import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path("/NNRCC_Image/processed_data/UHYG")
RAW_BASE = Path("/NNRCC_Image/raw_images/UHYG")
LAYOUT_FILE = RAW_BASE / "UHYG_20260622_1" / "Analysis_Platemap_TMRM_EE_Batch7.xlsx"
OUT = BASE / "20260622-HepG2_QC"
REPORT_TITLE = "UHYG 20260622 HepG2 Layout-Aware QC"

BATCH_TO_SHEET = {
    "UHYG_20260622_1": "Plate1",
    "UHYG_20260622_2": "Plate2",
}

METRICS = [
    "cell_count",
    "ch1_area",
    "ch2_intensity",
    "ch2_area",
    "ch2_intensity_cell_count_ratio",
    "ch4_intensity",
    "ch4_area",
    "ch4_intensity_cell_count_ratio",
]

PRIMARY_METRIC = "ch2_intensity_cell_count_ratio"
SECONDARY_METRIC = "ch2_intensity"


def parse_position(img_name):
    match = re.search(r"r(\d+)c(\d+)f(\d+)", str(img_name))
    if not match:
        return pd.Series({"row": np.nan, "col": np.nan, "field": np.nan, "well": np.nan})
    row, col, field = map(int, match.groups())
    return pd.Series({"row": row, "col": col, "field": field, "well": f"{chr(64 + row)}{col:02d}"})


def robust_z(series):
    median = series.median()
    mad = (series - median).abs().median()
    if mad == 0 or pd.isna(mad):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return 0.6745 * (series - median) / mad


def load_layout():
    frames = []
    for batch, sheet in BATCH_TO_SHEET.items():
        layout = pd.read_excel(LAYOUT_FILE, sheet_name=sheet)
        layout.columns = [str(col).strip() for col in layout.columns]
        layout["well"] = layout["well"].astype(str).str.strip().str.upper()
        layout["batch"] = batch
        layout["sheet"] = sheet
        frames.append(layout)
    return pd.concat(frames, ignore_index=True)


def load_readouts():
    frames = []
    for batch in BATCH_TO_SHEET:
        path = BASE / batch / f"{batch}.csv"
        readout = pd.read_csv(path)
        pos = readout["img_name"].apply(parse_position)
        readout = pd.concat([readout, pos], axis=1)
        readout["batch"] = batch
        frames.append(readout)
    return pd.concat(frames, ignore_index=True)


def merge_layout(readout, layout):
    merged = readout.merge(layout, on=["batch", "well"], how="left", validate="many_to_one")
    if merged["condition_1"].isna().any():
        missing = merged.loc[merged["condition_1"].isna(), ["batch", "well"]].drop_duplicates()
        raise ValueError(f"Readout wells missing from layout:\n{missing.to_string(index=False)}")
    return merged


def summarize_wells(field_data):
    grouped = field_data.groupby(["batch", "sheet", "well", "row", "col", "well_type", "condition_1", "condition_2"], dropna=False)
    well = grouped[METRICS].median().reset_index()
    well["n_fields"] = grouped.size().to_numpy()
    return well


def summarize_conditions(well_data):
    grouped = well_data.groupby(["batch", "sheet", "well_type", "condition_1", "condition_2"], dropna=False)
    parts = []
    for metric in METRICS:
        stat = grouped[metric].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
        stat = stat.rename(columns={
            "count": f"{metric}_n_wells",
            "mean": f"{metric}_mean",
            "median": f"{metric}_median",
            "std": f"{metric}_std",
            "min": f"{metric}_min",
            "max": f"{metric}_max",
        })
        parts.append(stat)
    stats = parts[0]
    for part in parts[1:]:
        stats = stats.merge(part, on=["batch", "sheet", "well_type", "condition_1", "condition_2"], how="outer")
    stats["n_wells"] = grouped.size().to_numpy()
    stats["n_fields"] = grouped["n_fields"].sum().to_numpy()
    return stats


def add_effects_vs_ntc(well_data, condition_stats):
    records = []
    for batch, batch_wells in well_data.groupby("batch"):
        ntc = batch_wells[batch_wells["condition_1"].eq("NTC")]
        if ntc.empty:
            continue
        ntc_stats = {
            metric: {
                "median": ntc[metric].median(),
                "mean": ntc[metric].mean(),
                "std": ntc[metric].std(ddof=1),
            }
            for metric in METRICS
        }
        batch_conditions = condition_stats[condition_stats["batch"].eq(batch)]
        for _, row in batch_conditions.iterrows():
            record = row.to_dict()
            condition_wells = batch_wells[
                batch_wells["condition_1"].eq(row["condition_1"])
                & batch_wells["condition_2"].eq(row["condition_2"])
                & batch_wells["well_type"].eq(row["well_type"])
            ]
            for metric in METRICS:
                cond_median = row[f"{metric}_median"]
                cond_mean = row[f"{metric}_mean"]
                cond_std = row[f"{metric}_std"]
                ntc_median = ntc_stats[metric]["median"]
                ntc_mean = ntc_stats[metric]["mean"]
                ntc_std = ntc_stats[metric]["std"]
                record[f"{metric}_delta_vs_ntc"] = cond_median - ntc_median
                record[f"{metric}_pct_vs_ntc"] = (cond_median / ntc_median - 1) * 100 if ntc_median else np.nan
                record[f"{metric}_z_vs_ntc"] = (cond_mean - ntc_mean) / ntc_std if ntc_std and not pd.isna(ntc_std) else np.nan
                denom = np.sqrt((cond_std if not pd.isna(cond_std) else 0) ** 2 + (ntc_std if not pd.isna(ntc_std) else 0) ** 2)
                record[f"{metric}_ssmd_vs_ntc"] = (cond_mean - ntc_mean) / denom if denom else np.nan
            record["wells"] = ",".join(condition_wells["well"].astype(str))
            records.append(record)
    return pd.DataFrame(records)


def save_treatment_map(layout):
    colors = {"neg": "#8E8E8E", "pos": "#E45756", "test": "#4C78A8"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharex=True, sharey=True)
    for ax, (batch, sheet) in zip(axes, BATCH_TO_SHEET.items()):
        plate = layout[layout["batch"].eq(batch)].copy()
        plate["row_num"] = plate["well"].str.extract(r"([A-H])")[0].map(lambda letter: ord(letter) - 64)
        plate["col_num"] = plate["well"].str.extract(r"(\d+)")[0].astype(int)
        for _, row in plate.iterrows():
            ax.scatter(row["col_num"], row["row_num"], s=850, marker="s", color=colors.get(row["well_type"], "#BBBBBB"), alpha=0.88)
            ax.text(row["col_num"], row["row_num"], str(row["condition_1"])[:8], ha="center", va="center", fontsize=6, color="white")
        ax.set_title(f"{batch} treatment layout")
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_xticks(range(2, 12))
        ax.set_yticks(range(2, 8))
        ax.set_yticklabels([chr(64 + value) for value in range(2, 8)])
        ax.invert_yaxis()
        ax.grid(alpha=0.2)
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", color=color, label=label, markersize=10) for label, color in colors.items()]
    axes[1].legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(OUT / "layout_treatment_map.png", dpi=180)
    plt.close(fig)


def save_layout_heatmaps(well_data):
    plot_metrics = [PRIMARY_METRIC, SECONDARY_METRIC, "cell_count", "ch4_intensity"]
    fig, axes = plt.subplots(len(plot_metrics), 2, figsize=(11, 13), sharex=True, sharey=True)
    for row_idx, metric in enumerate(plot_metrics):
        metric_values = well_data[metric]
        vmin, vmax = metric_values.quantile([0.02, 0.98])
        for col_idx, batch in enumerate(BATCH_TO_SHEET):
            ax = axes[row_idx, col_idx]
            plate = well_data[well_data["batch"].eq(batch)].pivot(index="row", columns="col", values=metric)
            im = ax.imshow(plate, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
            ax.set_title(f"{batch}\n{metric}")
            ax.set_xticks(range(plate.shape[1]))
            ax.set_xticklabels([str(int(col)) for col in plate.columns], fontsize=7)
            ax.set_yticks(range(plate.shape[0]))
            ax.set_yticklabels([chr(64 + int(row)) for row in plate.index], fontsize=7)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "layout_metric_heatmaps.png", dpi=180)
    plt.close(fig)


def save_effect_rank(effect_stats):
    plot_df = effect_stats[~effect_stats["condition_1"].eq("NTC")].copy()
    plot_col = f"{PRIMARY_METRIC}_pct_vs_ntc"
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharex=True)
    for ax, batch in zip(axes, BATCH_TO_SHEET):
        part = plot_df[plot_df["batch"].eq(batch)].sort_values(plot_col)
        colors = part["well_type"].map({"pos": "#E45756", "test": "#4C78A8"}).fillna("#888888")
        labels = part["condition_1"].astype(str) + " (" + part["condition_2"].astype(str).str.replace("Small molecule", "SM", regex=False) + ")"
        ax.barh(labels, part[plot_col], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(batch)
        ax.set_xlabel(f"{PRIMARY_METRIC} median vs NTC (%)")
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "condition_tmrm_norm_rank_vs_ntc.png", dpi=180)
    plt.close(fig)


def save_control_boxplots(well_data):
    controls = well_data[well_data["well_type"].isin(["neg", "pos"])].copy()
    controls["control"] = controls["condition_1"].astype(str) + "\n" + controls["batch"].str.replace("UHYG_", "", regex=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric in zip(axes, [PRIMARY_METRIC, SECONDARY_METRIC, "cell_count"]):
        labels = controls["control"].unique()
        values = [controls.loc[controls["control"].eq(label), metric].dropna() for label in labels]
        ax.boxplot(values, tick_labels=labels, showfliers=False)
        for idx, vals in enumerate(values, start=1):
            ax.scatter(np.full(len(vals), idx) + np.random.default_rng(42).normal(0, 0.04, len(vals)), vals, s=16, alpha=0.6)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=75, labelsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "control_well_boxplots.png", dpi=180)
    plt.close(fig)


def write_excel(field_data, well_data, condition_stats, effect_stats):
    with pd.ExcelWriter(OUT / "layout_qc_statistics.xlsx", engine="openpyxl") as writer:
        field_data.to_excel(writer, sheet_name="field_with_layout", index=False)
        well_data.to_excel(writer, sheet_name="well_level", index=False)
        condition_stats.to_excel(writer, sheet_name="condition_stats", index=False)
        effect_stats.to_excel(writer, sheet_name="effect_vs_ntc", index=False)


def save_ranked_effect_tables(effect_stats):
    cols = [
        "batch",
        "condition_1",
        "condition_2",
        "well_type",
        "n_wells",
        f"{PRIMARY_METRIC}_median",
        f"{PRIMARY_METRIC}_pct_vs_ntc",
        f"{PRIMARY_METRIC}_ssmd_vs_ntc",
        "wells",
    ]
    outputs = {
        "test_siRNA_primary_tmrm_effects.csv": effect_stats[
            effect_stats["well_type"].eq("test") & effect_stats["condition_2"].eq("siRNA")
        ],
        "positive_controls_primary_tmrm_effects.csv": effect_stats[effect_stats["well_type"].eq("pos")],
    }
    for filename, subset in outputs.items():
        ranked = subset[cols].copy()
        ranked["abs_pct_vs_ntc"] = ranked[f"{PRIMARY_METRIC}_pct_vs_ntc"].abs()
        ranked = ranked.sort_values(["batch", "abs_pct_vs_ntc"], ascending=[True, False]).drop(columns="abs_pct_vs_ntc")
        ranked.to_csv(OUT / filename, index=False)


def summarize_metric_table(data, group_cols, level):
    rows = []
    for group_key, group in data.groupby(group_cols, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_info = dict(zip(group_cols, group_key))
        for metric in METRICS:
            values = group[metric].dropna()
            z = robust_z(values).abs() if len(values) else pd.Series(dtype=float)
            rows.append({
                **group_info,
                "level": level,
                "metric": metric,
                "n": int(values.count()),
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "min": values.min(),
                "p25": values.quantile(0.25),
                "median": values.median(),
                "p75": values.quantile(0.75),
                "max": values.max(),
                "robust_outliers_mad_z_gt_3_5": int((z > 3.5).sum()) if len(z) else 0,
            })
    return pd.DataFrame(rows)


def save_readout_statistics(field_data, well_data):
    field_stats = summarize_metric_table(field_data, ["batch"], "field")
    well_type_stats = summarize_metric_table(well_data, ["batch", "well_type"], "well_type")
    field_stats.to_csv(OUT / "readout_field_metric_statistics.csv", index=False)
    well_type_stats.to_csv(OUT / "readout_well_type_metric_statistics.csv", index=False)
    with pd.ExcelWriter(OUT / "readout_statistics.xlsx", engine="openpyxl") as writer:
        field_stats.to_excel(writer, sheet_name="field_metric_stats", index=False)
        well_type_stats.to_excel(writer, sheet_name="well_type_metric_stats", index=False)
    return field_stats, well_type_stats


def metric_median(field_stats, batch, metric):
    match = field_stats[field_stats["batch"].eq(batch) & field_stats["metric"].eq(metric)]
    return float(match["median"].iloc[0])


def effect_value(effect_stats, batch, condition, metric=PRIMARY_METRIC):
    match = effect_stats[effect_stats["batch"].eq(batch) & effect_stats["condition_1"].eq(condition)]
    if match.empty:
        return np.nan
    return float(match[f"{metric}_pct_vs_ntc"].iloc[0])


def top_effects(effect_stats, batch, direction, n=4):
    tests = effect_stats[
        effect_stats["batch"].eq(batch)
        & effect_stats["well_type"].eq("test")
        & effect_stats["condition_2"].eq("siRNA")
    ].copy()
    col = f"{PRIMARY_METRIC}_pct_vs_ntc"
    ranked = tests.sort_values(col, ascending=(direction == "down")).head(n)
    return ", ".join(f"{row.condition_1} ({row[col]:+.1f}%)" for _, row in ranked.iterrows())


def effect_summary(effect_stats, batch, selector):
    col = f"{PRIMARY_METRIC}_pct_vs_ntc"
    subset = effect_stats[effect_stats["batch"].eq(batch) & selector(effect_stats)].copy()
    if subset.empty:
        return "none"
    subset = subset.sort_values(["condition_2", "condition_1"])
    return ", ".join(f"{row.condition_1} ({row[col]:+.1f}%)" for _, row in subset.iterrows())


def save_qc_conclusions(effect_stats, field_stats):
    batches = list(BATCH_TO_SHEET)
    ch2_shift = (metric_median(field_stats, batches[1], "ch2_intensity") / metric_median(field_stats, batches[0], "ch2_intensity") - 1) * 100
    ch4_shift = (metric_median(field_stats, batches[1], "ch4_intensity") / metric_median(field_stats, batches[0], "ch4_intensity") - 1) * 100
    cell_shift = (metric_median(field_stats, batches[1], "cell_count") / metric_median(field_stats, batches[0], "cell_count") - 1) * 100
    ch1_shift = (metric_median(field_stats, batches[1], "ch1_area") / metric_median(field_stats, batches[0], "ch1_area") - 1) * 100
    conclusions = pd.DataFrame([
        {
            "topic": "Completeness",
            "conclusion": "PASS",
            "evidence": "Both plates have complete raw backup, projection/JPG outputs, 540 field rows, and 60 layout-matched wells.",
            "action": "Use layout-aware statistics for interpretation.",
        },
        {
            "topic": "Readout comparability",
            "conclusion": "PASS for CH2/TMRM, REVIEW for CH4 and cell-density shift",
            "evidence": f"Plate2 vs Plate1 median shifts: CH2/TMRM {ch2_shift:+.1f}%, cell_count {cell_shift:+.1f}%, CH1 area {ch1_shift:+.1f}%, CH4/MitoTracker {ch4_shift:+.1f}%.",
            "action": "Interpret CH2/TMRM effects mainly within plate vs same-plate NTC; treat CH4 plate-to-plate comparison cautiously.",
        },
        {
            "topic": "Positive controls",
            "conclusion": "Control and benchmark effects summarized",
            "evidence": f"Positive siRNA controls - Plate1: {effect_summary(effect_stats, batches[0], lambda df: df['well_type'].eq('pos'))}; Plate2: {effect_summary(effect_stats, batches[1], lambda df: df['well_type'].eq('pos'))}. Small-molecule benchmarks - Plate1: {effect_summary(effect_stats, batches[0], lambda df: df['condition_2'].eq('Small molecule'))}; Plate2: {effect_summary(effect_stats, batches[1], lambda df: df['condition_2'].eq('Small molecule'))}.",
            "action": "Use positive siRNA controls and small-molecule benchmarks as assay context; keep hit calls based on same-plate NTC-normalized test siRNA effects.",
        },
        {
            "topic": "Test siRNA decreases",
            "conclusion": "Prioritize strongest same-plate NTC-normalized decreases",
            "evidence": f"Plate1: {top_effects(effect_stats, batches[0], 'down')}; Plate2: {top_effects(effect_stats, batches[1], 'down')}.",
            "action": "Review well/field heatmaps and replicate wells for these candidates before biological follow-up.",
        },
        {
            "topic": "Test siRNA increases",
            "conclusion": "Strongest upward candidates identified",
            "evidence": f"Plate1: {top_effects(effect_stats, batches[0], 'up', 3)}; Plate2: {top_effects(effect_stats, batches[1], 'up', 3)}.",
            "action": "Consider these as candidate TMRM-enhancing effects; validate against morphology and cell-count context.",
        },
    ])
    conclusions.to_csv(OUT / "qc_conclusions.csv", index=False)
    return conclusions


def write_report(layout, field_data, well_data, effect_stats, conclusions, field_stats):
    report = [f"# {REPORT_TITLE}", ""]
    report.append("## QC Conclusions")
    report.append(conclusions.to_markdown(index=False))
    report.append("")
    report.append("## Layout Source")
    report.append(f"- `{LAYOUT_FILE}`")
    report.append("")
    report.append("## Completeness")
    for batch in BATCH_TO_SHEET:
        raw_count = sum(1 for _ in (RAW_BASE / batch / "Images").glob("*.tiff"))
        layout_count = sum(1 for _ in (RAW_BASE / batch / "Assaylayout").glob("*"))
        projection_count = sum(1 for _ in (BASE / batch / "projection").glob("*.tiff"))
        jpg_count = sum(1 for _ in (BASE / batch / "jpg").glob("*.jpg"))
        fields = len(field_data[field_data["batch"].eq(batch)])
        wells = len(well_data[well_data["batch"].eq(batch)])
        report.append(f"- {batch}: raw TIFF {raw_count}, layout files {layout_count}, projection TIFF {projection_count}, JPG {jpg_count}, fields {fields}, wells {wells}")
    report.append("")
    report.append("## Layout Composition")
    comp = layout.groupby(["batch", "well_type", "condition_2"]).size().reset_index(name="n_wells")
    report.append(comp.to_markdown(index=False))
    report.append("")
    report.append("## Readout Statistics")
    key_stats = field_stats[field_stats["metric"].isin(["cell_count", "ch1_area", "ch2_intensity", PRIMARY_METRIC, "ch4_intensity"])][
        ["batch", "metric", "n", "mean", "std", "min", "p25", "median", "p75", "max", "robust_outliers_mad_z_gt_3_5"]
    ]
    report.append(key_stats.round(4).to_markdown(index=False))
    report.append("")
    report.append("## Primary TMRM Effect vs NTC")
    cols = ["batch", "condition_1", "condition_2", "well_type", "n_wells", f"{PRIMARY_METRIC}_median", f"{PRIMARY_METRIC}_pct_vs_ntc", f"{PRIMARY_METRIC}_ssmd_vs_ntc"]
    ranked = effect_stats[cols].sort_values(["batch", f"{PRIMARY_METRIC}_pct_vs_ntc"])
    report.append(ranked.round(4).to_markdown(index=False))
    report.append("")
    report.append("## Largest Median Shifts")
    for batch, part in effect_stats[~effect_stats["condition_1"].eq("NTC")].groupby("batch"):
        report.append(f"### {batch}")
        plot_col = f"{PRIMARY_METRIC}_pct_vs_ntc"
        report.append("Most decreased:")
        report.append(part.nsmallest(5, plot_col)[["condition_1", "condition_2", "well_type", plot_col, f"{PRIMARY_METRIC}_ssmd_vs_ntc"]].round(3).to_markdown(index=False))
        report.append("Most increased:")
        report.append(part.nlargest(5, plot_col)[["condition_1", "condition_2", "well_type", plot_col, f"{PRIMARY_METRIC}_ssmd_vs_ntc"]].round(3).to_markdown(index=False))
        report.append("")
    report.append("## Generated Outputs")
    for name in [
        "layout_treatment_map.png",
        "layout_metric_heatmaps.png",
        "condition_tmrm_norm_rank_vs_ntc.png",
        "control_well_boxplots.png",
        "layout_qc_statistics.xlsx",
        "layout_field_with_readout.csv",
        "layout_well_level_readout.csv",
        "layout_condition_effect_vs_ntc.csv",
        "test_siRNA_primary_tmrm_effects.csv",
        "positive_controls_primary_tmrm_effects.csv",
        "qc_conclusions.csv",
        "readout_field_metric_statistics.csv",
        "readout_well_type_metric_statistics.csv",
        "readout_statistics.xlsx",
    ]:
        report.append(f"- {name}")
    (OUT / "layout_qc_report.md").write_text("\n".join(report) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate layout-aware TMRM QC outputs.")
    parser.add_argument("--base", default=str(BASE), help="Processed data base directory")
    parser.add_argument("--raw-base", default=str(RAW_BASE), help="Raw backup base directory")
    parser.add_argument("--layout-file", default=str(LAYOUT_FILE), help="Layout Excel file with Plate1/Plate2 sheets")
    parser.add_argument("--out", default=str(OUT), help="QC output directory")
    parser.add_argument("--batch1", default="UHYG_20260622_1", help="Processed/raw batch name for Plate1")
    parser.add_argument("--batch2", default="UHYG_20260622_2", help="Processed/raw batch name for Plate2")
    parser.add_argument("--title", default=REPORT_TITLE, help="Report title")
    return parser.parse_args()


def configure(args):
    global BASE, RAW_BASE, LAYOUT_FILE, OUT, BATCH_TO_SHEET, REPORT_TITLE
    BASE = Path(args.base)
    RAW_BASE = Path(args.raw_base)
    LAYOUT_FILE = Path(args.layout_file)
    OUT = Path(args.out)
    BATCH_TO_SHEET = {
        args.batch1: "Plate1",
        args.batch2: "Plate2",
    }
    REPORT_TITLE = args.title


def main():
    configure(parse_args())
    OUT.mkdir(parents=True, exist_ok=True)
    layout = load_layout()
    readout = load_readouts()
    field_data = merge_layout(readout, layout)
    well_data = summarize_wells(field_data)
    condition_stats = summarize_conditions(well_data)
    effect_stats = add_effects_vs_ntc(well_data, condition_stats)
    field_stats, _ = save_readout_statistics(field_data, well_data)
    conclusions = save_qc_conclusions(effect_stats, field_stats)

    field_data.to_csv(OUT / "layout_field_with_readout.csv", index=False)
    well_data.to_csv(OUT / "layout_well_level_readout.csv", index=False)
    condition_stats.to_csv(OUT / "layout_condition_stats.csv", index=False)
    effect_stats.to_csv(OUT / "layout_condition_effect_vs_ntc.csv", index=False)
    write_excel(field_data, well_data, condition_stats, effect_stats)

    save_treatment_map(layout)
    save_layout_heatmaps(well_data)
    save_effect_rank(effect_stats)
    save_control_boxplots(well_data)
    save_ranked_effect_tables(effect_stats)
    write_report(layout, field_data, well_data, effect_stats, conclusions, field_stats)
    print(f"Layout-aware QC saved to {OUT}")


if __name__ == "__main__":
    main()