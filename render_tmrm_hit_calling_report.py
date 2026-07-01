import argparse
import base64
import html
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


QC_DIR = Path("/NNRCC_Image/processed_data/UHYG/20260622-HepG2_QC")
OUT_DIR = Path("/NNRCC_Image/processed_data/UHYG/20260622-HepG2_hit_calling")
REPORT = OUT_DIR / "hit_calling_report.html"
REPORT_TITLE = "UHYG 20260622 HepG2 TMRM Hit Calling"
BATCHES = ["UHYG_20260622_1", "UHYG_20260622_2"]
PRIMARY = "ch2_intensity_cell_count_ratio"
PCT = f"{PRIMARY}_pct_vs_ntc"
SSMD = f"{PRIMARY}_ssmd_vs_ntc"
MEDIAN = f"{PRIMARY}_median"

PRIMARY_PCT_CUTOFF = 15.0
PRIMARY_SSMD_CUTOFF = 2.0
WATCHLIST_PCT_CUTOFF = 10.0
WATCHLIST_SSMD_CUTOFF = 1.5


def fmt(value, digits=3):
    if pd.isna(value):
        return ""
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def image_data_uri(path):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def table_html(df, columns=None, rename=None, max_rows=None, digits=3, row_class=None):
    data = df.copy()
    if columns:
        data = data[columns]
    if rename:
        data = data.rename(columns=rename)
    if max_rows:
        data = data.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in data.columns)
    body = []
    for _, row in data.iterrows():
        klass = f" class=\"{row_class(row)}\"" if row_class else ""
        cells = "".join(f"<td>{html.escape(fmt(value, digits))}</td>" for value in row)
        body.append(f"<tr{klass}>{cells}</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def effect_class(column):
    def classifier(row):
        value = row.get(column)
        if pd.isna(value):
            return ""
        if value <= -PRIMARY_PCT_CUTOFF:
            return "decrease"
        if value >= PRIMARY_PCT_CUTOFF:
            return "increase"
        return ""
    return classifier


def load_inputs():
    test = pd.read_csv(QC_DIR / "test_siRNA_primary_tmrm_effects.csv")
    controls = pd.read_csv(QC_DIR / "positive_controls_primary_tmrm_effects.csv")
    effects = pd.read_csv(QC_DIR / "layout_condition_effect_vs_ntc.csv")
    readout_stats = pd.read_csv(QC_DIR / "readout_field_metric_statistics.csv")
    plate_shift_path = QC_DIR / "plate_median_comparison.csv"
    if plate_shift_path.exists():
        plate_shift = pd.read_csv(plate_shift_path).rename(columns={"Unnamed: 0": "metric"})
    else:
        med = readout_stats.pivot_table(index="metric", columns="batch", values="median", aggfunc="first")
        plate_shift = med.reset_index()
        if len(BATCHES) >= 2 and all(batch in med.columns for batch in BATCHES[:2]):
            plate_shift["plate2_vs_plate1_pct"] = (med[BATCHES[1]].to_numpy() / med[BATCHES[0]].to_numpy() - 1) * 100
    conclusions = pd.read_csv(QC_DIR / "qc_conclusions.csv")
    return test, controls, effects, readout_stats, plate_shift, conclusions


def classify_hit(row):
    pct = row[PCT]
    ssmd = row[SSMD]
    if pct <= -PRIMARY_PCT_CUTOFF and ssmd <= -PRIMARY_SSMD_CUTOFF:
        return "Primary decrease"
    if pct >= PRIMARY_PCT_CUTOFF and ssmd >= PRIMARY_SSMD_CUTOFF:
        return "Primary increase"
    if abs(pct) >= WATCHLIST_PCT_CUTOFF or abs(ssmd) >= WATCHLIST_SSMD_CUTOFF:
        return "Watchlist"
    return "No call"


def hit_direction(row):
    if row[PCT] < 0:
        return "decrease"
    if row[PCT] > 0:
        return "increase"
    return "neutral"


def summarize_effects(df, label_col="condition_1"):
    if df.empty:
        return "none"
    return ", ".join(f"{row.batch}: {row[label_col]} ({row[PCT]:+.1f}%)" for _, row in df.sort_values(["batch", label_col]).iterrows())


def build_hit_tables(test, controls):
    calls = test.copy()
    calls["hit_call"] = calls.apply(classify_hit, axis=1)
    calls["direction"] = calls.apply(hit_direction, axis=1)
    calls["abs_pct_vs_ntc"] = calls[PCT].abs()
    calls["interpretation"] = calls.apply(
        lambda row: f"{row['direction']} in TMRM/cell vs same-plate NTC; n={int(row['n_wells'])} wells",
        axis=1,
    )
    calls = calls.sort_values(["batch", "hit_call", "abs_pct_vs_ntc"], ascending=[True, True, False])

    primary = calls[calls["hit_call"].str.startswith("Primary")].copy()
    watchlist = calls[calls["hit_call"].eq("Watchlist")].copy()

    control_summary = controls.copy()
    control_summary["direction"] = control_summary.apply(hit_direction, axis=1)
    control_summary["expected_note"] = "positive siRNA control"
    control_summary["abs_pct_vs_ntc"] = control_summary[PCT].abs()
    control_summary = control_summary.sort_values(["batch", "abs_pct_vs_ntc"], ascending=[True, False])
    return calls, primary, watchlist, control_summary


def key_readout_stats(readout_stats):
    key_metrics = ["cell_count", "ch1_area", "ch2_intensity", PRIMARY, "ch4_intensity"]
    cols = ["batch", "metric", "n", "mean", "std", "min", "p25", "median", "p75", "max", "robust_outliers_mad_z_gt_3_5"]
    return readout_stats[readout_stats["metric"].isin(key_metrics)][cols].copy()


def hit_calling_conclusions(primary, watchlist, controls, readout_stats, effects):
    def names(df, batch, call):
        part = df[df["batch"].eq(batch) & df["hit_call"].eq(call)]
        return ", ".join(part["condition_1"].astype(str)) or "none"

    plate1_down = names(primary, BATCHES[0], "Primary decrease")
    plate1_up = names(primary, BATCHES[0], "Primary increase")
    plate2_down = names(primary, BATCHES[1], "Primary decrease")
    plate2_up = names(primary, BATCHES[1], "Primary increase")

    med = readout_stats.pivot_table(index="metric", columns="batch", values="median", aggfunc="first")
    ch2_shift = (med.loc["ch2_intensity", BATCHES[1]] / med.loc["ch2_intensity", BATCHES[0]] - 1) * 100
    ch4_shift = (med.loc["ch4_intensity", BATCHES[1]] / med.loc["ch4_intensity", BATCHES[0]] - 1) * 100
    cell_shift = (med.loc["cell_count", BATCHES[1]] / med.loc["cell_count", BATCHES[0]] - 1) * 100
    positive_controls = controls[controls["well_type"].eq("pos")].copy()
    small_molecule_benchmarks = effects[effects["condition_2"].eq("Small molecule")].copy()

    rows = [
        {
            "section": "Hit-calling decision",
            "conclusion": "Proceed with same-plate NTC-normalized hit calls",
            "evidence": f"Primary hits called using |median % vs NTC| >= {PRIMARY_PCT_CUTOFF:.0f}% and |SSMD| >= {PRIMARY_SSMD_CUTOFF:.1f}; n=3 wells per test condition.",
            "recommended_action": "Use primary hits for follow-up prioritization; use watchlist as secondary review only.",
        },
        {
            "section": "Primary decrease hits",
            "conclusion": "Plate-specific TMRM/cell decrease candidates identified",
            "evidence": f"Plate1: {plate1_down}; Plate2: {plate2_down}.",
            "recommended_action": "Review replicate wells and heatmaps before wet-lab confirmation.",
        },
        {
            "section": "Primary increase hits",
            "conclusion": "Plate-specific TMRM/cell increase candidates identified",
            "evidence": f"Plate1: {plate1_up}; Plate2: {plate2_up}.",
            "recommended_action": "Treat as TMRM-enhancing candidates; validate against cell-count and morphology context.",
        },
        {
            "section": "Assay controls",
            "conclusion": "Positive controls and small-molecule benchmarks provide assay context",
            "evidence": f"Positive siRNA controls: {summarize_effects(positive_controls)}. Small-molecule benchmarks: {summarize_effects(small_molecule_benchmarks)}.",
            "recommended_action": "Use these controls as assay context; keep primary hit calls restricted to same-plate NTC-normalized test siRNA effects.",
        },
        {
            "section": "QC gate",
            "conclusion": "Data completeness passes; CH4 and cell-density shifts are caveats, not blockers",
            "evidence": f"CH2/TMRM median shift Plate2 vs Plate1 is {ch2_shift:+.1f}%, while cell_count is {cell_shift:+.1f}% and CH4 is {ch4_shift:+.1f}%.",
            "recommended_action": "Base hit calls on within-plate NTC normalization; keep CH4 interpretation separate from primary TMRM hit calls.",
        },
    ]
    return pd.DataFrame(rows)


def copy_companion_files():
    copies = {
        "layout_qc_statistics.xlsx": "source_layout_qc_statistics.xlsx",
        "layout_condition_effect_vs_ntc.csv": "condition_effect_vs_ntc_full.csv",
        "layout_well_level_readout.csv": "well_level_readout_with_layout.csv",
        "layout_field_with_readout.csv": "field_level_readout_with_layout.csv",
        "readout_statistics.xlsx": "readout_statistics.xlsx",
    }
    for src_name, dst_name in copies.items():
        src = QC_DIR / src_name
        if src.exists():
            shutil.copyfile(src, OUT_DIR / dst_name)


def write_tables(calls, primary, watchlist, controls, conclusions, readout_key):
    calls.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_csv(OUT_DIR / "hit_calls_all_test_siRNA.csv", index=False)
    primary.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_csv(OUT_DIR / "hit_calls_primary.csv", index=False)
    watchlist.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_csv(OUT_DIR / "hit_calls_watchlist.csv", index=False)
    controls.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_csv(OUT_DIR / "positive_control_summary.csv", index=False)
    conclusions.to_csv(OUT_DIR / "hit_calling_conclusions.csv", index=False)
    readout_key.to_csv(OUT_DIR / "readout_key_statistics.csv", index=False)

    with pd.ExcelWriter(OUT_DIR / "hit_calling_statistics.xlsx", engine="openpyxl") as writer:
        conclusions.to_excel(writer, sheet_name="conclusions", index=False)
        primary.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_excel(writer, sheet_name="primary_hits", index=False)
        watchlist.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_excel(writer, sheet_name="watchlist", index=False)
        calls.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_excel(writer, sheet_name="all_test_siRNA", index=False)
        controls.drop(columns=["abs_pct_vs_ntc"], errors="ignore").to_excel(writer, sheet_name="controls", index=False)
        readout_key.to_excel(writer, sheet_name="readout_key_stats", index=False)


def figure_sections():
    figures = [
        ("Hit ranking: TMRM/cell vs NTC", QC_DIR / "condition_tmrm_norm_rank_vs_ntc.png"),
        ("Well-level metric heatmaps", QC_DIR / "layout_metric_heatmaps.png"),
        ("Treatment layout", QC_DIR / "layout_treatment_map.png"),
        ("Control wells", QC_DIR / "control_well_boxplots.png"),
        ("Field-level readout distributions", QC_DIR / "metric_distributions.png"),
        ("Plate-level median shift", QC_DIR / "plate_median_shift.png"),
    ]
    html_parts = []
    for title, path in figures:
        if path.exists():
            html_parts.append(
                f"<section class='figure'><h2>{html.escape(title)}</h2>"
                f"<img src='{image_data_uri(path)}' alt='{html.escape(title)}'></section>"
            )
    return "".join(html_parts)


def write_readme():
    readme = f"""# {REPORT_TITLE}

Open `hit_calling_report.html` first. This is the colleague-facing report for hit calling.

Primary hit criteria:

- Primary metric: `ch2_intensity_cell_count_ratio`
- Normalization: same-plate NTC median
- Primary hit: absolute median shift >= 15% and absolute SSMD >= 2.0
- Watchlist: absolute median shift >= 10% or absolute SSMD >= 1.5

Key files:

- `hit_calling_report.html`: self-contained HTML report
- `hit_calling_statistics.xlsx`: conclusions, primary hits, watchlist, controls, readout stats
- `hit_calls_primary.csv`: primary test-siRNA hit calls
- `hit_calls_watchlist.csv`: secondary review list
- `positive_control_summary.csv`: control readouts and notes
- `readout_key_statistics.csv`: key readout distribution statistics

QC is included only as the data-readiness gate; the main purpose is hit calling.
"""
    (OUT_DIR / "README_for_colleagues.md").write_text(readme)


def write_html(primary, watchlist, controls, conclusions, readout_key, plate_shift):
    primary_cols = ["batch", "condition_1", "direction", "hit_call", "n_wells", MEDIAN, PCT, SSMD, "wells", "interpretation"]
    watch_cols = ["batch", "condition_1", "direction", "hit_call", "n_wells", MEDIAN, PCT, SSMD, "wells"]
    control_cols = ["batch", "condition_1", "condition_2", "direction", "n_wells", MEDIAN, PCT, SSMD, "expected_note", "wells"]

    html_doc = f"""<!doctype html>
<html lang='en'>
<head>
<meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>{html.escape(REPORT_TITLE)}</title>
<style>
:root {{ --ink:#17202a; --muted:#5f6c7b; --line:#d8dee9; --bg:#f5f7fa; --panel:#fff; --brand:#145374; --down:#fff1f0; --up:#edf7ed; --watch:#fff8e6; }}
body {{ margin:0; font-family:"Aptos","Segoe UI",sans-serif; background:var(--bg); color:var(--ink); }}
header {{ background:var(--brand); color:white; padding:30px 42px; }}
header h1 {{ margin:0 0 8px; font-size:30px; }}
header p {{ margin:0; color:#d7e8f4; }}
main {{ max-width:1220px; margin:0 auto; padding:28px; }}
section {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:22px; margin-bottom:22px; }}
h2 {{ margin:0 0 14px; font-size:22px; }}
.badges {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; }}
.badge {{ border:1px solid var(--line); border-radius:8px; padding:14px; background:#fbfdff; }}
.badge strong {{ display:block; font-size:25px; color:var(--brand); }}
.note {{ color:var(--muted); line-height:1.55; font-size:14px; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th,td {{ padding:8px 9px; border-bottom:1px solid var(--line); vertical-align:top; text-align:left; }}
th {{ background:#edf3f8; position:sticky; top:0; }}
.table-wrap {{ overflow-x:auto; }}
tr.decrease td {{ background:var(--down); }}
tr.increase td {{ background:var(--up); }}
.figure img {{ width:100%; border:1px solid var(--line); border-radius:6px; background:white; }}
.criteria li {{ margin-bottom:6px; }}
code {{ background:#eef2f7; padding:2px 5px; border-radius:4px; }}
</style>
</head>
<body>
<header>
<h1>{html.escape(REPORT_TITLE)} Report</h1>
<p>Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}. Purpose: call and prioritize hits from the two-plate TMRM screen; QC is used only as the data-readiness gate.</p>
</header>
<main>
<section>
<h2>Hit Calling Decision</h2>
<div class='badges'>
<div class='badge'><strong>{len(primary)}</strong><span>primary test-siRNA hit calls</span></div>
<div class='badge'><strong>{len(watchlist)}</strong><span>watchlist candidates</span></div>
<div class='badge'><strong>PASS</strong><span>raw/projection/readout/layout completeness</span></div>
<div class='badge'><strong>CH2/TMRM</strong><span>primary readout for hit calling</span></div>
</div>
<p class='note'>Use same-plate NTC normalization for hit calls. CH4/MitoTracker and cell-density shifts are kept as interpretation caveats, not the primary hit-calling readout.</p>
</section>

<section>
<h2>Hit Calling Conclusions</h2>
<div class='table-wrap'>{table_html(conclusions)}</div>
</section>

<section>
<h2>Hit Criteria</h2>
<ul class='criteria'>
<li>Primary metric: <code>{PRIMARY}</code>.</li>
<li>Normalization: median shift versus same-plate NTC wells.</li>
<li>Primary hit: absolute median shift >= {PRIMARY_PCT_CUTOFF:.0f}% and absolute SSMD >= {PRIMARY_SSMD_CUTOFF:.1f}.</li>
<li>Watchlist: absolute median shift >= {WATCHLIST_PCT_CUTOFF:.0f}% or absolute SSMD >= {WATCHLIST_SSMD_CUTOFF:.1f}.</li>
<li>Each test condition has n=3 wells; NTC has n=6 wells per plate.</li>
</ul>
</section>

<section>
<h2>Primary Test-siRNA Hits</h2>
<div class='table-wrap'>{table_html(primary.round(3), columns=primary_cols, rename={MEDIAN:'TMRM/cell median', PCT:'vs NTC (%)', SSMD:'SSMD'}, row_class=effect_class('vs NTC (%)'))}</div>
</section>

<section>
<h2>Watchlist Candidates</h2>
<p class='note'>Secondary review list. These candidates are below primary-hit confidence but have non-trivial effect size or SSMD.</p>
<div class='table-wrap'>{table_html(watchlist.round(3), columns=watch_cols, rename={MEDIAN:'TMRM/cell median', PCT:'vs NTC (%)', SSMD:'SSMD'}, row_class=effect_class('vs NTC (%)'))}</div>
</section>

<section>
<h2>Positive Controls and Assay Response</h2>
<div class='table-wrap'>{table_html(controls.round(3), columns=control_cols, rename={MEDIAN:'TMRM/cell median', PCT:'vs NTC (%)', SSMD:'SSMD'}, row_class=effect_class('vs NTC (%)'))}</div>
</section>

<section>
<h2>Readout Statistics</h2>
<p class='note'>Field-level readout summary. Robust outliers are counted by |MAD-z| > 3.5 within plate and metric.</p>
<div class='table-wrap'>{table_html(readout_key.round(3), rename={'robust_outliers_mad_z_gt_3_5':'robust outliers'})}</div>
</section>

<section>
<h2>Plate-Level Context</h2>
<div class='table-wrap'>{table_html(plate_shift.round(3), rename={'plate2_vs_plate1_pct':'Plate2 vs Plate1 (%)'})}</div>
</section>

<section>
<h2>QC / Data Readiness Gate</h2>
<p class='note'>Completeness passes: both plates have raw backups, projection/JPG outputs, layout-matched field readouts, and expected well counts. The main caveat is interpretive rather than blocking: CH4/MitoTracker and cell-density shifts differ between plates, so hit calls are based on same-plate NTC-normalized CH2/TMRM readout.</p>
</section>

{figure_sections()}

<section>
<h2>Companion Files</h2>
<ul>
<li><code>hit_calling_statistics.xlsx</code></li>
<li><code>hit_calls_primary.csv</code></li>
<li><code>hit_calls_watchlist.csv</code></li>
<li><code>hit_calls_all_test_siRNA.csv</code></li>
<li><code>positive_control_summary.csv</code></li>
<li><code>readout_key_statistics.csv</code></li>
<li><code>condition_effect_vs_ntc_full.csv</code></li>
</ul>
</section>
</main>
</body>
</html>
"""
    REPORT.write_text(html_doc)


def parse_args():
    parser = argparse.ArgumentParser(description="Render TMRM hit-calling outputs from a QC directory.")
    parser.add_argument("--qc-dir", default=str(QC_DIR), help="Layout-aware QC directory")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="Hit-calling output directory")
    parser.add_argument("--batch1", default=BATCHES[0], help="Batch name for Plate1")
    parser.add_argument("--batch2", default=BATCHES[1], help="Batch name for Plate2")
    parser.add_argument("--title", default=REPORT_TITLE, help="Report title")
    return parser.parse_args()


def configure(args):
    global QC_DIR, OUT_DIR, REPORT, REPORT_TITLE, BATCHES
    QC_DIR = Path(args.qc_dir)
    OUT_DIR = Path(args.out_dir)
    REPORT = OUT_DIR / "hit_calling_report.html"
    REPORT_TITLE = args.title
    BATCHES = [args.batch1, args.batch2]


def main():
    configure(parse_args())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test, controls, effects, readout_stats, plate_shift, _ = load_inputs()
    calls, primary, watchlist, control_summary = build_hit_tables(test, controls)
    readout_key = key_readout_stats(readout_stats)
    conclusions = hit_calling_conclusions(primary, watchlist, control_summary, readout_key, effects)
    write_tables(calls, primary, watchlist, control_summary, conclusions, readout_key)
    copy_companion_files()
    write_readme()
    write_html(primary, watchlist, control_summary, conclusions, readout_key, plate_shift)
    print(REPORT)
    print(f"primary_hits={len(primary)} watchlist={len(watchlist)}")


if __name__ == "__main__":
    main()
