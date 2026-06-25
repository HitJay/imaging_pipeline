# HepG2 TMRM Hit-Calling Pipeline

This repository contains the image-processing and hit-calling workflow used for UHYG HepG2 TMRM Operetta CLS batches.

The main analysis goal is **calling and prioritizing hits** from the TMRM screen. QC is used as a data-readiness gate and interpretation support, not as the final deliverable.

## Directory Conventions

Raw exports from UHYG usually arrive under:

```bash
/TDE_TV/shared_folder/UHYG/01 Operetta CLS/96wp/<YYYYMMDD>-HepG2/<Plate export folder>/
```

Each plate export should contain:

```text
Assaylayout/
Images/
```

Always keep a raw backup under:

```bash
/NNRCC_Image/raw_images/UHYG/UHYG_<YYYYMMDD>_<plate>/
```

Processed data and reports go under:

```bash
/NNRCC_Image/processed_data/UHYG/UHYG_<YYYYMMDD>_<plate>/
/NNRCC_Image/processed_data/UHYG/<YYYYMMDD>-HepG2_hit_calling/
```

## Required Raw Backup

Do not rely only on `/TDE_TV`, and do not use symlinks as the only raw-data record. Copy the original `Images/` and `Assaylayout/` into `raw_images`.

The network storage may reject timestamp, owner, or permission preservation. Use `rsync` without metadata preservation:

```bash
src='/TDE_TV/shared_folder/UHYG/01 Operetta CLS/96wp/<YYYYMMDD>-HepG2/<Plate export folder>'
dst='/NNRCC_Image/raw_images/UHYG/UHYG_<YYYYMMDD>_<plate>'

mkdir -p "$dst/Images" "$dst/Assaylayout"
rsync -r --ignore-existing --no-perms --no-owner --no-group --omit-dir-times "$src/Images/" "$dst/Images/"
rsync -r --ignore-existing --no-perms --no-owner --no-group --omit-dir-times "$src/Assaylayout/" "$dst/Assaylayout/"
```

Expected for the 20260622 96-well 3-plane, 4-channel format:

```text
Images/*.tiff = 6480 per plate
Assaylayout/* = 1 per plate
```

## Step 1: Preprocess Raw TIFFs

Run MIP projection and JPG conversion with `1_preprocess.py`.

For raw data already under `/NNRCC_Image/raw_images`, the script can infer the processed-data output path. For shared-folder exports, pass `-o` explicitly:

```bash
python 1_preprocess.py \
  -f '<plate export folder>' \
  -o /NNRCC_Image/processed_data/UHYG/UHYG_<YYYYMMDD>_<plate> \
  -p 3
```

Outputs:

```text
projection/*.tiff
jpg/*.jpg
```

Expected for the current 96-well format:

```text
projection/*.tiff = 2160 per plate
jpg/*.jpg = 2160 per plate
```

Implementation notes:

- `1_preprocess.py` reads and writes TIFFs through OpenCV to avoid `skimage` / NumPy ABI issues seen in the current environment.
- `-o/--output-folder` is supported for shared-folder inputs.

## Step 2: TMRM Readout

Run `2_tmrm.py` on the `projection/` folder using the Cellpose conda environment:

```bash
/data/user/QYJI/miniforge3/envs/cellpose/bin/python 2_tmrm.py \
  -f /NNRCC_Image/processed_data/UHYG/UHYG_<YYYYMMDD>_<plate>/projection
```

Output:

```text
/NNRCC_Image/processed_data/UHYG/UHYG_<YYYYMMDD>_<plate>/new_readout.csv
```

Copy the readout to the standard batch filename:

```bash
cp /NNRCC_Image/processed_data/UHYG/UHYG_<YYYYMMDD>_<plate>/new_readout.csv \
   /NNRCC_Image/processed_data/UHYG/UHYG_<YYYYMMDD>_<plate>/UHYG_<YYYYMMDD>_<plate>.csv
```

Expected for the current format:

```text
540 rows per plate
16 readout columns
```

Implementation notes:

- The current `cellpose` environment has Cellpose 4.x, which uses `models.CellposeModel` rather than older `models.Cellpose`.
- `2_tmrm.py` is compatible with both old and new Cellpose APIs.

## Step 3: Add Plate Layout

Place the uploaded analysis platemap workbook under one of the raw backup directories, for example:

```bash
/NNRCC_Image/raw_images/UHYG/UHYG_<YYYYMMDD>_1/Analysis_Platemap_TMRM_EE_Batch7.xlsx
```

Expected workbook format:

```text
Sheet names: Plate1, Plate2
Columns: well, well_type, condition_1, condition_2
```

For the 20260622 batch:

```text
60 wells per plate
42 test wells
12 positive-control wells
6 NTC negative-control wells
Most conditions have 3 replicate wells; NTC has 6 wells per plate.
```

## Step 4: Layout-Aware Statistics

Run the layout-aware statistics script:

```bash
python qc_tmrm_20260622_layout.py
```

Despite the historical `qc_` prefix, this script produces the core layout-aware field, well, condition, control, and NTC-normalized effect tables that feed hit calling.

Main outputs under:

```bash
/NNRCC_Image/processed_data/UHYG/20260622-HepG2_QC/
```

Important files:

```text
layout_field_with_readout.csv
layout_well_level_readout.csv
layout_condition_effect_vs_ntc.csv
layout_qc_statistics.xlsx
test_siRNA_primary_tmrm_effects.csv
positive_controls_primary_tmrm_effects.csv
qc_conclusions.csv
readout_field_metric_statistics.csv
readout_well_type_metric_statistics.csv
readout_statistics.xlsx
```

## Step 5: Hit Calling Report

Generate the colleague-facing hit-calling report:

```bash
python render_tmrm_hit_calling_report.py
```

Outputs under:

```bash
/NNRCC_Image/processed_data/UHYG/20260622-HepG2_hit_calling/
```

Main file for colleagues:

```text
hit_calling_report.html
```

Companion files:

```text
README_for_colleagues.md
hit_calling_statistics.xlsx
hit_calling_conclusions.csv
hit_calls_primary.csv
hit_calls_watchlist.csv
hit_calls_all_test_siRNA.csv
positive_control_summary.csv
readout_key_statistics.csv
condition_effect_vs_ntc_full.csv
well_level_readout_with_layout.csv
field_level_readout_with_layout.csv
```

The HTML report is self-contained and embeds the key figures and summary tables.

## Hit-Calling Rules

Primary hit-calling readout:

```text
ch2_intensity_cell_count_ratio
```

Normalization:

```text
same-plate NTC median
```

Primary hit criteria:

```text
abs(median % vs NTC) >= 15%
abs(SSMD vs NTC) >= 2.0
```

Watchlist criteria:

```text
abs(median % vs NTC) >= 10%
or abs(SSMD vs NTC) >= 1.5
```

Interpretation rules:

- Use same-plate NTC normalization for hit calls.
- Use CH2/TMRM as the primary hit-calling readout.
- Treat CH4/MitoTracker and cell-density shifts as interpretation caveats, not as primary hit-calling readouts.
- Positive controls should support assay responsiveness, but a directionally unstable control should not be used alone as a hit-calling anchor.

## 20260622 Batch Result Snapshot

For `UHYG_20260622_1` and `UHYG_20260622_2`:

```text
Primary hits: 8
Watchlist candidates: 6
```

Primary decrease hits:

```text
Plate1: ST5, ABCB8, SRSF9, HDAC11
Plate2: CCDC92, NUCKS1
```

Primary increase hits:

```text
Plate1: GTF3A
Plate2: ADCY9
```

Control behavior:

```text
BAM15_10uM: TMRM/cell decrease on both plates
MK8722_100uM: TMRM/cell increase on both plates
PSMC3: directionally inconsistent across plates; flag as a caveat
```

Readout context:

```text
Plate2 vs Plate1 median CH2/TMRM shift: +2.2%
Plate2 vs Plate1 median cell_count shift: +11.4%
Plate2 vs Plate1 median CH1 area shift: +11.3%
Plate2 vs Plate1 median CH4/MitoTracker shift: +39.1%
```

Conclusion:

```text
Data completeness passes. Hit calling can proceed using same-plate NTC-normalized CH2/TMRM. CH4 and cell-density differences should be treated as caveats for interpretation, not blockers.
```

## Troubleshooting

### `cp -a` or plain `cp -r` prints `Operation not permitted`

The network storage may reject timestamp or permission preservation. Use:

```bash
rsync -r --ignore-existing --no-perms --no-owner --no-group --omit-dir-times <src>/ <dst>/
```

### `cellpose` is not found in `base`

Use the dedicated environment:

```bash
/data/user/QYJI/miniforge3/envs/cellpose/bin/python
```

### Cellpose API mismatch

The current environment uses Cellpose 4.x. `2_tmrm.py` handles both older `models.Cellpose` and newer `models.CellposeModel`.

### `skimage` / NumPy ABI error during preprocessing

Use the current `1_preprocess.py`, which uses OpenCV for TIFF MIP read/write.
