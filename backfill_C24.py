#!/usr/bin/env python
"""Backfill C24 (ch2 TMRM + ch4 MitoTracker) DINOv2 aggregation + vAssay
(Seahorse pred_MB / pred_AUC) for plates that only have the raw DINOv2 features.

Mirrors the existing pipeline exactly:
  * 4_FeatureAggregation.py : reID -> pick Channel in [2,4] -> mean per ImgID
  * 5_vAssay_Prediction.py  : TabPFN models on the 384-dim aggregated features

Run from the 1_Pipeline directory (so ./weights/ resolves) with the cp3 env and
SCIPY_ARRAY_API=1 (required by tabpfn):

    cd /das/user/QYJI/1_Pipeline
    SCIPY_ARRAY_API=1 /data/user/QYJI/miniforge3/envs/cp3/bin/python backfill_C24.py
"""
from __future__ import annotations

import glob
import os
import re

import joblib
import pandas as pd

CHANNEL = [2, 4]  # C24 = TMRM + MitoTracker
TAG = "C24"
BASE = "/NNRCC_Image/processed_data/UHYG/2025"
MODEL_MB = "./weights/tabpfn_MB_C24_v1.pkl"
MODEL_AUC = "./weights/tabpfn_AUC_C24_v1.pkl"

PLATES = [
    "UHYG_20250804_1",
    "UHYG_20250804_2",
    "UHYG_20250804_3",
    "UHYG_20250908_1",
    "UHYG_20250915_1",
]


def row_to_letter(row_num: int) -> str:
    return chr(64 + row_num)


def extract_row_col(filename: str):
    m = re.search(r"r(\d+)c(\d+)", str(filename))
    if m:
        return row_to_letter(int(m.group(1))), int(m.group(2))
    return None, None


def extract_channel(filename: str):
    m = re.search(r"ch(\d+)", str(filename))
    return int(m.group(1)) if m else None


def reid(raw_csv: str, id_csv: str) -> str:
    """Replicates 4_FeatureAggregation.reID: add ImgID + Channel, drop Filename/Type."""
    df = pd.read_csv(raw_csv)
    df["Row"], df["Column"] = zip(*df["Filename"].apply(extract_row_col))
    df.drop(columns=["Type"], inplace=True)
    df["ImgID"] = df.apply(lambda x: f"{x['Row']}{int(x['Column']):02}", axis=1)
    df.insert(0, "ImgID", df.pop("ImgID"))
    df["Channel"] = df["Filename"].apply(extract_channel)
    df.drop(columns=["Row", "Column", "Filename"], inplace=True)
    df.to_csv(id_csv, index=False)
    return id_csv


def aggregate(id_csv: str, agg_csv: str, channels: list[int]) -> pd.DataFrame:
    """Replicates 4_FeatureAggregation.aggregate_data: filter channels, mean per ImgID."""
    df = pd.read_csv(id_csv)
    df = df[df["Channel"].isin(channels)]
    df.drop(columns=["Channel"], inplace=True)
    agg = df.groupby("ImgID").mean().reset_index()
    agg.to_csv(agg_csv, index=False)
    return agg


def predict(agg_csv: str, out_csv: str, models) -> pd.DataFrame:
    """Replicates 5_vAssay_Prediction: TabPFN on columns 1:385 -> pred_MB/pred_AUC."""
    data = pd.read_csv(agg_csv)
    X = data.iloc[:, 1:385]
    data["pred_MB"] = models[0].predict(X)
    data["pred_AUC"] = models[1].predict(X)
    data.to_csv(out_csv, index=False)
    return data


def main() -> int:
    print(f"Loading C24 TabPFN models...")
    models = (joblib.load(MODEL_MB), joblib.load(MODEL_AUC))

    for plate in PLATES:
        csvd = os.path.join(BASE, plate, "csv")
        raw = glob.glob(os.path.join(csvd, "*DINO2_features.csv"))
        # exclude the *_ID / *_aggre variants
        raw = [r for r in raw if re.search(r"DINO2_features\.csv$", r)]
        if not raw:
            print(f"  [SKIP] {plate}: no raw DINO2_features.csv")
            continue
        raw = raw[0]
        prefix = os.path.basename(raw).replace("_DINO2_features.csv", "")

        id_csv = os.path.join(csvd, f"{prefix}_DINO2_features_{TAG}_ID.csv")
        agg_csv = os.path.join(csvd, f"{prefix}_DINO2_features_{TAG}_ID_aggre.csv")
        out_csv = os.path.join(csvd, f"{prefix}_vAssay_readout_{TAG}.csv")

        reid(raw, id_csv)
        agg = aggregate(id_csv, agg_csv, CHANNEL)
        out = predict(agg_csv, out_csv, models)
        print(f"  [OK] {plate}: {len(agg)} wells | "
              f"pred_MB[{out['pred_MB'].min():.2f},{out['pred_MB'].max():.2f}] "
              f"pred_AUC[{out['pred_AUC'].min():.1f},{out['pred_AUC'].max():.1f}]")
        print(f"        -> {os.path.basename(agg_csv)}, {os.path.basename(out_csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
