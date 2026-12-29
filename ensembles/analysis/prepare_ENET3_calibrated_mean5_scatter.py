#!/usr/bin/env python3
"""Prepare the calibrated ENET3 mean-of-five-seeds scatter input.

Reads the five independently calibrated (m42..m46) ten-CNN predictions,
aligns all 873 images by filename, and averages their calibrated composite
scores. Does NOT refit temperatures, run CNNs, or modify existing results.

Output is compatible with ensembles/plotting/plot_css_scatter.py:
    filename, easi_target, easi_pred, ...

NOTE: RMSE of the averaged predictions is NOT the mean of the five seed RMSEs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (42, 43, 44, 45, 46)
EXPECTED_N = 873


def read_seed(path: Path, seed: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing calibrated m{seed} predictions: {path}")
    df = pd.read_csv(path, dtype={"filename": str})
    required = {"filename", "css_target", "css_pred_temperature_scaled"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    if len(df) != EXPECTED_N or df["filename"].isna().any() or not df["filename"].is_unique:
        raise ValueError(f"{path}: expected {EXPECTED_N} unique test filenames")
    for c in ("css_target", "css_pred_temperature_scaled"):
        df[c] = pd.to_numeric(df[c], errors="raise")
        if not np.isfinite(df[c].to_numpy(float)).all():
            raise ValueError(f"{path}: non-finite values in {c}")
    summary_path = path.parent / "summary.json"
    temperatures_path = path.parent / "temperatures_per_sign.csv"
    if not summary_path.is_file() or not temperatures_path.is_file():
        raise FileNotFoundError(f"Incomplete fitted calibration result in {path.parent}")
    summary = json.loads(summary_path.read_text())
    if (summary.get("seed") != seed or summary.get("n_test") != EXPECTED_N or
            summary.get("n_calibration") != 352 or
            not np.isclose(rmse(df["css_target"], df["css_pred_temperature_scaled"]),
                           float(summary["calibrated_rmse"]), atol=2e-3, rtol=0)):
        raise ValueError(f"m{seed}: calibrated predictions disagree with {summary_path}")
    return df[["filename", "css_target", "css_pred_temperature_scaled"]].copy()


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-root", type=Path,
                   default=Path("res/train/pred/calibration/ENET3_10cnn"))
    p.add_argument("--test-metadata", type=Path,
                   default=Path("data/DATA1_DATAA_DATAB_20241110/metadata_folds/metadata_test.csv"))
    p.add_argument("--output-csv", type=Path,
                   default=Path("res/train/pred/derived/ENET3_mean5/ENET3_calibrated_mean5seeds_predictions.csv"))
    p.add_argument("--overwrite", action="store_true", help="Explicitly replace the prepared CSV")
    args = p.parse_args()

    if args.output_csv.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {args.output_csv}; use --overwrite to replace it")

    if not args.test_metadata.is_file():
        raise FileNotFoundError(f"Missing frozen test metadata: {args.test_metadata}")
    meta = pd.read_csv(args.test_metadata, dtype={"filename": str})
    if (len(meta) != EXPECTED_N or "filename" not in meta.columns
            or meta["filename"].isna().any() or not meta["filename"].is_unique):
        raise ValueError("Frozen test metadata must have exactly 873 unique filenames")

    first = read_seed(args.input_root / "m42" / "predictions_original_873.csv", 42)
    if set(first.filename) != set(meta.filename):
        raise ValueError("m42 predictions do not match frozen test metadata filenames")
    out = first.rename(columns={"css_target": "easi_target",
                                 "css_pred_temperature_scaled": "easi_pred_m42"})
    y_ref = out.set_index("filename")["easi_target"]

    for seed in SEEDS[1:]:
        curr = read_seed(args.input_root / f"m{seed}" / "predictions_original_873.csv", seed)
        if set(curr.filename) != set(out.filename):
            raise ValueError(f"m{seed}: frozen test image membership differs from m42")
        target = curr.set_index("filename")["css_target"].reindex(y_ref.index)
        if not np.allclose(target.to_numpy(float), y_ref.to_numpy(float), atol=1e-8, rtol=0):
            raise ValueError(f"m{seed}: targets disagree with m42")
        out = out.merge(
            curr[["filename", "css_pred_temperature_scaled"]].rename(
                columns={"css_pred_temperature_scaled": f"easi_pred_m{seed}"}),
            on="filename", validate="one_to_one", how="left"
        )
    if len(out) != EXPECTED_N or out.isna().any().any():
        raise ValueError("Incomplete or invalid five-seed merge")

    pred_cols = [f"easi_pred_m{seed}" for seed in SEEDS]
    out["easi_pred"] = out[pred_cols].mean(axis=1)
    out = out[["filename", "easi_target", "easi_pred", *pred_cols]]
    y = out["easi_target"].to_numpy(float)
    summary = {"n_test": int(len(out)), "seeds": list(SEEDS),
               "input_root": str(args.input_root), "test_metadata": str(args.test_metadata),
               "aggregation": "image-wise arithmetic mean of five already-calibrated ten-CNN CSS predictions",
               "rmse_calibrated_mean_predictions": rmse(y, out["easi_pred"].to_numpy(float)),
               "per_seed_calibrated_rmse": {
                   f"m{s}": rmse(y, out[f"easi_pred_m{s}"].to_numpy(float)) for s in SEEDS
               }}
    summary["mean_of_five_seed_rmses"] = float(np.mean(list(summary["per_seed_calibrated_rmse"].values())))
    summary["se_of_five_seed_rmses"] = float(
        np.std(list(summary["per_seed_calibrated_rmse"].values()), ddof=1) / np.sqrt(len(SEEDS))
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    summary_path = args.output_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"PASS: {len(out)} frozen test images aligned across five calibrated seeds")
    print(f"Calibrated mean-prediction RMSE: {summary['rmse_calibrated_mean_predictions']:.6f}")
    print(f"Mean of five calibrated per-seed RMSEs: {summary['mean_of_five_seed_rmses']:.6f} "
          f"± {summary['se_of_five_seed_rmses']:.6f} SE")
    print(f"Scatter input: {args.output_csv}")
    print(f"Provenance and metrics: {summary_path}")


if __name__ == "__main__":
    main()
