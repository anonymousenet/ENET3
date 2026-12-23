#!/usr/bin/env python3
"""Figure S2 — Model backbone comparison.

Compare the performance of selected CNN backbone configurations using
temperature-calibrated five-CNN ensembles.

Four configurations are evaluated across five independent seeds (m42–m46).
Each bar shows the mean held-out EASI RMSE ± standard error across seeds.

Results are loaded from the canonical calibrated prediction files.
No training, inference, or temperature fitting is performed.

Note: Configurations also differ in classification head, dropout and
optimizer. This is a comparison of selected model configurations,
not an isolated backbone ablation.

Usage:
    python ensembles/plotting/plot_models_backbone.py \
        --out_dir Figures/Fig-S2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (ALL_SKIN_COLOR, DARK_SKIN_COLOR,
                               DEFAULT_DATASET as DATASET, LIGHT_SKIN_COLOR,
                               SEEDS, require_columns, resolve_path,
                               rmse as array_rmse, save_figure)

EXPECTED_N = 873
BACKBONES = ("EfficientNet-B0", "EfficientNetV2-S")
GROUPS = ("All skin tones", "Fairer skin", "Darker skin")
COLORS = (ALL_SKIN_COLOR, LIGHT_SKIN_COLOR, DARK_SKIN_COLOR)
# Explicit current calibrated configurations; do not select the old top-4
# ranks from an uncalibrated hyperparameter-search summary.
CONFIGS = (
    dict(label="Raw1", modality="raw", backbone="EfficientNetV2-S",
         experiment="raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble"),
    dict(label="Raw2", modality="raw", backbone="EfficientNet-B0",
         experiment="raw_standardaug_ascorad_2fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble"),
    dict(label="Segmented1", modality="segmented", backbone="EfficientNet-B0",
         experiment="nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble"),
    dict(label="Segmented2", modality="segmented", backbone="EfficientNetV2-S",
         experiment="nnseg_standardaug_efficientnetv2s_1fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble"),
)


def fitz_group(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    s = str(value).upper().strip()
    for token in ("FITZPATRICK", "TYPE", "SKIN", "FST"):
        s = s.replace(token, "")
    s = s.strip().replace("–", "-").replace("—", "-").replace(" ", "")
    if s in {"I", "II", "III", "1", "2", "3", "1.0", "2.0", "3.0", "I-III"}:
        return "Fairer skin"
    if s in {"IV", "V", "VI", "4", "5", "6", "4.0", "5.0", "6.0", "IV-VI"}:
        return "Darker skin"
    return "Unknown"


def load_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype={"filename": str})
    require_columns(df, {"filename", "Fitzpatrick", "EASI_truth"}, path)
    if len(df) != EXPECTED_N:
        raise ValueError(f"{path}: expected {EXPECTED_N} frozen-test images, got {len(df)}")
    df = df[["filename", "Fitzpatrick", "EASI_truth"]].copy()
    df["filename"] = df.filename.str.strip()
    if df.filename.isna().any() or df.filename.duplicated().any():
        raise ValueError(f"{path}: missing or duplicated filenames")
    df["group"] = df.Fitzpatrick.map(fitz_group)
    if (df.group == "Unknown").any():
        examples = df.loc[df.group == "Unknown", "Fitzpatrick"].unique()[:5]
        raise ValueError(f"{path}: unknown Fitzpatrick groups: {list(examples)}")
    df["EASI_truth"] = pd.to_numeric(df.EASI_truth, errors="raise")
    if not np.isfinite(df.EASI_truth.to_numpy(float)).all():
        raise ValueError("Metadata EASI_truth contains nonfinite values")
    return df


def metrics_rmse(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(path)
    table = pd.read_csv(path)
    if {"metric_name", "value"}.issubset(table.columns):
        rows = table.loc[table.metric_name.astype(str).eq("ensemble_easi_rmse"), "value"]
        if len(rows) != 1:
            raise ValueError(f"Expected one ensemble_easi_rmse metric in {path}")
        return float(rows.iloc[0])
    raw = pd.read_csv(path, header=None)
    rows = raw.loc[raw.iloc[:, 1].astype(str).eq("ensemble_easi_rmse")]
    if len(rows) != 1 or raw.shape[1] < 3:
        raise ValueError(f"Unsupported ensemble metrics CSV format: {path}")
    return float(rows.iloc[0, 2])


def verify_manifest_and_paths(run: Path, config: dict, seed: int, dataset: str):
    prefix = f"{config['experiment']}_{dataset}"
    pred = run / f"{prefix}_ensemble_predictions.csv"
    metrics = run / f"{prefix}_ensemble_metrics.csv"
    manifest_path = run / "ensemble_temperature_scaling_manifest.json"
    for path in (pred, metrics, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Calibrated migration file missing: {path}")
    with manifest_path.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("migration") == "temperature_scaled_fivecnn_ensemble_v1":
        expected = dict(experiment=config["experiment"], dataset=dataset, seed=seed,
                        n_test=873, n_calibration=352)
        source_rmse = manifest.get("calibrated_rmse")
    elif manifest.get("migration_type") == "legacy_canonical_csv_replaced_with_temperature_scaled_ensemble":
        expected = dict(experiment=config["experiment"], dataset=dataset, model_seed=seed,
                        test_n=873, calibration_n=352)
        source_rmse = manifest.get("calibrated_ensemble_rmse")
    else:
        raise ValueError(f"Unknown calibrated migration manifest type: {manifest_path}")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{manifest_path}: expected {key}={value!r}; got {manifest.get(key)!r}")
    if source_rmse is None:
        raise ValueError(f"Manifest missing calibrated RMSE: {manifest_path}")
    return pred, metrics, float(source_rmse)


def one_run(root: Path, config: dict, seed: int, dataset: str,
            meta: pd.DataFrame, reference_truth: pd.Series | None):
    run = root / "res/train/pred" / config["experiment"] / dataset / f"run_0001_m{seed}"
    pred_path, metrics_path, source_rmse = verify_manifest_and_paths(run, config, seed, dataset)
    df = pd.read_csv(pred_path, usecols=["filename", "easi_target", "easi_pred"],
                     dtype={"filename": str})
    df["filename"] = df.filename.str.strip()
    if len(df) != EXPECTED_N or df.filename.isna().any() or df.filename.duplicated().any():
        raise ValueError(f"{pred_path}: expected {EXPECTED_N} distinct filenames")
    if set(df.filename) != set(meta.filename):
        raise ValueError(f"{pred_path}: predictions do not match the frozen test images")
    df = df.merge(meta[["filename", "group", "EASI_truth"]], on="filename",
                  how="inner", validate="one_to_one")
    for column in ("easi_target", "easi_pred"):
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df[["easi_target", "easi_pred"]].to_numpy(float)).all():
        raise ValueError(f"Nonfinite EASI predictions/targets: {pred_path}")
    if not np.allclose(df.easi_target, df.EASI_truth, atol=1e-6, rtol=0):
        raise ValueError(f"Prediction targets differ from test metadata: {pred_path}")
    truth = df.set_index("filename").easi_target.sort_index()
    if reference_truth is not None and (
        not truth.index.equals(reference_truth.index) or
        not np.allclose(truth.to_numpy(float), reference_truth.to_numpy(float), atol=1e-6, rtol=0)
    ):
        raise ValueError(f"Frozen test targets differ across runs: {pred_path}")
    observed_rmse = rmse(df)
    recorded_rmse = metrics_rmse(metrics_path)
    if not all(np.isfinite(x) for x in (source_rmse, recorded_rmse, observed_rmse)) or any(
        abs(observed_rmse - v) > 2e-4 for v in (source_rmse, recorded_rmse)
    ):
        raise ValueError(f"Calibrated RMSE disagreement {config['label']} m{seed}: "
                         f"pred={observed_rmse:.6f}, metric={recorded_rmse:.6f}, "
                         f"manifest={source_rmse:.6f}")
    return df, truth, observed_rmse, pred_path


def rmse(df: pd.DataFrame) -> float:
    return array_rmse(df.easi_target, df.easi_pred)


def calculate(meta: pd.DataFrame, root: Path, dataset: str):
    records = []
    truth_ref = None
    for config in CONFIGS:
        print(f"\n{config['label']} ({config['backbone']}; {config['modality']}):", flush=True)
        for seed in SEEDS:
            data, truth_ref, overall, source = one_run(root, config, seed, dataset, meta, truth_ref)
            print(f"  m{seed}: calibrated RMSE={overall:.6f}", flush=True)
            for group in GROUPS:
                sub = data if group == "All skin tones" else data.loc[data.group == group]
                if len(sub) == 0:
                    raise ValueError(f"No samples for group {group}: {source}")
                records.append({
                    "configuration": config["label"], "modality": config["modality"],
                    "backbone": config["backbone"], "seed": seed,
                    "skin_tone_group": group, "n_images": len(sub),
                    "rmse": rmse(sub), "prediction_csv": str(source),
                })
    per_seed = pd.DataFrame(records)
    agg = (per_seed.groupby(["configuration", "modality", "backbone", "skin_tone_group"],
                            sort=False, as_index=False)
           .agg(n_seeds=("seed", "nunique"), n_images=("n_images", "first"),
                rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std")))
    if len(per_seed) != len(CONFIGS) * len(SEEDS) * len(GROUPS) or not (agg.n_seeds == 5).all():
        raise ValueError("Not all selected configurations/groups have exactly five seeds")
    agg["rmse_se"] = agg.rmse_sd / np.sqrt(agg.n_seeds)
    return per_seed, agg


def plot_modality(agg: pd.DataFrame, modality: str, output: Path):
    sub = agg.loc[agg.modality == modality]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x = np.array([0.0, 0.40])
    width = 0.10
    max_y = 0.0
    mapping = {c["backbone"]: c["label"] for c in CONFIGS if c["modality"] == modality}
    grouped = sub.set_index(["backbone", "skin_tone_group"])
    for j, (group, color) in enumerate(zip(GROUPS, COLORS)):
        values = np.asarray([grouped.loc[(b, group), "rmse_mean"] for b in BACKBONES], dtype=float)
        errors = np.asarray([grouped.loc[(b, group), "rmse_se"] for b in BACKBONES], dtype=float)
        max_y = max(max_y, float(np.max(values + errors)))
        bars = ax.bar(x + (j - 1) * width, values, width, yerr=errors,
                      color=color, edgecolor="0.20", linewidth=0.8, capsize=4,
                      error_kw={"elinewidth": 1.1, "capthick": 1.1}, label=group, zorder=3)
        for bar, val, err in zip(bars, values, errors):
            ax.text(bar.get_x() + bar.get_width()/2, val + err + 0.045,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(BACKBONES, fontsize=14)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel("RMSE", fontsize=15)
    ax.set_title(f"Calibrated RMSE by selected configuration ({modality})", fontsize=16)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(2.25, max_y + 0.18))
    ax.legend(loc="lower left", fontsize=12, frameon=True)
    fig.tight_layout()
    save_figure(fig, output / f"rmse_backbone_skin_tone_{modality}_calibrated",
                formats=("png", "svg", "pdf"), dpi=320, facecolor="white", print_saved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="ENET project root")
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--metadata_csv", type=Path,
                        default=Path("data") / DATASET / "metadata_folds/metadata_test.csv")
    parser.add_argument("--out_dir", "--output_dir", type=Path,
                        default=Path("Figures/Fig-S2"))
    parser.add_argument("--results_dir", type=Path, default=Path("res/analysis/fig_s2"),
                        help="Derived calibrated per-seed and aggregate tables")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    metadata_path = resolve_path(root, args.metadata_csv)
    output = resolve_path(root, args.out_dir)
    meta = load_metadata(metadata_path)
    per_seed, aggregate = calculate(meta, root, args.dataset)
    output.mkdir(parents=True, exist_ok=True)
    results = resolve_path(root, args.results_dir)
    if results.resolve() == output.resolve():
        raise ValueError("Figure and result directories must differ")
    results.mkdir(parents=True, exist_ok=True)
    if any((results / name).exists() for name in
           ("backbone_fitzpatrick_per_seed_calibrated.csv",
            "backbone_fitzpatrick_mean_se_calibrated.csv")):
        raise FileExistsError(f"Derived results already exist in {results}")
    per_seed.to_csv(results / "backbone_fitzpatrick_per_seed_calibrated.csv", index=False)
    aggregate.to_csv(results / "backbone_fitzpatrick_mean_se_calibrated.csv", index=False)
    print("\nCalibrated five-seed RMSE mean +/- SE (NOT pooled-seed RMSE):")
    for config in CONFIGS:
        sub = aggregate[(aggregate.configuration == config["label"]) &
                        (aggregate.skin_tone_group == "All skin tones")]
        row = sub.iloc[0]
        print(f"  {config['label']:12s} {row.rmse_mean:.6f} +/- {row.rmse_se:.6f}")
    plot_modality(aggregate, "raw", output)
    plot_modality(aggregate, "segmented", output)
    print("\nPASS: 4 calibrated configurations x 5 seeds x 873 frozen test images; no inference/training", flush=True)


if __name__ == "__main__":
    main()
