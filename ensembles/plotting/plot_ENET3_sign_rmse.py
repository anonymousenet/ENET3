#!/usr/bin/env python3
"""ENET3: calibrated seven-sign RMSE by Fitzpatrick skin type.

Rebuilds EACH seed's ten-CNN predictions from its ORIGINAL unscaled per-fold
logits (5 Raw1 + 5 Segmented1), then applies its ALREADY FITTED, independent
seven-sign temperatures to the mean of TEN logits. The script NEVER fits
any temperature on test data, retrains models, or runs GPU inference.

It REQUIRES numerical parity against the previously validated 873-image
calibrated AND uncalibrated ten-CNN reference for EACH seed, so it will not
silently substitute the five-CNN calibrated predictions or old Fig-5 results.

Runs from the ENET repository root:

  python ensembles/plotting/plot_ENET3_sign_rmse.py \\
    --output_dir Figures/Fig-S3/review \
    --results_dir res/analysis/fig_s3/review

Optional first audit:
  python ensembles/plotting/plot_ENET3_sign_rmse.py --check_only

Outputs (publication figure + table-ready CSVs):
  ENET3_calibrated_7sign_rmse.png/.pdf/.svg
  ENET3_calibrated_7sign_rmse_per_seed.csv       # 105 rows (7 x 3 x 5)
  ENET3_calibrated_7sign_rmse_summary.csv        # 21 rows (7 x 3)
  ENET3_calibrated_7sign_rmse_paper_table.csv    # 7 rows (7 signs)
  ENET3_calibrated_predictions_per_image.csv     # full audit of sign preds
  ENET3_calibrated_composite_rmse_summary.csv    # EASI/CSS ten-CNN check
  ENET3_calibrated_parity_audit.csv

The shorter filename still denotes the saved temperature-calibrated ten-CNN
ensemble. The mean +/- SE is across FIVE separately calibrated seed-specific 10-CNN
ensembles, NOT the RMSE of predictions averaged over five seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (ALL_SKIN_COLOR, DARK_SKIN_COLOR,
                               LIGHT_SKIN_COLOR, compare_arrays as assert_close,
                               normalize_fitzpatrick_type, parse_logits,
                               require_columns as fail_if_missing,
                               resolve_path as resolve, rmse, save_figure, softmax)

DATASET = "DATA1_DATA2_DATA3_20241110"
SEEDS = (42, 43, 44, 45, 46)
SIGNS = ("lic", "dry", "ery", "exc", "exu", "cra", "oed")
EASI_IDX = (0, 2, 3, 6)
MODEL_COLS = tuple(f"model{i}_logits" for i in range(1, 6))
EXPECTED_N = 873

EXP = {
    "Raw 1": "raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble",
    "Segmented 1": "nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble",
}

# Top to bottom, matching the supplied figure.
PLOT_SIGNS = (
    ("cra", "Cracking"),
    ("dry", "Dryness"),
    ("ery", "Erythema"),
    ("exc", "Excoriation"),
    ("exu", "Exudation"),
    ("lic", "Lichenification"),
    ("oed", "Oedema"),
)
GROUPS = ("All skin tones", "Lighter skin", "Darker skin")  # Fitzpatrick I-III, IV-VI
COLORS = {
    "All skin tones": ALL_SKIN_COLOR,
    "Lighter skin": LIGHT_SKIN_COLOR,
    "Darker skin": DARK_SKIN_COLOR,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("."), help="ENET repo root")
    p.add_argument("--output_dir", type=Path, default=Path("Figures/Fig-S3"))
    p.add_argument("--results_dir", type=Path, default=Path("res/analysis/fig_s3"))
    p.add_argument("--ten_dir", type=Path, default=Path("res/train/pred/calibration/ENET3_10cnn"),
                   help="Existing seed-specific calibrated ENET3 10-CNN summaries/temperatures")
    p.add_argument("--match_atol", type=float, default=2e-3,
                   help="Max per-image parity error against saved 10-CNN predictions (default 0.002)")
    p.add_argument("--check_only", action="store_true", help="Validate and print results, without saving anything")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing files created by a previous run")
    args = p.parse_args()
    if not 0 < args.match_atol <= 0.01:
        p.error("--match_atol must be >0 and <=0.01")
    return args


def map_fitz(v):
    kind = normalize_fitzpatrick_type(v)
    if kind in {"I", "II", "III"}:
        return GROUPS[1]
    if kind in {"IV", "V", "VI"}:
        return GROUPS[2]
    raise ValueError(f"Unrecognised Fitzpatrick value {v!r}")


def read_metadata(root: Path) -> pd.DataFrame:
    path = root / "data" / DATASET / "metadata_folds" / "metadata_test.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    meta = pd.read_csv(path, dtype={"filename": str})
    fail_if_missing(meta, {"filename", "Fitzpatrick", "EASI_truth", *SIGNS}, path)
    if len(meta) != EXPECTED_N or meta.filename.isna().any() or not meta.filename.is_unique:
        raise ValueError(f"{path}: expected 873 unique filenames")
    meta = meta.set_index("filename", verify_integrity=True).sort_index()
    labels = meta[list(SIGNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1, 2, 3]).all():
        raise ValueError("Invalid 0-3 clinical sign labels in frozen test metadata")
    assert_close(labels[:, EASI_IDX].sum(axis=1), meta.EASI_truth,
                 "Frozen test EASI/CSS labels", 1e-6)
    meta["skin_group"] = meta.Fitzpatrick.map(map_fitz)
    if meta.skin_group.isna().any():
        raise ValueError("Missing skin groups")
    print("873-image test cohort sizes:", meta.skin_group.value_counts().to_dict(), flush=True)
    return meta


def read_fivecnn_logits(root: Path, experiment: str, seed: int, meta: pd.DataFrame) -> np.ndarray:
    run = root / "res" / "train" / "pred" / experiment / DATASET / f"run_0001_m{seed}"
    csv = run / f"{experiment}_{DATASET}_ensemble_predictions.csv"
    manifest = run / "ensemble_temperature_scaling_manifest.json"
    for path in (csv, manifest):
        if not path.is_file():
            raise FileNotFoundError(f"Missing canonical migrated five-CNN source: {path}")
    df = pd.read_csv(csv, dtype={"filename": str})
    fail_if_missing(df, {"filename", "easi_target", *MODEL_COLS}, csv)
    if len(df) != EXPECTED_N or df.filename.isna().any() or not df.filename.is_unique:
        raise ValueError(f"{csv}: expected 873 unique predictions")
    if set(df.filename) != set(meta.index):
        raise ValueError(f"{csv}: filenames do not equal frozen held-out test membership")
    df = df.set_index("filename", verify_integrity=True).loc[meta.index]
    assert_close(df.easi_target.to_numpy(float), meta.EASI_truth.to_numpy(float),
                 f"{experiment} m{seed} target parity", 1e-6)
    # Raw per-model logits are unaffected by the five-CNN calibration migration.
    # Sum directly across folds to avoid retaining the 5 x 873 arrays.
    summed = np.zeros((EXPECTED_N, 7, 4), dtype=np.float64)
    for col in MODEL_COLS:
        summed += np.stack([parse_logits(cell, csv, filename, col)
                            for filename, cell in zip(meta.index, df[col])], axis=0)
    return summed


def read_temperatures(ref_dir: Path, seed: int):
    temp_path = ref_dir / "temperatures_per_sign.csv"
    summary_path = ref_dir / "summary.json"
    if not temp_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Missing previously fitted 10-CNN temperature files: {ref_dir}")
    temp = pd.read_csv(temp_path)
    fail_if_missing(temp, {"sign", "temperature"}, temp_path)
    signs = list(temp.sign.astype(str))
    if len(signs) != len(SIGNS) or set(signs) != set(SIGNS):
        raise ValueError(f"{temp_path}: must have one temperature for each of {SIGNS}")
    temperatures = temp.set_index("sign").loc[list(SIGNS), "temperature"].to_numpy(float)
    if not np.isfinite(temperatures).all() or (temperatures <= 0).any():
        raise ValueError(f"{temp_path}: invalid temperatures")
    summary = json.loads(summary_path.read_text())
    if int(summary.get("seed", -1)) != seed or int(summary.get("n_test", -1)) != EXPECTED_N or int(summary.get("n_calibration", -1)) != 352:
        raise ValueError(f"{summary_path}: wrong seed, test or calibration size")
    from_summary = summary.get("temperatures")
    if not isinstance(from_summary, dict) or set(from_summary) != set(SIGNS):
        raise ValueError(f"{summary_path}: invalid sign temperatures")
    assert_close(temperatures, [from_summary[s] for s in SIGNS],
                 f"m{seed}: summary/CSV temperature parity", 2e-5)
    return temperatures, summary


def predict_scores(mean_logits: np.ndarray, temps: np.ndarray) -> np.ndarray:
    p = softmax(mean_logits / temps[None, :, None])
    return (p * np.arange(4, dtype=np.float64)[None, None, :]).sum(axis=-1)


def calc_per_seed(root: Path, ten_dir: Path, meta: pd.DataFrame, parity_atol: float):
    measures = []
    image_rows = []
    parity = []
    composite = []
    masks = {GROUPS[0]: np.ones(EXPECTED_N, dtype=bool)}
    for g in GROUPS[1:]:
        masks[g] = meta.skin_group.eq(g).to_numpy()
        if masks[g].sum() == 0:
            raise ValueError(f"Empty skin group {g}")
    if masks[GROUPS[1]].sum() + masks[GROUPS[2]].sum() != EXPECTED_N:
        raise ValueError("Skin tone groups do not partition the test set")
    for seed in SEEDS:
        print(f"ENET3 ten-CNN m{seed}: reading 5 Raw + 5 Segmented original test logits...", flush=True)
        sum10 = np.zeros((EXPECTED_N, 7, 4), dtype=np.float64)
        for label in ("Raw 1", "Segmented 1"):
            sum10 += read_fivecnn_logits(root, EXP[label], seed, meta)
        mean10 = sum10 / 10.0
        ref_dir = ten_dir / f"m{seed}"
        temps, summary = read_temperatures(ref_dir, seed)
        uncal_scores = predict_scores(mean10, np.ones(7, dtype=float))
        calibrated_scores = predict_scores(mean10, temps)
        y_css = meta.EASI_truth.to_numpy(float)
        css_uncal = uncal_scores[:, EASI_IDX].sum(axis=1)
        css_cal = calibrated_scores[:, EASI_IDX].sum(axis=1)
        pred_path = ref_dir / "predictions_original_873.csv"
        if not pred_path.is_file():
            raise FileNotFoundError(pred_path)
        ref = pd.read_csv(pred_path, dtype={"filename": str})
        fail_if_missing(ref, {"filename", "css_target", "css_pred_uncalibrated", "css_pred_temperature_scaled"}, pred_path)
        if len(ref) != EXPECTED_N or not ref.filename.is_unique or set(ref.filename) != set(meta.index):
            raise ValueError(f"{pred_path}: wrong test set")
        ref = ref.set_index("filename", verify_integrity=True).loc[meta.index]
        assert_close(y_css, ref.css_target, f"m{seed} CSS truth", 1e-6)
        unc_delta = assert_close(css_uncal, ref.css_pred_uncalibrated, f"m{seed} original 10-CNN uncalibrated parity", parity_atol)
        cal_delta = assert_close(css_cal, ref.css_pred_temperature_scaled, f"m{seed} original 10-CNN calibrated parity", parity_atol)
        assert_close(rmse(y_css, css_cal), float(summary["calibrated_rmse"]),
                     f"m{seed} calibrated CSS RMSE", parity_atol)
        parity.append({"seed": seed, "max_abs_uncalibrated_prediction_diff": unc_delta,
                       "max_abs_calibrated_prediction_diff": cal_delta,
                       "css_rmse_calibrated": rmse(y_css, css_cal),
                       "reference_source": str(pred_path)})
        for group in GROUPS:
            mask = masks[group]
            composite.append({"seed": seed, "skin_group": group, "n_images": int(mask.sum()),
                              "css_rmse": rmse(y_css[mask], css_cal[mask])})
        for code, label in PLOT_SIGNS:
            i = SIGNS.index(code)
            truth = meta[code].to_numpy(float)
            predicted = calibrated_scores[:, i]
            for group in GROUPS:
                mask = masks[group]
                measures.append({"seed": seed, "sign": label, "sign_code": code,
                                 "skin_group": group, "n_images": int(mask.sum()),
                                 "rmse": rmse(truth[mask], predicted[mask])})
        rows = pd.DataFrame({"seed": seed, "filename": meta.index.to_numpy(),
                             "Fitzpatrick": meta.Fitzpatrick.to_numpy(),
                             "skin_group": meta.skin_group.to_numpy(),
                             "css_target": y_css, "css_pred_calibrated": css_cal})
        for i, sign in enumerate(SIGNS):
            rows[f"{sign}_target"] = meta[sign].to_numpy(float)
            rows[f"{sign}_pred_calibrated"] = calibrated_scores[:, i]
        image_rows.append(rows)
        print(f"  PASS reference parity: uncal={unc_delta:.6g}, calibrated={cal_delta:.6g}; "
              f"EASI/CSS RMSE={rmse(y_css, css_cal):.6f}", flush=True)
    return (pd.DataFrame(measures), pd.concat(image_rows, ignore_index=True),
            pd.DataFrame(parity), pd.DataFrame(composite))


def aggregate(per_seed: pd.DataFrame, composite: pd.DataFrame):
    table = []
    paper = []
    for code, sign in PLOT_SIGNS:
        row = {"sign": sign, "sign_code": code}
        for group in GROUPS:
            sub = per_seed[(per_seed.sign_code == code) & (per_seed.skin_group == group)].sort_values("seed")
            if tuple(sub.seed.astype(int)) != SEEDS or sub.n_images.nunique() != 1:
                raise ValueError(f"Unexpected seed/count table for {sign}/{group}")
            values = sub.rmse.to_numpy(float)
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            se = sd / np.sqrt(len(values))
            table.append({"sign": sign, "sign_code": code, "skin_group": group,
                          "n_images": int(sub.n_images.iloc[0]), "n_seeds": len(values),
                          "mean_rmse": mean, "sd_rmse": sd, "se_rmse": se,
                          "mean_plus_minus_se": f"{mean:.4f} ± {se:.4f}",
                          **{f"m{s}": float(v) for s, v in zip(SEEDS, values)}})
            key = {GROUPS[0]: "all", GROUPS[1]: "fitz_I_III", GROUPS[2]: "fitz_IV_VI"}[group]
            row[f"{key}_n_images"] = int(sub.n_images.iloc[0])
            row[f"{key}_mean_rmse"] = mean
            row[f"{key}_se_rmse"] = se
            row[f"{key}_mean_plus_minus_se"] = f"{mean:.3f} ± {se:.3f}"
        paper.append(row)
    summary = pd.DataFrame(table)
    paper_table = pd.DataFrame(paper)
    crows = []
    for group in GROUPS:
        part = composite[composite.skin_group == group].sort_values("seed")
        if tuple(part.seed.astype(int)) != SEEDS:
            raise ValueError(f"Missing EASI/CSS seed/group: {group}")
        values = part.css_rmse.to_numpy(float)
        crows.append({"skin_group": group, "n_images": int(part.n_images.iloc[0]),
                      "n_seeds": len(values), "mean_rmse": float(values.mean()),
                      "sd_rmse": float(values.std(ddof=1)),
                      "se_rmse": float(values.std(ddof=1) / np.sqrt(len(values))),
                      **{f"m{s}": float(v) for s, v in zip(SEEDS, values)}})
    return summary, paper_table, pd.DataFrame(crows)


def plot_signs(summary: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(11.5, 6.3), facecolor="white")
    horizontal = []
    for sign_index, (code, label) in enumerate(PLOT_SIGNS):
        y = len(PLOT_SIGNS) - 1 - sign_index
        ax.axhline(y, color="0.90", lw=0.8, zorder=0)
        for group in GROUPS:
            r = summary[(summary.sign_code == code) & (summary.skin_group == group)]
            if len(r) != 1:
                raise ValueError(f"Missing plot data: {label}, {group}")
            r = r.iloc[0]
            values = np.array([float(r[f"m{s}"]) for s in SEEDS])
            jitter = np.linspace(-0.035, 0.035, len(SEEDS))
            ax.scatter(values, np.full(len(values), y) + jitter,
                       s=40, color=COLORS[group], alpha=0.27,
                       edgecolors="black", linewidths=0.45, zorder=2)
            mean = float(r.mean_rmse)
            se = float(r.se_rmse)
            ax.errorbar(mean, y, xerr=se, fmt="o", ms=11.0, capsize=3,
                        elinewidth=1.35, capthick=1.1, color=COLORS[group],
                        markerfacecolor=COLORS[group], markeredgecolor="black",
                        markeredgewidth=1.1, zorder=5)
            horizontal.extend([*values, mean - se, mean + se])

    ax.set_yticks(list(range(6, -1, -1)))
    ax.set_yticklabels([s[1] for s in PLOT_SIGNS], fontsize=15)
    ax.set_ylim(-0.75, 6.35)
    ax.set_xlabel("RMSE", fontsize=16)
    ax.tick_params(axis="x", labelsize=13)
    ax.grid(axis="x", color="0.85", linestyle="--", linewidth=0.8, alpha=0.50)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")
    xmin = min(horizontal)
    xmax = max(horizontal)
    pad = max(0.035, (xmax - xmin) * 0.055)
    ax.set_xlim(max(0.0, xmin - pad), xmax + pad)
    handles = [Line2D([0], [0], marker="o", linestyle="None", markersize=10,
                      markerfacecolor=COLORS[g], markeredgecolor="black",
                      markeredgewidth=1.0, label=g) for g in GROUPS]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.025),
              facecolor="white", edgecolor="0.83", frameon=True,
              fontsize=14, columnspacing=1.5, handletextpad=0.45)
    fig.tight_layout()
    stem = "ENET3_calibrated_7sign_rmse"
    save_figure(fig, output_dir / stem, formats=("png", "svg", "pdf"),
                dpi=320, facecolor="white", print_saved=True)


def main():
    args = parse_args()
    root = args.root.expanduser().resolve()
    output_dir = resolve(root, args.output_dir).resolve()
    results_dir = resolve(root, args.results_dir).resolve()
    if output_dir == results_dir:
        raise ValueError("Figure and result directories must differ")
    ten_dir = resolve(root, args.ten_dir).resolve()
    meta = read_metadata(root)
    per_seed, images, parity, composite = calc_per_seed(root, ten_dir, meta, args.match_atol)
    summary, paper, composite_summary = aggregate(per_seed, composite)
    print("\nCalibrated seven-sign RMSE (mean ± SE across 5 ten-CNN seeds):", flush=True)
    print(paper[["sign", "all_mean_plus_minus_se", "fitz_I_III_mean_plus_minus_se",
                 "fitz_IV_VI_mean_plus_minus_se"]].to_string(index=False), flush=True)
    row = composite_summary.loc[composite_summary.skin_group == GROUPS[0]].iloc[0]
    print(f"\nENET3 calibrated composite EASI/CSS RMSE: "
          f"{row.mean_rmse:.6f} ± {row.se_rmse:.6f} SE", flush=True)
    if args.check_only:
        print("CHECK ONLY: no files saved.", flush=True)
        return
    names = ["ENET3_calibrated_7sign_rmse." + ext for ext in ("png", "svg", "pdf")]
    names += ["ENET3_calibrated_7sign_rmse_per_seed.csv",
              "ENET3_calibrated_7sign_rmse_summary.csv",
              "ENET3_calibrated_7sign_rmse_paper_table.csv",
              "ENET3_calibrated_predictions_per_image.csv",
              "ENET3_calibrated_composite_rmse_summary.csv",
              "ENET3_calibrated_parity_audit.csv"]
    if not args.overwrite:
        taken = [output_dir / name for name in names[:3] if (output_dir / name).exists()]
        taken += [results_dir / name for name in names[3:] if (results_dir / name).exists()]
        if taken:
            raise FileExistsError(f"Outputs already exist: {taken[:4]}. Choose a new --output_dir or --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(results_dir / "ENET3_calibrated_7sign_rmse_per_seed.csv", index=False)
    summary.to_csv(results_dir / "ENET3_calibrated_7sign_rmse_summary.csv", index=False)
    paper.to_csv(results_dir / "ENET3_calibrated_7sign_rmse_paper_table.csv", index=False)
    images.to_csv(results_dir / "ENET3_calibrated_predictions_per_image.csv", index=False)
    composite_summary.to_csv(results_dir / "ENET3_calibrated_composite_rmse_summary.csv", index=False)
    parity.to_csv(results_dir / "ENET3_calibrated_parity_audit.csv", index=False)
    plot_signs(summary, output_dir)
    print("\nDONE. Original calibrated ten-CNN sources and res/train/pred files unchanged.", flush=True)


if __name__ == "__main__":
    main()

