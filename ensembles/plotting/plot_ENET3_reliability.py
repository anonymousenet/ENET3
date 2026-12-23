#!/usr/bin/env python3
"""Calibrated ENET3 ten-CNN reliability diagrams and ECE tables.

ENET3 is 5 Raw1 CNNs + 5 Segmented1 CNNs. For each seed, the ten
RAW per-fold logits are averaged first; the previously fitted 7 temperatures
are then applied to these averaged logits. NO test-set temperature fitting,
checkpoint loading, or GPU inference is performed.

Default figure: 2x2 four signs (Erythema, Excoriation, Lichenification, Oedema).
Each panel's bars show exact-severity-class accuracy among predictions grouped
by their maximum 4-class probability (top-label confidence), across the 873
held-out images. ECE is reported for all images and the two Fitzpatrick groups.

By default, the plotted reliability and ECE use the AVERAGE of the five
independently temperature-calibrated seed-specific probability vectors. This
is different from the mean of five seed-level ECEs; both are saved separately.
Use --seeds 42 to plot a single ten-CNN seed instead.

Example from repository root:
  python ensembles/plotting/plot_ENET3_reliability.py \
    --output_dir Figures/Fig-S6 \
    --results_dir res/analysis/fig_s6

  * frozen metadata_test.csv (873 images).

The shorter filename still denotes the saved temperature-calibrated ten-CNN
ensemble. Outputs: PNG/PDF/SVG, ECE per-seed, summary, 4-sign paper table,
per-image calibrated confidence/probabilities, reliability bin CSVs,
and prediction-parity audit. All original inputs remain unchanged.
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
from ensembles.plotting.utils import (compare_arrays as compare, parse_logits as parse_logit,
                               normalize_fitzpatrick_type,
                               require_columns as require_cols, resolve_path as resolve,
                               rmse, save_figure, softmax)

DATASET = "DATA1_DATA2_DATA3_20241110"
SIGNS = ("lic", "dry", "ery", "exc", "exu", "cra", "oed")
EASI_IDX = (0, 2, 3, 6)
PLOT_SIGNS = (("ery", "Erythema"), ("exc", "Excoriation"),
              ("lic", "Lichenification"), ("oed", "Oedema"))
GROUPS = ("All skin tones", "Fitzpatrick I-III", "Fitzpatrick IV-VI")
DISPLAY_GROUPS = ("All skin tones", "Lighter skin", "Darker skin")
EXP = {
    "Raw 1": "raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble",
    "Segmented 1": "nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble",
}
MODEL_COLS = [f"model{i}_logits" for i in range(1, 6)]
N_TEST = 873


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."), help="ENET repository root")
    parser.add_argument("--output_dir", type=Path,
                        default=Path("Figures/Fig-S6"))
    parser.add_argument("--results_dir", type=Path, default=Path("res/analysis/fig_s6"))
    parser.add_argument("--ten_dir", type=Path,
                        default=Path("res/train/pred/calibration/ENET3_10cnn"),
                        help="Existing seed-specific ten-CNN calibration and validation files")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                        help="Seed-specific ten-CNN ensembles; default m42-m46")
    parser.add_argument("--bins", type=int, default=20,
                        help="Number of fixed-width bins, default 20 (width=0.05)")
    parser.add_argument("--parity_atol", type=float, default=2e-3,
                        help="Maximum allowable prediction discrepancy to saved 10-CNN reference")
    parser.add_argument("--check_only", action="store_true", help="Validate and print ECE, do not write")
    parser.add_argument("--overwrite", action="store_true", help="Replace outputs of previous run")
    args = parser.parse_args()
    if args.bins < 2 or args.bins > 100:
        parser.error("--bins must be in [2,100]")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("--seeds must be distinct, non-empty integers")
    if not (0 < args.parity_atol <= 0.01):
        parser.error("--parity_atol must be >0 and <=0.01")
    return args


def skin_group(x):
    kind = normalize_fitzpatrick_type(x)
    if kind in {"I", "II", "III"}:
        return GROUPS[1]
    if kind in {"IV", "V", "VI"}:
        return GROUPS[2]
    raise ValueError(f"Unknown Fitzpatrick label {x!r}")


def read_meta(root):
    path = root / "data" / DATASET / "metadata_folds" / "metadata_test.csv"
    df = pd.read_csv(path, dtype={"filename": str})
    require_cols(df, ["filename", "Fitzpatrick", "EASI_truth", *SIGNS], path)
    if len(df) != N_TEST or df.filename.isna().any() or df.filename.duplicated().any():
        raise ValueError(f"{path}: expected exactly 873 distinct frozen test filenames")
    df = df.set_index("filename", verify_integrity=True).sort_index()
    labels = df[list(SIGNS)].to_numpy(float)
    if not np.isfinite(labels).all() or not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError("Invalid 0-3 severity targets")
    compare(labels[:, EASI_IDX].sum(axis=1), df.EASI_truth,
            "Frozen test composite targets", 1e-6)
    df["skin_group"] = df.Fitzpatrick.map(skin_group)
    for g in GROUPS[1:]:
        if (df.skin_group == g).sum() == 0:
            raise ValueError(f"Empty Fitzpatrick group {g}")
    print("Frozen test:", len(df), "images; groups:", df.skin_group.value_counts().to_dict(), flush=True)
    return df


def read_branch_logits(root, experiment, seed, meta):
    run = root / "res" / "train" / "pred" / experiment / DATASET / f"run_0001_m{seed}"
    csv = run / f"{experiment}_{DATASET}_ensemble_predictions.csv"
    manifest = run / "ensemble_temperature_scaling_manifest.json"
    for p in (csv, manifest):
        if not p.is_file():
            raise FileNotFoundError(f"Missing migrated canonical model source: {p}")
    df = pd.read_csv(csv, dtype={"filename": str})
    require_cols(df, ["filename", "easi_target", *MODEL_COLS], csv)
    if len(df) != N_TEST or df.filename.isna().any() or df.filename.duplicated().any():
        raise ValueError(f"{csv}: need 873 unique test rows")
    if set(df.filename) != set(meta.index):
        raise ValueError(f"{csv}: does not match frozen test image set")
    df = df.set_index("filename", verify_integrity=True).loc[meta.index]
    compare(df.easi_target, meta.EASI_truth, f"m{seed} {experiment} target parity", 1e-6)
    summed = np.zeros((N_TEST, 7, 4), dtype=np.float64)
    for col in MODEL_COLS:
        summed += np.stack([parse_logit(cell, csv, filename, col)
                            for filename, cell in zip(meta.index, df[col])], axis=0)
    return summed


def load_temps_and_reference(ten_dir, seed, meta):
    directory = ten_dir / f"m{seed}"
    temp_path = directory / "temperatures_per_sign.csv"
    summary_path = directory / "summary.json"
    pred_path = directory / "predictions_original_873.csv"
    for p in (temp_path, summary_path, pred_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    temps_csv = pd.read_csv(temp_path)
    require_cols(temps_csv, ["sign", "temperature"], temp_path)
    if len(temps_csv) != 7 or set(temps_csv.sign.astype(str)) != set(SIGNS):
        raise ValueError(f"{temp_path}: expected exactly 7 signs: {SIGNS}")
    ts = temps_csv.set_index("sign").loc[list(SIGNS), "temperature"].to_numpy(float)
    if not np.isfinite(ts).all() or (ts <= 0).any():
        raise ValueError(f"{temp_path}: invalid temperatures")
    summary = json.loads(summary_path.read_text())
    if int(summary.get("seed", -1)) != seed or int(summary.get("n_test", -1)) != N_TEST or int(summary.get("n_calibration", -1)) != 352:
        raise ValueError(f"{summary_path}: seed or calibration/test sample counts mismatch")
    reported_temps = summary.get("temperatures")
    if not isinstance(reported_temps, dict) or set(reported_temps) != set(SIGNS):
        raise ValueError(f"{summary_path}: missing saved sign temperatures")
    compare(ts, [reported_temps[s] for s in SIGNS], f"m{seed} temperature manifest parity", 2e-5)
    ref = pd.read_csv(pred_path, dtype={"filename": str})
    require_cols(ref, ["filename", "css_target", "css_pred_uncalibrated",
                       "css_pred_temperature_scaled"], pred_path)
    if len(ref) != N_TEST or ref.filename.duplicated().any() or set(ref.filename) != set(meta.index):
        raise ValueError(f"{pred_path}: wrong frozen test membership")
    ref = ref.set_index("filename", verify_integrity=True).loc[meta.index]
    compare(ref.css_target, meta.EASI_truth, f"m{seed} reference EASI/CSS target parity", 1e-6)
    return ts, summary, ref


def read_all_seed_probs(root, ten_dir, meta, seeds, atol):
    probs = []
    checks = []
    for seed in seeds:
        print(f"m{seed}: reading 10 original CNN logits, applying saved temperatures...", flush=True)
        ten_logits_sum = np.zeros((N_TEST, 7, 4), dtype=np.float64)
        for exp in EXP.values():
            ten_logits_sum += read_branch_logits(root, exp, seed, meta)
        mean_logits = ten_logits_sum / 10
        temps, summary, ref = load_temps_and_reference(ten_dir, seed, meta)
        p_uncal = softmax(mean_logits)
        p_cal = softmax(mean_logits / temps[None, :, None])
        severity = np.arange(4, dtype=np.float64)
        css_uncal = (p_uncal * severity).sum(axis=-1)[:, EASI_IDX].sum(axis=1)
        css_cal = (p_cal * severity).sum(axis=-1)[:, EASI_IDX].sum(axis=1)
        err_uncal = compare(css_uncal, ref.css_pred_uncalibrated,
                            f"m{seed} ten-CNN uncalibrated parity", atol)
        err_cal = compare(css_cal, ref.css_pred_temperature_scaled,
                          f"m{seed} ten-CNN calibrated parity", atol)
        this_rmse = rmse(meta.EASI_truth.to_numpy(float), css_cal)
        compare(this_rmse, float(summary["calibrated_rmse"]),
                f"m{seed} saved composite RMSE", atol)
        probs.append(p_cal)
        checks.append({"seed": seed, "n_test": N_TEST, "n_calibration": 352,
                       "max_abs_uncalibrated_diff": err_uncal,
                       "max_abs_calibrated_diff": err_cal,
                       "calibrated_css_rmse": this_rmse,
                       "temperature_source": str(ten_dir / f"m{seed}" / "temperatures_per_sign.csv")})
        print(f"  PASS: max parity difference uncal={err_uncal:.6g}; "
              f"calibrated={err_cal:.6g}; composite RMSE={this_rmse:.6f}", flush=True)
    return np.stack(probs, axis=0), pd.DataFrame(checks)


def reliability_bins(conf, correct, n_bins):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if len(conf) != len(correct) or len(conf) == 0 or not np.isfinite(conf).all():
        raise ValueError("Missing or invalid image-level confidence/correctness")
    if (conf < 0).any() or (conf > 1 + 1e-10).any():
        raise ValueError("Confidence not within [0,1]")
    ids = np.minimum(np.floor(np.clip(conf, 0, 1) * n_bins).astype(int), n_bins - 1)
    rows = []
    for i in range(n_bins):
        mask = ids == i
        count = int(mask.sum())
        a = float(correct[mask].mean()) if count else float("nan")
        c = float(conf[mask].mean()) if count else float("nan")
        rows.append({"bin_index": i + 1,
                     "bin_lower": i / n_bins,
                     "bin_upper": (i + 1) / n_bins,
                     "bin_center": (i + 0.5) / n_bins,
                     "n_images": count,
                     "mean_confidence": c,
                     "accuracy": a,
                     "abs_gap": abs(a-c) if count else float("nan"),
                     "weighted_ece_contribution": (count/len(conf))*abs(a-c) if count else 0.0})
    result = pd.DataFrame(rows)
    if int(result.n_images.sum()) != len(conf):
        raise AssertionError("Binning dropped images")
    return result


def ece_metrics(p, y, group, n_bins):
    if p.ndim != 2 or p.shape[1] != 4 or len(p) != len(y):
        raise ValueError("Incorrect shape for sign probabilities/labels")
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1, atol=1e-8):
        raise ValueError("Non-probabilities were passed to reliability evaluator")
    pred = p.argmax(axis=-1)
    confidence = p.max(axis=-1)
    correct = pred == y
    bins = reliability_bins(confidence, correct, n_bins)
    ECE = float(bins.weighted_ece_contribution.sum())
    return {"skin_group": group, "n_images": int(len(y)), "ece": ECE,
            "accuracy": float(correct.mean()), "mean_confidence": float(confidence.mean()),
            "brier_multiclass": float(np.mean(np.sum((p - np.eye(4)[y.astype(int)]) ** 2, axis=1)))}, bins


def compute_statistics(probs_by_seed, seeds, meta, n_bins):
    true_signs = meta[list(SIGNS)].to_numpy(dtype=int)
    group_masks = {GROUPS[0]: np.ones(N_TEST, dtype=bool)}
    group_masks.update({g: meta.skin_group.eq(g).to_numpy() for g in GROUPS[1:]})
    mean_probs = probs_by_seed.mean(axis=0)  # Average CALIBRATED probabilities, not logits.
    seed_metrics, seed_bins = [], []
    combined_metrics, combined_bins = [], []
    per_image = []
    for code, label in PLOT_SIGNS:
        i = SIGNS.index(code)
        y = true_signs[:, i]
        p = mean_probs[:, i, :]
        pred = p.argmax(axis=1)
        conf = p.max(axis=1)
        df = pd.DataFrame({"filename": meta.index.to_numpy(), "sign": label,
                           "sign_code": code, "Fitzpatrick": meta.Fitzpatrick.to_numpy(),
                           "skin_group": meta.skin_group.to_numpy(), "target_class": y,
                           "predicted_class": pred, "confidence": conf,
                           "correct": (pred == y).astype(int)})
        for c in range(4):
            df[f"p_class{c}"] = p[:, c]
        per_image.append(df)
        for group, mask in group_masks.items():
            metric, bins = ece_metrics(p[mask], y[mask], group, n_bins)
            metric.update({"sign": label, "sign_code": code, "method": "mean_calibrated_probabilities"})
            combined_metrics.append(metric)
            bins["sign"] = label
            bins["sign_code"] = code
            bins["skin_group"] = group
            bins["method"] = "mean_calibrated_probabilities"
            combined_bins.append(bins)
        for seed, probs in zip(seeds, probs_by_seed):
            for group, mask in group_masks.items():
                metric, bins = ece_metrics(probs[mask, i, :], y[mask], group, n_bins)
                metric.update({"seed": seed, "sign": label, "sign_code": code})
                seed_metrics.append(metric)
                bins["seed"] = seed
                bins["sign"] = label
                bins["sign_code"] = code
                bins["skin_group"] = group
                seed_bins.append(bins)
    return (pd.DataFrame(combined_metrics), pd.DataFrame(seed_metrics),
            pd.concat(combined_bins, ignore_index=True),
            pd.concat(seed_bins, ignore_index=True),
            pd.concat(per_image, ignore_index=True))


def make_tables(combined_metrics, seed_metrics, seeds):
    rows, paper = [], []
    for code, label in PLOT_SIGNS:
        paper_row = {"sign": label, "sign_code": code,
                     "aggregation": "mean of calibrated probability vectors across seeds"}
        for group, key in zip(GROUPS, ("all", "fitzpatrick_I_III", "fitzpatrick_IV_VI")):
            pooled = combined_metrics[(combined_metrics.sign_code == code) &
                                      (combined_metrics.skin_group == group)]
            subset = seed_metrics[(seed_metrics.sign_code == code) &
                                  (seed_metrics.skin_group == group)].sort_values("seed")
            if len(pooled) != 1 or tuple(subset.seed.astype(int)) != tuple(sorted(seeds)):
                raise ValueError(f"Missing reliability results for {label}/{group}")
            values = subset.ece.to_numpy(dtype=float)
            sd = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            se = sd / np.sqrt(len(values)) if len(values) > 1 else float("nan")
            p = pooled.iloc[0]
            rows.append({"sign": label, "sign_code": code, "skin_group": group,
                         "n_images": int(p.n_images), "n_seeds": len(values),
                         "mean_probability_ensemble_ece": float(p.ece),
                         "mean_probability_ensemble_accuracy": float(p.accuracy),
                         "mean_probability_ensemble_mean_confidence": float(p.mean_confidence),
                         "mean_seed_ece": float(values.mean()), "sd_seed_ece": sd,
                         "se_seed_ece": se,
                         **{f"m{int(s)}_ece": float(v) for s, v in zip(sorted(seeds), values)}})
            paper_row[f"{key}_n_images"] = int(p.n_images)
            paper_row[f"{key}_ece_mean_probabilities"] = float(p.ece)
            paper_row[f"{key}_ece_mean_probabilities_formatted"] = f"{p.ece:.3f}"
            paper_row[f"{key}_ece_mean_seed"] = float(values.mean())
            paper_row[f"{key}_ece_se_seed"] = se
            paper_row[f"{key}_ece_mean_seed_plus_minus_se"] = (f"{values.mean():.3f} ± {se:.3f}"
                                                           if len(values) > 1 else "N/A (one seed)")
        paper.append(paper_row)
    return pd.DataFrame(rows), pd.DataFrame(paper)


def plot_reliability(bins, combined, output_dir, n_bins):
    color = "#4169E1"
    fig, axs = plt.subplots(2, 2, figsize=(13.1, 10.1), facecolor="white")
    for ax, (code, label) in zip(axs.ravel(), PLOT_SIGNS):
        tab = bins[(bins.sign_code == code) & (bins.skin_group == GROUPS[0])].sort_values("bin_index")
        occupied = tab.n_images.to_numpy(dtype=int) > 0
        ax.bar(tab.bin_center.to_numpy(float)[occupied],
               tab.accuracy.to_numpy(float)[occupied],
               width=(1 / n_bins) * 0.95, color=color,
               edgecolor="black", linewidth=0.85, alpha=0.98, zorder=2)
        ax.plot([0, 1], [0, 1], color="0.48", linestyle="--", linewidth=1.5, zorder=3)
        ax.set_title(label, fontweight="bold", fontsize=18, pad=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.tick_params(axis="both", labelsize=12)
        ax.set_xlabel("Confidence", fontsize=15)
        ax.set_ylabel("Accuracy", fontsize=15)
        ax.grid(color="0.86", linestyle=":", linewidth=0.85, zorder=0)
        def get_ece(group):
            subset = combined[(combined.sign_code == code) & (combined.skin_group == group)]
            if len(subset) != 1:
                raise ValueError(f"Missing {label} ECE for {group}")
            return float(subset.ece.iloc[0])
        note = ("ECE:\n"
                f"{DISPLAY_GROUPS[0]}: {get_ece(GROUPS[0]):.3f}\n"
                f"{DISPLAY_GROUPS[1]}: {get_ece(GROUPS[1]):.3f}\n"
                f"{DISPLAY_GROUPS[2]}: {get_ece(GROUPS[2]):.3f}")
        ax.text(0.045, 0.957, note, ha="left", va="top", fontsize=12.3,
                transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.78", alpha=0.94),
                zorder=5)
    fig.legend([Line2D([0], [0], color="0.48", ls="--", lw=1.5)],
               ["Perfect Calibration"], loc="lower center", ncol=1,
               bbox_to_anchor=(0.5, 0.012), frameon=True, fontsize=13)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=2.3, w_pad=2.0)
    save_figure(fig, output_dir / "ENET3_calibrated_reliability_4sign",
                formats=("png", "pdf", "svg"), dpi=320, facecolor="white", print_saved=True)


def main():
    args = parse_args()
    root = args.root.expanduser().resolve()
    ten_dir = resolve(root, args.ten_dir).resolve()
    output_dir = resolve(root, args.output_dir).resolve()
    results_dir = resolve(root, args.results_dir).resolve()
    if output_dir == results_dir:
        raise ValueError("Figure and result directories must differ")
    meta = read_meta(root)
    seed_probs, parity = read_all_seed_probs(root, ten_dir, meta, args.seeds, args.parity_atol)
    combined, seed_values, bins, seed_bins, per_image = compute_statistics(seed_probs, args.seeds, meta, args.bins)
    summary, paper = make_tables(combined, seed_values, args.seeds)
    print("\nECE for ENET3 (averaged calibrated probabilities across seeds):", flush=True)
    print(paper[["sign", "all_ece_mean_probabilities_formatted",
                 "fitzpatrick_I_III_ece_mean_probabilities_formatted",
                 "fitzpatrick_IV_VI_ece_mean_probabilities_formatted"]].to_string(index=False), flush=True)
    print("\nNote: ECE above is computed AFTER averaging seed probabilities; mean ± SE of "
          "individual seed ECEs is a separate statistic in the CSVs.", flush=True)
    if args.check_only:
        print("CHECK ONLY. No files written.", flush=True)
        return
    stem = "ENET3_calibrated_reliability_4sign"
    files = [f"{stem}.{e}" for e in ("png", "pdf", "svg")]
    files += ["ENET3_calibrated_ece_per_seed.csv", "ENET3_calibrated_ece_summary.csv",
              "ENET3_calibrated_ece_paper_table.csv", "ENET3_calibrated_reliability_bins_mean5.csv",
              "ENET3_calibrated_reliability_bins_per_seed.csv", "ENET3_calibrated_reliability_per_image.csv",
              "ENET3_calibrated_reliability_parity_audit.csv", "ENET3_calibrated_reliability_manifest.json"]
    if not args.overwrite:
        existing = [p for p in (output_dir / f for f in files[:3]) if p.exists()]
        existing += [p for p in (results_dir / f for f in files[3:]) if p.exists()]
        if existing:
            raise FileExistsError(f"Outputs already exist: {existing[:5]}; choose new --output_dir or --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    seed_values.to_csv(results_dir / files[3], index=False)
    summary.to_csv(results_dir / files[4], index=False)
    paper.to_csv(results_dir / files[5], index=False)
    bins.to_csv(results_dir / files[6], index=False)
    seed_bins.to_csv(results_dir / files[7], index=False)
    per_image.to_csv(results_dir / files[8], index=False)
    parity.to_csv(results_dir / files[9], index=False)
    (results_dir / files[10]).write_text(json.dumps({
        "model": "ENET3 Raw1 (5 CNN) + Segmented1 (5 CNN)",
        "calibration": "seven sign-specific temperatures applied to each seed's mean ten logits",
        "n_test": N_TEST,
        "seeds": args.seeds,
        "n_bins": args.bins,
        "bin_strategy": "fixed equal-width bins in [0,1], rightmost includes confidence 1",
        "confidence": "maximum predicted class probability among 4 severity grades",
        "accuracy": "fraction of samples with exact argmax severity grade match",
        "ece": "sum_b (n_b/N) * abs(mean confidence in bin - accuracy in bin)",
        "plot_prediction": "average calibrated 4-class probability vectors across listed seeds",
        "plotted_bars": "all 873 image bin-wise accuracy; subgroups are reported in ECE annotation",
        "note": "Mean5-probability ECE is not mean seed ECE. Nonempty bins only are drawn.",
        "original_sources_unchanged": True,
    }, indent=2) + "\n")
    plot_reliability(bins, combined, output_dir, args.bins)
    print("\nDONE. Source CSVs, fits and checkpoint files unchanged.", flush=True)


if __name__ == "__main__":
    main()
    
    