#!/usr/bin/env python3
"""Compare calibrated Raw1, Segmented1 and ENET3 across skin tones."""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (ALL_SKIN_COLOR, DARK_SKIN_COLOR,
                               DEFAULT_DATASET, LIGHT_SKIN_COLOR, SEEDS,
                               format_mean_se, rmse, save_figure,
                               verify_calibrated_run)

RAW1_EXPERIMENT = (
    "raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_"
    "lr1em4_noschedule_wd1em4_bs32_CE_ensemble"
)
SEG1_EXPERIMENT = (
    "nnseg_standardaug_ascorad_1fc_drop_AdamW_"
    "lr1em4_noschedule_wd1em4_bs32_CE_ensemble"
)

COLORS = {
    "All Skin Tones": ALL_SKIN_COLOR,
    "Lighter skin": LIGHT_SKIN_COLOR,
    "Darker skin": DARK_SKIN_COLOR,
}
ENET3 = "ENET3 (Raw1 + Segmented1)"
Y_BASE = {"Raw1": 2.0, "Segmented1": 1.0, ENET3: 0.0}
GROUP_METRICS = {"All Skin Tones": "logit10_rmse", "Lighter skin": "logit10_rmse_fitzpatrick_I_III",
                 "Darker skin": "logit10_rmse_fitzpatrick_IV_VI"}
PREFIX = "figS10_raw1_seg1_ENET3"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output_dir", type=Path, default=Path("Figures/Fig-S10"))
    parser.add_argument("--results_dir", type=Path, default=Path("res/analysis/fig_s10"))
    parser.add_argument("--ENET3_metrics_csv", type=Path,
                        default=Path("res/analysis/fig_5/ENET3/aggregated_true_logit_metrics_5seeds.csv"))
    parser.add_argument("--check_only", action="store_true", help="Validate inputs without writing outputs")
    return parser.parse_args()


def choose_prediction_target_columns(df):
    pred = next((c for c in ("easi_pred", "css_pred_temperature_scaled", "css_calibrated",
                             "css_pred_calibrated") if c in df), None)
    target = next((c for c in ("easi_target", "css_target", "EASI_truth") if c in df), None)
    if pred is None or target is None:
        raise ValueError(f"Missing prediction/target columns: {list(df.columns[:15])}")
    return pred, target


def load_test_metadata(root, dataset):
    path = root / "data" / dataset / "metadata_folds/metadata_test.csv"
    return pd.read_csv(path, usecols=["filename", "Fitzpatrick"])[["filename", "Fitzpatrick"]]


def load_5cnn_seed_metrics(root, dataset, experiment, label, test_meta):
    rows = []
    for seed in SEEDS:
        run, _, _ = verify_calibrated_run(root, experiment, dataset, seed)
        path = Path(run) / f"{experiment}_{dataset}_ensemble_predictions.csv"
        df = pd.read_csv(path)
        pred, target = choose_prediction_target_columns(df)
        if "Fitzpatrick" not in df:
            df = df.merge(test_meta, on="filename", how="left", validate="one_to_one")
        skin = df["Fitzpatrick"].astype(str).str.strip()
        groups = {"All Skin Tones": df,
                  "Lighter skin": df[skin.isin(["I", "II", "III"])],
                  "Darker skin": df[skin.isin(["IV", "V", "VI"])]}
        rows.append({"ensemble": label, "seed": seed,
                     **{name: rmse(sub[target], sub[pred]) for name, sub in groups.items()},
                     "source": str(path)})
    return rows


def load_ENET3_10cnn_metrics(csv_path, root):
    df = pd.read_csv(csv_path)
    seed_cols = [f"m{s}" for s in SEEDS]
    missing = {"metric", "n_seeds", *seed_cols} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")
    df = df.set_index("metric")
    per_seed = {seed: {} for seed in SEEDS}
    for group, metric in GROUP_METRICS.items():
        if metric not in df.index or int(df.loc[metric, "n_seeds"]) != len(SEEDS):
            raise ValueError(f"{csv_path}: expected five seeds for {metric}")
        for seed in SEEDS:
            per_seed[seed][group] = float(df.loc[metric, f"m{seed}"])

    calibration_root = root / "res/train/pred/calibration/ENET3_10cnn"
    for seed, values in per_seed.items():
        ref = calibration_root / f"m{seed}"
        for name in ("summary.json", "temperatures_per_sign.csv", "predictions_original_873.csv"):
            if not (ref / name).is_file():
                raise FileNotFoundError(ref / name)
        summary = json.loads((ref / "summary.json").read_text())
        if any(summary.get(k) != v for k, v in {"seed": seed, "n_test": 873, "n_calibration": 352}.items()):
            raise ValueError(f"Invalid calibration provenance: {ref / 'summary.json'}")
        if not math.isclose(values["All Skin Tones"], float(summary["calibrated_rmse"]), abs_tol=2e-3):
            raise ValueError(f"m{seed}: aggregate is not the saved calibrated ten-CNN result")
        ref_groups = {row["group"]: float(row["calibrated_rmse"]) for row in summary.get("group_metrics", [])}
        for label, group in (("Lighter skin", "Fairer I-III"), ("Darker skin", "Darker IV-VI")):
            if group not in ref_groups or not math.isclose(values[label], ref_groups[group], abs_tol=2e-3):
                raise ValueError(f"m{seed}: {label} aggregate disagrees with saved calibration")
    return [{"ensemble": ENET3, "seed": seed, **values, "source": str(csv_path)}
            for seed, values in per_seed.items()]


def build_results_table(raw_rows, seg_rows, ecz_rows):
    per_seed = pd.DataFrame(raw_rows + seg_rows + ecz_rows)
    rows = []
    for ensemble in Y_BASE:
        sub = per_seed[per_seed["ensemble"] == ensemble]
        if len(sub) != len(SEEDS):
            raise ValueError(f"{ensemble}: expected five seeds, found {len(sub)}")
        for group in COLORS:
            vals = sub[group].to_numpy(float)
            sd = float(vals.std(ddof=1))
            rows.append({"ensemble": ensemble, "skin_group": group, "mean_rmse": float(vals.mean()),
                         "sd_rmse": sd, "se_rmse": sd / np.sqrt(len(vals)), "n_seeds": len(vals),
                         **{f"m{s}": float(sub.loc[sub["seed"] == s, group].iloc[0]) for s in SEEDS}})
    return per_seed, pd.DataFrame(rows)


def create_plot(summary_df, output_dir):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    all_x = []
    rows = summary_df.set_index(["ensemble", "skin_group"])
    jitter = np.linspace(-0.025, 0.025, len(SEEDS))
    for ensemble, y in Y_BASE.items():
        for group, color in COLORS.items():
            vals = rows.loc[(ensemble, group), [f"m{s}" for s in SEEDS]].to_numpy(float)
            ax.scatter(vals, y + jitter, s=42, color=color, alpha=0.28,
                       edgecolors="black", linewidths=0.5, zorder=1)
            all_x.extend(vals)
    for ensemble, y in Y_BASE.items():
        for group, color in COLORS.items():
            mean, se = rows.loc[(ensemble, group), ["mean_rmse", "se_rmse"]].astype(float)
            ax.errorbar(mean, y, xerr=se if np.isfinite(se) else None, fmt="o", ms=13,
                        capsize=5, elinewidth=2, color=color, markerfacecolor=color,
                        markeredgecolor="black", markeredgewidth=1.2, zorder=4)
            all_x.append(mean)
    for y in Y_BASE.values():
        ax.axhline(y, color="0.92", linewidth=1, zorder=0)
    ax.set_yticks(list(Y_BASE.values()))
    ax.set_yticklabels(list(Y_BASE), fontsize=12, fontweight="normal")
    ax.set_xlabel("RMSE", fontsize=13)
    ax.grid(axis="x", linestyle="--", alpha=0.30)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=color,
                          markeredgecolor="black", markersize=11, label=group)
               for group, color in COLORS.items()]
    ax.legend(handles=handles, frameon=True, facecolor="white", edgecolor="0.85",
              loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=13,
              columnspacing=1.5, handletextpad=0.6)
    all_x = np.asarray(all_x, dtype=float)
    all_x = all_x[np.isfinite(all_x)]
    if all_x.size:
        xmin, xmax = all_x.min(), all_x.max()
        pad = max(0.03, (xmax - xmin) * 0.12)
        ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(-0.35, 2.35)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_dir / f"{PREFIX}_calibrated", formats=("png", "svg", "pdf"))


def print_comparison(summary):
    table = summary.assign(RMSE=[format_mean_se(m, s) for m, s in zip(summary["mean_rmse"], summary["se_rmse"])])
    table = table.pivot(index="ensemble", columns="skin_group", values="RMSE").reindex(
        index=list(Y_BASE), columns=list(COLORS))
    table = table.rename(index={ENET3: "ENET3"}, columns={"All Skin Tones": "All skin tones"})
    print("\nFig-S10 | Calibrated test EASI RMSE (mean ± SE, 5 seeds)\n")
    print(table.rename_axis(index="Model", columns=None).reset_index().to_string(index=False))
    print("\nLower RMSE is better. ENET3 combines Raw1 and Segmented1.")


def main():
    args = parse_args()
    root = args.root.resolve()
    output_dir, results_dir = args.output_dir.resolve(), args.results_dir.resolve()
    if output_dir == results_dir:
        raise ValueError("Figure and tabular result directories must differ")
    meta = load_test_metadata(root, args.dataset)
    raw = load_5cnn_seed_metrics(root, args.dataset, RAW1_EXPERIMENT, "Raw1", meta)
    seg = load_5cnn_seed_metrics(root, args.dataset, SEG1_EXPERIMENT, "Segmented1", meta)
    ecz = load_ENET3_10cnn_metrics(args.ENET3_metrics_csv, root)
    per_seed, summary = build_results_table(raw, seg, ecz)
    if args.check_only:
        print_comparison(summary)
        print("CHECK ONLY: no outputs written")
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = results_dir / f"{PREFIX}_per_seed.csv"
    summary_path = results_dir / f"{PREFIX}_summary.csv"
    if per_seed_path.exists() or summary_path.exists():
        raise FileExistsError(f"Derived results already exist in {results_dir}; refusing to overwrite")
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    create_plot(summary, output_dir)
    print_comparison(summary)
    print(f"\nSaved 3 figures (PNG, SVG, PDF): {output_dir}")
    print(f"Saved 2 CSVs:                  {results_dir}")


if __name__ == "__main__":
    main()
