#!/usr/bin/env python3
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (DEFAULT_DATASET, FIXED_XLIM,
                                         compact_labels, format_mean_se,
                                         experiment_labels as parse_experiment_labels,
                                         finish_rmse_axis, read_metric_values, require_new_outputs,
                                         save_figure, setup_rmse_axis)

RUN_NAME = "run_0001_m42"
MODEL_COLS = [f"model_{k}_easi_rmse" for k in range(1, 6)]
ENSEMBLE = "ensemble_easi_rmse"
MEAN, SE = "mean_easi_rmse", "se_easi_rmse"
# Model names follow the five-seed Figure 4 ranking, not the seed-42 order.
MODEL_LABELS = {
    "raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble": "Raw1",
    "nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble": "Segmented1",
    "raw_standardaug_ascorad_2fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble": "Raw2",
    "nnseg_standardaug_efficientnetv2s_1fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble": "Segmented2",
    "raw_standardaug_ascorad_1fc_nodrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble": "Raw3",
}


def prediction_rmse(path):
    df = pd.read_csv(path)
    pred, target = (pd.to_numeric(df[c], errors="coerce").to_numpy()
                    for c in ("easi_pred", "easi_target"))
    valid = np.isfinite(pred) & np.isfinite(target)
    return np.sqrt(np.mean((pred[valid] - target[valid]) ** 2)) if valid.any() else np.nan


def scan_results(root, dataset):
    pred_root = root / "res/train/pred"
    if not pred_root.is_dir():
        raise FileNotFoundError(pred_root)

    rows, skipped = [], Counter()
    for exp in sorted(pred_root.iterdir()):
        if not (exp / dataset).is_dir():
            continue
        run = exp / dataset / RUN_NAME
        prefix = f"{exp.name}_{dataset}"
        pred = run / f"{prefix}_ensemble_predictions.csv"
        metrics = run / f"{prefix}_ensemble_metrics.csv"
        manifest = run / "ensemble_temperature_scaling_manifest.json"
        if not run.is_dir():
            skipped["missing run"] += 1
            continue
        if not (pred.is_file() or metrics.is_file()):
            skipped["missing results"] += 1
            continue
        if not all(p.is_file() for p in (pred, metrics, manifest)):
            skipped["incomplete calibration files"] += 1
            continue

        scores = read_metric_values(metrics)
        ens = scores.get(ENSEMBLE, np.nan)
        expected = float(json.loads(manifest.read_text(encoding="utf-8"))["calibrated_ensemble_rmse"])
        # The manifest, saved metric and predictions must agree after calibration.
        if not (np.isfinite(expected) and np.isfinite(ens)
                and np.allclose([ens, prediction_rmse(pred)], expected, atol=1e-5, rtol=0)):
            raise ValueError(f"Calibrated metrics/predictions disagree: {run}")

        models = scores.reindex(MODEL_COLS).to_numpy(dtype=float)
        models[~np.isfinite(models)] = np.nan
        valid = models[np.isfinite(models)]
        mean, se = scores.get(MEAN, np.nan), scores.get(SE, np.nan)
        if not np.isfinite(mean):
            mean = valid.mean() if len(valid) else np.nan
        if not np.isfinite(se):
            se = valid.std(ddof=1) / np.sqrt(len(valid)) if len(valid) > 1 else np.nan

        rows.append({"dataset": dataset, "experiment": exp.name, "run": RUN_NAME,
                     ENSEMBLE: ens, **dict(zip(MODEL_COLS, models)), MEAN: mean, SE: se,
                     "metrics_csv": str(metrics), "predictions_csv": str(pred), "dir": str(run)})

    print(f"Verified calibrated m42 runs: {len(rows)}")
    if skipped:
        print(f"Skipped: {sum(skipped.values())} runs")
        print("  " + "; ".join(f"{count} {reason}" for reason, count in skipped.items()))
    return pd.DataFrame(rows)


def experiment_labels(exp):
    return parse_experiment_labels(exp, reverse=True)


def rank_results(df, topk):
    if df.empty:
        raise RuntimeError("No verified calibrated m42 results found.")
    labels = df["experiment"].map(experiment_labels).apply(pd.Series)
    df = df.assign(Input=labels["Input"])
    df = df.loc[df["Input"].isin(["Raw", "Segmented"]) & np.isfinite(df[ENSEMBLE])]
    df = df.sort_values([ENSEMBLE, "experiment"], kind="mergesort").reset_index(drop=True)
    if len(df) < topk:
        raise RuntimeError(f"Only {len(df)} verified candidates for top {topk}.")
    df.insert(0, "global_rank", np.arange(1, len(df) + 1))
    top = df.head(topk).copy()
    top["plot_label"] = top.experiment.map(MODEL_LABELS)
    for modality in ("Raw", "Segmented"):
        missing = top.plot_label.isna() & top.Input.eq(modality)
        next_rank = max(int(label.removeprefix(modality)) for label in MODEL_LABELS.values()
                        if label.startswith(modality)) + 1
        top.loc[missing, "plot_label"] = [f"{modality}{rank}"
                                           for rank in range(next_rank, next_rank + missing.sum())]
    top["modality_rank"] = top.plot_label.str.extract(r"(\d+)$").iloc[:, 0].astype(int)
    return df, top


def print_ranking(top, n_candidates):
    table = top[["global_rank", "plot_label"]].rename(columns={"global_rank": "Rank", "plot_label": "Model"})
    table = table.join(compact_labels(top["experiment"], experiment_labels))
    table["Ens RMSE"] = top[ENSEMBLE]
    table["Mean ± SE"] = [format_mean_se(m, s) for m, s in zip(top[MEAN], top[SE])]
    print(f"\nTop {len(top)} of {n_candidates} configurations | m42 test EASI RMSE (lower is better)")
    print(table.to_string(index=False, float_format="{:.4f}".format, na_rep="NA"))
    print("Ens RMSE: calibrated ensemble; Mean ± SE: uncalibrated individual models.")


def plot_topk(top, out, detailed=False, xlim=None):
    n = len(top)
    ys = np.arange(n)
    grey, blue, red = "#9e9e9e", "#1f77b4", "#d62728"
    fig, ax = plt.subplots(figsize=(15, max(4.2, 0.95 * n + 1.5)))
    setup_rmse_axis(ax, n)
    all_x = []

    for y, (_, row) in enumerate(top.iterrows()):
        vals = row[MODEL_COLS].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            jitter = np.linspace(-0.03, 0.03, len(vals)) if len(vals) > 1 else np.zeros(1)
            ax.scatter(vals, y + jitter, s=40, color=grey, alpha=0.35,
                       edgecolors="black", linewidths=0.6, zorder=2)
            all_x.extend(vals)

    for y, (_, row) in enumerate(top.iterrows()):
        mean, se = row[MEAN], row[SE]
        if np.isfinite(mean):
            ax.errorbar(mean, y, xerr=se if np.isfinite(se) else None, fmt="o",
                        ms=11, capsize=5, elinewidth=1.8, color=blue,
                        markerfacecolor=blue, markeredgecolor="black", markeredgewidth=1, zorder=4)
            all_x.append(mean)
            if np.isfinite(se):
                all_x.extend([mean - se, mean + se])

    ens = top[ENSEMBLE].to_numpy(dtype=float)
    ax.scatter(ens, ys, s=100, marker="o", color=red,
               edgecolors="black", linewidths=1, zorder=5)
    all_x.extend(ens)

    labels = top["plot_label"].tolist()
    if detailed:
        labels = [" | ".join([label, *list(experiment_labels(exp).values())[1:]])
                  for label, exp in zip(labels, top["experiment"])]
    finish_rmse_axis(ax, labels, all_x, xlim, bold_labels=detailed)

    handles = [plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=color,
                          markeredgecolor="black", markeredgewidth=width, markersize=size,
                          alpha=alpha, label=label)
               for color, width, size, alpha, label in (
                   (grey, 0.8, 8, 0.35, "Individual models"),
                   (blue, 1, 10, 1, "Mean individual models ± SE"),
                   (red, 1, 10, 1, "five-CNN ensemble"))]
    ax.legend(handles=handles, frameon=True, facecolor="white", edgecolor="0.85",
              loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=17)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out)


def main():
    parser = argparse.ArgumentParser(description="Plot the lowest calibrated m42 ensemble RMSEs.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--plot_dir", default="Figures/Fig-S9")
    parser.add_argument("--results_dir", default="res/analysis/fig_s9")
    args = parser.parse_args()
    if args.topk < 1:
        parser.error("--topk must be positive")

    ranked, top = rank_results(scan_results(args.root, args.dataset), args.topk)
    plot_dir, results_dir = args.root / args.plot_dir, args.root / args.results_dir
    if plot_dir.resolve() == results_dir.resolve():
        raise ValueError("Figure and result directories must differ")
    ranking_csv = results_dir / f"all_m42_ranked_{args.dataset}.csv"
    top_csv = results_dir / f"top{args.topk}_m42_{args.dataset}.csv"
    prefix = f"top{args.topk}_m42_{args.dataset}_easi_rmse"
    figure_stems = [plot_dir / f"{prefix}_{mode}{suffix}"
                    for mode in ("simple", "detailed") for suffix in ("", "_autoscale")]
    require_new_outputs([ranking_csv, top_csv, *(
        stem.with_suffix(f".{ext}") for stem in figure_stems for ext in ("png", "svg"))])
    for path in (plot_dir, results_dir):
        path.mkdir(parents=True, exist_ok=True)

    ranked.to_csv(ranking_csv, index=False)
    details = top["experiment"].map(experiment_labels).apply(pd.Series)
    pd.concat([details, top.drop(columns="Input")], axis=1).to_csv(top_csv, index=False)
    print_ranking(top, len(ranked))

    for mode in ("simple", "detailed"):
        for suffix, limits in (("", FIXED_XLIM), ("_autoscale", None)):
            plot_topk(top, plot_dir / f"{prefix}_{mode}{suffix}.png", mode == "detailed", limits)

    print(f"\nSaved 8 figures (4 PNG, 4 SVG): {plot_dir}")
    print(f"Saved 2 ranking CSVs:             {results_dir}")


if __name__ == "__main__":
    main()
