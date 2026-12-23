#!/usr/bin/env python3
"""Screen calibrated ensembles by m42 RMSE; plot five-seed mean and SE."""

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (DEFAULT_DATASET, FIXED_XLIM,
                                         compact_labels, experiment_labels, finish_rmse_axis,
                                         format_mean_se, MANIFEST, METRIC, SEEDS,
                                         require_new_outputs, run_name, save_figure,
                                         setup_rmse_axis, verify_run)

METRIC_SE = "ensemble_easi_rmse_se"
BLUE = "#8ecae6"
TOP_K = 5


def scan_runs(root, dataset):
    pred_root = os.path.join(root, "res/train/pred")
    rows = []
    for exp in sorted(Path(pred_root).iterdir()):
        if not exp.is_dir():
            continue
        tokens = exp.name.lower().split("_")
        modality = next((m for m in ("raw", "nnseg") if m in tokens), None)
        exp_dir = os.path.join(pred_root, exp.name, dataset)
        # Exclude m42-only configurations before screening.
        if modality is None or not all((Path(exp_dir) / run_name(s) / MANIFEST).is_file() for s in SEEDS):
            continue
        ref = verify_run(exp_dir, exp.name, dataset, 42)
        rows.append({"dataset": dataset, "experiment": exp.name, "img_type": modality,
                     "reference_m42_ensemble_easi_rmse": ref[METRIC], "reference_seed": 42,
                     "metrics_csv": ref["metrics_csv"], "dir": ref["run_dir"]})
    if len(rows) < TOP_K:
        raise RuntimeError(f"Need {TOP_K} calibrated m42 configurations, found {len(rows)}")
    df = pd.DataFrame(rows).sort_values(["reference_m42_ensemble_easi_rmse", "experiment"],
                                       kind="mergesort").reset_index(drop=True)
    df["m42_global_rank"] = np.arange(1, len(df) + 1)
    print(f"Configurations with five seed manifests: {len(df)}")
    return df


def summarise_seeds(df, root, dataset):
    rows, details, incomplete = [], {}, []
    for row in df.head(TOP_K).to_dict("records"):
        exp = row["experiment"]
        exp_dir = os.path.join(root, "res/train/pred", exp, dataset)
        runs = []
        for seed in SEEDS:
            try:
                runs.append(verify_run(exp_dir, exp, dataset, seed))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                incomplete.append(f"{exp} m{seed}: {exc}")
        if len(runs) != len(SEEDS):
            continue
        seeds = pd.DataFrame(runs)
        vals = seeds[METRIC].to_numpy()
        rows.append({**{k: row[k] for k in ("dataset", "experiment", "img_type", "m42_global_rank",
                                          "reference_m42_ensemble_easi_rmse")},
                     "source": "calibrated_canonical_pred_m42_m46", "n_seed_runs": len(vals),
                     METRIC: vals.mean(), METRIC_SE: vals.std(ddof=1) / np.sqrt(len(vals)),
                     "dir": exp_dir})
        details[exp] = seeds
    if incomplete:
        raise RuntimeError("Incomplete calibrated seed sets; no outputs generated:\n" + "\n".join(incomplete))

    # m42 screens the candidates; the five-seed mean determines final labels and order.
    final = pd.DataFrame(rows)
    final["modality_rank"] = final.groupby("img_type")[METRIC].rank(method="first").astype(int)
    final["label"] = final["img_type"].map({"raw": "Raw", "nnseg": "Segmented"}) + final["modality_rank"].astype(str)
    final = final.sort_values([METRIC, "experiment"], kind="mergesort").reset_index(drop=True)
    final["final_overall_rank"] = np.arange(1, len(final) + 1)
    return final, details


def shorten_experiment_name(exp: str) -> str:
    for tok in (
        "_standardaug", "_reducedaug", "_lr1em4", "_noschedule",
        "_wd1em4", "_bs32", "_CE", "_ensemble",
    ):
        exp = exp.replace(tok, "")
    return exp


def split_experiment_columns(exp: str) -> dict:
    return experiment_labels(shorten_experiment_name(exp))


def build_row_label(row: pd.Series) -> str:
    details = split_experiment_columns(row["experiment"])
    return " | ".join([
        row["label"], details["Backbone"], details["Head"],
        details["Dropout"], details["Optim"],
    ])


def plot_final_figure(df_plot, seed_details, out_png, label_mode="simple", xlim=FIXED_XLIM):
    if df_plot.empty:
        raise RuntimeError("No configurations to plot")
    n = len(df_plot)
    fig, ax = plt.subplots(figsize=(15, max(4.2, 0.95 * n + 1.5)))
    all_x = []
    setup_rmse_axis(ax, n)
    for y, (_, row) in enumerate(df_plot.iterrows()):
        seed_df = seed_details[row["experiment"]].sort_values("model_seed")
        vals = seed_df[METRIC].to_numpy(dtype=float)
        jitter = np.linspace(-0.03, 0.03, len(vals))
        ax.scatter(
            vals, np.full(len(vals), y) + jitter,
            s=45, marker="o", color=BLUE, alpha=0.30,
            edgecolors="black", linewidths=0.7, zorder=2,
        )
        mean, se = float(row[METRIC]), float(row[METRIC_SE])
        ax.errorbar(
            mean, y, xerr=se if np.isfinite(se) else None,
            fmt="o", ms=11, capsize=5, elinewidth=1.8,
            color=BLUE, markerfacecolor=BLUE, markeredgecolor="black",
            markeredgewidth=1.0, zorder=4,
        )
        # Include error-bar endpoints so autoscaling never clips mean +/- SE.
        all_x.extend(vals.tolist() + [mean])
        if np.isfinite(se):
            all_x.extend([mean - se, mean + se])
    if label_mode == "simple":
        labels = df_plot["label"].tolist()
    elif label_mode == "detailed":
        labels = [build_row_label(row) for _, row in df_plot.iterrows()]
    else:
        raise ValueError(f"Unexpected label_mode {label_mode!r}")
    finish_rmse_axis(ax, labels, all_x, xlim, bold_labels=label_mode == "detailed")
    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=BLUE,
               markeredgecolor="black", markeredgewidth=1.0, markersize=9,
               label="Mean ensemble RMSE ± SE (5 seeds)"),
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=BLUE,
               markeredgecolor="black", markeredgewidth=0.8, markersize=6,
               alpha=0.30, label="Individual seed runs"),
    ]
    ax.legend(
        handles=handles, frameon=True, facecolor="white", edgecolor="0.85",
        loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=15,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, Path(out_png))


def print_ranking(final, n_candidates):
    table = final[["final_overall_rank", "label"]].rename(columns={"final_overall_rank": "Rank", "label": "Model"})
    table = table.join(compact_labels(final["experiment"], split_experiment_columns))
    table["m42 RMSE"] = final["reference_m42_ensemble_easi_rmse"]
    table["Mean ± SE"] = [format_mean_se(m, s) for m, s in zip(final[METRIC], final[METRIC_SE])]
    print(f"\nTop {len(final)} of {n_candidates} configurations | Five-seed test EASI RMSE")
    print(table.to_string(index=False, float_format="{:.4f}".format))
    print("\nm42 screens candidates; five-seed mean determines final rank (lower is better).")


def main():
    ap = argparse.ArgumentParser(description="Calibrated five-seed RMSE from canonical CSVs")
    ap.add_argument("--root", default=".", help="Project root containing res/")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--topk", type=int, default=TOP_K)
    ap.add_argument("--plot_dir", default="Figures/Fig-4")
    ap.add_argument("--results_dir", default="res/analysis/fig_4")
    args = ap.parse_args()
    if args.topk != TOP_K:
        ap.error("--topk must be 5")

    screened = scan_runs(args.root, args.dataset)
    final, details = summarise_seeds(screened, args.root, args.dataset)
    plot_dir = Path(args.root) / args.plot_dir
    results_dir = Path(args.root) / args.results_dir
    if os.path.abspath(plot_dir) == os.path.abspath(results_dir):
        raise ValueError("Figure and result directories must differ")
    # Keep the historical filename despite the current global (no-quota) screening.
    prefix = f"figure5_raw3_segmented2_m42_m46_{args.dataset}"
    summary_csv = results_dir / f"{prefix}_summary.csv"
    all_csv = results_dir / f"all_screened_m42_{args.dataset}.csv"
    seed_csvs = [results_dir / f"seed_details_{re.sub(r'[^A-Za-z0-9._-]+', '_', exp)}_{args.dataset}.csv"
                 for exp in final["experiment"]]
    figure_stems = [plot_dir / f"{prefix}_{mode}{suffix}"
                    for mode in ("simple", "detailed") for suffix in ("", "_autoscale")]
    require_new_outputs([summary_csv, all_csv, *seed_csvs, *(
        stem.with_suffix(f".{ext}") for stem in figure_stems for ext in ("png", "svg"))])
    plot_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    final.to_csv(summary_csv, index=False)
    screened.to_csv(all_csv, index=False)
    for exp, path in zip(final["experiment"], seed_csvs):
        details[exp].to_csv(path, index=False)

    for mode in ("simple", "detailed"):
        for suffix, limits in (("", FIXED_XLIM), ("_autoscale", None)):
            out = plot_dir / f"{prefix}_{mode}{suffix}.png"
            plot_final_figure(final, details, str(out), label_mode=mode, xlim=limits)
    print_ranking(final, len(screened))
    print(f"\nSaved 8 figures (4 PNG, 4 SVG): {plot_dir}")
    print(f"Saved {2 + len(final)} CSVs (2 summaries, {len(final)} seed tables): {results_dir}")


if __name__ == "__main__":
    main()
