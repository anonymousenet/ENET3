#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (DARK_SKIN_COLOR, LIGHT_SKIN_COLOR,
                               read_csv_checked as safe_read_csv)


def map_fitzpatrick_group(x) -> str:
    """Map Fitzpatrick skin type to the two analysis groups used in the figure."""
    if pd.isna(x):
        return "Unknown"

    value = str(x).strip().upper()
    value = value.replace("FITZPATRICK", "").replace("TYPE", "").strip()

    if value in {"I", "II", "III", "1", "2", "3", "1.0", "2.0", "3.0"}:
        return "I-III"
    if value in {"IV", "V", "VI", "4", "5", "6", "4.0", "5.0", "6.0"}:
        return "IV-VI"
    return "Unknown"


def add_fitzpatrick_group(pred_df: pd.DataFrame, metadata_df: pd.DataFrame) -> pd.DataFrame:
    if "filename" not in pred_df.columns:
        raise ValueError("Predictions CSV must contain a 'filename' column.")

    if "filename" not in metadata_df.columns or "Fitzpatrick" not in metadata_df.columns:
        raise ValueError(
            "Metadata CSV must contain 'filename' and 'Fitzpatrick' columns."
        )

    # Use the plotting metadata as the canonical Fitzpatrick source.
    # The mega-ensemble prediction CSV may already contain a Fitzpatrick
    # column, so remove it first to avoid Fitzpatrick_x/Fitzpatrick_y
    # after the merge.
    out = pred_df.drop(
        columns=["Fitzpatrick", "Fitzpatrick_group"],
        errors="ignore",
    ).copy()

    meta = metadata_df[["filename", "Fitzpatrick"]].copy()
    meta["filename"] = meta["filename"].astype(str)
    meta["Fitzpatrick"] = meta["Fitzpatrick"].astype(str).str.strip()

    if meta["filename"].duplicated().any():
        raise ValueError(
            "Metadata contains duplicate filenames; cannot safely attach Fitzpatrick."
        )

    out["filename"] = out["filename"].astype(str)

    out = out.merge(
        meta,
        on="filename",
        how="left",
        validate="many_to_one",
    )

    if out["Fitzpatrick"].isna().any():
        missing = out.loc[
            out["Fitzpatrick"].isna(),
            "filename",
        ].head(10).tolist()

        raise ValueError(
            "Some prediction filenames have no Fitzpatrick metadata. "
            f"Examples: {missing}"
        )

    out["Fitzpatrick_group"] = out["Fitzpatrick"].apply(
        map_fitzpatrick_group
    )

    return out

def get_train_test_counts_from_metadata(
    metadata_df: pd.DataFrame,
    score_col: str = "EASI_truth",
    split_col: str = "split",
    score_range=range(13),
):
    """Count images by CSS, train/test split, and skin-tone group."""
    required_cols = {score_col, split_col, "Fitzpatrick"}
    missing_cols = required_cols - set(metadata_df.columns)
    if missing_cols:
        raise ValueError(
            f"Metadata CSV must contain columns {sorted(required_cols)}. "
            f"Missing: {sorted(missing_cols)}. "
            f"Found: {list(metadata_df.columns)}"
        )

    df = metadata_df.copy()
    df["_score"] = pd.to_numeric(df[score_col], errors="coerce")
    df = df[np.isfinite(df["_score"])].copy()
    df["_score"] = df["_score"].astype(int)
    df["_split"] = df[split_col].astype(str).str.strip().str.lower()
    df["_fitz_group"] = df["Fitzpatrick"].apply(map_fitzpatrick_group)

    groups = ["I-III", "IV-VI", "Unknown"]
    splits = ["train", "test"]

    stacked_counts = {
        split: {group: np.zeros(len(score_range), dtype=int) for group in groups}
        for split in splits
    }

    for split in splits:
        for group in groups:
            vals = df.loc[
                (df["_split"] == split) & (df["_fitz_group"] == group),
                "_score",
            ]
            stacked_counts[split][group] = (
                vals.value_counts()
                .sort_index()
                .reindex(score_range, fill_value=0)
                .to_numpy(dtype=int)
            )

    return stacked_counts


def plot_easi_scatter_with_bars(
    predictions_csv: str,
    model_name: str,
    out_root: str = "plots",
    metadata_csv: str | None = None,
    target_col: str = "easi_target",
    pred_col: str = "easi_pred",
    metadata_score_col: str = "EASI_truth",
    metadata_split_col: str = "split",
    add_horizontal_jitter: bool = True,
    jitter_scale: float = 0.05,
):
    pred_df = safe_read_csv(predictions_csv)

    if target_col not in pred_df.columns or pred_col not in pred_df.columns:
        raise ValueError(
            f"Predictions CSV must contain '{target_col}' and '{pred_col}'. "
            f"Found: {list(pred_df.columns)}"
        )

    out_dir = Path(out_root) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_easi_scatter_with_bars"
    out_png, out_svg = out_dir / f"{stem}.png", out_dir / f"{stem}.svg"
    out_png_fitz = out_dir / f"{stem}_fitzpatrick.png"
    out_svg_fitz = out_dir / f"{stem}_fitzpatrick.svg"

    x_categories = np.arange(13)

    metadata_df = None
    empty_counts = np.zeros(13, dtype=int)
    stacked_counts = {
        "train": {"I-III": empty_counts.copy(), "IV-VI": empty_counts.copy(), "Unknown": empty_counts.copy()},
        "test": {"I-III": empty_counts.copy(), "IV-VI": empty_counts.copy(), "Unknown": empty_counts.copy()},
    }

    if metadata_csv is not None:
        metadata_df = safe_read_csv(metadata_csv)
        stacked_counts = get_train_test_counts_from_metadata(
            metadata_df,
            score_col=metadata_score_col,
            split_col=metadata_split_col,
            score_range=range(13),
        )
    else:
        pred_counts = (
            pd.to_numeric(pred_df[target_col], errors="coerce")
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
            .reindex(range(13), fill_value=0)
            .values
        )
        stacked_counts["test"]["Unknown"] = pred_counts

    scatter_color = "#2B6EA6"
    perfect_color = "#C44E52"
    fitz_light_color = LIGHT_SKIN_COLOR
    fitz_dark_color = DARK_SKIN_COLOR
    fitz_unknown_color = "#bdbdbd"

    plt.rcParams.update({
        "font.size": 15,
        "axes.labelsize": 17,
        "axes.titlesize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    def _draw_plot(color_by_fitzpatrick: bool, save_png: str, save_svg: str):
        df_plot = pred_df.copy()

        if color_by_fitzpatrick and metadata_df is not None:
            df_plot = add_fitzpatrick_group(df_plot, metadata_df)
        else:
            df_plot["Fitzpatrick_group"] = "All"

        x = pd.to_numeric(df_plot[target_col], errors="coerce").to_numpy()
        y = pd.to_numeric(df_plot[pred_col], errors="coerce").to_numpy()
        groups = df_plot["Fitzpatrick_group"].astype(str).to_numpy()

        ok = np.isfinite(x) & np.isfinite(y)
        x = x[ok]
        y = y[ok]
        groups = groups[ok]

        fig, ax1 = plt.subplots(figsize=(11.5, 7.5))
        ax2 = ax1.twinx()

        width = 0.65

        total_light = (
            stacked_counts["train"]["I-III"]
            + stacked_counts["test"]["I-III"]
        )
        total_dark = (
            stacked_counts["train"]["IV-VI"]
            + stacked_counts["test"]["IV-VI"]
        )
        total_unknown = (
            stacked_counts["train"]["Unknown"]
            + stacked_counts["test"]["Unknown"]
        )

        bar_alpha = 0.50
        bar_edge = "0.55"
        bar_lw = 0.25

        bottom = np.zeros_like(total_light)
        for group, counts, color in (("I-III", total_light, fitz_light_color),
                                     ("IV-VI", total_dark, fitz_dark_color),
                                     ("Unknown", total_unknown, fitz_unknown_color)):
            if group == "Unknown" and not np.any(counts):
                continue
            ax1.bar(
                x_categories, counts, bottom=bottom,
                width=width, color=color,
                alpha=bar_alpha, edgecolor=bar_edge,
                linewidth=bar_lw, zorder=1,
            )
            bottom = bottom + counts

        x_plot = x.copy()
        if add_horizontal_jitter:
            rng = np.random.default_rng(42)
            x_plot = x_plot + rng.normal(0.0, jitter_scale, size=len(x_plot))

        if color_by_fitzpatrick and metadata_df is not None:
            mask_light = groups == "I-III"
            mask_dark = groups == "IV-VI"
            mask_unknown = ~(mask_light | mask_dark)

            if mask_light.any():
                ax2.scatter(
                    x_plot[mask_light], y[mask_light],
                    color=fitz_light_color,
                    s=26, alpha=0.82, edgecolors="none",
                    label="Lighter skin", zorder=4
                )
            if mask_dark.any():
                ax2.scatter(
                    x_plot[mask_dark], y[mask_dark],
                    color=fitz_dark_color,
                    s=26, alpha=0.82, edgecolors="none",
                    label="Darker skin", zorder=4
                )
            if mask_unknown.any():
                ax2.scatter(
                    x_plot[mask_unknown], y[mask_unknown],
                    color=fitz_unknown_color,
                    s=24, alpha=0.60, edgecolors="none",
                    label="_nolegend_", zorder=4
                )
        else:
            ax2.scatter(
                x_plot, y,
                color=scatter_color,
                s=26, alpha=0.78, edgecolors="none",
                label="Predictions", zorder=4
            )

        line_x = np.linspace(0, 12, 300)
        ax2.plot(
            line_x, line_x,
            color=perfect_color,
            linewidth=2.0,
            alpha=0.85,
            label="Prediction = Actual",
            zorder=5,
        )

        ax1.set_xlabel("HCP-assigned CSS", fontweight="bold")
        ax2.set_ylabel("Predicted CSS", color="black", fontweight="bold")
        ax1.set_ylabel("Number of images", color="black", fontweight="bold")

        ax1.tick_params(axis="y", labelcolor="black")
        ax2.tick_params(axis="y", labelcolor="black")

        ax1.set_xlim(-0.9, 12.9)
        ax2.set_xlim(-0.9, 12.9)
        ax1.set_xticks(x_categories)

        ax2.set_ylim(0, 13)
        ax2.set_yticks(np.arange(0, 13, 1))

        ax1.grid(False)
        ax2.grid(False)

        ax1.spines["top"].set_visible(True)
        ax1.spines["right"].set_visible(False)
        ax2.spines["top"].set_visible(True)

        for spine in ["left", "bottom", "top"]:
            ax1.spines[spine].set_alpha(0.4)
            ax1.spines[spine].set_linewidth(0.6)

        for spine in ["left", "bottom", "top", "right"]:
            ax2.spines[spine].set_alpha(0.4)
            ax2.spines[spine].set_linewidth(0.6)

        bar_handles = [
            Patch(
                facecolor=fitz_light_color,
                edgecolor="0.55",
                alpha=bar_alpha,
                label="Images: Lighter skin",
            ),
            Patch(
                facecolor=fitz_dark_color,
                edgecolor="0.55",
                alpha=bar_alpha,
                label="Images: Darker skin",
            ),
        ]

        ax1.legend(
            handles=bar_handles,
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor="0.85",
            fontsize=14,
        )

        point_handles = []

        if color_by_fitzpatrick and metadata_df is not None:
            point_handles.extend([
                Line2D(
                    [0], [0], marker="o", linestyle="None",
                    color=fitz_light_color, markersize=8,
                    label="Lighter skin",
                ),
                Line2D(
                    [0], [0], marker="o", linestyle="None",
                    color=fitz_dark_color, markersize=8,
                    label="Darker skin",
                ),
            ])
        else:
            point_handles.append(
                Line2D(
                    [0], [0], marker="o", linestyle="None",
                    color=scatter_color, markersize=8,
                    label="Predictions",
                )
            )

        point_handles.append(
            Line2D(
                [0], [0],
                color=perfect_color,
                linewidth=2,
                label="Prediction = Actual",
            )
        )

        ax2.legend(
            handles=point_handles,
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="0.85",
            fontsize=14,
        )

        fig.tight_layout()
        fig.savefig(save_png, dpi=400, bbox_inches="tight")
        fig.savefig(save_svg, bbox_inches="tight")
        plt.close(fig)

    _draw_plot(
        color_by_fitzpatrick=False,
        save_png=out_png,
        save_svg=out_svg,
    )

    if metadata_df is not None:
        _draw_plot(
            color_by_fitzpatrick=True,
            save_png=out_png_fitz,
            save_svg=out_svg_fitz,
        )
    print(f"Scatter plots: {out_dir} (PNG and SVG)")
    return pred_df


def main():
    parser = argparse.ArgumentParser(description="Plot CSS predictions and image counts.")
    parser.add_argument("--predictions_csv", required=True, help="Predictions CSV")
    parser.add_argument("--model_name", required=True, help="Output folder and filename prefix")
    parser.add_argument("--metadata_csv", help="Metadata CSV with split, EASI_truth and Fitzpatrick")
    parser.add_argument("--out_root", default="Figures/Fig-6", help="Figure output directory")
    parser.add_argument("--spearman-only", action="store_true",
                        help="Report Spearman correlation without making figures")
    args = parser.parse_args()

    if args.spearman_only:
        df = safe_read_csv(args.predictions_csv)
    else:
        df = plot_easi_scatter_with_bars(
            predictions_csv=args.predictions_csv,
            model_name=args.model_name,
            metadata_csv=args.metadata_csv,
            out_root=args.out_root,
        )

    y_true = pd.to_numeric(df["easi_target"], errors="coerce")
    y_pred = pd.to_numeric(df["easi_pred"], errors="coerce")

    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    if valid.sum() < 2 or y_true[valid].nunique() < 2 or y_pred[valid].nunique() < 2:
        raise ValueError("Insufficient variation to compute Spearman correlation")

    rho, p_value = spearmanr(y_true[valid], y_pred[valid])

    print(f"CSS Spearman ρ={rho:.4f} (n={valid.sum()}, p={p_value:.3e})")


if __name__ == "__main__":
    main()
