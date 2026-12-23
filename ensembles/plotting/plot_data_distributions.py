#!/usr/bin/env python3
"""Figure S1: age, gender and ethnicity from dataset metadata."""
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ensembles.plotting.utils import (read_csv_checked, resolve_path as resolve,
                               save_figure, sha256_file)

DEFAULT_METADATA = Path("data/DATA1_DATA2_DATA3_20241110/metadata_inc_nnunet_with_DoB_gender.csv")
FIGURE_DIR = Path("Figures/Fig-S1")
RESULTS_DIR = Path("res/analysis/fig_s1")
STEM = "distribution_age_gender_ethnicity"
UNKNOWN_ETHNICITY = "Not Stated/Unknown/Other"

# Preserve the grouping used by the original distribution script.
ETHNICITY_GROUPS = {
    "White": ("White", "British", "Other_white"),
    "South Asian": ("Indian", "Indian/Sri Lankan", "Pakistani", "Bangladeshi", "Sri Lankan"),
    "Chinese": ("Chinese",),
    "African / Black": ("African", "Black-African", "Caribbean", "Black-Caribbean",
                        "Black-Other", "Other_Black"),
    "Mixed": ("Other_mixed", "mixed", "White_and_Black_Caribbean",
              "White/Black-Caribbean", "White_and_Black_African",
              "White/Black-African", "White_and_Asian", "White/Asian",
              "Asian/White", "British/Asian", "Asian-Caribean, Middle-Eastern"),
    "Arab": ("Arab",),
    UNKNOWN_ETHNICITY: ("Any_other_ethnic_group", "other", "Not Stated/Unknown",
                        "Other_Asian", "Asian", "Asian/Other/Mauritian", "Mauritian"),
}
ETHNICITY_MAP = {
    value.casefold(): group
    for group, values in ETHNICITY_GROUPS.items()
    for value in values
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root")
    parser.add_argument("--metadata_csv", type=Path, default=DEFAULT_METADATA,
                        help="Metadata with age, gender, ethnicity and EASI_truth")
    parser.add_argument("--output_dir", "--out_dir", type=Path, default=FIGURE_DIR,
                        help="Figure directory")
    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR,
                        help="CSV and manifest directory")
    return parser.parse_args()


def normalize_ethnicity(series: pd.Series) -> pd.Series:
    raw = series.astype("string").str.strip()
    keys = raw.str.casefold()
    mapped = keys.map(ETHNICITY_MAP)
    unknown = keys.notna() & keys.ne("") & mapped.isna()
    if unknown.any():
        values = sorted(raw[unknown].unique().tolist())
        raise ValueError(f"Unmapped ethnicity categories: {values}")
    return mapped.fillna(UNKNOWN_ETHNICITY)


def normalize_gender(series: pd.Series) -> pd.Series:
    keys = series.astype("string").str.strip().str.casefold()
    unknown = keys.notna() & keys.ne("") & ~keys.isin(("male", "female"))
    if unknown.any():
        raise ValueError(f"Unmapped gender categories: {sorted(keys[unknown].unique().tolist())}")
    return keys.map({"male": "Male", "female": "Female"}).fillna("Unknown")


def load_metadata(path: Path) -> pd.DataFrame:
    df = read_csv_checked(path, low_memory=False)
    required = {"age", "gender", "ethnicity", "EASI_truth"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path}: metadata is empty")
    for column in ("age", "EASI_truth"):
        numeric = pd.to_numeric(df[column], errors="coerce")
        if (df[column].notna() & numeric.isna()).any():
            raise ValueError(f"{path}: nonnumeric values in {column}")
        df[column] = numeric
    df["gender_group"] = normalize_gender(df["gender"])
    df["ethnicity_group"] = normalize_ethnicity(df["ethnicity"])
    return df


def counts_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sources = (
        ("age", df["age"]),
        ("gender", df["gender_group"]),
        ("ethnicity", df["ethnicity_group"]),
        ("EASI_truth", df["EASI_truth"]),
    )
    for variable, series in sources:
        counts = series.value_counts(dropna=False)
        if variable in ("age", "EASI_truth"):
            counts = counts.sort_index()
        for value, count in counts.items():
            if pd.isna(value):
                label = "Unknown"
            elif variable in ("age", "EASI_truth"):
                label = f"{value:g}"
            else:
                label = str(value)
            rows.append({"variable": variable, "category": label,
                         "n_images": int(count),
                         "percent_of_all_images": 100 * int(count) / len(df)})
    return pd.DataFrame(rows)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variable in ("age", "EASI_truth"):
        values = df[variable].dropna()
        rows.append({"variable": variable, "n_images": len(values),
                     "n_missing": int(df[variable].isna().sum()),
                     "mean": float(values.mean()) if len(values) else np.nan,
                     "median": float(values.median()) if len(values) else np.nan,
                     "min": float(values.min()) if len(values) else np.nan,
                     "max": float(values.max()) if len(values) else np.nan})
    return pd.DataFrame(rows)


def plot_distributions(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    fig = plt.figure(figsize=(13.6, 8.2), facecolor="white")
    top = fig.add_gridspec(1, 2, width_ratios=(1.3, 1), left=0.11, right=0.94,
                           bottom=0.58, top=0.94, wspace=0.27)
    age_ax = fig.add_subplot(top[0, 0])
    gender_ax = fig.add_subplot(top[0, 1])
    ethnicity_ax = fig.add_axes((0.17, 0.09, 0.68, 0.36))
    blue, orange = "#4C72B0", "#CB8056"

    def style(ax: plt.Axes, grid_axis: str) -> None:
        ax.set_axisbelow(True)
        ax.grid(axis=grid_axis, color="0.88", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=12, length=0, pad=7)

    ages = df["age"].dropna()
    if len(ages):
        age_counts = ages.value_counts().sort_index()
        age_ax.bar(age_counts.index, age_counts.to_numpy(), width=0.86,
                   color=blue, edgecolor="white", linewidth=0.6)
        step = 2 if ages.max() - ages.min() > 14 else 1
        age_ax.set_xticks(np.arange(np.ceil(ages.min()), np.floor(ages.max()) + 1, step))
        age_ax.set_ylim(0, age_counts.max() * 1.17)
    else:
        age_ax.text(0.5, 0.5, "No age values", ha="center", va="center",
                    transform=age_ax.transAxes, fontsize=14)
    age_ax.set_title("Age", loc="left", fontsize=18, fontweight="bold", pad=13)
    age_ax.set_xlabel("Age (years)", fontsize=15, labelpad=9)
    age_ax.set_ylabel("Images", fontsize=15, labelpad=9)
    style(age_ax, "y")

    genders = df["gender_group"].value_counts().reindex(
        ("Male", "Female", "Unknown"), fill_value=0)
    genders = genders[genders.gt(0)]
    _, _, percentages = gender_ax.pie(
        genders.to_numpy(), labels=genders.index,
        colors=[{"Male": blue, "Female": orange,
                 "Unknown": "0.65"}[label] for label in genders.index],
        autopct=lambda pct: f"{round(pct * genders.sum() / 100):,}\n({pct:.1f}%)",
        startangle=90, counterclock=False, pctdistance=0.62,
        labeldistance=1.08, wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 13})
    for label in percentages:
        label.set_color("white")
        label.set_fontweight("bold")
        label.set_fontsize(12)
    gender_ax.set_title("Gender", loc="left", fontsize=18, fontweight="bold", pad=13)

    ethnicities = df["ethnicity_group"].value_counts().sort_values()
    display_labels = ethnicities.index.astype(str).str.replace(
        "Not Stated/Unknown/Other", "Unknown / Other", regex=False)
    bars = ethnicity_ax.barh(display_labels, ethnicities.to_numpy(),
                              color=blue, edgecolor="white", height=0.7)
    ethnicity_ax.set_xlim(0, max(ethnicities) * 1.25)
    ethnicity_ax.set_xlabel("Images", fontsize=15, labelpad=9)
    ethnicity_ax.set_title("Ethnicity", loc="left", fontsize=18,
                           fontweight="bold", pad=13)
    style(ethnicity_ax, "x")
    ethnicity_ax.tick_params(axis="y", labelsize=13)
    for bar, count in zip(bars, ethnicities):
        ethnicity_ax.text(bar.get_width() + max(ethnicities) * 0.01,
                          bar.get_y() + bar.get_height() / 2,
                          f"{count:,} ({count / len(df):.1%})",
                          va="center", fontsize=12)

    paths = save_figure(fig, output_dir / STEM, formats=("png", "svg", "pdf"),
                        facecolor="white")
    for path in paths:
        print(f"Saved: {path}")
    return paths


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    metadata_path = resolve(root, args.metadata_csv)
    figure_dir = resolve(root, args.output_dir)
    results_dir = resolve(root, args.results_dir)
    if figure_dir == results_dir:
        raise ValueError("Figure and result directories must differ")

    figures = [figure_dir / f"{STEM}.{ext}" for ext in ("png", "svg", "pdf")]
    counts_path = results_dir / f"{STEM}_counts.csv"
    summary_path = results_dir / f"{STEM}_numeric_summary.csv"
    manifest_path = results_dir / f"{STEM}_manifest.json"
    conflicts = [path for path in (*figures, counts_path, summary_path, manifest_path)
                 if path.exists()]
    if conflicts:
        raise FileExistsError(f"Output already exists: {conflicts[0]}; choose fresh output directories")

    df = load_metadata(metadata_path)
    counts = counts_table(df)
    summary = numeric_summary(df)
    figure_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_distributions(df, figure_dir)
    counts.to_csv(counts_path, index=False)
    summary.to_csv(summary_path, index=False)
    manifest_path.write_text(json.dumps({
        "source_metadata": str(metadata_path),
        "source_sha256": sha256_file(metadata_path),
        "n_images": len(df),
        "figure_files": [str(path) for path in figures],
        "counts_csv": str(counts_path),
        "numeric_summary_csv": str(summary_path),
        "ethnicity_grouping": ETHNICITY_GROUPS,
        "note": "Counts are image-level; EASI_truth is tabulated but not plotted.",
    }, indent=2) + "\n")
    print(f"Input: {metadata_path} ({len(df)} images)")
    print(f"Aggregate counts: {counts_path}")
    print(f"Age and EASI summary: {summary_path}")


if __name__ == "__main__":
    main()
