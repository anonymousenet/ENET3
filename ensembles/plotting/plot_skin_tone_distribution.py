#!/usr/bin/env python3
"""
Create the full-dataset Fitzpatrick distribution and audit the image partitioning
between nnU-Net segmentation training and ENET severity prediction.

The script uses:

1. metadata_all.csv
   Complete source image pool. The Fitzpatrick pie chart is generated from THIS
   file, so every source image is represented. By default, the script requires
   exactly 6,113 images.

2. metadata_exc_nnunet.csv
   Images remaining after the nnU-Net segmentation-training images were removed.
   These are the images available to ENET.

Dataset identities
------------------
Segmentation-training images
    = metadata_all.csv - metadata_exc_nnunet.csv

ENET-available images
    = metadata_exc_nnunet.csv

Within the ENET pool:
    ENET train
        = split == "train"

    ENET held-out source
        = split != "train"

    Held-out eligible for calibration/test
        = split != "train" AND Fitzpatrick label available

Important
---------
The Fitzpatrick pie chart uses ALL rows in metadata_all.csv. Missing Fitzpatrick
labels are retained as an "Unknown" slice, so the pie-chart denominator remains
the complete source image count (6,113 by default).

Default output directory
------------------------
Figures/Fig-1/

Main outputs
------------
fitzpatrick_distribution.png
fitzpatrick_distribution.svg
fitzpatrick_distribution_counts.csv
fitzpatrick_distribution_full_metadata.csv

dataset_partition_summary.csv
dataset_partition_split_counts.csv
dataset_partition_membership.csv
segmentation_training_images.csv
ENET_heldout_missing_fitzpatrick.csv

full_dataset_fitzpatrick_unlabelled_images.csv
ENET_fitzpatrick_unlabelled_images.csv

Example
-------
python ensembles/plotting/plot_skin_tone_distribution.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (normalize_fitzpatrick_type, read_csv_checked,
                               save_figure)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_METADATA_ALL = "data/DATA1_DATAA_DATAB_20241110/metadata_all.csv"
DEFAULT_METADATA_EXC_NNUNET = (
    "data/DATA1_DATAA_DATAB_20241110/metadata_exc_nnunet.csv"
)
DEFAULT_OUT_DIR = "Figures/Fig-1"

DEFAULT_EXPECTED_TOTAL_IMAGES = 6113

FITZ_ORDER = ["I", "II", "III", "IV", "V", "VI", "Unknown"]


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def normalize_string_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def find_fitzpatrick_column(
    df: pd.DataFrame,
    requested_col: str | None = None,
) -> str:
    if requested_col is not None:
        if requested_col not in df.columns:
            raise ValueError(
                f"Requested Fitzpatrick column '{requested_col}' was not found.\n"
                f"Available columns: {list(df.columns)}"
            )
        return requested_col

    candidates = [
        "Fitzpatrick",
        "fitzpatrick",
        "fitzpatrick_scale",
        "Fitzpatrick_scale",
    ]

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    possible = [c for c in df.columns if "fitz" in c.lower()]

    if len(possible) == 1:
        return possible[0]

    if len(possible) > 1:
        raise ValueError(
            "Multiple possible Fitzpatrick columns found. "
            f"Specify one with --fitz_col. Candidates: {possible}"
        )

    raise ValueError(
        "No Fitzpatrick column found. "
        f"Available columns: {list(df.columns)}"
    )


def find_first_existing_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


# ---------------------------------------------------------------------------
# Image / patient identity
# ---------------------------------------------------------------------------

def choose_image_identity_columns(
    metadata_all: pd.DataFrame,
    metadata_exc: pd.DataFrame,
) -> list[str]:
    """
    Choose a safe image identity shared by both metadata files.

    Prefer folder + filename for the merged DATA1/DATAB dataset.
    """
    if all(
        col in metadata_all.columns and col in metadata_exc.columns
        for col in ["folder", "filename"]
    ):
        return ["folder", "filename"]

    if (
        "filename" in metadata_all.columns
        and "filename" in metadata_exc.columns
    ):
        print(
            "WARNING: 'folder' is not available in both metadata files; "
            "matching images using filename only."
        )
        return ["filename"]

    for candidate in ["filepath", "path", "image_path"]:
        if (
            candidate in metadata_all.columns
            and candidate in metadata_exc.columns
        ):
            print(f"Matching images using '{candidate}'.")
            return [candidate]

    raise ValueError(
        "Could not find a common image identity. Expected either "
        "['folder', 'filename'], 'filename', or a common filepath column."
    )


def add_image_key(
    df: pd.DataFrame,
    identity_cols: list[str],
) -> pd.DataFrame:
    out = df.copy()

    pieces = []
    for col in identity_cols:
        values = normalize_string_series(out[col])

        if col.lower() == "folder":
            values = values.str.lower()

        pieces.append(values)

    key = pieces[0]
    for values in pieces[1:]:
        key = key + "||" + values

    out["_image_key"] = key
    return out


def validate_unique_image_keys(
    df: pd.DataFrame,
    label: str,
    identity_cols: list[str],
) -> None:
    duplicated_mask = df["_image_key"].duplicated(keep=False)

    if not duplicated_mask.any():
        return

    duplicated = df.loc[
        duplicated_mask,
        identity_cols + ["_image_key"],
    ].copy()

    raise ValueError(
        f"{label} contains duplicated image identities. "
        f"Matching by {identity_cols} is ambiguous.\n"
        f"First duplicated rows:\n"
        f"{duplicated.head(20).to_string(index=False)}"
    )


def add_patient_key_if_possible(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, str | None]:
    out = df.copy()

    if "patient_key" in out.columns:
        out["_patient_key_audit"] = normalize_string_series(
            out["patient_key"]
        )
        return out, "_patient_key_audit"

    if "folder" in out.columns and "refno" in out.columns:
        folder = normalize_string_series(out["folder"]).str.lower()
        refno = normalize_string_series(out["refno"])
        out["_patient_key_audit"] = folder + "||" + refno
        return out, "_patient_key_audit"

    if "refno" in out.columns:
        out["_patient_key_audit"] = normalize_string_series(out["refno"])
        return out, "_patient_key_audit"

    return out, None


def count_patients(
    df: pd.DataFrame,
    patient_col: str | None,
) -> int | float:
    if patient_col is None or patient_col not in df.columns:
        return np.nan

    return int(df[patient_col].nunique(dropna=True))


# ---------------------------------------------------------------------------
# Dataset partition audit
# ---------------------------------------------------------------------------

def audit_dataset_partition(
    metadata_all_path: str | Path,
    metadata_exc_path: str | Path,
    out_dir: str | Path,
    split_col: str = "split",
    fitz_col: str | None = None,
    expected_total_images: int | None = DEFAULT_EXPECTED_TOTAL_IMAGES,
    expected_segmentation_images: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Compare metadata_all.csv with metadata_exc_nnunet.csv.

    Returns
    -------
    metadata_all_augmented
    metadata_exc_augmented
    segmentation_training_df
    audit_info
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_all = read_csv_checked(metadata_all_path)
    metadata_exc = read_csv_checked(metadata_exc_path)

    # Strict full-dataset denominator check.
    n_total = len(metadata_all)

    if (
        expected_total_images is not None
        and n_total != expected_total_images
    ):
        raise AssertionError(
            "Unexpected number of total source images: "
            f"metadata_all contains {n_total}, "
            f"expected {expected_total_images}."
        )

    identity_cols = choose_image_identity_columns(
        metadata_all,
        metadata_exc,
    )

    metadata_all = add_image_key(metadata_all, identity_cols)
    metadata_exc = add_image_key(metadata_exc, identity_cols)

    validate_unique_image_keys(
        metadata_all,
        "metadata_all.csv",
        identity_cols,
    )
    validate_unique_image_keys(
        metadata_exc,
        "metadata_exc_nnunet.csv",
        identity_cols,
    )

    metadata_all, all_patient_col = add_patient_key_if_possible(
        metadata_all
    )
    metadata_exc, exc_patient_col = add_patient_key_if_possible(
        metadata_exc
    )

    all_keys = set(metadata_all["_image_key"])
    exc_keys = set(metadata_exc["_image_key"])

    # metadata_exc_nnunet must be a true subset of metadata_all.
    exc_not_in_all = exc_keys - all_keys

    if exc_not_in_all:
        unexpected = metadata_exc.loc[
            metadata_exc["_image_key"].isin(exc_not_in_all)
        ].copy()

        unexpected_path = (
            out_dir
            / "images_in_exc_nnunet_but_not_metadata_all.csv"
        )
        unexpected.to_csv(unexpected_path, index=False)

        raise ValueError(
            "metadata_exc_nnunet.csv is not a subset of metadata_all.csv. "
            f"Found {len(exc_not_in_all)} unexpected images.\n"
            f"Saved them to: {unexpected_path}"
        )

    # The complement is interpreted as nnU-Net segmentation training.
    segmentation_keys = all_keys - exc_keys
    segmentation_training = metadata_all.loc[
        metadata_all["_image_key"].isin(segmentation_keys)
    ].copy()

    n_ENET_available = len(metadata_exc)
    n_segmentation = len(segmentation_training)

    # Strict partition identity.
    if n_total != n_segmentation + n_ENET_available:
        raise AssertionError(
            "Dataset partition count failed: "
            f"{n_total} != {n_segmentation} + "
            f"{n_ENET_available}"
        )

    if (
        expected_segmentation_images is not None
        and n_segmentation != expected_segmentation_images
    ):
        raise AssertionError(
            "Unexpected number of segmentation-training images: "
            f"found {n_segmentation}, "
            f"expected {expected_segmentation_images}."
        )

    if split_col not in metadata_exc.columns:
        raise ValueError(
            f"Split column '{split_col}' was not found in "
            "metadata_exc_nnunet.csv."
        )

    split_norm = (
        metadata_exc[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    metadata_exc["_split_clean"] = split_norm

    train_mask = split_norm.eq("train")
    nontrain_mask = ~train_mask

    detected_fitz_col_exc = find_fitzpatrick_column(
        metadata_exc,
        fitz_col,
    )

    metadata_exc["_fitzpatrick_clean"] = metadata_exc[
        detected_fitz_col_exc
    ].apply(normalize_fitzpatrick_type)

    metadata_exc["_has_fitzpatrick"] = (
        metadata_exc["_fitzpatrick_clean"] != "Unknown"
    )

    train_df = metadata_exc.loc[train_mask].copy()
    heldout_source_df = metadata_exc.loc[nontrain_mask].copy()

    heldout_labelled_df = metadata_exc.loc[
        nontrain_mask & metadata_exc["_has_fitzpatrick"]
    ].copy()

    heldout_missing_fitz_df = metadata_exc.loc[
        nontrain_mask & ~metadata_exc["_has_fitzpatrick"]
    ].copy()

    train_labelled_df = metadata_exc.loc[
        train_mask & metadata_exc["_has_fitzpatrick"]
    ].copy()

    train_missing_fitz_df = metadata_exc.loc[
        train_mask & ~metadata_exc["_has_fitzpatrick"]
    ].copy()

    if (
        len(train_df) + len(heldout_source_df)
        != n_ENET_available
    ):
        raise AssertionError(
            "ENET train/non-train partition does not sum to "
            "metadata_exc_nnunet."
        )

    # -----------------------------------------------------------------------
    # Save exact lists
    # -----------------------------------------------------------------------

    segmentation_path = (
        out_dir / "segmentation_training_images.csv"
    )
    segmentation_training.to_csv(segmentation_path, index=False)

    heldout_missing_path = (
        out_dir / "ENET_heldout_missing_fitzpatrick.csv"
    )
    heldout_missing_fitz_df.to_csv(
        heldout_missing_path,
        index=False,
    )

    # One row per source image with an inferred role.
    membership = metadata_all.copy()
    membership["dataset_role"] = "segmentation_training"

    exc_role = metadata_exc[
        ["_image_key", "_split_clean"]
    ].copy()

    exc_role["dataset_role"] = np.where(
        exc_role["_split_clean"].eq("train"),
        "ENET_train",
        "ENET_heldout_source",
    )

    role_map = dict(
        zip(exc_role["_image_key"], exc_role["dataset_role"])
    )

    membership.loc[
        membership["_image_key"].isin(exc_keys),
        "dataset_role",
    ] = membership.loc[
        membership["_image_key"].isin(exc_keys),
        "_image_key",
    ].map(role_map)

    membership_path = (
        out_dir / "dataset_partition_membership.csv"
    )
    membership.to_csv(membership_path, index=False)

    split_counts = (
        metadata_exc["_split_clean"]
        .value_counts(dropna=False)
        .rename_axis("split")
        .reset_index(name="n_images")
    )

    split_counts["percentage_of_ENET_pool"] = (
        split_counts["n_images"]
        / n_ENET_available
        * 100
    )

    split_counts_path = (
        out_dir / "dataset_partition_split_counts.csv"
    )
    split_counts.to_csv(split_counts_path, index=False)

    summary_rows = [
        {
            "category": "Total source images (metadata_all)",
            "n_images": n_total,
            "n_patients": count_patients(
                metadata_all,
                all_patient_col,
            ),
            "percentage_of_total_images": 100.0,
        },
        {
            "category": (
                "Segmentation training images "
                "(metadata_all - metadata_exc_nnunet)"
            ),
            "n_images": n_segmentation,
            "n_patients": count_patients(
                segmentation_training,
                all_patient_col,
            ),
            "percentage_of_total_images": (
                100 * n_segmentation / n_total
            ),
        },
        {
            "category": (
                "ENET available images "
                "(metadata_exc_nnunet)"
            ),
            "n_images": n_ENET_available,
            "n_patients": count_patients(
                metadata_exc,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * n_ENET_available / n_total
            ),
        },
        {
            "category": "ENET training images",
            "n_images": len(train_df),
            "n_patients": count_patients(
                train_df,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * len(train_df) / n_total
            ),
        },
        {
            "category": (
                "ENET held-out/test source images"
            ),
            "n_images": len(heldout_source_df),
            "n_patients": count_patients(
                heldout_source_df,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * len(heldout_source_df) / n_total
            ),
        },
        {
            "category": (
                "ENET held-out/test images with "
                "Fitzpatrick label "
                "(eligible for calibration/test split)"
            ),
            "n_images": len(heldout_labelled_df),
            "n_patients": count_patients(
                heldout_labelled_df,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * len(heldout_labelled_df) / n_total
            ),
        },
        {
            "category": (
                "ENET held-out/test images missing "
                "Fitzpatrick"
            ),
            "n_images": len(heldout_missing_fitz_df),
            "n_patients": count_patients(
                heldout_missing_fitz_df,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * len(heldout_missing_fitz_df)
                / n_total
            ),
        },
        {
            "category": (
                "ENET training images with "
                "Fitzpatrick label"
            ),
            "n_images": len(train_labelled_df),
            "n_patients": count_patients(
                train_labelled_df,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * len(train_labelled_df) / n_total
            ),
        },
        {
            "category": (
                "ENET training images missing "
                "Fitzpatrick"
            ),
            "n_images": len(train_missing_fitz_df),
            "n_patients": count_patients(
                train_missing_fitz_df,
                exc_patient_col,
            ),
            "percentage_of_total_images": (
                100 * len(train_missing_fitz_df)
                / n_total
            ),
        },
    ]

    summary = pd.DataFrame(summary_rows)

    summary_path = out_dir / "dataset_partition_summary.csv"
    summary.to_csv(summary_path, index=False)

    # -----------------------------------------------------------------------
    # Console summary
    # -----------------------------------------------------------------------

    print("\n" + "=" * 86)
    print("DATASET PARTITION CONSISTENCY AUDIT")
    print("=" * 86)

    print(f"metadata_all:        {metadata_all_path}")
    print(f"metadata_exc_nnunet: {metadata_exc_path}")
    print(
        f"Image identity:      {' + '.join(identity_cols)}"
    )
    print()

    print(
        f"Total source images:                         "
        f"{n_total}"
    )
    print(
        f"Segmentation-training images (ALL - EXC):    "
        f"{n_segmentation}"
    )
    print(
        f"ENET-available images (EXC):            "
        f"{n_ENET_available}"
    )
    print(
        "CHECK total = segmentation + ENET:       "
        f"{n_total} = {n_segmentation} + "
        f"{n_ENET_available}  [PASS]"
    )
    print(
        "CHECK total = segmentation + train + heldout:  "
        f"{n_total} = {n_segmentation} + "
        f"{len(train_df)} + {len(heldout_source_df)}  "
        "[PASS]"
    )
    print()

    print(
        f"ENET training images:                   "
        f"{len(train_df)}"
    )
    print(
        f"ENET held-out/test source images:       "
        f"{len(heldout_source_df)}"
    )
    print(
        "CHECK ENET = train + heldout:             "
        f"{n_ENET_available} = {len(train_df)} + "
        f"{len(heldout_source_df)}  [PASS]"
    )
    print()

    print(
        "Held-out/test with Fitzpatrick label:          "
        f"{len(heldout_labelled_df)}"
    )
    print(
        "Held-out/test missing Fitzpatrick:             "
        f"{len(heldout_missing_fitz_df)}"
    )
    print()

    print("Raw split labels in metadata_exc_nnunet:")
    print(split_counts.to_string(index=False))
    print()

    print(f"Saved summary:                 {summary_path}")
    print(f"Saved split counts:            {split_counts_path}")
    print(f"Saved image membership:        {membership_path}")
    print(f"Saved segmentation image list: {segmentation_path}")
    print(f"Saved held-out missing Fitz:   {heldout_missing_path}")

    print("=" * 86 + "\n")

    audit_info = {
        "identity_cols": identity_cols,
        "fitz_col_exc": detected_fitz_col_exc,
        "all_patient_col": all_patient_col,
        "exc_patient_col": exc_patient_col,
        "n_total": n_total,
        "n_segmentation": n_segmentation,
        "n_ENET_available": n_ENET_available,
        "n_ENET_train": len(train_df),
        "n_ENET_heldout_source": len(
            heldout_source_df
        ),
        "n_ENET_heldout_labelled": len(
            heldout_labelled_df
        ),
        "n_ENET_heldout_missing_fitz": len(
            heldout_missing_fitz_df
        ),
    }

    return (
        metadata_all,
        metadata_exc,
        segmentation_training,
        audit_info,
    )


# ---------------------------------------------------------------------------
# Full-dataset Fitzpatrick distribution
# ---------------------------------------------------------------------------

def make_autopct(
    values: list[int],
    min_pct_to_show: float = 2.0,
    single_decimal: bool = True,
):
    total = np.sum(values)

    def _autopct(pct):
        count = int(round(pct * total / 100.0))

        if count == 0 or pct < min_pct_to_show:
            return ""

        if single_decimal:
            return f"{pct:.1f}%\n({count})"

        return f"{pct:.0f}%\n({count})"

    return _autopct


def adjust_side_positions(
    y_values: list[float],
    min_gap: float = 0.12,
    lower: float = -1.15,
    upper: float = 1.15,
) -> list[float]:
    if not y_values:
        return []

    y_sorted = list(y_values)

    for i in range(1, len(y_sorted)):
        if y_sorted[i] - y_sorted[i - 1] < min_gap:
            y_sorted[i] = y_sorted[i - 1] + min_gap

    if y_sorted[-1] > upper:
        shift = y_sorted[-1] - upper
        y_sorted = [y - shift for y in y_sorted]

    for i in range(len(y_sorted) - 2, -1, -1):
        if y_sorted[i + 1] - y_sorted[i] < min_gap:
            y_sorted[i] = y_sorted[i + 1] - min_gap

    if y_sorted[0] < lower:
        shift = lower - y_sorted[0]
        y_sorted = [y + shift for y in y_sorted]

    return y_sorted


def plot_full_dataset_fitzpatrick_distribution(
    metadata_all: pd.DataFrame,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    results_dir: str | Path | None = None,
    fitz_col: str = "Fitzpatrick",
    output_prefix: str = "fitzpatrick_distribution",
    expected_total_images: int | None = DEFAULT_EXPECTED_TOTAL_IMAGES,
    show_plot: bool = False,
    tiny_slice_threshold_pct: float = 2.0,
) -> pd.DataFrame:
    """
    Plot Fitzpatrick distribution over ALL rows in metadata_all.csv.

    Unknown labels are retained so the pie-chart denominator is exactly the
    complete source dataset.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(results_dir) if results_dir is not None else out_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    data = metadata_all.copy()

    if (
        expected_total_images is not None
        and len(data) != expected_total_images
    ):
        raise AssertionError(
            "Full-dataset Fitzpatrick plot received the wrong number "
            f"of rows: {len(data)} != {expected_total_images}."
        )

    data["_fitzpatrick_clean"] = data[fitz_col].apply(
        normalize_fitzpatrick_type
    )

    counts = (
        data["_fitzpatrick_clean"]
        .value_counts(dropna=False)
        .reindex(FITZ_ORDER, fill_value=0)
    )

    if int(counts.sum()) != len(data):
        raise AssertionError(
            "Fitzpatrick counts do not sum to the complete metadata_all "
            f"row count: {int(counts.sum())} != {len(data)}."
        )

    labels = [
        label
        for label in FITZ_ORDER
        if int(counts[label]) > 0
    ]
    sizes = [int(counts[label]) for label in labels]

    total = sum(sizes)

    if total != len(data):
        raise AssertionError(
            f"Pie-chart denominator mismatch: {total} != {len(data)}."
        )

    percentages = [
        100.0 * value / total
        for value in sizes
    ]

    # Existing skin-tone palette.
    color_map = {
        "I": (238, 209, 183),
        "II": (223, 181, 148),
        "III": (202, 159, 131),
        "IV": (177, 122, 88),
        "V": (156, 97, 52),
        "VI": (56, 32, 28),
        "Unknown": (213, 126, 190),
    }

    colors = [
        tuple(v / 255 for v in color_map[label])
        for label in labels
    ]

    text_color_map = {
        "I": "black",
        "II": "black",
        "III": "black",
        "IV": "black",
        "V": "black",
        "VI": "white",
        "Unknown": "black",
    }

    is_tiny = [
        pct < tiny_slice_threshold_pct
        for pct in percentages
    ]

    labels_for_pie = [
        label if not tiny else ""
        for label, tiny in zip(labels, is_tiny)
    ]

    explode = [
        0.06 if tiny else 0.0
        for tiny in is_tiny
    ]

    out_png = out_dir / f"{output_prefix}.png"
    out_svg = out_dir / f"{output_prefix}.svg"
    out_csv = results_dir / f"{output_prefix}_counts.csv"
    out_metadata = (
        results_dir
        / f"{output_prefix}_full_metadata.csv"
    )

    counts_df = pd.DataFrame(
        {
            "Fitzpatrick": labels,
            "n_images": sizes,
            "percentage": percentages,
        }
    )

    counts_df.to_csv(out_csv, index=False)
    data.to_csv(out_metadata, index=False)

    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels_for_pie,
        autopct=make_autopct(
            sizes,
            min_pct_to_show=tiny_slice_threshold_pct,
            single_decimal=True,
        ),
        colors=colors,
        startangle=90,
        counterclock=False,
        textprops={"fontsize": 13},
        wedgeprops={
            "edgecolor": "white",
            "linewidth": 1.2,
        },
        labeldistance=1.12,
        pctdistance=0.62,
        explode=explode,
    )

    for i, autotext in enumerate(autotexts):
        if autotext.get_text():
            autotext.set_color(
                text_color_map[labels[i]]
            )
            autotext.set_fontsize(12)
            autotext.set_fontweight("bold")

    # Put tiny slices outside the pie.
    tiny_infos = []

    for i, (wedge, tiny) in enumerate(
        zip(wedges, is_tiny)
    ):
        if not tiny:
            continue

        angle = 0.5 * (wedge.theta1 + wedge.theta2)
        angle_rad = np.deg2rad(angle)

        x = np.cos(angle_rad)
        y = np.sin(angle_rad)
        side = 1 if x >= 0 else -1

        tiny_infos.append(
            {
                "i": i,
                "x": x,
                "y": y,
                "side": side,
            }
        )

    for side in [-1, 1]:
        side_infos = [
            item
            for item in tiny_infos
            if item["side"] == side
        ]

        if not side_infos:
            continue

        side_infos = sorted(
            side_infos,
            key=lambda item: item["y"],
        )

        y_targets = [
            1.10 * item["y"]
            for item in side_infos
        ]

        y_adjusted = adjust_side_positions(
            y_targets,
            min_gap=0.12,
            lower=-1.10,
            upper=1.10,
        )

        for info, y_text in zip(
            side_infos,
            y_adjusted,
        ):
            i = info["i"]
            x = info["x"]
            y = info["y"]

            label = labels[i]
            pct = percentages[i]
            count = sizes[i]

            text = f"{label}\n{pct:.1f}% ({count})"

            x_text = 1.28 * side
            ha = "left" if side > 0 else "right"
            va = "center"
            connectionstyle = "arc3,rad=0.15"

            if label == "Unknown":
                x_text = 0.10
                y_text = 1.22
                ha = "center"
                va = "bottom"
                connectionstyle = "arc3,rad=0.0"

            ax.annotate(
                text,
                xy=(x, y),
                xytext=(x_text, y_text),
                ha=ha,
                va=va,
                fontsize=12,
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "0.35",
                    "lw": 1.0,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "connectionstyle": connectionstyle,
                },
            )

    ax.axis("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.25, 1.35)

    plt.tight_layout()

    save_figure(fig, out_dir / output_prefix, formats=("png", "svg"),
                dpi=400, close=False)

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    print("\n" + "=" * 76)
    print("FULL-DATASET FITZPATRICK DISTRIBUTION")
    print("=" * 76)
    print(f"Rows represented in pie chart: {len(data)}")
    print()
    print(counts_df.to_string(index=False))
    print()
    print(
        "CHECK pie counts sum to full dataset: "
        f"{counts_df['n_images'].sum()} = {len(data)}  [PASS]"
    )
    print()
    print(f"Saved PNG:      {out_png}")
    print(f"Saved SVG:      {out_svg}")
    print(f"Saved counts:   {out_csv}")
    print(f"Saved metadata: {out_metadata}")
    print("=" * 76 + "\n")

    return counts_df


# ---------------------------------------------------------------------------
# Missing-Fitzpatrick audit
# ---------------------------------------------------------------------------

def save_unlabelled_fitzpatrick_images(
    data: pd.DataFrame,
    fitz_col: str,
    out_path: str | Path,
) -> int:
    out = data.copy()
    out["_fitzpatrick_clean"] = out[fitz_col].apply(
        normalize_fitzpatrick_type
    )

    unlabelled = out.loc[
        out["_fitzpatrick_clean"].eq("Unknown")
    ].copy()

    Path(out_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    unlabelled.to_csv(out_path, index=False)
    return int(len(unlabelled))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the 6,113-image Fitzpatrick distribution and "
            "audit metadata_all vs metadata_exc_nnunet."
        )
    )

    parser.add_argument(
        "--metadata_all",
        type=str,
        default=DEFAULT_METADATA_ALL,
        help=(
            "Complete source metadata CSV used for the "
            "Fitzpatrick distribution."
        ),
    )

    parser.add_argument(
        "--metadata_exc_nnunet",
        type=str,
        default=DEFAULT_METADATA_EXC_NNUNET,
        help=(
            "Metadata CSV after nnU-Net segmentation-training "
            "images were excluded."
        ),
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help=(
            "Output directory. Default: "
            "Figures/Fig-1"
        ),
    )
    parser.add_argument("--results_dir", default="res/analysis/fig_1",
                        help="Destination for dataset audit and distribution CSVs")

    parser.add_argument(
        "--fitz_col",
        type=str,
        default=None,
        help=(
            "Optional Fitzpatrick column name. "
            "Auto-detected separately in each metadata file."
        ),
    )

    parser.add_argument(
        "--split_col",
        type=str,
        default="split",
        help=(
            "Train/test split column in "
            "metadata_exc_nnunet.csv."
        ),
    )

    parser.add_argument(
        "--output_prefix",
        type=str,
        default="fitzpatrick_distribution",
        help="Prefix for the pie-chart outputs.",
    )

    parser.add_argument(
        "--expected_total_images",
        type=int,
        default=DEFAULT_EXPECTED_TOTAL_IMAGES,
        help=(
            "Strict expected number of rows in metadata_all.csv. "
            "Default: 6113. Set to a negative value to disable."
        ),
    )

    parser.add_argument(
        "--expected_segmentation_images",
        type=int,
        default=None,
        help=(
            "Optional strict expected number of "
            "metadata_all - metadata_exc_nnunet images."
        ),
    )

    parser.add_argument(
        "--tiny_slice_threshold_pct",
        type=float,
        default=2.0,
        help=(
            "Pie slices below this percentage are "
            "annotated externally."
        ),
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the pie chart interactively after saving.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)
    if out_dir.resolve() == results_dir.resolve():
        raise ValueError("Figure and result directories must differ")
    if (results_dir.exists() and any(results_dir.iterdir())) or any(
        (out_dir / f"{args.output_prefix}.{ext}").exists() for ext in ("png", "svg")
    ):
        raise FileExistsError("Figure 1 outputs already exist; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    expected_total_images = (
        None
        if args.expected_total_images < 0
        else args.expected_total_images
    )

    # -----------------------------------------------------------------------
    # 1) Partition audit
    # -----------------------------------------------------------------------

    (
        metadata_all,
        metadata_exc,
        _segmentation_training,
        audit_info,
    ) = audit_dataset_partition(
        metadata_all_path=args.metadata_all,
        metadata_exc_path=args.metadata_exc_nnunet,
        out_dir=results_dir,
        split_col=args.split_col,
        fitz_col=args.fitz_col,
        expected_total_images=expected_total_images,
        expected_segmentation_images=(
            args.expected_segmentation_images
        ),
    )

    # -----------------------------------------------------------------------
    # 2) Full 6,113-image Fitzpatrick distribution
    # -----------------------------------------------------------------------

    fitz_col_all = find_fitzpatrick_column(
        metadata_all,
        args.fitz_col,
    )

    plot_full_dataset_fitzpatrick_distribution(
        metadata_all=metadata_all,
        out_dir=out_dir,
        results_dir=results_dir,
        fitz_col=fitz_col_all,
        output_prefix=args.output_prefix,
        expected_total_images=expected_total_images,
        show_plot=args.show,
        tiny_slice_threshold_pct=(
            args.tiny_slice_threshold_pct
        ),
    )

    # -----------------------------------------------------------------------
    # 3) Save explicit missing-label lists
    # -----------------------------------------------------------------------

    full_missing_path = (
        results_dir
        / "full_dataset_fitzpatrick_unlabelled_images.csv"
    )

    n_full_missing = save_unlabelled_fitzpatrick_images(
        data=metadata_all,
        fitz_col=fitz_col_all,
        out_path=full_missing_path,
    )

    fitz_col_exc = audit_info["fitz_col_exc"]

    exc_missing_path = (
        results_dir
        / "ENET_fitzpatrick_unlabelled_images.csv"
    )

    n_exc_missing = save_unlabelled_fitzpatrick_images(
        data=metadata_exc,
        fitz_col=fitz_col_exc,
        out_path=exc_missing_path,
    )

    print("\n" + "=" * 76)
    print("FITZPATRICK MISSING-LABEL AUDIT")
    print("=" * 76)
    print(
        f"Full dataset missing/Unknown Fitzpatrick: "
        f"{n_full_missing} / {len(metadata_all)}"
    )
    print(
        f"ENET pool missing/Unknown Fitzpatrick: "
        f"{n_exc_missing} / {len(metadata_exc)}"
    )
    print(f"Saved: {full_missing_path}")
    print(f"Saved: {exc_missing_path}")
    print("=" * 76 + "\n")

    print("Completed successfully.")
    print(f"Figure saved in: {out_dir}")
    print(f"Audit tables saved in: {results_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
