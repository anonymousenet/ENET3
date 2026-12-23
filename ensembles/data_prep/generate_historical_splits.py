#!/usr/bin/env python3
"""
Generate and freeze the canonical historical-preserved ENET data splits.

PURPOSE
-------
This script is the standalone source of truth for the corrected historical
DATA1 + DATA2/DATA3 split used by ENET.

It reproduces the ORIGINAL image assignment:
    - train/validation folds are assigned using historical raw `refno`
    - calibration/test are first reproduced on the original 1222 eligible
      held-out images using historical raw `refno` and seed 42
    - the 3 images whose Fitzpatrick values were historically missing are then
      restored WITHOUT reshuffling the old calibration/test split

Correct real-patient identity is ALWAYS:
    patient_key = folder || refno

So:
    - raw `refno` is used only to reproduce historical assignment
    - `folder||refno` is used for real-patient counting and leakage audits

DEFAULT OUTPUT
--------------
data/DATA1_DATA2_DATA3_20241110/metadata_folds_historical/

Files written:
    metadata_train_fold1.csv ... metadata_train_fold5.csv
    metadata_val_fold1.csv   ... metadata_val_fold5.csv
    metadata_calibrate.csv
    metadata_test.csv

    split_summary.csv
    patient_assignments_trainval.csv
    patient_assignments_heldout.csv
    restored_fitzpatrick_images.csv
    split_checks.csv
    split_manifest.json
    README_SPLITS.txt

RUN
---
From the ENET-Pytorch-25-v3 project root:

    python scripts/generate_historical_corrected_splits.py

or, if you place this file somewhere else:

    python generate_historical_corrected_splits.py --project_root /path/to/ENET-Pytorch-25-v3

The script exits with an error BEFORE writing final outputs if any required
verification fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONSTANTS: canonical historical reconstruction
# =============================================================================

DEFAULT_DATASET = "DATA1_DATA2_DATA3_20241110"
DEFAULT_N_FOLDS = 5
DEFAULT_TEST_SPLIT_RATIO = 0.25
DEFAULT_TRAINVAL_SEED = 42
DEFAULT_TEST_SEED = 42

# These 3 images are now eligible because Fitzpatrick values were restored.
# Historically, they were absent from the calibration/test splitting pool.
RESTORED_IMAGES_EXPECTED = {
    ("DATA1", "02109_wk04_2.jpg"): {
        "refno": 2109,
        "expected_partition": "test",
    },
    ("DATA1", "03052_wk04.jpg"): {
        "refno": 3052,
        "expected_partition": "calibrate",
    },
    ("DATA1", "05048_wk00.jpg"): {
        "refno": 5048,
        "expected_partition": "test",
    },
}

# Expected final image counts and REAL-patient counts (folder||refno).
EXPECTED_COUNTS = {
    "train_fold_1": (3664, 344),
    "val_fold_1": (975, 86),
    "train_fold_2": (3684, 343),
    "val_fold_2": (955, 87),
    "train_fold_3": (3831, 344),
    "val_fold_3": (808, 86),
    "train_fold_4": (3728, 344),
    "val_fold_4": (911, 86),
    "train_fold_5": (3649, 345),
    "val_fold_5": (990, 85),
    "calibrate": (352, 29),
    "test": (873, 89),
}

EXPECTED_SOURCE_IMAGES = 5864
EXPECTED_SOURCE_REAL_PATIENTS = 548
EXPECTED_TRAIN_IMAGES = 4639
EXPECTED_TRAIN_REAL_PATIENTS = 430
EXPECTED_TRAIN_REFNO_GROUPS = 421
EXPECTED_HELDOUT_ELIGIBLE_IMAGES = 1225
EXPECTED_HELDOUT_REAL_PATIENTS = 118

EXPECTED_HISTORICAL_HELDOUT_IMAGES = 1222
EXPECTED_RESTORED_IMAGES = 3
EXPECTED_HISTORICAL_CAL_IMAGES = 351
EXPECTED_HISTORICAL_TEST_IMAGES = 871

EXPECTED_HISTORICAL_EASI_BIN_COUNTS = {
    "0-2": 26,
    "3-5": 61,
    "6-8": 24,
    "9-12": 6,
}


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate, verify, and save the canonical historical-preserved "
            "ENET train/val/calibration/test splits."
        )
    )

    parser.add_argument(
        "--project_root",
        type=str,
        default=os.getcwd(),
        help="ENET-Pytorch-25-v3 project root (default: current directory).",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help=f"Dataset directory name (default: {DEFAULT_DATASET}).",
    )

    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help=(
            "Optional explicit source metadata CSV. Default: "
            "data/<dataset>/metadata_exc_nnunet.csv"
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Optional explicit output directory. Default: "
            "data/<dataset>/metadata_folds_historical"
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite an existing canonical output directory. "
            "Without this flag, an existing non-empty directory causes the "
            "script to stop rather than silently replace it."
        ),
    )

    return parser.parse_args()


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalise_folder(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


def add_patient_key(df: pd.DataFrame) -> pd.DataFrame:
    """
    Correct REAL-patient identity.

    DATA1 and DATA3 reuse numeric refno values independently, so refno alone
    is not globally unique in the merged dataset.
    """
    df = df.copy()

    required = {"folder", "refno"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Cannot create patient_key; missing columns: {sorted(missing)}"
        )

    df["patient_key"] = (
        normalise_folder(df["folder"])
        + "||"
        + df["refno"].astype(str).str.strip()
    )
    return df


def image_key_series(df: pd.DataFrame) -> pd.Series:
    """
    Dataset-specific image identity.

    `folder||filename` is used rather than filename alone in case two source
    datasets ever contain the same filename.
    """
    return (
        normalise_folder(df["folder"])
        + "||"
        + df["filename"].astype(str).str.strip()
    )


def image_key_set(df: pd.DataFrame) -> set[str]:
    return set(image_key_series(df))


def assert_no_duplicate_images(df: pd.DataFrame, name: str) -> None:
    keys = image_key_series(df)
    duplicate_mask = keys.duplicated(keep=False)
    if duplicate_mask.any():
        duplicated = df.loc[duplicate_mask, ["folder", "filename"]].copy()
        raise AssertionError(
            f"{name}: duplicate image identities found:\n"
            f"{duplicated.to_string(index=False)}"
        )


def split_list_historical(a: list[pd.DataFrame], n: int, seed: int) -> list[list[pd.DataFrame]]:
    """
    Exact historical fold helper.

    IMPORTANT:
    - Python random is used.
    - the input list order comes from pandas groupby(refno)
    - raw numeric refno is NEVER cast to string before grouping
    """
    random.seed(seed)
    random.shuffle(a)

    k, m = divmod(len(a), n)

    return [
        a[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]
        for i in range(n)
    ]


# =============================================================================
# EXACT HISTORICAL CALIBRATION/TEST SPLITTER
# =============================================================================

def stratified_calibration_split_historical(
    test_df: pd.DataFrame,
    test_split_ratio: float = DEFAULT_TEST_SPLIT_RATIO,
    random_seed: int = DEFAULT_TEST_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    Reproduce the historical ENET calibration/test assignment.

    Historical grouping is raw numeric `refno`.
    The EASI_truth value used for each refno group is the first value returned
    by pandas groupby(...).agg({"EASI_truth": "first"}).

    Returns
    -------
    final_test_df, calibrate_df, easi_bin_counts
    """

    np.random.seed(random_seed)
    random.seed(random_seed)

    test_df = add_patient_key(test_df)

    if "EASI_truth" not in test_df.columns:
        raise ValueError(
            "EASI_truth is required for exact historical stratified splitting."
        )

    # Historical assignment used raw refno.
    patient_col = "refno"

    patient_groups = (
        test_df.groupby(patient_col)
        .agg({"EASI_truth": "first"})
        .reset_index()
    )

    bins = [0, 3, 6, 9, float("inf")]
    bin_labels = ["0-2", "3-5", "6-8", "9-12"]

    patient_groups["easi_bin"] = pd.cut(
        patient_groups["EASI_truth"].values,
        bins=bins,
        labels=bin_labels,
        right=False,
    )

    easi_dist = patient_groups["easi_bin"].value_counts().sort_index()

    easi_bin_counts = {
        bin_name: int(easi_dist.get(bin_name, 0))
        for bin_name in bin_labels
    }

    print("\nHistorical 1222-image held-out EASI distribution:")
    for bin_name in bin_labels:
        count = easi_bin_counts[bin_name]
        pct = 100.0 * count / len(patient_groups)
        print(f"  {bin_name}: {count} raw-refno groups ({pct:.1f}%)")

    calibrate_refnos: list = []
    test_refnos: list = []

    print("\nHistorical stratified assignment:")
    for bin_name in bin_labels:
        bin_refnos = patient_groups[
            patient_groups["easi_bin"] == bin_name
        ][patient_col].tolist()

        if len(bin_refnos) == 0:
            continue

        n_calibrate = max(
            1,
            int(len(bin_refnos) * test_split_ratio),
        )

        calibrate_bin = random.sample(
            bin_refnos,
            min(n_calibrate, len(bin_refnos)),
        )

        test_bin = [
            r for r in bin_refnos
            if r not in calibrate_bin
        ]

        calibrate_refnos.extend(calibrate_bin)
        test_refnos.extend(test_bin)

        print(
            f"  {bin_name}: "
            f"{len(calibrate_bin)} -> calibration, "
            f"{len(test_bin)} -> test"
        )

    calibrate_df = test_df[
        test_df[patient_col].isin(calibrate_refnos)
    ].copy()

    final_test_df = test_df[
        test_df[patient_col].isin(test_refnos)
    ].copy()

    return final_test_df, calibrate_df, easi_bin_counts


# =============================================================================
# SPLIT GENERATION
# =============================================================================

def generate_splits(metadata_path: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    print("=" * 92)
    print("GENERATING CANONICAL HISTORICAL-PRESERVED SPLITS")
    print("=" * 92)
    print(f"Source metadata: {metadata_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

    df = pd.read_csv(metadata_path)
    df = add_patient_key(df)

    required_columns = {
        "folder",
        "filename",
        "refno",
        "split",
        "Fitzpatrick",
        "EASI_truth",
        "patient_key",
    }

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Metadata is missing required columns: {sorted(missing_columns)}"
        )

    # Critical for exact historical ordering:
    # pandas groupby sorted numeric refnos historically. If refno is loaded as
    # strings, ordering changes and seed 42 does NOT reproduce the same folds.
    if not pd.api.types.is_numeric_dtype(df["refno"]):
        raise TypeError(
            "refno is not numeric. Exact historical reproduction requires "
            "raw numeric refno ordering; do not cast refno to string."
        )

    assert_no_duplicate_images(df, "source metadata")

    source_images = len(df)
    source_real_patients = df["patient_key"].nunique()

    print(
        f"Source: {source_images} images / "
        f"{source_real_patients} real patients"
    )

    if source_images != EXPECTED_SOURCE_IMAGES:
        raise AssertionError(
            f"Expected {EXPECTED_SOURCE_IMAGES} source images, found {source_images}."
        )

    if source_real_patients != EXPECTED_SOURCE_REAL_PATIENTS:
        raise AssertionError(
            f"Expected {EXPECTED_SOURCE_REAL_PATIENTS} real patients, "
            f"found {source_real_patients}."
        )

    # -------------------------------------------------------------------------
    # Development / held-out pools
    # -------------------------------------------------------------------------

    train_df = df[df["split"] == "train"].copy()

    # Same eligibility rule used by the training pipeline.
    heldout_df = df[
        (df["split"] == "test")
        & (df["Fitzpatrick"].notna())
        & (df["Fitzpatrick"] != "")
    ].copy()

    print(
        f"Development pool: {len(train_df)} images / "
        f"{train_df['patient_key'].nunique()} real patients / "
        f"{train_df['refno'].nunique()} raw-refno groups"
    )

    print(
        f"Eligible held-out pool: {len(heldout_df)} images / "
        f"{heldout_df['patient_key'].nunique()} real patients"
    )

    if len(train_df) != EXPECTED_TRAIN_IMAGES:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_IMAGES} train images, found {len(train_df)}."
        )

    if train_df["patient_key"].nunique() != EXPECTED_TRAIN_REAL_PATIENTS:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_REAL_PATIENTS} train real patients, "
            f"found {train_df['patient_key'].nunique()}."
        )

    if train_df["refno"].nunique() != EXPECTED_TRAIN_REFNO_GROUPS:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_REFNO_GROUPS} historical train refno groups, "
            f"found {train_df['refno'].nunique()}."
        )

    if len(heldout_df) != EXPECTED_HELDOUT_ELIGIBLE_IMAGES:
        raise AssertionError(
            f"Expected {EXPECTED_HELDOUT_ELIGIBLE_IMAGES} eligible held-out images, "
            f"found {len(heldout_df)}."
        )

    if heldout_df["patient_key"].nunique() != EXPECTED_HELDOUT_REAL_PATIENTS:
        raise AssertionError(
            f"Expected {EXPECTED_HELDOUT_REAL_PATIENTS} held-out real patients, "
            f"found {heldout_df['patient_key'].nunique()}."
        )

    # -------------------------------------------------------------------------
    # Identify the 3 Fitzpatrick-restored images robustly by folder+filename.
    # -------------------------------------------------------------------------

    restored_mask = pd.Series(False, index=heldout_df.index)

    for (folder, filename), info in RESTORED_IMAGES_EXPECTED.items():
        match = (
            (heldout_df["folder"].astype(str).str.strip() == folder)
            & (heldout_df["filename"].astype(str).str.strip() == filename)
        )

        n_match = int(match.sum())

        if n_match != 1:
            raise AssertionError(
                f"Expected exactly one restored image {folder}/{filename}; "
                f"found {n_match}."
            )

        actual_refno = heldout_df.loc[match, "refno"].iloc[0]

        if int(actual_refno) != int(info["refno"]):
            raise AssertionError(
                f"{folder}/{filename}: expected refno {info['refno']}, "
                f"found {actual_refno}."
            )

        restored_mask = restored_mask | match

    restored_df = heldout_df[restored_mask].copy()
    historical_heldout_df = heldout_df[~restored_mask].copy()

    print(
        f"\nHistorical eligible held-out pool: "
        f"{len(historical_heldout_df)} images"
    )
    print(f"Restored Fitzpatrick images: {len(restored_df)}")

    if len(historical_heldout_df) != EXPECTED_HISTORICAL_HELDOUT_IMAGES:
        raise AssertionError(
            f"Expected {EXPECTED_HISTORICAL_HELDOUT_IMAGES} historical "
            f"held-out images, found {len(historical_heldout_df)}."
        )

    if len(restored_df) != EXPECTED_RESTORED_IMAGES:
        raise AssertionError(
            f"Expected {EXPECTED_RESTORED_IMAGES} restored images, "
            f"found {len(restored_df)}."
        )

    # -------------------------------------------------------------------------
    # Historical calibration/test split on ORIGINAL 1222 images.
    # -------------------------------------------------------------------------

    historical_test_df, historical_calibrate_df, historical_bin_counts = (
        stratified_calibration_split_historical(
            historical_heldout_df,
            test_split_ratio=DEFAULT_TEST_SPLIT_RATIO,
            random_seed=DEFAULT_TEST_SEED,
        )
    )

    if historical_bin_counts != EXPECTED_HISTORICAL_EASI_BIN_COUNTS:
        raise AssertionError(
            "Historical EASI-bin counts do not match the verified split.\n"
            f"Expected: {EXPECTED_HISTORICAL_EASI_BIN_COUNTS}\n"
            f"Found:    {historical_bin_counts}"
        )

    if len(historical_calibrate_df) != EXPECTED_HISTORICAL_CAL_IMAGES:
        raise AssertionError(
            f"Expected historical calibration = {EXPECTED_HISTORICAL_CAL_IMAGES} "
            f"images, found {len(historical_calibrate_df)}."
        )

    if len(historical_test_df) != EXPECTED_HISTORICAL_TEST_IMAGES:
        raise AssertionError(
            f"Expected historical test = {EXPECTED_HISTORICAL_TEST_IMAGES} "
            f"images, found {len(historical_test_df)}."
        )

    print(
        f"\nHistorical split reproduced: "
        f"{len(historical_calibrate_df)} calibration / "
        f"{len(historical_test_df)} test images"
    )

    # -------------------------------------------------------------------------
    # Restore the 3 images WITHOUT reshuffling the original 1222.
    # -------------------------------------------------------------------------

    historical_cal_refnos = set(historical_calibrate_df["refno"])
    historical_test_refnos = set(historical_test_df["refno"])

    restored_assignments = []

    restored_cal_parts = []
    restored_test_parts = []

    for (folder, filename), info in RESTORED_IMAGES_EXPECTED.items():
        row = restored_df[
            (restored_df["folder"].astype(str).str.strip() == folder)
            & (restored_df["filename"].astype(str).str.strip() == filename)
        ].copy()

        refno = row["refno"].iloc[0]

        in_cal = refno in historical_cal_refnos
        in_test = refno in historical_test_refnos

        if in_cal == in_test:
            raise AssertionError(
                f"Restored image {folder}/{filename} refno={refno} could not be "
                "uniquely assigned from the historical partition."
            )

        partition = "calibrate" if in_cal else "test"

        if partition != info["expected_partition"]:
            raise AssertionError(
                f"{folder}/{filename}: expected {info['expected_partition']}, "
                f"but historical refno assignment gives {partition}."
            )

        if partition == "calibrate":
            restored_cal_parts.append(row)
        else:
            restored_test_parts.append(row)

        restored_assignments.append({
            "folder": folder,
            "filename": filename,
            "refno": int(refno),
            "patient_key": row["patient_key"].iloc[0],
            "assigned_partition": partition,
            "reason": "restored_to_existing_historical_refno_partition",
        })

    restored_cal_df = (
        pd.concat(restored_cal_parts, ignore_index=True)
        if restored_cal_parts
        else restored_df.iloc[0:0].copy()
    )

    restored_test_df = (
        pd.concat(restored_test_parts, ignore_index=True)
        if restored_test_parts
        else restored_df.iloc[0:0].copy()
    )

    calibrate_df = pd.concat(
        [historical_calibrate_df, restored_cal_df],
        ignore_index=True,
    )

    final_test_df = pd.concat(
        [historical_test_df, restored_test_df],
        ignore_index=True,
    )

    print(
        f"Corrected historical-preserved split: "
        f"{len(calibrate_df)} calibration / "
        f"{len(final_test_df)} test images"
    )

    # -------------------------------------------------------------------------
    # Exact historical 5-fold train/validation assignment.
    # -------------------------------------------------------------------------

    # IMPORTANT: do not cast refno to string.
    train_groups = [
        x
        for _, x in train_df.groupby("refno")
    ]

    folds = split_list_historical(
        train_groups,
        DEFAULT_N_FOLDS,
        DEFAULT_TRAINVAL_SEED,
    )

    split_data: dict[str, pd.DataFrame] = {}

    for fold_idx in range(DEFAULT_N_FOLDS):
        val_groups = folds[fold_idx]

        train_groups_for_fold = []
        for i in range(DEFAULT_N_FOLDS):
            if i != fold_idx:
                train_groups_for_fold.extend(folds[i])

        fold_train_df = pd.concat(
            train_groups_for_fold,
            ignore_index=False,
        ).copy()

        fold_val_df = pd.concat(
            val_groups,
            ignore_index=False,
        ).copy()

        split_data[f"train_fold_{fold_idx + 1}"] = fold_train_df
        split_data[f"val_fold_{fold_idx + 1}"] = fold_val_df

    split_data["calibrate"] = calibrate_df
    split_data["test"] = final_test_df

    generation_info = {
        "historical_bin_counts": historical_bin_counts,
        "restored_assignments": restored_assignments,
        "historical_calibration_images": len(historical_calibrate_df),
        "historical_test_images": len(historical_test_df),
    }

    return split_data, generation_info


# =============================================================================
# VERIFICATION
# =============================================================================

def verify_splits(
    split_data: dict[str, pd.DataFrame],
    generation_info: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 92)
    print("VERIFYING GENERATED SPLITS")
    print("=" * 92)

    checks = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({
            "check": name,
            "passed": bool(passed),
            "detail": detail,
        })

        mark = "PASS" if passed else "FAIL"
        icon = "" if passed else ""
        print(f"{icon} {mark}: {name} -- {detail}")

    # -------------------------------------------------------------------------
    # Partition counts and duplicate-image checks
    # -------------------------------------------------------------------------

    summary_rows = []

    for key, (expected_images, expected_real_patients) in EXPECTED_COUNTS.items():
        df = add_patient_key(split_data[key])

        actual_images = len(df)
        actual_real_patients = df["patient_key"].nunique()
        raw_refno_groups = df["refno"].nunique()

        count_ok = (
            actual_images == expected_images
            and actual_real_patients == expected_real_patients
        )

        record(
            f"{key}_expected_counts",
            count_ok,
            (
                f"{actual_images} images / {actual_real_patients} real patients "
                f"(expected {expected_images} / {expected_real_patients})"
            ),
        )

        duplicate_count = int(image_key_series(df).duplicated().sum())

        record(
            f"{key}_no_duplicate_images",
            duplicate_count == 0,
            f"{duplicate_count} duplicate image rows",
        )

        summary_rows.append({
            "partition": key,
            "n_images": actual_images,
            "n_real_patients_folder_refno": actual_real_patients,
            "n_historical_refno_groups": raw_refno_groups,
            "expected_n_images": expected_images,
            "expected_n_real_patients": expected_real_patients,
        })

    # -------------------------------------------------------------------------
    # Fold integrity: every fold is a complete split of the same 4639 images.
    # -------------------------------------------------------------------------

    for fold_k in range(1, DEFAULT_N_FOLDS + 1):
        train_df = split_data[f"train_fold_{fold_k}"]
        val_df = split_data[f"val_fold_{fold_k}"]

        train_keys = image_key_set(train_df)
        val_keys = image_key_set(val_df)

        image_overlap = train_keys & val_keys
        union_count = len(train_keys | val_keys)

        record(
            f"fold_{fold_k}_train_val_image_overlap",
            len(image_overlap) == 0,
            f"{len(image_overlap)} overlapping images",
        )

        record(
            f"fold_{fold_k}_train_val_union",
            union_count == EXPECTED_TRAIN_IMAGES,
            f"{union_count} unique development images",
        )

        train_patients = set(add_patient_key(train_df)["patient_key"])
        val_patients = set(add_patient_key(val_df)["patient_key"])
        patient_overlap = train_patients & val_patients

        record(
            f"fold_{fold_k}_train_val_real_patient_overlap",
            len(patient_overlap) == 0,
            f"{len(patient_overlap)} overlapping real patients",
        )

    # -------------------------------------------------------------------------
    # Across the 5 validation folds, every development image should appear
    # exactly once as validation.
    # -------------------------------------------------------------------------

    all_val = pd.concat(
        [split_data[f"val_fold_{k}"] for k in range(1, DEFAULT_N_FOLDS + 1)],
        ignore_index=True,
    )

    val_keys = image_key_series(all_val)
    val_unique = val_keys.nunique()
    val_duplicate_rows = int(val_keys.duplicated().sum())

    record(
        "validation_folds_cover_development_once",
        (
            len(all_val) == EXPECTED_TRAIN_IMAGES
            and val_unique == EXPECTED_TRAIN_IMAGES
            and val_duplicate_rows == 0
        ),
        (
            f"{len(all_val)} validation rows / {val_unique} unique images / "
            f"{val_duplicate_rows} duplicates"
        ),
    )

    # -------------------------------------------------------------------------
    # Development vs calibration/test leakage using REAL patient identity.
    # Any one fold's train+val union is the whole development pool.
    # -------------------------------------------------------------------------

    development_df = pd.concat(
        [
            split_data["train_fold_1"],
            split_data["val_fold_1"],
        ],
        ignore_index=True,
    )

    calibrate_df = split_data["calibrate"]
    test_df = split_data["test"]

    dev_patients = set(add_patient_key(development_df)["patient_key"])
    cal_patients = set(add_patient_key(calibrate_df)["patient_key"])
    test_patients = set(add_patient_key(test_df)["patient_key"])

    dev_cal_overlap = dev_patients & cal_patients
    dev_test_overlap = dev_patients & test_patients
    cal_test_overlap = cal_patients & test_patients

    record(
        "development_calibration_real_patient_overlap",
        len(dev_cal_overlap) == 0,
        f"{len(dev_cal_overlap)} overlapping real patients",
    )

    record(
        "development_test_real_patient_overlap",
        len(dev_test_overlap) == 0,
        f"{len(dev_test_overlap)} overlapping real patients",
    )

    record(
        "calibration_test_real_patient_overlap",
        len(cal_test_overlap) == 0,
        f"{len(cal_test_overlap)} overlapping real patients",
    )

    # Image-level held-out integrity.
    heldout_union = image_key_set(calibrate_df) | image_key_set(test_df)
    heldout_intersection = image_key_set(calibrate_df) & image_key_set(test_df)

    record(
        "calibration_test_image_overlap",
        len(heldout_intersection) == 0,
        f"{len(heldout_intersection)} overlapping images",
    )

    record(
        "calibration_test_union",
        len(heldout_union) == EXPECTED_HELDOUT_ELIGIBLE_IMAGES,
        f"{len(heldout_union)} unique held-out images",
    )

    # -------------------------------------------------------------------------
    # Restored image assignments
    # -------------------------------------------------------------------------

    cal_keys = set(
        zip(
            calibrate_df["folder"].astype(str).str.strip(),
            calibrate_df["filename"].astype(str).str.strip(),
        )
    )
    test_keys = set(
        zip(
            test_df["folder"].astype(str).str.strip(),
            test_df["filename"].astype(str).str.strip(),
        )
    )

    for key, info in RESTORED_IMAGES_EXPECTED.items():
        expected_partition = info["expected_partition"]

        if key in cal_keys:
            actual_partition = "calibrate"
        elif key in test_keys:
            actual_partition = "test"
        else:
            actual_partition = "missing"

        record(
            f"restored_{key[1]}_assignment",
            actual_partition == expected_partition,
            f"actual={actual_partition}, expected={expected_partition}",
        )

    # Historical stage sizes.
    record(
        "historical_calibration_size_before_restoration",
        generation_info["historical_calibration_images"]
        == EXPECTED_HISTORICAL_CAL_IMAGES,
        (
            f"{generation_info['historical_calibration_images']} images "
            f"(expected {EXPECTED_HISTORICAL_CAL_IMAGES})"
        ),
    )

    record(
        "historical_test_size_before_restoration",
        generation_info["historical_test_images"]
        == EXPECTED_HISTORICAL_TEST_IMAGES,
        (
            f"{generation_info['historical_test_images']} images "
            f"(expected {EXPECTED_HISTORICAL_TEST_IMAGES})"
        ),
    )

    record(
        "historical_easi_bin_counts",
        generation_info["historical_bin_counts"]
        == EXPECTED_HISTORICAL_EASI_BIN_COUNTS,
        json.dumps(generation_info["historical_bin_counts"], sort_keys=True),
    )

    checks_df = pd.DataFrame(checks)
    summary_df = pd.DataFrame(summary_rows)

    if not checks_df["passed"].all():
        failed = checks_df[~checks_df["passed"]]
        raise AssertionError(
            "\nSPLIT VERIFICATION FAILED.\n\n"
            + failed.to_string(index=False)
        )

    print("\nALL SPLIT CHECKS PASSED ")

    return checks_df, summary_df


# =============================================================================
# PATIENT-LEVEL TABLES
# =============================================================================

def make_trainval_patient_assignments(
    split_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    One row per REAL development patient, with the fold in which that patient
    appears in validation.

    A real patient can share a historical raw refno with an unrelated patient
    from the other source dataset; this table keeps both identities visible.
    """
    rows = []

    for fold_k in range(1, DEFAULT_N_FOLDS + 1):
        val_df = add_patient_key(split_data[f"val_fold_{fold_k}"])

        for patient_key, patient_df in val_df.groupby("patient_key"):
            folders = sorted(
                patient_df["folder"].astype(str).str.strip().unique().tolist()
            )
            refnos = sorted(patient_df["refno"].unique().tolist())

            rows.append({
                "patient_key": patient_key,
                "folder": folders[0] if len(folders) == 1 else "|".join(folders),
                "refno": refnos[0] if len(refnos) == 1 else "|".join(map(str, refnos)),
                "validation_fold": fold_k,
                "n_images": len(patient_df),
            })

    out = pd.DataFrame(rows).sort_values(
        ["validation_fold", "folder", "refno", "patient_key"],
        kind="stable",
    ).reset_index(drop=True)

    if len(out) != EXPECTED_TRAIN_REAL_PATIENTS:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_REAL_PATIENTS} real development patients "
            f"in patient assignment table, found {len(out)}."
        )

    if out["patient_key"].duplicated().any():
        raise AssertionError(
            "A real development patient was assigned to more than one validation fold."
        )

    return out


def make_heldout_patient_assignments(
    split_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = []

    for partition in ["calibrate", "test"]:
        df = add_patient_key(split_data[partition])

        for patient_key, patient_df in df.groupby("patient_key"):
            folders = sorted(
                patient_df["folder"].astype(str).str.strip().unique().tolist()
            )
            refnos = sorted(patient_df["refno"].unique().tolist())

            rows.append({
                "patient_key": patient_key,
                "folder": folders[0] if len(folders) == 1 else "|".join(folders),
                "refno": refnos[0] if len(refnos) == 1 else "|".join(map(str, refnos)),
                "partition": partition,
                "n_images": len(patient_df),
            })

    out = pd.DataFrame(rows).sort_values(
        ["partition", "folder", "refno", "patient_key"],
        kind="stable",
    ).reset_index(drop=True)

    if len(out) != EXPECTED_HELDOUT_REAL_PATIENTS:
        raise AssertionError(
            f"Expected {EXPECTED_HELDOUT_REAL_PATIENTS} real held-out patients, "
            f"found {len(out)}."
        )

    if out["patient_key"].duplicated().any():
        raise AssertionError(
            "A real held-out patient appears in both calibration and test."
        )

    return out


# =============================================================================
# SAVE
# =============================================================================

def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """
    Write CSV through a temporary file, then atomically replace the destination.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix=f".{path.name}.",
        dir=str(path.parent),
        delete=False,
    ) as tmp:
        temp_path = Path(tmp.name)
        df.to_csv(tmp, index=False)

    os.replace(temp_path, path)


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        existing = list(output_dir.iterdir())

        if existing and not overwrite:
            raise FileExistsError(
                f"\nOutput directory already exists and is not empty:\n"
                f"  {output_dir}\n\n"
                "Use --overwrite if you intentionally want to replace the "
                "canonical generated files."
            )

        if overwrite:
            # Remove only files/directories inside this dedicated output folder.
            for item in existing:
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
    else:
        output_dir.mkdir(parents=True, exist_ok=True)


def save_all(
    split_data: dict[str, pd.DataFrame],
    generation_info: dict,
    checks_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    trainval_patients_df: pd.DataFrame,
    heldout_patients_df: pd.DataFrame,
    metadata_path: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    prepare_output_dir(output_dir, overwrite=overwrite)

    print("\n" + "=" * 92)
    print("SAVING CANONICAL SPLITS AND AUDIT FILES")
    print("=" * 92)
    print(f"Output directory: {output_dir}")

    # -------------------------------------------------------------------------
    # Canonical image-level split CSVs
    # -------------------------------------------------------------------------

    saved_files = {}

    for fold_k in range(1, DEFAULT_N_FOLDS + 1):
        for split_name in ["train", "val"]:
            key = f"{split_name}_fold_{fold_k}"
            filename = f"metadata_{split_name}_fold{fold_k}.csv"
            path = output_dir / filename

            write_csv_atomic(split_data[key], path)
            saved_files[filename] = sha256_file(path)

    for key, filename in [
        ("calibrate", "metadata_calibrate.csv"),
        ("test", "metadata_test.csv"),
    ]:
        path = output_dir / filename
        write_csv_atomic(split_data[key], path)
        saved_files[filename] = sha256_file(path)

    # -------------------------------------------------------------------------
    # Summary / audit CSVs
    # -------------------------------------------------------------------------

    summary_out = summary_df.copy()
    summary_out["assignment_identity"] = "historical_raw_refno"
    summary_out["real_patient_identity"] = "folder||refno"
    summary_out["trainval_seed"] = DEFAULT_TRAINVAL_SEED
    summary_out["test_seed"] = DEFAULT_TEST_SEED
    summary_out["test_split_ratio"] = DEFAULT_TEST_SPLIT_RATIO

    write_csv_atomic(summary_out, output_dir / "split_summary.csv")
    write_csv_atomic(checks_df, output_dir / "split_checks.csv")
    write_csv_atomic(
        trainval_patients_df,
        output_dir / "patient_assignments_trainval.csv",
    )
    write_csv_atomic(
        heldout_patients_df,
        output_dir / "patient_assignments_heldout.csv",
    )

    restored_df = pd.DataFrame(generation_info["restored_assignments"])
    write_csv_atomic(
        restored_df,
        output_dir / "restored_fitzpatrick_images.csv",
    )

    # -------------------------------------------------------------------------
    # Manifest
    # -------------------------------------------------------------------------

    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Canonical corrected historical-preserved ENET split. "
            "Historical image assignments are reproduced using raw refno; "
            "real-patient counting/auditing uses folder||refno."
        ),
        "source_metadata": {
            "path": str(metadata_path.resolve()),
            "sha256": sha256_file(metadata_path),
            "n_images": EXPECTED_SOURCE_IMAGES,
            "n_real_patients_folder_refno": EXPECTED_SOURCE_REAL_PATIENTS,
        },
        "configuration": {
            "dataset": DEFAULT_DATASET,
            "n_folds": DEFAULT_N_FOLDS,
            "test_split_ratio": DEFAULT_TEST_SPLIT_RATIO,
            "trainval_seed": DEFAULT_TRAINVAL_SEED,
            "test_seed": DEFAULT_TEST_SEED,
            "historical_assignment_identity": "refno",
            "real_patient_identity": "folder||refno",
            "historical_heldout_before_restoration": (
                EXPECTED_HISTORICAL_HELDOUT_IMAGES
            ),
            "restored_fitzpatrick_images": EXPECTED_RESTORED_IMAGES,
        },
        "expected_final": {
            "calibration_images": EXPECTED_COUNTS["calibrate"][0],
            "calibration_real_patients": EXPECTED_COUNTS["calibrate"][1],
            "test_images": EXPECTED_COUNTS["test"][0],
            "test_real_patients": EXPECTED_COUNTS["test"][1],
        },
        "historical_easi_bin_counts": generation_info["historical_bin_counts"],
        "restored_assignments": generation_info["restored_assignments"],
        "generated_split_file_sha256": saved_files,
        "all_verification_checks_passed": True,
    }

    with (output_dir / "split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # -------------------------------------------------------------------------
    # Human-readable README
    # -------------------------------------------------------------------------

    readme = f"""CANONICAL ENET HISTORICAL-CORRECTED SPLITS
================================================

Source metadata
---------------
{metadata_path.resolve()}

Purpose
-------
These files preserve the historical ENET image assignments while
correcting real-patient identity and restoring three images whose Fitzpatrick
values were historically missing.

Historical assignment identity
------------------------------
raw numeric refno

This is used ONLY to reproduce the original train/validation and
calibration/test assignment.

Correct real-patient identity
-----------------------------
folder||refno

Use this identity for:
- patient counts
- leakage checks
- reporting patient numbers
- all future patient-level analyses

Final canonical split
---------------------
Development pool:
  {EXPECTED_TRAIN_IMAGES} images
  {EXPECTED_TRAIN_REAL_PATIENTS} real patients

Calibration:
  {EXPECTED_COUNTS["calibrate"][0]} images
  {EXPECTED_COUNTS["calibrate"][1]} real patients

Final test:
  {EXPECTED_COUNTS["test"][0]} images
  {EXPECTED_COUNTS["test"][1]} real patients

Restored Fitzpatrick images
---------------------------
DATA1 / 02109_wk04_2.jpg -> test
DATA1 / 03052_wk04.jpg   -> calibration
DATA1 / 05048_wk00.jpg   -> test

Important
---------
The old 1222-image held-out pool is split FIRST using the exact historical
seed-42 raw-refno stratified algorithm:
  351 calibration images
  871 test images

Only then are the 3 newly eligible Fitzpatrick images added back to the
partition containing their historical raw-refno group:
  +1 calibration
  +2 test

Final:
  352 calibration images
  873 test images

Files useful for collaborators
------------------------------
metadata_calibrate.csv
    Canonical calibration metadata. This is the file to share when someone
    needs the calibration-set image distribution (e.g. USER1).

metadata_test.csv
    Canonical final-test metadata.

patient_assignments_heldout.csv
    Patient-level calibration/test assignment using the correct
    folder||refno identity.

split_summary.csv
    Image counts, correct real-patient counts, and historical refno-group
    counts for every partition.

split_checks.csv
    Verification results. Every row should have passed=True.

split_manifest.json
    Reproducibility metadata and SHA256 hashes of the canonical split CSVs.

Verification status
-------------------
ALL CHECKS PASSED at generation time.
"""

    (output_dir / "README_SPLITS.txt").write_text(readme, encoding="utf-8")

    print("\nSaved files:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path.name}")


# =============================================================================
# OPTIONAL RE-READ VERIFICATION
# =============================================================================

def verify_saved_files(output_dir: Path) -> None:
    """
    Re-read the actual CSVs from disk and ensure saved contents still have the
    expected counts and no real-patient leakage.
    """
    print("\n" + "=" * 92)
    print("RE-READING SAVED FILES FOR FINAL DISK CHECK")
    print("=" * 92)

    saved = {}

    for fold_k in range(1, DEFAULT_N_FOLDS + 1):
        saved[f"train_fold_{fold_k}"] = pd.read_csv(
            output_dir / f"metadata_train_fold{fold_k}.csv"
        )
        saved[f"val_fold_{fold_k}"] = pd.read_csv(
            output_dir / f"metadata_val_fold{fold_k}.csv"
        )

    saved["calibrate"] = pd.read_csv(output_dir / "metadata_calibrate.csv")
    saved["test"] = pd.read_csv(output_dir / "metadata_test.csv")

    # Counts
    for key, (expected_images, expected_patients) in EXPECTED_COUNTS.items():
        df = add_patient_key(saved[key])

        if len(df) != expected_images:
            raise AssertionError(
                f"Disk check {key}: expected {expected_images} images, "
                f"found {len(df)}."
            )

        if df["patient_key"].nunique() != expected_patients:
            raise AssertionError(
                f"Disk check {key}: expected {expected_patients} real patients, "
                f"found {df['patient_key'].nunique()}."
            )

    # Leakage
    for fold_k in range(1, DEFAULT_N_FOLDS + 1):
        train_pts = set(
            add_patient_key(saved[f"train_fold_{fold_k}"])["patient_key"]
        )
        val_pts = set(
            add_patient_key(saved[f"val_fold_{fold_k}"])["patient_key"]
        )

        if train_pts & val_pts:
            raise AssertionError(
                f"Disk check fold {fold_k}: real-patient train/val leakage."
            )

    dev_df = pd.concat(
        [saved["train_fold_1"], saved["val_fold_1"]],
        ignore_index=True,
    )

    dev_pts = set(add_patient_key(dev_df)["patient_key"])
    cal_pts = set(add_patient_key(saved["calibrate"])["patient_key"])
    test_pts = set(add_patient_key(saved["test"])["patient_key"])

    if dev_pts & cal_pts:
        raise AssertionError("Disk check: development/calibration leakage.")

    if dev_pts & test_pts:
        raise AssertionError("Disk check: development/test leakage.")

    if cal_pts & test_pts:
        raise AssertionError("Disk check: calibration/test leakage.")

    print("FINAL DISK CHECK PASSED ")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    dataset = args.dataset

    if dataset != DEFAULT_DATASET:
        raise ValueError(
            f"This canonical reconstruction script is intentionally locked to "
            f"{DEFAULT_DATASET!r}. Received {dataset!r}."
        )

    metadata_path = (
        Path(args.metadata).expanduser().resolve()
        if args.metadata
        else project_root / "data" / dataset / "metadata_exc_nnunet.csv"
    )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (
            project_root
            / "data"
            / dataset
            / "metadata_folds_historical"
        )
    )

    print(f"Project root: {project_root}")
    print(f"Dataset:      {dataset}")
    print(f"Metadata:     {metadata_path}")
    print(f"Output:       {output_dir}")
    print()

    # Generate entirely in memory first.
    split_data, generation_info = generate_splits(metadata_path)

    # Verify BEFORE touching the canonical output directory.
    checks_df, summary_df = verify_splits(
        split_data,
        generation_info,
    )

    trainval_patients_df = make_trainval_patient_assignments(split_data)
    heldout_patients_df = make_heldout_patient_assignments(split_data)

    # Save only after all checks have passed.
    save_all(
        split_data=split_data,
        generation_info=generation_info,
        checks_df=checks_df,
        summary_df=summary_df,
        trainval_patients_df=trainval_patients_df,
        heldout_patients_df=heldout_patients_df,
        metadata_path=metadata_path,
        output_dir=output_dir,
        overwrite=args.overwrite,
    )

    # Re-read the actual files on disk and verify them once more.
    verify_saved_files(output_dir)

    print("\n" + "=" * 92)
    print("FINAL RESULT: PASS ")
    print("=" * 92)
    print("Canonical historical-corrected split generated, verified, and saved.")
    print()
    print("For USER1 / calibration-set analyses, use:")
    print(f"  {output_dir / 'metadata_calibrate.csv'}")
    print()
    print("Canonical test metadata:")
    print(f"  {output_dir / 'metadata_test.csv'}")
    print()
    print("Audit/reproducibility files are in the same directory.")
    print("=" * 92)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n" + "=" * 92, file=sys.stderr)
        print("FINAL RESULT: FAIL ", file=sys.stderr)
        print("=" * 92, file=sys.stderr)
        print(str(exc), file=sys.stderr)
        print("=" * 92, file=sys.stderr)
        raise