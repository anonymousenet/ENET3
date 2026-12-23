#!/usr/bin/env python3
"""
Recreate the exact historical ENET train/validation/calibration/test splits.

This script mirrors the split logic used by the training pipeline in
"historical_refno" mode for DATA1_DATA2_DATA3_20241110:

1. Training/development rows are split into 5 folds by RAW refno using the
   historical shuffled-group algorithm (NOT sklearn GroupKFold).
2. The currently eligible 1225-image held-out pool is reduced to the exact
   historical 1222-image pool by temporarily removing the three Fitzpatrick
   rows that were missing historically.
3. The historical calibration/test split is recreated on those 1222 images
   using raw refno + EASI-bin stratification + random seed 42.
4. The three restored images are then added back to the same partition as
   their refno, yielding the corrected canonical:
       calibration = 352 images
       final test  = 873 images
5. The generated CSVs are saved to a separate recreation folder and compared
   against metadata_folds_historical/. The frozen historical folder is never
   overwritten.

IMPORTANT:
    raw refno is deliberately used for SPLIT ASSIGNMENT because that is what
    reproduces the historical experiments. patient_key = folder||refno is also
    retained for auditing/counting true patients.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DATASET = "DATA1_DATA2_DATA3_20241110"
DEFAULT_N_FOLDS = 5
DEFAULT_TRAINVAL_SEED = 42
DEFAULT_TEST_SEED = 42
DEFAULT_CALIBRATION_RATIO = 0.25
DEFAULT_OUTPUT_DIRNAME = "metadata_folds"
HISTORICAL_DIRNAME = "metadata_folds_historical"

RESTORED_FILENAMES = {
    "02109_wk04_2.jpg",  # historical partition -> test
    "03052_wk04.jpg",    # historical partition -> calibration
    "05048_wk00.jpg",    # historical partition -> test
}


def add_patient_key_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the true dataset-specific patient identifier for auditing.

    Split assignment in historical mode still uses raw refno.
    """
    df = df.copy()

    if "patient_key" not in df.columns:
        if "folder" in df.columns and "refno" in df.columns:
            df["patient_key"] = (
                df["folder"].astype(str).str.strip()
                + "||"
                + df["refno"].astype(str).str.strip()
            )
        elif "refno" in df.columns:
            df["patient_key"] = df["refno"].astype(str).str.strip()
        else:
            raise ValueError("Missing required patient identifier column: refno")

    return df


def split_list(a, n, trainval_seed=42):
    """
    Historical train/validation fold assignment.

    This intentionally mirrors the training code:
        random.seed(trainval_seed)
        random.shuffle(a)
        split into n approximately equal chunks

    Each element of 'a' is one raw-refno dataframe.
    """
    random.seed(trainval_seed)
    random.shuffle(a)

    k, m = divmod(len(a), n)

    return [
        a[
            i * k + min(i, m):
            (i + 1) * k + min(i + 1, m)
        ]
        for i in range(n)
    ]


def stratified_calibration_split_dynamic(
    test_df,
    test_split_ratio=0.25,
    random_seed=42,
    grouping_col="refno",
):
    """
    Mirror the training pipeline's historical calibration/test split exactly.

    For historical reproduction, grouping_col MUST be "refno".
    """
    np.random.seed(random_seed)
    random.seed(random_seed)

    test_df = add_patient_key_if_missing(test_df)

    if grouping_col not in {"refno", "patient_key"}:
        raise ValueError(
            f"Unknown grouping_col={grouping_col!r}; "
            "expected 'refno' or 'patient_key'"
        )

    patient_col = grouping_col

    if "EASI_truth" not in test_df.columns:
        print(
            "WARNING: EASI_truth not found. "
            "Falling back to historical random grouped split."
        )

        test_patients = [
            x for _, x in test_df.groupby(patient_col)
        ]
        random.shuffle(test_patients)

        n_test_patients = len(test_patients)
        n_calibrate = int(test_split_ratio * n_test_patients)

        calibrate_patients = test_patients[:n_calibrate]
        final_test_patients = test_patients[n_calibrate:]

        final_test_df = (
            pd.concat(final_test_patients)
            if final_test_patients
            else pd.DataFrame()
        )
        calibrate_df = (
            pd.concat(calibrate_patients)
            if calibrate_patients
            else pd.DataFrame()
        )

        return final_test_df, calibrate_df

    # Historical behaviour: first EASI_truth per raw refno.
    patient_groups = (
        test_df.groupby(patient_col)
        .agg({"EASI_truth": "first"})
        .reset_index()
    )

    easi_values = patient_groups["EASI_truth"].values

    bins = [0, 3, 6, 9, float("inf")]
    bin_labels = ["0-2", "3-5", "6-8", "9-12"]

    patient_groups["easi_bin"] = pd.cut(
        easi_values,
        bins=bins,
        labels=bin_labels,
        right=False,
    )

    print("  Historical EASI distribution in held-out refno groups:")
    easi_dist = (
        patient_groups["easi_bin"]
        .value_counts()
        .sort_index()
    )

    for bin_name, count in easi_dist.items():
        print(
            f"    {bin_name}: {count} refno groups "
            f"({count / len(patient_groups) * 100:.1f}%)"
        )

    calibrate_keys = []
    test_keys = []

    for bin_name in bin_labels:
        bin_keys = patient_groups[
            patient_groups["easi_bin"] == bin_name
        ][patient_col].tolist()

        if len(bin_keys) == 0:
            continue

        # EXACT historical rule.
        n_calibrate = max(
            1,
            int(len(bin_keys) * test_split_ratio),
        )

        calibrate_bin_keys = random.sample(
            bin_keys,
            min(n_calibrate, len(bin_keys)),
        )

        test_bin_keys = [
            key for key in bin_keys
            if key not in calibrate_bin_keys
        ]

        calibrate_keys.extend(calibrate_bin_keys)
        test_keys.extend(test_bin_keys)

        print(
            f"    {bin_name}: "
            f"{len(calibrate_bin_keys)} -> calibration, "
            f"{len(test_bin_keys)} -> test"
        )

    calibrate_df = test_df[
        test_df[patient_col].isin(calibrate_keys)
    ].copy()

    final_test_df = test_df[
        test_df[patient_col].isin(test_keys)
    ].copy()

    return final_test_df, calibrate_df


def make_historical_folds(
    train_df: pd.DataFrame,
    n_folds: int,
    trainval_seed: int,
):
    """
    Recreate the exact historical 5 train/validation folds.

    IMPORTANT:
    This is NOT sklearn GroupKFold.
    It mirrors generate_dynamic_splits():
        train_patients = [x for _, x in train_df.groupby("refno")]
        folds = split_list(train_patients, n_folds, trainval_seed)
    """
    train_patients = [
        x for _, x in train_df.groupby("refno")
    ]

    folds = split_list(
        train_patients,
        n_folds,
        trainval_seed,
    )

    fold_data = {}

    for fold_idx in range(n_folds):
        val_patients = folds[fold_idx]

        train_patients_fold = []

        for i in range(n_folds):
            if i != fold_idx:
                train_patients_fold.extend(folds[i])

        fold_train_df = (
            pd.concat(train_patients_fold)
            if train_patients_fold
            else pd.DataFrame()
        )

        fold_val_df = (
            pd.concat(val_patients)
            if val_patients
            else pd.DataFrame()
        )

        fold_data[f"train_fold_{fold_idx + 1}"] = fold_train_df
        fold_data[f"val_fold_{fold_idx + 1}"] = fold_val_df

    return fold_data


def generate_exact_historical_splits(
    metadata_path: Path,
    n_folds: int = 5,
    calibration_ratio: float = 0.25,
    trainval_seed: int = 42,
    test_seed: int = 42,
):
    """Generate the historical folds plus corrected 352/873 held-out split."""
    print("\n" + "=" * 78)
    print("RECREATING EXACT HISTORICAL ENET SPLITS")
    print("=" * 78)
    print(f"Metadata:      {metadata_path}")
    print(f"Trainval seed: {trainval_seed}")
    print(f"Test seed:     {test_seed}")
    print("Split identity: raw refno (historical)")
    print("=" * 78)

    df = pd.read_csv(metadata_path)
    df = add_patient_key_if_missing(df)

    required = {
        "filename",
        "folder",
        "refno",
        "split",
        "Fitzpatrick",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Metadata missing required columns: {sorted(missing)}"
        )

    # Match generate_dynamic_splits() exactly.
    train_df = df[df["split"] == "train"].copy()

    test_df = df[
        (df["split"] == "test")
        & (df["Fitzpatrick"].notna())
        & (df["Fitzpatrick"].astype(str).str.strip() != "")
    ].copy()

    print(
        f"\nTraining/development: {len(train_df)} images, "
        f"{train_df['refno'].nunique()} historical refno groups, "
        f"{train_df['patient_key'].nunique()} real patients"
    )
    print(
        f"Eligible held-out:    {len(test_df)} images, "
        f"{test_df['refno'].nunique()} historical refno groups, "
        f"{test_df['patient_key'].nunique()} real patients"
    )

    # Dataset-specific sanity checks for the current canonical dataset.
    if metadata_path.parent.name == DEFAULT_DATASET:
        if len(train_df) != 4639:
            raise AssertionError(
                f"Expected 4639 training images, found {len(train_df)}."
            )
        if len(test_df) != 1225:
            raise AssertionError(
                f"Expected 1225 currently eligible held-out images, "
                f"found {len(test_df)}."
            )

    # ------------------------------------------------------------
    # EXACT historical calibration/test recreation
    # ------------------------------------------------------------
    old_test_df = test_df[
        ~test_df["filename"].isin(RESTORED_FILENAMES)
    ].copy()

    restored_df = test_df[
        test_df["filename"].isin(RESTORED_FILENAMES)
    ].copy()

    if len(old_test_df) != 1222:
        raise AssertionError(
            f"Expected exact historical pool of 1222 images, "
            f"found {len(old_test_df)}."
        )

    if len(restored_df) != 3:
        found = sorted(restored_df["filename"].astype(str).tolist())
        raise AssertionError(
            "Expected all 3 restored images. "
            f"Found {len(restored_df)}: {found}"
        )

    print("\nHistorical held-out reconstruction:")
    print("  Current eligible pool:       1225")
    print("  Temporarily remove restored:    3")
    print("  Historical split pool:       1222")

    final_test_df, calibrate_df = stratified_calibration_split_dynamic(
        old_test_df,
        test_split_ratio=calibration_ratio,
        random_seed=test_seed,
        grouping_col="refno",
    )

    if len(calibrate_df) != 351:
        raise AssertionError(
            f"Historical calibration should be 351 images before restoration; "
            f"got {len(calibrate_df)}."
        )

    if len(final_test_df) != 871:
        raise AssertionError(
            f"Historical test should be 871 images before restoration; "
            f"got {len(final_test_df)}."
        )

    # Add restored images back to their refno's historical partition.
    cal_refnos = set(calibrate_df["refno"])
    test_refnos = set(final_test_df["refno"])

    if cal_refnos & test_refnos:
        raise AssertionError(
            "Historical raw-refno assignment overlaps between "
            "calibration and test."
        )

    restored_cal = restored_df[
        restored_df["refno"].isin(cal_refnos)
    ].copy()

    restored_test = restored_df[
        restored_df["refno"].isin(test_refnos)
    ].copy()

    assigned_restored = set(
        pd.concat(
            [restored_cal, restored_test],
            ignore_index=True,
        )["filename"].astype(str)
    )

    if assigned_restored != RESTORED_FILENAMES:
        raise AssertionError(
            "Not all restored images could be assigned from their "
            "historical refno partition.\n"
            f"Assigned: {sorted(assigned_restored)}"
        )

    calibrate_df = pd.concat(
        [calibrate_df, restored_cal],
        ignore_index=True,
    )

    final_test_df = pd.concat(
        [final_test_df, restored_test],
        ignore_index=True,
    )

    if len(calibrate_df) != 352:
        raise AssertionError(
            f"Corrected calibration MUST contain 352 images; "
            f"got {len(calibrate_df)}."
        )

    if len(final_test_df) != 873:
        raise AssertionError(
            f"Corrected final test MUST contain 873 images; "
            f"got {len(final_test_df)}."
        )

    if calibrate_df["filename"].astype(str).nunique() != 352:
        raise AssertionError(
            "Calibration does not contain 352 unique filenames."
        )

    if final_test_df["filename"].astype(str).nunique() != 873:
        raise AssertionError(
            "Final test does not contain 873 unique filenames."
        )

    if set(calibrate_df["filename"].astype(str)) & set(
        final_test_df["filename"].astype(str)
    ):
        raise AssertionError(
            "Calibration and final test contain overlapping filenames."
        )

    print("\nCorrected canonical held-out split recreated:")
    print(
        f"  Calibration: {len(calibrate_df)} images, "
        f"{calibrate_df['patient_key'].nunique()} real patients"
    )
    print(
        f"  Final test:  {len(final_test_df)} images, "
        f"{final_test_df['patient_key'].nunique()} real patients"
    )

    print("\nRestored images:")
    for filename in sorted(RESTORED_FILENAMES):
        where = (
            "calibration"
            if filename in set(
                restored_cal["filename"].astype(str)
            )
            else "test"
        )
        print(f"  {filename:<22} -> {where}")

    # ------------------------------------------------------------
    # EXACT historical train/validation folds
    # ------------------------------------------------------------
    fold_data = make_historical_folds(
        train_df=train_df,
        n_folds=n_folds,
        trainval_seed=trainval_seed,
    )

    print("\nHistorical train/validation folds:")
    for fold_idx in range(1, n_folds + 1):
        tr = fold_data[f"train_fold_{fold_idx}"]
        va = fold_data[f"val_fold_{fold_idx}"]

        print(
            f"  Fold {fold_idx}: "
            f"train={len(tr)} images / "
            f"{tr['refno'].nunique()} refno groups / "
            f"{tr['patient_key'].nunique()} real patients; "
            f"val={len(va)} images / "
            f"{va['refno'].nunique()} refno groups / "
            f"{va['patient_key'].nunique()} real patients"
        )

    fold_data["calibrate"] = calibrate_df
    fold_data["test"] = final_test_df

    return fold_data


def save_splits(
    split_data: dict,
    output_dir: Path,
    n_folds: int,
    overwrite: bool,
):
    """Save exactly the historical metadata filenames."""
    if output_dir.name == HISTORICAL_DIRNAME:
        raise ValueError(
            "REFUSING to write into metadata_folds_historical/. "
            "That directory is the frozen canonical source of truth."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    expected_names = [
        "metadata_calibrate.csv",
        "metadata_test.csv",
        *[
            f"metadata_train_fold{i}.csv"
            for i in range(1, n_folds + 1)
        ],
        *[
            f"metadata_val_fold{i}.csv"
            for i in range(1, n_folds + 1)
        ],
    ]

    existing = [
        output_dir / name
        for name in expected_names
        if (output_dir / name).exists()
    ]

    if existing and not overwrite:
        raise FileExistsError(
            f"{output_dir} already contains recreated split files.\n"
            "Rerun with --overwrite to replace ONLY the recreated copies."
        )

    for fold_idx in range(1, n_folds + 1):
        split_data[f"train_fold_{fold_idx}"].to_csv(
            output_dir / f"metadata_train_fold{fold_idx}.csv",
            index=False,
        )
        split_data[f"val_fold_{fold_idx}"].to_csv(
            output_dir / f"metadata_val_fold{fold_idx}.csv",
            index=False,
        )

    split_data["calibrate"].to_csv(
        output_dir / "metadata_calibrate.csv",
        index=False,
    )

    split_data["test"].to_csv(
        output_dir / "metadata_test.csv",
        index=False,
    )

    print(f"\nSaved recreated files to:\n  {output_dir}")


def compare_one_csv(
    recreated_path: Path,
    historical_path: Path,
):
    """
    Compare row count, exact filename set, and filename row order.

    The split membership is identical if filename sets match.
    Exact order matching is also reported because row order can matter for
    strict reproducibility checks.
    """
    recreated = pd.read_csv(recreated_path)
    historical = pd.read_csv(historical_path)

    if "filename" not in recreated.columns:
        raise ValueError(
            f"Missing filename column: {recreated_path}"
        )

    if "filename" not in historical.columns:
        raise ValueError(
            f"Missing filename column: {historical_path}"
        )

    r_list = recreated["filename"].astype(str).tolist()
    h_list = historical["filename"].astype(str).tolist()

    r_set = set(r_list)
    h_set = set(h_list)

    return {
        "recreated_n": len(recreated),
        "historical_n": len(historical),
        "same_n": len(recreated) == len(historical),
        "same_filename_set": r_set == h_set,
        "same_filename_order": r_list == h_list,
        "only_recreated": sorted(r_set - h_set),
        "only_historical": sorted(h_set - r_set),
    }


def compare_to_frozen_historical(
    recreated_dir: Path,
    historical_dir: Path,
    n_folds: int,
):
    """Require every recreated split to match the frozen historical split."""
    print("\n" + "=" * 78)
    print("VERIFYING AGAINST FROZEN metadata_folds_historical/")
    print("=" * 78)

    filenames = [
        "metadata_calibrate.csv",
        "metadata_test.csv",
    ]

    for fold_idx in range(1, n_folds + 1):
        filenames.append(
            f"metadata_train_fold{fold_idx}.csv"
        )
        filenames.append(
            f"metadata_val_fold{fold_idx}.csv"
        )

    failures = []

    for filename in filenames:
        recreated_path = recreated_dir / filename
        historical_path = historical_dir / filename

        if not recreated_path.is_file():
            failures.append(
                f"{filename}: recreated file missing"
            )
            continue

        if not historical_path.is_file():
            failures.append(
                f"{filename}: frozen historical file missing"
            )
            continue

        result = compare_one_csv(
            recreated_path,
            historical_path,
        )

        set_status = (
            "PASS"
            if result["same_filename_set"]
            else "FAIL"
        )

        order_status = (
            "PASS"
            if result["same_filename_order"]
            else "DIFF"
        )

        print(
            f"{filename:<30} "
            f"n={result['recreated_n']:<5} "
            f"set={set_status:<4} "
            f"order={order_status}"
        )

        if not result["same_filename_set"]:
            failures.append(
                f"{filename}: filename set differs; "
                f"only recreated={len(result['only_recreated'])}, "
                f"only historical={len(result['only_historical'])}"
            )

            if result["only_recreated"]:
                print(
                    "    only recreated examples:",
                    result["only_recreated"][:5],
                )

            if result["only_historical"]:
                print(
                    "    only historical examples:",
                    result["only_historical"][:5],
                )

    print("=" * 78)

    if failures:
        print("HISTORICAL SPLIT REPRODUCTION: FAIL")
        for failure in failures:
            print(f"  - {failure}")
        raise RuntimeError(
            "Recreated split membership is not identical to "
            "metadata_folds_historical/."
        )

    print(
        "HISTORICAL SPLIT REPRODUCTION: PASS "
        "(all filename sets identical)"
    )
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Recreate and verify the exact historical ENET split "
            "used by the training pipeline."
        )
    )

    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Dataset (default: {DEFAULT_DATASET})",
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help=(
            "Input metadata. Default: "
            "data/<dataset>/metadata_exc_nnunet.csv"
        ),
    )

    parser.add_argument(
        "--output-dirname",
        default=DEFAULT_OUTPUT_DIRNAME,
        help=(
            "Recreated output folder inside the dataset directory "
            f"(default: {DEFAULT_OUTPUT_DIRNAME})"
        ),
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=DEFAULT_N_FOLDS,
    )

    parser.add_argument(
        "--calibration-ratio",
        type=float,
        default=DEFAULT_CALIBRATION_RATIO,
    )

    parser.add_argument(
        "--trainval-seed",
        type=int,
        default=DEFAULT_TRAINVAL_SEED,
    )

    parser.add_argument(
        "--test-seed",
        type=int,
        default=DEFAULT_TEST_SEED,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite existing files only in the recreated output "
            "directory."
        ),
    )

    parser.add_argument(
        "--no-verify",
        action="store_true",
        help=(
            "Do not compare recreated files against "
            "metadata_folds_historical/. Verification is ON by default."
        ),
    )

    args = parser.parse_args()

    metadata_path = (
        args.metadata
        if args.metadata is not None
        else Path("data")
        / args.dataset
        / "metadata_exc_nnunet.csv"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata not found:\n  {metadata_path}"
        )

    dataset_dir = metadata_path.parent

    output_dir = (
        dataset_dir
        / args.output_dirname
    )

    historical_dir = (
        dataset_dir
        / HISTORICAL_DIRNAME
    )

    if output_dir.resolve() == historical_dir.resolve():
        raise ValueError(
            "Output directory cannot be metadata_folds_historical/. "
            "The frozen canonical split must remain untouched."
        )

    split_data = generate_exact_historical_splits(
        metadata_path=metadata_path,
        n_folds=args.n_folds,
        calibration_ratio=args.calibration_ratio,
        trainval_seed=args.trainval_seed,
        test_seed=args.test_seed,
    )

    save_splits(
        split_data=split_data,
        output_dir=output_dir,
        n_folds=args.n_folds,
        overwrite=args.overwrite,
    )

    if not args.no_verify:
        if not historical_dir.is_dir():
            raise FileNotFoundError(
                "Frozen historical directory not found:\n"
                f"  {historical_dir}"
            )

        compare_to_frozen_historical(
            recreated_dir=output_dir,
            historical_dir=historical_dir,
            n_folds=args.n_folds,
        )

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())