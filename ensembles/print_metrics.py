#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULTS = {
    "img_type": "raw",
    "augmentation": "standardaug",
    "base_model": "ascorad",
    "num_fc": "1fc",
    "dropout_type": "doubledrop",
    "optimizer_type": "AdamW",
    "lr": 1e-4,
    "lr_scheduler": "noschedule",
    "weight_decay": 1e-4,
    "batch_size": 32,
    "loss_fn": "CE",
    "dataset": "DATA1_DATAA_DATAB_20241110",
}

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
EXPECTED_TEST_N = 873


def _sci_token(prefix: str, x: float) -> str:
    s = (
        f"{x:.0e}"
        .replace("e-0", "e-")
        .replace("e+0", "e+")
        .replace("e+", "e")
    )
    if "e-" in s:
        base, exp = s.split("e-")
        return f"{prefix}{base}em{exp}"
    if "e" in s:
        base, exp = s.split("e")
        return f"{prefix}{base}ep{exp}"
    return f"{prefix}{s}"


def normalize_experiment_name(base_exp_name: str) -> str:
    toks = base_exp_name.strip().split("_")

    img_type = next(
        (t for t in toks if t in {"raw", "nnseg"}),
        DEFAULTS["img_type"]
    )

    augmentation = next(
        (t for t in toks if t in {"standardaug", "reducedaug"}),
        DEFAULTS["augmentation"]
    )

    base_model = next(
        (t for t in toks if t in {
            "ascorad",
            "mobilenetv3large",
            "efficientnetv2s"
        }),
        DEFAULTS["base_model"]
    )

    num_fc = next(
        (t for t in toks if t in {"1fc", "2fc", "3fc"}),
        DEFAULTS["num_fc"]
    )

    dropout_type = next(
        (t for t in toks if t in {"doubledrop", "drop", "nodrop"}),
        DEFAULTS["dropout_type"]
    )

    optimizer_type = next(
        (t for t in toks if t in {"Adam", "AdamW", "Lion"}),
        DEFAULTS["optimizer_type"]
    )

    lr_tok = (
        next((t for t in toks if t.startswith("lr")), None)
        or _sci_token("lr", DEFAULTS["lr"])
    )

    lr_scheduler = next(
        (t for t in toks if t in {"noschedule"}),
        DEFAULTS["lr_scheduler"]
    )

    wd_tok = (
        next((t for t in toks if t.startswith("wd")), None)
        or _sci_token("wd", DEFAULTS["weight_decay"])
    )

    bs_tok = (
        next((t for t in toks if t.startswith("bs")), None)
        or f"bs{DEFAULTS['batch_size']}"
    )

    loss_fn = next(
        (t for t in toks if t in {"CE", "CDWCE"}),
        DEFAULTS["loss_fn"]
    )

    # Optional EASI variant, e.g. easi4, easi3, easi2...
    easi_tok = next(
        (
            t for t in toks
            if t.lower().startswith("easi")
            and t.lower() != "ensemble"
        ),
        None
    )

    parts = [
        img_type,
        augmentation,
        base_model,
        num_fc,
        dropout_type,
        optimizer_type,
        lr_tok,
        lr_scheduler,
        wd_tok,
        bs_tok,
        loss_fn,
    ]

    # Only add EASI token when the experiment contains one
    if easi_tok is not None:
        parts.append(easi_tok)

    parts.append("ensemble")

    return "_".join(parts)

def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    if pred.size == 0 or target.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def mean_sd_se(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    if x.size == 1:
        return mean, np.nan, np.nan
    sd = float(np.std(x, ddof=1))
    se = float(sd / np.sqrt(x.size))
    return mean, sd, se


def _fmt(x):
    return f"{x:.6f}" if pd.notna(x) and np.isfinite(x) else "NA"


def load_and_validate_frozen_test(dataset: str) -> pd.DataFrame:
    frozen_path = Path(
        "data",
        dataset,
        "metadata_folds_historical",
        "metadata_test.csv",
    )

    if not frozen_path.is_file():
        raise FileNotFoundError(f"Frozen test metadata not found:\n  {frozen_path}")

    frozen = pd.read_csv(frozen_path).copy()

    required = {"filename", "EASI_truth", "Fitzpatrick"}
    missing = required - set(frozen.columns)
    if missing:
        raise ValueError(f"Frozen test metadata is missing columns: {sorted(missing)}")

    if len(frozen) != EXPECTED_TEST_N:
        raise AssertionError(f"Expected {EXPECTED_TEST_N} frozen test rows, got {len(frozen)}")

    frozen["filename"] = frozen["filename"].astype(str)
    if frozen["filename"].nunique() != EXPECTED_TEST_N:
        raise AssertionError("Frozen test metadata does not contain 873 unique filenames.")

    frozen["EASI_truth"] = pd.to_numeric(frozen["EASI_truth"], errors="raise")
    frozen["Fitzpatrick"] = frozen["Fitzpatrick"].astype(str).str.strip().str.upper()

    valid_fitz = {"I", "II", "III", "IV", "V", "VI"}
    invalid_fitz = sorted(set(frozen["Fitzpatrick"]) - valid_fitz)
    if invalid_fitz:
        raise ValueError(f"Unexpected Fitzpatrick values in frozen test metadata: {invalid_fitz}")

    return frozen


def load_metrics_file(metrics_csv: Path) -> pd.DataFrame:
    metrics = pd.read_csv(metrics_csv).copy()
    required = {"metric_type", "metric_name", "value"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(
            f"Unexpected metrics format in {metrics_csv}.\n"
            f"Required columns: {sorted(required)}\n"
            f"Found columns: {list(metrics.columns)}"
        )

    metrics["metric_type"] = metrics["metric_type"].astype(str).str.strip()
    metrics["metric_name"] = metrics["metric_name"].astype(str).str.strip()
    metrics["value"] = pd.to_numeric(metrics["value"], errors="coerce")
    return metrics


def get_metric_value(metrics_df: pd.DataFrame, metric_name: str):
    hit = metrics_df.loc[metrics_df["metric_name"] == metric_name, "value"]
    if hit.empty:
        return np.nan
    return float(hit.iloc[0])


def load_seed_predictions(exp_name: str, dataset: str, seed: int, frozen_test: pd.DataFrame):
    run_dir = Path(
        "res",
        "train",
        "pred",
        exp_name,
        dataset,
        f"run_0001_m{seed}",
    )

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Canonical seed run directory not found:\n  {run_dir}")

    output_filename = f"{exp_name}_{dataset}"
    predictions_csv = run_dir / f"{output_filename}_ensemble_predictions.csv"
    metrics_csv = run_dir / f"{output_filename}_ensemble_metrics.csv"

    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Canonical predictions file not found:\n  {predictions_csv}")
    if not metrics_csv.is_file():
        raise FileNotFoundError(f"Canonical metrics file not found:\n  {metrics_csv}")

    df = pd.read_csv(predictions_csv).copy()

    required = {"filename", "easi_target", "easi_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{predictions_csv} is missing columns: {sorted(missing)}")

    if len(df) != EXPECTED_TEST_N:
        raise AssertionError(f"m{seed}: expected {EXPECTED_TEST_N} predictions, got {len(df)}")

    df["filename"] = df["filename"].astype(str)
    if df["filename"].nunique() != EXPECTED_TEST_N:
        raise AssertionError(f"m{seed}: prediction CSV contains duplicate filenames.")

    frozen_filenames = set(frozen_test["filename"])
    prediction_filenames = set(df["filename"])
    if prediction_filenames != frozen_filenames:
        raise AssertionError(
            f"m{seed}: prediction filename set does not exactly match the frozen 873-image test set.\n"
            f"  only predictions: {len(prediction_filenames - frozen_filenames)}\n"
            f"  only frozen test: {len(frozen_filenames - prediction_filenames)}"
        )

    truth_map = pd.Series(
        frozen_test["EASI_truth"].to_numpy(dtype=float),
        index=frozen_test["filename"],
    )
    pred_targets = pd.Series(
        pd.to_numeric(df["easi_target"], errors="raise").to_numpy(dtype=float),
        index=df["filename"],
    )
    expected_targets = truth_map.loc[pred_targets.index]

    if not np.allclose(
        pred_targets.to_numpy(dtype=float),
        expected_targets.to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise AssertionError(f"m{seed}: easi_target values do not match frozen EASI_truth by filename.")

    fitz_map = frozen_test.set_index("filename")["Fitzpatrick"]
    df["Fitzpatrick_canonical"] = fitz_map.loc[df["filename"]].to_numpy()

    return df, predictions_csv, metrics_csv


def check_metrics_consistency(
    metrics_csv: Path,
    overall_rmse: float,
    fitz_i_iii_rmse: float,
    fitz_iv_vi_rmse: float,
    seed: int,
    atol: float = 1e-4,
):
    metrics = load_metrics_file(metrics_csv)

    checks = {
        "ensemble_easi_rmse": overall_rmse,
        "ensemble_easi_rmse_fitzpatrick_I_III": fitz_i_iii_rmse,
        "ensemble_easi_rmse_fitzpatrick_IV_VI": fitz_iv_vi_rmse,
    }

    for metric_name, recomputed in checks.items():
        stored = get_metric_value(metrics, metric_name)
        if np.isnan(stored):
            continue
        if not np.isclose(stored, recomputed, atol=atol, rtol=0.0):
            raise AssertionError(
                f"m{seed}: metrics/predictions mismatch for {metric_name}: "
                f"stored={stored:.12f}, recomputed={recomputed:.12f}"
            )


def analyze_seed(exp_name: str, dataset: str, seed: int, frozen_test: pd.DataFrame) -> dict:
    df, predictions_csv, metrics_csv = load_seed_predictions(
        exp_name=exp_name,
        dataset=dataset,
        seed=seed,
        frozen_test=frozen_test,
    )

    target = pd.to_numeric(df["easi_target"], errors="raise").to_numpy(dtype=float)
    pred = pd.to_numeric(df["easi_pred"], errors="raise").to_numpy(dtype=float)
    fitz = df["Fitzpatrick_canonical"].astype(str)

    mask_i_iii = fitz.isin(["I", "II", "III"]).to_numpy()
    mask_iv_vi = fitz.isin(["IV", "V", "VI"]).to_numpy()
    mask_9_12 = (target >= 9) & (target <= 12)

    result = {
        "seed": seed,
        "n": len(df),
        "n_fitz_I_III": int(mask_i_iii.sum()),
        "n_fitz_IV_VI": int(mask_iv_vi.sum()),
        "n_easi_9_12": int(mask_9_12.sum()),
        "overall_rmse": rmse(pred, target),
        "fitz_I_III_rmse": rmse(pred[mask_i_iii], target[mask_i_iii]),
        "fitz_IV_VI_rmse": rmse(pred[mask_iv_vi], target[mask_iv_vi]),
        "easi_9_12_rmse": rmse(pred[mask_9_12], target[mask_9_12]),
        "predictions_csv": str(predictions_csv),
        "metrics_csv": str(metrics_csv),
    }

    check_metrics_consistency(
        metrics_csv=metrics_csv,
        overall_rmse=result["overall_rmse"],
        fitz_i_iii_rmse=result["fitz_I_III_rmse"],
        fitz_iv_vi_rmse=result["fitz_IV_VI_rmse"],
        seed=seed,
    )

    return result


def analyze_experiment(user_exp_name: str, dataset: str, seeds: list[int], save_csv: bool = True):
    exp_name = normalize_experiment_name(user_exp_name)
    frozen_test = load_and_validate_frozen_test(dataset)

    print("\n" + "=" * 88)
    print("CANONICAL ENET SEED ANALYSIS")
    print("=" * 88)
    print(f"Experiment input:     {user_exp_name}")
    print(f"Experiment canonical: {exp_name}")
    print(f"Dataset:              {dataset}")
    print(f"Seeds:                {', '.join('m' + str(s) for s in seeds)}")
    print(f"Frozen test:          {len(frozen_test)} images ({frozen_test['filename'].nunique()} unique filenames)")
    print("=" * 88)

    seed_results = []

    for seed in seeds:
        print(f"\nChecking m{seed}...")
        result = analyze_seed(
            exp_name=exp_name,
            dataset=dataset,
            seed=seed,
            frozen_test=frozen_test,
        )
        seed_results.append(result)

        print(f"  Overall RMSE:      {result['overall_rmse']:.6f}")
        print(f"  Fitz I-III RMSE:   {result['fitz_I_III_rmse']:.6f} (n={result['n_fitz_I_III']})")
        print(f"  Fitz IV-VI RMSE:   {result['fitz_IV_VI_rmse']:.6f} (n={result['n_fitz_IV_VI']})")
        print(f"  EASI 9-12 RMSE:    {result['easi_9_12_rmse']:.6f} (n={result['n_easi_9_12']})")
        print("  Frozen 873-image filename/target checks: PASS")
        print("  Metrics CSV consistency check:           PASS")

    results_df = pd.DataFrame(seed_results)

    metric_columns = [
        ("Overall", "overall_rmse"),
        ("Fitz I-III", "fitz_I_III_rmse"),
        ("Fitz IV-VI", "fitz_IV_VI_rmse"),
        ("EASI 9-12", "easi_9_12_rmse"),
    ]

    aggregate_rows = []
    for label, column in metric_columns:
        mean, sd, se = mean_sd_se(results_df[column].to_numpy(dtype=float))
        aggregate_rows.append({
            "metric": label,
            "mean": mean,
            "sd": sd,
            "se": se,
            "n_seeds": int(np.isfinite(results_df[column].to_numpy(dtype=float)).sum()),
        })

    aggregate_df = pd.DataFrame(aggregate_rows)

    print("\n" + "=" * 88)
    print("PER-SEED ENSEMBLE RMSE")
    print("=" * 88)

    header = (
        f"{'Seed':<8}"
        f"{'Overall':>14}"
        f"{'Fitz I-III':>16}"
        f"{'Fitz IV-VI':>16}"
        f"{'EASI 9-12':>16}"
    )
    print(header)
    print("-" * len(header))

    for _, row in results_df.iterrows():
        print(
            f"{('m' + str(int(row['seed']))):<8}"
            f"{row['overall_rmse']:>14.6f}"
            f"{row['fitz_I_III_rmse']:>16.6f}"
            f"{row['fitz_IV_VI_rmse']:>16.6f}"
            f"{row['easi_9_12_rmse']:>16.6f}"
        )

    print("\n" + "=" * 88)
    print("MEAN ± SE ACROSS MODEL SEEDS")
    print("=" * 88)

    for _, row in aggregate_df.iterrows():
        print(
            f"{row['metric']:<16}: "
            f"{_fmt(row['mean'])} ± {_fmt(row['se'])} "
            f"(SD={_fmt(row['sd'])}, n={int(row['n_seeds'])})"
        )

    if save_csv:
        base_dir = Path("res", "train", "pred", exp_name, dataset)
        seed_tag = "_".join(f"m{s}" for s in seeds)

        per_seed_path = base_dir / f"canonical_seed_rmse_{seed_tag}.csv"
        aggregate_path = base_dir / f"canonical_seed_rmse_summary_{seed_tag}.csv"

        results_df.to_csv(per_seed_path, index=False)
        aggregate_df.to_csv(aggregate_path, index=False)

        print("\nSaved:")
        print(f"  {per_seed_path}")
        print(f"  {aggregate_path}")

    print("\nIMPORTANT:")
    print("  Mean ± SE above is calculated from the separate seed-level ensemble RMSEs.")
    print("  It is NOT mean_easi_rmse/se_easi_rmse from one seed's metrics CSV, which")
    print("  summarizes the five fold models within that seed.")

    return results_df, aggregate_df


def main():
    parser = argparse.ArgumentParser(
        description="Analyze canonical ENET ensemble predictions across model seeds m42-m46."
    )

    parser.add_argument(
        "experiment_name",
        type=str,
        help=(
            "Short or full experiment name, e.g. "
            "'nnseg_ascorad_1fc_doubledrop_AdamW_CE' or the full canonical name."
        ),
    )

    parser.add_argument(
        "--dataset",
        default=DEFAULTS["dataset"],
        help=f"Dataset name (default: {DEFAULTS['dataset']})",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Model seeds to analyze (default: 42 43 44 45 46)",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print results without writing summary CSV files.",
    )

    args = parser.parse_args()

    analyze_experiment(
        user_exp_name=args.experiment_name,
        dataset=args.dataset,
        seeds=args.seeds,
        save_csv=not args.no_save,
    )


if __name__ == "__main__":
    main()