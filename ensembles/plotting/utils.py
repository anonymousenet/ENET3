"""Shared metrics, calibration and plotting helpers."""

import ast
import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_DATASET = "DATA1_DATA2_DATA3_20241110"
FIXED_XLIM = (1.39, 1.84)
SEEDS = range(42, 47)
METRIC = "ensemble_easi_rmse"
MANIFEST = "ensemble_temperature_scaling_manifest.json"
ALL_SKIN_COLOR = "#8ecae6"
LIGHT_SKIN_COLOR = "#ddb892"
DARK_SKIN_COLOR = "#a66a2c"
LABEL_MAPS = {
    "Input": {"raw": "Raw", "nnseg": "Segmented"},
    "Backbone": {"efficientnetv2s": "EfficientNet-V2S", "ascorad": "EfficientNet-B0",
                 "mobilenetv3large": "MobileNetV3-L"},
    "Head": {f"{k}fc": f"{k}FC" for k in range(1, 4)},
    "Dropout": {"drop": "Dropout", "doubledrop": "Double Dropout", "nodrop": "No Dropout"},
    "Optim": {name: name for name in ("Adam", "AdamW", "Lion")},
}


def read_csv_checked(path, **read_csv_kwargs):
    """Read a CSV with a useful error for a missing or malformed file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    try:
        return pd.read_csv(path, **read_csv_kwargs)
    except Exception as exc:
        raise RuntimeError(f"Could not read CSV: {path}\n{exc}") from exc


def resolve_path(root, path):
    """Resolve an input or output path relative to the project root."""
    root, path = Path(root), Path(path).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def require_columns(df, columns, path):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def require_new_outputs(paths):
    """Refuse a run before writing if any intended output already exists."""
    existing = [Path(path) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(f"Output already exists: {existing[:3]}")


def compare_arrays(actual, expected, label, atol):
    """Check finite, identically shaped arrays and return the maximum error."""
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()):
        raise ValueError(f"{label}: non-finite values or incompatible shapes "
                         f"{actual.shape}, {expected.shape}")
    difference = float(np.max(np.abs(actual - expected)))
    if difference > atol:
        raise ValueError(f"{label}: max difference {difference:.8f} > {atol:.8f}")
    return difference


def parse_logits(cell, path, filename, column, shape=(7, 4)):
    """Parse one saved model-logit cell, including older Python-list CSVs."""
    try:
        if isinstance(cell, str):
            try:
                cell = json.loads(cell)
            except json.JSONDecodeError:
                cell = ast.literal_eval(cell)
        logits = np.asarray(cell, dtype=np.float64)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ValueError(f"{path}: invalid {column} for {filename}") from exc
    if logits.shape != shape or not np.isfinite(logits).all():
        raise ValueError(f"{path}: {filename}/{column}, expected finite {shape}, got {logits.shape}")
    return logits


def softmax(logits):
    logits = np.asarray(logits, np.float64)
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp_logits / exp_logits.sum(axis=-1, keepdims=True)


def normalize_fitzpatrick_type(value):
    """Return a single Fitzpatrick type as a Roman numeral, or Unknown."""
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip().upper()
    for token in ("FITZPATRICK", "TYPE", "SKIN", "PHOTOTYPE"):
        text = text.replace(token, "")
    text = text.strip()
    mapping = {
        "1": "I", "1.0": "I", "I": "I",
        "2": "II", "2.0": "II", "II": "II",
        "3": "III", "3.0": "III", "III": "III",
        "4": "IV", "4.0": "IV", "IV": "IV",
        "5": "V", "5.0": "V", "V": "V",
        "6": "VI", "6.0": "VI", "VI": "VI",
    }
    return mapping.get(text, "Unknown")


def read_metric_values(path):
    df = pd.read_csv(path)
    if not {"metric_name", "value"}.issubset(df.columns):
        df = pd.read_csv(path, header=None)
        if df.shape[1] < 3:
            raise ValueError(f"Unrecognised metrics format: {path}")
        df = df.iloc[:, :3].set_axis(["score", "metric_name", "value"], axis=1)
        df = df.loc[df["score"].astype(str).str.lower() == "easi"]
    values = pd.to_numeric(df["value"], errors="coerce")
    return values.set_axis(df["metric_name"]).groupby(level=0, sort=False).agg(lambda x: x.iloc[0])


def experiment_labels(exp, reverse=False):
    parts = exp.split("_")
    if reverse:
        parts.reverse()
    return {field: next((mapping[p] for p in parts if p in mapping), "")
            for field, mapping in LABEL_MAPS.items()}


def compact_labels(experiments, parser=experiment_labels):
    labels = experiments.map(parser).apply(pd.Series)[["Backbone", "Head", "Dropout", "Optim"]]
    return labels.rename(columns={"Dropout": "Drop"}).replace({
        "Backbone": {"EfficientNet-V2S": "EffNet-V2S", "EfficientNet-B0": "EffNet-B0",
                     "MobileNetV3-L": "MNetV3-L"},
        "Drop": {"Dropout": "1x", "Double Dropout": "2x", "No Dropout": "None"},
    })


def format_mean_se(mean, se):
    return " ± ".join(f"{v:.4f}" if np.isfinite(v) else "NA" for v in (mean, se))


def rmse(y_true, y_pred):
    """Root mean squared error for aligned numeric arrays."""
    truth, prediction = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean(np.square(truth - prediction))))


def sha256_file(path):
    """Hash a file without loading it all into memory."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def setup_rmse_axis(ax, n_rows):
    for y in range(n_rows):
        ax.axhline(y, color="0.94", linewidth=1, zorder=0)
    ax.grid(axis="x", linestyle="--", alpha=0.30)
    ax.set_axisbelow(True)


def finish_rmse_axis(ax, labels, x_values, xlim=None, bold_labels=False):
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=17, fontweight="bold" if bold_labels else "normal")
    ax.set_xlabel("RMSE", fontsize=17)
    ax.tick_params(axis="x", labelsize=17)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if xlim is None:
        xmin, xmax = min(x_values), max(x_values)
        pad = max(0.02, (xmax - xmin) * 0.10 if xmax > xmin else 0.05)
        xlim = (xmin - pad, xmax + pad)
    ax.set_xlim(xlim)
    ax.set_ylim(-0.7, len(labels) - 0.3)


def save_figure(fig, out, formats=("png", "svg"), *, dpi=300, facecolor=None,
                print_saved=False, close=True):
    paths = []
    for ext in formats:
        path = Path(out).with_suffix(f".{ext}")
        options = {"dpi": dpi, "bbox_inches": "tight"}
        if facecolor is not None:
            options["facecolor"] = facecolor
        fig.savefig(path, **options)
        paths.append(path)
        if print_saved:
            print("Saved:", path, flush=True)
    if close:
        plt.close(fig)
    return paths


save_png_svg = save_figure


def run_name(seed):
    return f"run_0001_m{seed}"


def verify_run(exp_dir, experiment, dataset, seed):
    run = Path(exp_dir) / run_name(seed)
    prefix = f"{experiment}_{dataset}_ensemble"
    metrics = run / f"{prefix}_metrics.csv"
    predictions = run / f"{prefix}_predictions.csv"
    manifest_file = run / MANIFEST
    for path in (metrics, predictions, manifest_file):
        if not path.is_file():
            raise FileNotFoundError(path)

    # The original m42 migration and later seed migrations use different keys.
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected = {"experiment": experiment, "dataset": dataset}
    if manifest.get("migration") == "temperature_scaled_fivecnn_ensemble_v1":
        expected.update(seed=seed, n_test=873, n_calibration=352)
        source_rmse = manifest.get("calibrated_rmse")
    elif manifest.get("migration_type") == "legacy_canonical_csv_replaced_with_temperature_scaled_ensemble":
        expected.update(model_seed=seed, test_n=873, calibration_n=352)
        source_rmse = manifest.get("calibrated_ensemble_rmse")
    else:
        raise ValueError(f"{manifest_file}: unrecognised migration format")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{manifest_file}: {key} != {value!r}")

    pred = pd.read_csv(predictions, usecols=["filename", "easi_pred", "easi_target"])
    if len(pred) != 873 or not pred["filename"].is_unique:
        raise ValueError(f"{predictions}: expected 873 unique images")
    values = pred[["easi_pred", "easi_target"]].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{predictions}: non-finite targets or predictions")
    measured_rmse = rmse(values[:, 1], values[:, 0])
    metric_rmse, source_rmse = float(read_metric_values(metrics).get(METRIC, np.nan)), float(source_rmse)
    if not np.isfinite([metric_rmse, source_rmse]).all() or not np.allclose(
        [metric_rmse, source_rmse], measured_rmse, atol=2e-4, rtol=0
    ):
        raise ValueError(f"RMSE mismatch for {experiment} m{seed}: prediction={measured_rmse:.6f}, "
                         f"metric={metric_rmse:.6f}, manifest={source_rmse:.6f}")

    # Preserve the original relative paths in exported CSVs (including ./).
    run_dir = os.path.join(exp_dir, run_name(seed))
    return {"model_seed": seed, "run_name": run_name(seed), "run_dir": run_dir,
            "metrics_csv": os.path.join(run_dir, metrics.name), METRIC: measured_rmse}


def verify_calibrated_run(root, experiment, dataset, seed):
    """Compatibility with callers using the original root-based validator."""
    exp_dir = os.path.join(root, "res/train/pred", experiment, dataset)
    run = verify_run(exp_dir, experiment, dataset, seed)
    return run["run_dir"], run["metrics_csv"], run[METRIC]
