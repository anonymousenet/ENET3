#!/usr/bin/env python3
"""Calibrate DATA1-only ENET3 (condition C) and prepare a NEW 2x2 analysis.

From ENET repository root in the project's Singularity image:
  python ensembles/temperature_scaling/calibrate_DATA1_only_ec3_and_prepare_2x2.py --check-only
  python ensembles/temperature_scaling/calibrate_DATA1_only_ec3_and_prepare_2x2.py --run \
    --output-dir res/ablation_2x2/full_873/calibrated_c_and_d

This script does NOT train any CNN or change old CSVs/checkpoints/figures.
It uses the ten DATA1-only checkpoints, historical preprocessing (RGB, ToTensor,
ImageNet normalization, no resizing), and precomputed NN-segmented images.
It fits one temperature for each of seven signs on 352 independent calibration
images AFTER averaging the 10 logits. It infers the original frozen 873 test
images for C, and requires uncalibrated outputs to match saved C predictions.
For D it reuses already-calibrated ten-CNN m42 predictions, requiring agreement
with the original full-test uncalibrated D predictions.

All outputs are written to a NEW, empty --output-dir; existing results untouched.
The resulting matched_873_predictions.csv and rmse_by_test_cohort.csv are
compatible with the existing plot_model_data_ablation.py via --run-dir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIGNS = ("lic", "dry", "ery", "exc", "exu", "cra", "oed")
EASI_IDX = (0, 2, 3, 6)
LEVELS = np.arange(4, dtype=float)
N_TEST, N_CAL = 873, 352
BASE = Path("res/ablation_2x2")
META = BASE / "DATA1_only_folds"
REFERENCE = BASE / "full_873/final/matched_873_predictions.csv"
D_REFERENCE = Path("res/train/pred/calibration/ENET3_10cnn/m42/predictions_original_873.csv")
C_REFERENCE_DIR = BASE / "ec3_C_DATA1_evaluation"
MODELS = BASE / "ec3_DATA1_only"
BRANCHES = {
    "Raw 1": {
        "stem": "raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble",
        "modality": "raw", "backbone": "efficientnetv2s", "nfc": "3fc", "dropout": "doubledrop",
    },
    "Segmented 1": {
        "stem": "nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble",
        "modality": "nnseg", "backbone": "ascorad", "nfc": "1fc", "dropout": "drop",
    },
}


def require_frame(path, n, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    d = pd.read_csv(path, dtype={"filename": str, "folder": str, "refno": str, "patient_key": str})
    missing = set(required) - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if len(d) != n or d.filename.isna().any() or not d.filename.is_unique:
        raise ValueError(f"{path}: expected {n} unique filenames, found {len(d)} rows")
    return d


def file_set(d):
    return set(d.filename.astype(str).str.strip())


def patient_set(d):
    # Cross-check both identification conventions to avoid false-negative leakage checks.
    if not {"folder", "refno"}.issubset(d.columns):
        raise ValueError("Missing folder/refno for patient-level split validation")
    if d.folder.isna().any() or d.refno.isna().any():
        raise ValueError("Null patient identification columns")
    ids = set(zip(d.folder.astype(str).str.strip().str.casefold(),
                  d.refno.astype(str).str.strip().str.casefold()))
    if any(not folder or not ref for folder, ref in ids):
        raise ValueError("Empty folder/refno patient identifiers")
    if "patient_key" in d:
        if d.patient_key.isna().any():
            raise ValueError("Missing patient_key values")
        # Do not insist on a specific patient_key formatting convention.
        if len(set(d.patient_key.astype(str))) != len(ids):
            raise ValueError("patient_key and folder/refno have different unique patient counts")
    return ids


def no_overlap(a, b, name):
    shared_images = file_set(a) & file_set(b)
    shared_patients = patient_set(a) & patient_set(b)
    if shared_images or shared_patients:
        raise ValueError(f"LEAKAGE ({name}): shared images {list(sorted(shared_images))[:4]}, "
                         f"shared patients {list(sorted(shared_patients))[:4]}")
    print(f"PASS disjoint {name}: 0 image and 0 patient overlaps", flush=True)


def score_check(df, tag):
    required = {"filename", "filepath", "EASI_truth", "folder", "refno", *SIGNS}
    if not required.issubset(df.columns):
        raise ValueError(f"{tag}: missing {sorted(required - set(df.columns))}")
    if not np.isfinite(df[list(SIGNS) + ["EASI_truth"]].to_numpy(float)).all():
        raise ValueError(f"{tag}: nonfinite sign labels or EASI target")
    labels = df[list(SIGNS)].to_numpy(float)
    if not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError(f"{tag}: out-of-range sign labels")
    if not np.allclose(labels[:, list(EASI_IDX)].sum(axis=1),
                       df.EASI_truth.to_numpy(float), rtol=0, atol=1e-6):
        raise ValueError(f"{tag}: EASI target differs from sum of four signs")


def find_checkpoints():
    results = {}
    for name, cfg in BRANCHES.items():
        pattern = f"{cfg['stem']}_DATA1_TRAINONLY_*/models"
        dirs = sorted(MODELS.glob(pattern))
        if len(dirs) != 1:
            raise RuntimeError(f"{name}: expected exactly one DATA1-only checkpoint directory for {pattern}, got {dirs}")
        ckpts = []
        for fold in range(1, 6):
            hits = list(dirs[0].glob(f"*_fold{fold}.pt"))
            if len(hits) != 1:
                raise RuntimeError(f"{name}: expected exactly one fold{fold} checkpoint, found {hits}")
            ckpts.append(hits[0])
        results[name] = ckpts
        print(f"PASS {name}: 5 DATA1-only checkpoints in {dirs[0]}", flush=True)
    return results


def align(original, other, col, target_col=None):
    if "filename" not in other:
        raise ValueError("Missing filename alignment column")
    if not other.filename.is_unique:
        raise ValueError("Duplicate filenames in reference")
    ref = other.set_index("filename").reindex(original.filename)
    if ref[col].isna().any():
        raise ValueError(f"Missing rows in reference for {col}")
    if target_col is not None:
        tgt = ref[target_col].to_numpy(float)
        if not np.allclose(tgt, original.EASI_truth.to_numpy(float), atol=1e-6, rtol=0):
            raise ValueError(f"Reference targets differ for {col}")
    return ref[col].to_numpy(float)


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def check_inputs():
    if not Path("ensembles/utils.py").is_file():
        raise FileNotFoundError("Run from ENET repository root (ensembles/utils.py missing)")
    test = require_frame(META / "metadata_test.csv", N_TEST, {"filepath", "EASI_truth", *SIGNS})
    cal = require_frame(META / "metadata_calibrate.csv", N_CAL, {"filepath", "EASI_truth", *SIGNS})
    score_check(test, "test")
    score_check(cal, "calibration")
    print(f"Metadata: frozen test={len(test)} images/{len(patient_set(test))} patients; "
          f"calibration={len(cal)} images/{len(patient_set(cal))} patients", flush=True)
    print("Calibration cohort distribution:", cal.folder.value_counts().to_dict(), flush=True)
    if test.folder.astype(str).str.casefold().eq("DATA1").sum() != 152:
        raise ValueError("Expected exactly 152 DATA1 images within the frozen test 873")
    no_overlap(test, cal, "test vs calibration")
    for i in range(1, 6):
        train = pd.read_csv(META / f"metadata_train_fold{i}.csv", dtype=str)
        val = pd.read_csv(META / f"metadata_val_fold{i}.csv", dtype=str)
        if not {"filename", "folder", "refno"}.issubset(train.columns) or not {"filename", "folder", "refno"}.issubset(val.columns):
            raise ValueError(f"fold{i}: missing patient/filename columns")
        if not train.folder.str.casefold().eq("DATA1").all() or not val.folder.str.casefold().eq("DATA1").all():
            raise ValueError(f"fold{i}: DATA1-only training/validation is not DATA1-only")
        no_overlap(train, val, f"fold{i}: train vs validation")
        no_overlap(train, cal, f"fold{i}: train vs calibration")
        no_overlap(val, cal, f"fold{i}: validation vs calibration")
        no_overlap(train, test, f"fold{i}: train vs frozen test")
        no_overlap(val, test, f"fold{i}: validation vs frozen test")
    original = require_frame(REFERENCE, N_TEST, {"truth", "ec3_DATA1_10model", "ec3_combined_10model", "folder", "refno"})
    old_ref = original.set_index("filename").reindex(test.filename)
    if not old_ref.index.is_unique or old_ref.truth.isna().any():
        raise ValueError("Original 2x2 analysis is missing some test images")
    if not np.allclose(old_ref.truth.to_numpy(float), test.EASI_truth.to_numpy(float), rtol=0, atol=1e-6):
        raise ValueError("Old ablation targets disagree with DATA1-only frozen metadata")
    c_paths = sorted(C_REFERENCE_DIR.glob("*/test_predictions.csv"))
    if len(c_paths) == 0:
        raise FileNotFoundError("No original C DATA1 test_predictions.csv")
    for p in c_paths:
        c_old = require_frame(p, 152, {"easi_pred", "easi_target"})
        mapped = original.loc[original.folder.str.casefold().eq("DATA1")]
        match = c_old.set_index("filename").reindex(mapped.filename)
        if match.easi_pred.isna().any() or not np.allclose(match.easi_pred.to_numpy(float), mapped.ec3_DATA1_10model.to_numpy(float), atol=1e-7, rtol=0):
            raise ValueError(f"C historical DATA1 prediction mismatch: {p}")
    print(f"PASS historical C: {len(c_paths)} matching DATA1 152-image evaluation(s)", flush=True)
    d = require_frame(D_REFERENCE, N_TEST, {"css_target", "css_pred_uncalibrated", "css_pred_temperature_scaled"})
    d_uncal = align(test, d, "css_pred_uncalibrated", "css_target")
    d_cal = align(test, d, "css_pred_temperature_scaled", "css_target")
    if not np.allclose(d_uncal, old_ref.ec3_combined_10model.to_numpy(float), atol=2e-2, rtol=0):
        diff = float(np.max(np.abs(d_uncal - old_ref.ec3_combined_10model.to_numpy(float))))
        raise ValueError(f"D original 873 baseline vs calibrated-reference unscaled mismatch: max={diff:.7f}")
    print(f"PASS D: original full-test 873 matches calibration reference (RMSE "
          f"{rmse(test.EASI_truth,d_uncal):.6f} -> {rmse(test.EASI_truth,d_cal):.6f})", flush=True)
    checkpoints = find_checkpoints()
    # Fast path validation; do not load images until --run.
    return test, cal, original, d_cal, checkpoints


def preflight_images(test, cal):
    missing = []
    for frame in (test, cal):
        for path in frame.filepath.astype(str):
            raw = Path(path)
            if "img/" not in path:
                raise ValueError(f"Unexpected historical image path (missing img/): {path}")
            segmented = Path(path.replace("img/", "img_nnseg/"))
            if not raw.is_file():
                missing.append(str(raw))
            if not segmented.is_file():
                missing.append(str(segmented))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} historical raw/segmented images, e.g. {missing[:5]}")
    print("PASS image preflight: all 873 test + 352 calibration images have raw and pre-generated NN-seg inputs", flush=True)


def run_branch(cfg, checkpoints, metadata, batch_size, device):
    """Exact historical forward-pass procedure, without importing newer transforms."""
    import torch
    from PIL import Image, ImageFile
    from torchvision import transforms
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    sys.path.insert(0, str(Path.cwd() / "ensembles"))
    from utils import DoubleDropoutModel, DropoutModel
    model_class = {"doubledrop": DoubleDropoutModel, "drop": DropoutModel}[cfg["dropout"]]
    transform = transforms.ToTensor()
    # Group consecutive images of the SAME tensor size, no resize or cropping.
    def batches():
        tensors, size, position = [], None, 0
        for i, path in enumerate(metadata.filepath.astype(str)):
            if cfg["modality"] == "nnseg":
                path = path.replace("img/", "img_nnseg/")
            with Image.open(path) as im:
                x = transform(im.convert("RGB"))
            if tensors and (tuple(x.shape) != size or len(tensors) == batch_size):
                yield position, torch.stack(tensors)
                position = i
                tensors = []
            size = tuple(x.shape)
            tensors.append(x)
        if tensors:
            yield position, torch.stack(tensors)

    # Prebuild batches for reuse across folds only if images fit in RAM? NO.
    fold_outputs = []
    for j, checkpoint in enumerate(checkpoints, 1):
        kwargs = {"base_model": cfg["backbone"], "num_fc": cfg["nfc"], "num_signs": 7, "weights": None,
                  "dropout_rate": 0.5}
        model = model_class(**kwargs)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model = model.to(device).eval()
        out = []
        position = 0
        with torch.inference_mode():
            for start, batch in batches():
                if start != position:
                    raise RuntimeError(f"Batch offset mismatch: {start} != {position}")
                z = model(batch.to(device)).detach().cpu().numpy()
                if z.shape != (len(batch), 7, 4) or not np.isfinite(z).all():
                    raise ValueError(f"{checkpoint.name}: unexpected logits shape {z.shape}")
                out.append(z)
                position += len(batch)
        z = np.concatenate(out, axis=0)
        if z.shape != (len(metadata), 7, 4):
            raise ValueError(f"{checkpoint}: incomplete inference {z.shape}")
        fold_outputs.append(z)
        print(f"  {cfg['modality']} fold{j}: {len(z)} images", flush=True)
        del model, weights
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return np.stack(fold_outputs, axis=0)


def score_probs(z, t):
    scaled = np.asarray(z, np.float64) / np.asarray(t, np.float64)[None, :, None]
    e = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
    probs = e / e.sum(axis=-1, keepdims=True)
    signs = np.sum(probs * LEVELS[None, None, :], axis=-1)
    return signs, probs, signs[:, list(EASI_IDX)].sum(axis=1)


def fit_temp(z_cal, y_cal):
    import torch
    import torch.nn.functional as F
    z = torch.from_numpy(z_cal.astype(np.float32))
    labels = torch.from_numpy(y_cal.astype(np.int64))
    t = torch.nn.Parameter(torch.ones(7, dtype=torch.float32) * 1.5)
    optimizer = torch.optim.LBFGS([t], lr=0.01, max_iter=100)
    def closure():
        optimizer.zero_grad()
        loss = sum(F.cross_entropy((z / t.view(1, 7, 1))[:, i, :], labels[:, i]) for i in range(7))
        loss.backward()
        return loss
    optimizer.step(closure)
    result = t.detach().cpu().numpy().astype(float)
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError(f"Invalid fitted temperatures: {result}")
    return result


def output_calibrated(test, cal, old_df, d_cal, z_test, z_cal, atol):
    y_test = test.EASI_truth.to_numpy(float)
    raw_signs, raw_probs, c_uncal = score_probs(z_test, np.ones(7))
    orig_c = align(test, old_df, "ec3_DATA1_10model", "truth")
    diff = float(np.max(np.abs(c_uncal - orig_c)))
    print(f"Historical C uncalibrated 873-image parity: max difference={diff:.7f}", flush=True)
    if diff > atol:
        raise RuntimeError(f"Refusing calibration: C recomputed test predictions differ from old C by {diff:.7f} (> {atol})")
    temps = fit_temp(z_cal, cal[list(SIGNS)].to_numpy(int))
    c_signs, c_probs, c_cal = score_probs(z_test, temps)
    pred = pd.DataFrame({"filename": test.filename.astype(str), "folder": test.folder.astype(str),
                         "easi_target": y_test, "easi_pred_uncalibrated": c_uncal,
                         "easi_pred_calibrated": c_cal})
    for i, sign in enumerate(SIGNS):
        pred[f"{sign}_target"] = test[sign].to_numpy(float)
        pred[f"{sign}_pred_calibrated"] = c_signs[:, i]
        pred[f"{sign}_probs_calibrated"] = [json.dumps(x.tolist(), separators=(",", ":")) for x in c_probs[:, i, :]]
    updated = old_df.copy()
    updated_idx = updated.set_index("filename", verify_integrity=True)
    c_map = dict(zip(test.filename.astype(str), c_cal))
    d_map = dict(zip(test.filename.astype(str), d_cal))
    updated_idx["ec3_DATA1_10model"] = updated_idx.index.map(c_map)
    updated_idx["ec3_combined_10model"] = updated_idx.index.map(d_map)
    updated = updated_idx.reset_index()
    if updated[["ec3_DATA1_10model", "ec3_combined_10model"]].isna().any().any():
        raise RuntimeError("Failed to align calibrated C/D with original 873 ablation rows")
    return pred, updated, temps, float(diff)


def make_cohort_summary(updated):
    rows = []
    from_cols = [f"legacy_DATA1_easi_pred_fold{i}" for i in range(1, 6)]
    comb_cols = [f"legacy_combined_easi_pred_fold{i}" for i in range(1, 6)]
    for cohort, sub in (("DATA1", updated[updated.folder.str.casefold().eq("DATA1")]), ("all", updated)):
        y = sub.truth.to_numpy(float)
        rows.append({"test_cohort": cohort,
                     "legacy_DATA1": float(np.mean([rmse(y, sub[c]) for c in from_cols])),
                     "legacy_combined": float(np.mean([rmse(y, sub[c]) for c in comb_cols])),
                     "ec3_DATA1": rmse(y, sub.ec3_DATA1_10model),
                     "ec3_combined": rmse(y, sub.ec3_combined_10model)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Validate splits, reference files and checkpoint availability; no inference/writes")
    mode.add_argument("--run", action="store_true", help="Infer, fit calibration, and write a new, isolated ablation input folder")
    p.add_argument("--output-dir", type=Path, default=BASE / "full_873/calibrated_c_and_d",
                   help="NEW output directory (must not already contain files)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--parity-atol", type=float, default=0.03,
                   help="Max allowed per-image difference vs old uncalibrated C predictions")
    args = p.parse_args()
    if args.batch_size < 1 or args.parity_atol <= 0:
        p.error("batch size and parity atol must be positive")
    if args.run and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output_dir}")
    test, cal, old, d_cal, ckpts = check_inputs()
    preflight_images(test, cal)
    if args.check_only:
        print("PASS: all split and provenance checks. No inference or files written.", flush=True)
        return
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    print(f"Device: {device}; historic preprocessing; no training", flush=True)
    print("C temperatures: 7 fitted AFTER averaging 10 DATA1-only CNN logits, on independent 352", flush=True)
    z_test = np.zeros((N_TEST, 7, 4), dtype=float)
    z_cal = np.zeros((N_CAL, 7, 4), dtype=float)
    for name, cfg in BRANCHES.items():
        print(f"Running DATA1-only {name}: frozen test 873", flush=True)
        z_test += run_branch(cfg, ckpts[name], test, args.batch_size, device).astype(float).sum(axis=0)
        print(f"Running DATA1-only {name}: calibration 352", flush=True)
        z_cal += run_branch(cfg, ckpts[name], cal, args.batch_size, device).astype(float).sum(axis=0)
    z_test /= 10.0
    z_cal /= 10.0
    c_pred, updated, temps, delta = output_calibrated(test, cal, old, d_cal, z_test, z_cal, args.parity_atol)
    summary = make_cohort_summary(updated)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False) if not output.exists() else None
    c_pred.to_csv(output / "ec3_C_DATA1_only_calibrated_873_predictions.csv", index=False)
    pd.DataFrame({"sign": SIGNS, "temperature": temps}).to_csv(output / "ec3_C_DATA1_only_temperatures_per_sign.csv", index=False)
    updated.to_csv(output / "matched_873_predictions.csv", index=False)
    summary.to_csv(output / "rmse_by_test_cohort.csv", index=False)
    (output / "calibration_manifest.json").write_text(json.dumps({
        "design": "DATA1-only ten-CNN C independently temperature-scaled, combined-data D reused from previously calibrated ten-CNN m42",
        "calibration_images": N_CAL, "test_images": N_TEST,
        "calibration_metadata": str(META / "metadata_calibrate.csv"),
        "test_metadata": str(META / "metadata_test.csv"),
        "c_checkpoint_paths": {k: [str(p) for p in v] for k, v in ckpts.items()},
        "d_calibration_reference": str(D_REFERENCE),
        "previous_ablation_reference": str(REFERENCE),
        "c_max_abs_uncalibrated_prediction_diff_vs_reference": delta,
        "c_seven_sign_temperatures": dict(zip(SIGNS, temps.tolist())),
        "source_files_unchanged": True,
        "note": "Legacy MobileNetV1 remains uncalibrated; ENET3 C and D use separately fitted seven-sign temperatures. Full 352 used even though C was trained only on DATA1.",
    }, indent=2) + "\n")
    print("\nCalibrated 2x2 RMSE table:", flush=True)
    print(summary.to_string(index=False, float_format=lambda z: f"{z:.6f}"), flush=True)
    print(f"\nSAVED NEW calibrated 2x2 inputs: {output}", flush=True)
    print("Next: run original plot_model_data_ablation.py with --run-dir this new output, plus separate output dirs.", flush=True)


if __name__ == "__main__":
    main()
