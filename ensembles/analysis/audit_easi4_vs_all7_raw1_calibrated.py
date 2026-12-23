#!/usr/bin/env python3
"""Read-only, matched 4-vs-7-sign ablation for RAW 1 (five-CNN ensembles).

Why Raw 1? The supplied four-sign experiment is a RAW-ONLY 5-CNN model.
Comparing it with ENET3's calibrated Raw1+Segmented1 TEN-CNN ensemble
would confound the number of clinical signs and the number/input type of CNNs.

The historical EASI4 training code FITS four temperatures on held-out
calibration images, but its exported *_ensemble_predictions.csv uses UNSCALED
mean logits. This audit reconstructs four-sign calibrated CSS from the original
saved [4,4] per-fold test logits and the four fitted temperatures in
*_ensemble_metrics.csv, without fitting anything on test images.

The seven-sign RAW 1 side uses already independently fitted temperatures
(`five_cnn_temperature_original873/raw_1_m{seed}/temperature_per_sign.csv`),
checks its result against the migrated canonical calibrated CSV, and requires
an existing calibration migration manifest and original backups.

Requires exact filename/target parity on the 873-image frozen test split,
independent 352-image calibration split, and (when available) patient disjointness.
Reports individual seeds, matched-seed mean +/- sample SE, three skin-tone groups,
and baseline uncalibrated results. Never edits original files.

Usage (from project root, inside project Singularity image):
  python ensembles/analysis/audit_easi4_vs_all7_raw1_calibrated.py
  python ensembles/analysis/audit_easi4_vs_all7_raw1_calibrated.py --check_only
  python ensembles/analysis/audit_easi4_vs_all7_raw1_calibrated.py --seeds 42

If four-sign runs are only available for m42, output is ONE matched comparison,
with no SE; it must NOT be reported as a five-seed mean +/- SE.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATASET = 'DATA1_DATA2_DATA3_20241110'
RAW7 = 'raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble'
RAW4 = 'raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_easi4_ensemble'
SIGNS4 = ('lic', 'ery', 'exc', 'oed')
SIGNS7 = ('lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed')
LABELS4 = ('Lichenification', 'Erythema', 'Excoriation', 'Oedema')
MODEL_COLUMNS = tuple(f'model{i}_logits' for i in range(1, 6))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float))**2)))


def parse_logits(cell, shape, *, source, column):
    try:
        if isinstance(cell, str):
            try:
                cell = json.loads(cell)
            except json.JSONDecodeError:
                cell = ast.literal_eval(cell)
        arr = np.asarray(cell, np.float64)
    except (ValueError, SyntaxError, TypeError) as exc:
        raise ValueError(f'Cannot parse {column} in {source}') from exc
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f'{source}: {column} must be finite {shape}, got {arr.shape}')
    return arr


def css_from_logits(logits, temps, sign_order):
    if logits.shape[-2:] != (len(sign_order), 4):
        raise ValueError(f'Wrong logits shape: {logits.shape}, sign order {sign_order}')
    t = np.asarray(temps, float)
    if t.shape != (len(sign_order),) or not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError(f'Invalid temperatures for {sign_order}: {t}')
    z = logits / t[None, :, None]
    z -= z.max(axis=2, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=2, keepdims=True)
    scores = (p * np.arange(4)[None, None, :]).sum(axis=2)
    return scores[:, [sign_order.index(s) for s in SIGNS4]].sum(axis=1)


def read_meta(root):
    test_file = root / 'data' / DATASET / 'metadata_folds' / 'metadata_test.csv'
    cal_file = root / 'data' / DATASET / 'metadata_folds' / 'metadata_calibrate.csv'
    for path in (test_file, cal_file):
        if not path.is_file():
            raise FileNotFoundError(f'Required original metadata missing: {path}')
    test = pd.read_csv(test_file, dtype={'filename': str})
    cal = pd.read_csv(cal_file, dtype={'filename': str})
    for name, data, n in [('test', test, 873), ('calibration', cal, 352)]:
        if len(data) != n or 'filename' not in data or data.filename.isna().any() or data.filename.duplicated().any():
            raise ValueError(f'{name}: must have {n} unique filenames')
    if set(test.filename) & set(cal.filename):
        raise ValueError('Calibration and test image sets overlap')
    for name, data in [('test', test), ('calibration', cal)]:
        if 'patient_key' in data and data.patient_key.isna().any():
            raise ValueError(f'{name}: missing patient keys')
    if {'patient_key'}.issubset(test) and {'patient_key'}.issubset(cal):
        if set(test.patient_key.astype(str)) & set(cal.patient_key.astype(str)):
            raise ValueError('Calibration and test patients overlap')
    need = {'EASI_truth', 'Fitzpatrick', *SIGNS4}
    if missing := need - set(test.columns):
        raise ValueError(f'{test_file}: missing {sorted(missing)}')
    test = test.set_index('filename', verify_integrity=True).sort_index()
    target = test[list(SIGNS4)].to_numpy(float).sum(axis=1)
    if not np.isfinite(target).all() or not np.allclose(target, test.EASI_truth, atol=1e-6, rtol=0):
        raise ValueError('Frozen CSS truth differs from sum(lic, ery, exc, oed)')
    return test, cal, test_file, cal_file


def check_run_split(run, cal, allow_presplit=False):
    split = run / 'splits' / 'metadata_calibrate.csv'
    if not split.is_file():
        if allow_presplit:
            print(f'  WARNING: {split} missing. Assuming presplit mode with the canonical 352-image calibration CSV; run-level split provenance NOT verified.', flush=True)
            return 'presplit_assumed_no_saved_run_split'
        raise FileNotFoundError(f'Cannot verify that four-sign temperatures used the original 352 calibration images: {split}. If the run was trained with --split_mode presplit, rerun with --allow_presplit_without_run_split after verifying its training command.')
    data = pd.read_csv(split, dtype={'filename': str})
    if len(data) != 352 or data.filename.isna().any() or data.filename.duplicated().any():
        raise ValueError(f'{split}: expected exactly 352 unique images')
    if set(data.filename) != set(cal.filename):
        raise ValueError(f'{split}: run used a DIFFERENT calibration population')
    return split


def load_predictions(root, experiment, seed, signs, test):
    run = root / 'res/train/pred' / experiment / DATASET / f'run_0001_m{seed}'
    prefix = f'{experiment}_{DATASET}'
    csv = run / f'{prefix}_ensemble_predictions.csv'
    if not csv.is_file():
        raise FileNotFoundError(csv)
    df = pd.read_csv(csv, dtype={'filename': str})
    need = {'filename', 'easi_target', 'easi_pred', *MODEL_COLUMNS}
    if missing := need - set(df.columns):
        raise ValueError(f'{csv}: missing {sorted(missing)}')
    if len(df) != 873 or df.filename.isna().any() or df.filename.duplicated().any() or set(df.filename) != set(test.index):
        raise ValueError(f'{csv}: does not match frozen 873-image test population')
    df = df.set_index('filename', verify_integrity=True).loc[test.index]
    y = df.easi_target.to_numpy(float)
    if not np.isfinite(y).all() or not np.allclose(y, test.EASI_truth.to_numpy(float), atol=1e-6, rtol=0):
        raise ValueError(f'{csv}: incorrect ground truth')
    for sign in SIGNS4:
        col = f'{sign}_target'
        if col in df and not np.allclose(df[col].to_numpy(float), test[sign].to_numpy(float), atol=1e-6, rtol=0):
            raise ValueError(f'{csv}: mismatch for sign {sign}')
    logits = np.stack([
        np.stack([parse_logits(cell, (len(signs), 4), source=csv, column=col) for cell in df[col]])
        for col in MODEL_COLUMNS
    ], axis=0).mean(axis=0)
    stored = pd.to_numeric(df.easi_pred, errors='raise').to_numpy(float)
    if not np.isfinite(stored).all():
        raise ValueError(f'{csv}: non-finite easi_pred')
    return run, csv, logits, stored, y


def raw4_temps(run, experiment):
    metrics = run / f'{experiment}_{DATASET}_ensemble_metrics.csv'
    if not metrics.is_file():
        raise FileNotFoundError(f'Fitted EASI4 temperatures not found: {metrics}')
    df = pd.read_csv(metrics)
    if not {'metric_name', 'value'}.issubset(df.columns):
        raise ValueError(f'{metrics}: expected metric_name/value columns')
    temps = []
    for label in LABELS4:
        rows = df.loc[df.metric_name.astype(str) == f'{label}_optimal_temperature']
        if len(rows) != 1:
            raise ValueError(f'{metrics}: missing/duplicate {label}_optimal_temperature')
        temps.append(float(rows.value.iloc[0]))
    t = np.array(temps, float)
    if not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError(f'{metrics}: invalid temperatures {t}')
    return t, metrics


def raw7_temps(root, seed):
    path = root / 'res/train/pred/calibration/five_cnn' / f'raw_1_m{seed}' / 'temperature_per_sign.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Previously fitted 7-sign Raw1 temperatures missing: {path}')
    df = pd.read_csv(path)
    if not {'sign', 'temperature'}.issubset(df.columns):
        raise ValueError(f'{path}: need sign/temperature columns')
    if df.sign.duplicated().any() or set(df.sign) != set(SIGNS7):
        raise ValueError(f'{path}: wrong sign order or duplicates')
    t = df.set_index('sign').loc[list(SIGNS7), 'temperature'].to_numpy(float)
    return t, path


def summarize(df):
    rows = []
    for group, sub in df.groupby('group', sort=False):
        seeds = sorted(sub.seed.unique())
        for col in ['raw7_5cnn_uncal_rmse', 'raw7_5cnn_cal_rmse', 'raw4_5cnn_uncal_rmse',
                    'raw4_5cnn_cal_rmse', 'calibrated_gain_raw4_minus_raw7']:
            vals = sub.sort_values('seed')[col].to_numpy(float)
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            se = sd / np.sqrt(len(vals)) if len(vals) > 1 else np.nan
            rows.append({'group': group, 'metric': col, 'n_seeds': len(seeds),
                         'seeds': ','.join(str(s) for s in seeds), 'mean': float(vals.mean()),
                         'sd_across_seeds': sd, 'se_across_seeds': se,
                         'mean_plus_minus_se': f'{vals.mean():.3f} ± {se:.3f}' if len(vals)>1 else f'{vals.mean():.3f} (one seed)',
                         **{f'm{s}': float(v) for s, v in zip(seeds, vals)}})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output_dir', type=Path, default=Path('res/train/pred/ablations/easi4_vs_all7_raw1'))
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    p.add_argument('--check_only', action='store_true', help='Validate and print only; do not write')
    p.add_argument('--allow_presplit_without_run_split', action='store_true', help='Only if the four-sign run used --split_mode presplit and therefore has no run/splits folder; canonical calibration metadata is assumed')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    root = args.root.resolve()
    test, cal, test_file, cal_file = read_meta(root)
    masks = {'All skin tones': np.ones(873, bool),
             'Lighter skin (I-III)': test.Fitzpatrick.isin(['I','II','III']).to_numpy(),
             'Darker skin (IV-VI)': test.Fitzpatrick.isin(['IV','V','VI']).to_numpy()}
    if masks['Lighter skin (I-III)'].sum() + masks['Darker skin (IV-VI)'].sum() != 873:
        raise ValueError('Unmapped Fitzpatrick values')
    measurements, images, audits, missing = [], [], [], []
    for seed in args.seeds:
        run4 = root / 'res/train/pred' / RAW4 / DATASET / f'run_0001_m{seed}'
        run7 = root / 'res/train/pred' / RAW7 / DATASET / f'run_0001_m{seed}'
        if not run4.is_dir() or not run7.is_dir():
            missing.append({'seed': seed, 'four_sign_run_exists': run4.is_dir(),
                            'seven_sign_run_exists': run7.is_dir(), 'four_sign_run': str(run4), 'seven_sign_run': str(run7)})
            print(f'm{seed}: skipped (4-sign exists: {run4.is_dir()}, 7-sign exists: {run7.is_dir()})', flush=True)
            continue
        print(f'm{seed}: reading original test logits and fitted calibration temperatures...', flush=True)
        split4 = check_run_split(run4, cal, args.allow_presplit_without_run_split)
        run4, csv4, z4, saved4, y4 = load_predictions(root, RAW4, seed, SIGNS4, test)
        run7, csv7, z7, saved7, y7 = load_predictions(root, RAW7, seed, SIGNS7, test)
        if not np.array_equal(y4, y7):
            raise ValueError(f'm{seed}: nonmatching CSS truth')
        t4, metrics4 = raw4_temps(run4, RAW4)
        t7, src7 = raw7_temps(root, seed)
        manifest7 = run7 / 'ensemble_temperature_scaling_manifest.json'
        old7 = run7 / f'{RAW7}_{DATASET}_ensemble_predictions_old.csv'
        if not manifest7.is_file() or not old7.is_file():
            raise FileNotFoundError(f'm{seed}: 7-sign canonical predictions missing migration manifest/original backup')
        p40 = css_from_logits(z4, np.ones(4), SIGNS4)
        p41 = css_from_logits(z4, t4, SIGNS4)
        p70 = css_from_logits(z7, np.ones(7), SIGNS7)
        p71 = css_from_logits(z7, t7, SIGNS7)
        delta4unc = float(np.max(abs(saved4 - p40)))
        delta4cal = float(np.max(abs(saved4 - p41)))
        if min(delta4unc, delta4cal) > 0.002:
            raise ValueError(f'm{seed}: archived 4-sign CSS is neither uncalibrated nor calibrated '
                             f'(max errors {delta4unc:.5g}, {delta4cal:.5g}); check checkpoint/split provenance')
        state4 = 'original_uncalibrated' if delta4unc <= 0.002 else 'already_calibrated'
        delta7cal = float(np.max(abs(saved7 - p71)))
        if delta7cal > 0.002:
            raise ValueError(f'm{seed}: seven-sign canonical calibration parity failed (max difference {delta7cal:.5g})')
        for group, mask in masks.items():
            r70 = rmse(y7[mask], p70[mask]); r71 = rmse(y7[mask], p71[mask])
            r40 = rmse(y4[mask], p40[mask]); r41 = rmse(y4[mask], p41[mask])
            measurements.append({'seed': seed, 'group': group, 'n_images': int(mask.sum()),
                'raw7_5cnn_uncal_rmse': r70, 'raw7_5cnn_cal_rmse': r71,
                'raw4_5cnn_uncal_rmse': r40, 'raw4_5cnn_cal_rmse': r41,
                'calibrated_gain_raw4_minus_raw7': r41-r71})
        images.append(pd.DataFrame({'seed': seed, 'filename': test.index.to_numpy(),
            'css_target': y4, 'raw4_5cnn_uncal': p40, 'raw4_5cnn_cal': p41,
            'raw7_5cnn_uncal': p70, 'raw7_5cnn_cal': p71,
            'Fitzpatrick': test.Fitzpatrick.to_numpy()}))
        audits.append({'seed': seed, 'four_sign_csv': str(csv4), 'four_sign_temperature_metrics_csv': str(metrics4),
            'four_sign_calibration_split': str(split4), 'seven_sign_csv': str(csv7),
            'seven_sign_temperature_csv': str(src7), 'seven_sign_migration_manifest': str(manifest7),
            'four_sign_stored_prediction_state': state4,
            'max_abs_four_sign_stored_vs_uncal': delta4unc,
            'max_abs_four_sign_stored_vs_cal': delta4cal,
            'max_abs_seven_sign_calibration_parity': delta7cal,
            'four_sign_temperatures': json.dumps(t4.tolist()),
            'seven_sign_temperatures': json.dumps(t7.tolist())})
        print(f'  4-sign: uncal {rmse(y4,p40):.6f}, CAL {rmse(y4,p41):.6f}; '
              f'7-sign Raw1: uncal {rmse(y7,p70):.6f}, CAL {rmse(y7,p71):.6f}; '
              f'gain={rmse(y4,p41)-rmse(y7,p71):+.6f}', flush=True)
    if not measurements:
        print('\nNo matched runs were found. Inspect the exact 4-sign run folders:', flush=True)
        print('  ' + str(root / 'res/train/pred' / RAW4 / DATASET), flush=True)
        if (root / 'res/train/pred' / RAW4).exists():
            print('  Existing runs:', sorted(p.name for p in (root / 'res/train/pred' / RAW4 / DATASET).glob('run_*')))
        raise SystemExit(2)
    per_seed = pd.DataFrame(measurements)
    summary = summarize(per_seed)
    print('\nMATCHED CALIBRATED RAW 1 ABLATION (same five-CNN size, same backbone, same test):')
    print(summary.loc[(summary.group == 'All skin tones') & summary.metric.str.endswith('_cal_rmse'),
                      ['metric', 'n_seeds', 'mean_plus_minus_se']].to_string(index=False))
    print(summary.loc[(summary.group == 'All skin tones') & summary.metric.eq('calibrated_gain_raw4_minus_raw7'),
                      ['metric', 'n_seeds', 'mean_plus_minus_se']].to_string(index=False))
    if missing:
        print(f'\nWARNING: missing seeds {sorted(m["seed"] for m in missing)}; do not claim 5-seed mean +/- SE.')
    print('\nIMPORTANT: this is Raw1 5-CNN versus Raw1-easi4 5-CNN; '
          'NOT ENET3 10-CNN versus a matched four-sign 10-CNN.')
    if args.check_only:
        print('CHECK ONLY: nothing saved.')
        return
    out = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    files = {'easi4_vs_all7_raw1_per_seed.csv': per_seed,
             'easi4_vs_all7_raw1_mean_se.csv': summary,
             'easi4_vs_all7_raw1_per_image.csv': pd.concat(images, ignore_index=True),
             'easi4_vs_all7_raw1_provenance.csv': pd.DataFrame(audits),
             'easi4_vs_all7_raw1_missing_seeds.csv': pd.DataFrame(missing, columns=['seed','four_sign_run_exists','seven_sign_run_exists','four_sign_run','seven_sign_run'])}
    if not args.overwrite and any((out / k).exists() for k in files):
        raise FileExistsError(f'{out} already has a result file. Use --overwrite or a new --output_dir.')
    out.mkdir(parents=True, exist_ok=True)
    for name, df in files.items():
        df.to_csv(out / name, index=False)
        print('Saved:', out / name)

if __name__ == '__main__':
    main()
