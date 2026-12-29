"""Reproduce Figure S8 DATA1-only ten-CNN ensembles without touching historical runs.

``status`` is read-only. ``train`` is expensive and must be invoked explicitly.
``evaluate`` combines saved, uncalibrated fold logits; it never loads a GPU model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Direct execution (python src/analysis/s8_seed_sweep.py) starts with
# src/analysis on sys.path; add the repository root for src.* imports.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (42, 43, 44, 45, 46)
DATASET = 'DATA1_DATAA_DATAB_20241110'
BRANCHES = {
    'raw': ('efficientnetv2s', '3fc', 'doubledrop'),
    'nnseg': ('ascorad', '1fc', 'drop'),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _rows(path: Path) -> list[dict]:
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not r.get('filename') for r in rows):
        raise ValueError(f'{path}: empty or missing filenames')
    if len({r['filename'] for r in rows}) != len(rows):
        raise ValueError(f'{path}: duplicate filenames')
    return rows


def validate_fixed_splits(root: Path) -> dict:
    fixed = root / 'res/ablation_2x2/DATA1_only_folds'
    historical = root / f'data/{DATASET}/metadata_folds_historical'
    paths = [fixed / 'metadata_test.csv', fixed / 'metadata_calibrate.csv']
    paths += [fixed / f'metadata_{kind}_fold{fold}.csv'
              for fold in range(1, 6) for kind in ('train', 'val')]
    rows = {p.name: _rows(p) for p in paths}
    test = rows['metadata_test.csv']
    calibration = rows['metadata_calibrate.csv']
    for fold in range(1, 6):
        train = rows[f'metadata_train_fold{fold}.csv']
        val = rows[f'metadata_val_fold{fold}.csv']
        if any(r.get('folder', '').casefold() != 'DATA1' for r in train + val):
            raise ValueError(f'Fold {fold}: DATA1-only training contains another cohort')
        heldout = {r.get('patient_key') for r in test + calibration}
        if {r.get('patient_key') for r in train + val} & heldout:
            raise ValueError(f'Fold {fold}: patient overlap with held-out data')
        if {r['filename'] for r in train} & {r['filename'] for r in val}:
            raise ValueError(f'Fold {fold}: train/validation image overlap')
    if {r['filename'] for r in test} & {r['filename'] for r in calibration}:
        raise ValueError('Calibration/test image overlap')
    if {r.get('patient_key') for r in test} & {r.get('patient_key') for r in calibration}:
        raise ValueError('Calibration/test patient overlap')
    reference = _rows(historical / 'metadata_test.csv')
    identity = lambda rr: {r['filename']: float(r['EASI_truth']) for r in rr}
    if identity(test) != identity(reference) or len(test) != 873:
        raise ValueError('Fixed test differs from historical frozen 873 images/targets')
    if sum(r['folder'].casefold() == 'DATA1' for r in test) != 152:
        raise ValueError('Fixed test lacks the 152-image DATA1 subset')
    return {'n_test': len(test), 'n_DATA1_test': 152, 'n_folds': 5,
            'split_sha256': {p.name: digest(p) for p in paths}}


def seed_dir(root: Path, seed: int) -> Path:
    return root / 'res/ablation_2x2/ec3_DATA1_only/five_seed' / f'm{seed}'


def experiment(branch: str) -> str:
    backbone, head, dropout = BRANCHES[branch]
    return f'{branch}_standardaug_{backbone}_{head}_{dropout}_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble'


def branch_run(root: Path, seed: int, branch: str) -> Path:
    return seed_dir(root, seed) / branch / f'run_0001_m{seed}'


def verify_branch(root: Path, seed: int, branch: str, splits: dict) -> Path:
    run = branch_run(root, seed, branch)
    manifest_path = run / 's6_training_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('model_seed') != seed or manifest.get('pipeline_seed') != 42
            or manifest.get('training_condition') != 'DATA1-only'
            or manifest.get('branch') != branch
            or manifest.get('split_sha256') != splits['split_sha256']):
        raise ValueError(f'{manifest_path}: training provenance mismatch')
    expected = [run / 'models' / f'{experiment(branch)}_{DATASET}_fold{i}.pt' for i in range(1, 6)]
    expected += [run / f'{experiment(branch)}_{DATASET}_ensemble_predictions.csv']
    for path in expected:
        if not path.is_file() or manifest['output_sha256'].get(str(path.relative_to(run))) != digest(path):
            raise ValueError(f'{path}: missing or changed training output')
    for filename, sha in splits['split_sha256'].items():
        if digest(run / 'splits' / filename) != sha:
            raise ValueError(f'{run}: archived split mismatch: {filename}')
    return expected[-1]


def train_branch(root: Path, seed: int, branch: str, splits: dict) -> None:
    parent = branch_run(root, seed, branch).parent
    if parent.exists():
        manifest_path = branch_run(root, seed, branch) / 's6_training_manifest.json'
        if manifest_path.is_file():
            verify_branch(root, seed, branch, splits)
            print(f'SKIP verified {branch} m{seed}')
            return
        # An interrupted fold has no trustworthy completed-run manifest. Keep
        # every checkpoint and log, then restart this branch from its fixed split.
        archive_root = seed_dir(root, seed) / 'interrupted'
        archive_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive = archive_root / f'{branch}_{stamp}'
        parent.rename(archive)
        print(f'ARCHIVED incomplete {branch} m{seed}: {archive}', flush=True)
    backbone, head, dropout = BRANCHES[branch]
    command = [sys.executable, '-u', str(root / 'src/train_ensemble.py'),
               '--no-imagenet-normalization', '--dataset', DATASET, '--task', 'all7', '--img_type', branch,
               '--augmentation', 'standardaug', '--base_model', backbone,
               '--num_fc', head, '--dropout_type', dropout,
               '--optimizer_type', 'AdamW', '--lr', '0.0001',
               '--lr_scheduler', 'noschedule', '--weight_decay', '0.0001',
               '--batch_size', '32', '--loss_fn', 'CE', '--split_mode', 'presplit',
               '--folds_dir', str(root / 'res/ablation_2x2/DATA1_only_folds'),
               '--output_base_dir', str(parent), '--model_seed', str(seed),
               '--pipeline_seed', '42', '--trainval_seed', '42', '--test_seed', '42']
    parent.mkdir(parents=True, exist_ok=False)
    print(f'TRAIN {branch} m{seed}; live log: {parent / "training.log"}', flush=True)
    with (parent / 'training.log').open('w') as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    run = branch_run(root, seed, branch)
    if not run.is_dir():
        raise FileNotFoundError(f'Expected run directory: {run}')
    (run / 'splits').mkdir(exist_ok=True)
    for filename in splits['split_sha256']:
        source = root / 'res/ablation_2x2/DATA1_only_folds' / filename
        target = run / 'splits' / filename
        if not target.exists():
            shutil.copy2(source, target)
    outputs = [run / 'models' / f'{experiment(branch)}_{DATASET}_fold{i}.pt' for i in range(1, 6)]
    outputs += [run / f'{experiment(branch)}_{DATASET}_ensemble_predictions.csv']
    manifest = {'training_condition': 'DATA1-only', 'model_seed': seed,
                'pipeline_seed': 42, 'trainval_seed': 42, 'test_seed': 42,
                'branch': branch, 'command': command,
                'split_sha256': splits['split_sha256'],
                'output_sha256': {str(p.relative_to(run)): digest(p) for p in outputs}}
    (run / 's6_training_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    verify_branch(root, seed, branch, splits)
    print(f'DONE verified {branch} m{seed}', flush=True)


def verify_evaluation(root: Path, seed: int, splits: dict,
                      source: dict[str, Path]) -> Path:
    out = seed_dir(root, seed) / 'ten_cnn'
    path = out / 'predictions_original_873.csv'
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('training_condition') != 'DATA1-only'
            or manifest.get('model_seed') != seed
            or manifest.get('ensemble') !=
            'softmax of mean logits from 5 Raw and 5 Segmented CNNs; uncalibrated'
            or manifest.get('split_sha256') != splits['split_sha256']
            or manifest.get('branch_prediction_sha256') !=
            {branch: digest(source_path) for branch, source_path in source.items()}
            or manifest.get('prediction_sha256') != digest(path)):
        raise ValueError(f'{manifest_path}: evaluation provenance mismatch')
    test = _rows(root / 'res/ablation_2x2/DATA1_only_folds/metadata_test.csv')
    predictions = _rows(path)
    if len(predictions) != len(test) or {
            row['filename'] for row in predictions} != {row['filename'] for row in test}:
        raise ValueError(f'{path}: frozen held-out image set mismatch')
    targets = {row['filename']: float(row['EASI_truth']) for row in test}
    for row in predictions:
        if (not math.isclose(float(row['css_target']), targets[row['filename']],
                             rel_tol=0, abs_tol=1e-6)
                or not math.isfinite(float(row['css_pred_uncalibrated']))):
            raise ValueError(f'{path}: target or prediction mismatch')
    return path


def evaluate(root: Path, seed: int, splits: dict) -> None:
    import numpy as np
    import pandas as pd
    source = {branch: verify_branch(root, seed, branch, splits) for branch in BRANCHES}
    out = seed_dir(root, seed) / 'ten_cnn'
    if out.exists():
        verify_evaluation(root, seed, splits, source)
        print(f'SKIP verified ten-CNN m{seed}', flush=True)
        return
    from src.temperature_scaling.historical_inference import css_from_logits, read_original_logits
    metadata = pd.read_csv(root / 'res/ablation_2x2/DATA1_only_folds/metadata_test.csv')
    logits = [read_original_logits(source[branch], metadata)[0] for branch in BRANCHES]
    predictions = css_from_logits((logits[0].sum(axis=0) + logits[1].sum(axis=0)) / 10)
    if not np.isfinite(predictions).all():
        raise ValueError('Non-finite ensemble predictions')
    out.mkdir()
    result = pd.DataFrame({'filename': metadata.filename, 'css_target': metadata.EASI_truth,
                           'css_pred_uncalibrated': predictions})
    path = out / 'predictions_original_873.csv'
    result.to_csv(path, index=False)
    manifest = {'training_condition': 'DATA1-only', 'model_seed': seed,
                'ensemble': 'softmax of mean logits from 5 Raw and 5 Segmented CNNs; uncalibrated',
                'split_sha256': splits['split_sha256'],
                'branch_prediction_sha256': {b: digest(p) for b, p in source.items()},
                'prediction_sha256': digest(path)}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    verify_evaluation(root, seed, splits, source)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'train', 'evaluate'), nargs='?', default='status')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()
    root = ROOT
    splits = validate_fixed_splits(root)
    for seed in args.seeds:
        if seed not in SEEDS:
            parser.error(f'Unsupported S8 seed: {seed}')
        if args.action == 'train':
            for branch in BRANCHES:
                train_branch(root, seed, branch, splits)
        elif args.action == 'evaluate':
            evaluate(root, seed, splits)
        else:
            for branch in BRANCHES:
                try:
                    verify_branch(root, seed, branch, splits)
                    state = 'verified'
                except (FileNotFoundError, ValueError, KeyError):
                    state = 'missing/unverified'
                print(f'm{seed} {branch}: {state}')


if __name__ == '__main__':
    main()
