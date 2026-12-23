#!/usr/bin/env python3
"""Read-only status and explicit missing-result generation for temperature scaling.

Run from the repository root:
  python -m ensembles.temperature_scaling status
  python -m ensembles.temperature_scaling run --targets ENET3 raw_raw seg_seg
  python -m ensembles.temperature_scaling run --targets five_cnn --five-config 'Raw 1'

`status` and `run --check-only` do no inference. Only explicit `run` invokes
calibration generators, and only for missing seed result folders.
Existing complete folders are verified and skipped, incomplete folders are
never overwritten, and reference files are never deleted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
SIGNS = {'lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed'}
FIVE_CONFIGS = {
    'Raw 1': 'raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Raw 2': 'raw_standardaug_ascorad_2fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Raw 3': 'raw_standardaug_ascorad_1fc_nodrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Segmented 1': 'nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Segmented 2': 'nnseg_standardaug_efficientnetv2s_1fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
}
# Historical folder name -> results subdirectory beside canonical predictions.
MIGRATION = {
    'five_cnn_temperature_original873': 'five_cnn',
    'ten_cnn_temperature_original873': 'ENET3_10cnn',
    'ten_cnn_temperature_original873_alternatives': 'single_input_10cnn',
}
TARGETS = ('ENET3', 'raw_raw', 'seg_seg', 'five_cnn')
TEN_FILES = ('predictions_original_873.csv', 'temperatures_per_sign.csv', 'group_metrics.csv', 'summary.json')
FIVE_FILES = ('predictions_original_873.csv', 'temperature_per_sign.csv', 'summary.json')


def old_sources(root: Path, old_name: str) -> tuple[Path, Path]:
    return root / 'ensembles' / 'Figures' / old_name, root / 'ensembles' / 'res' / old_name


def dest_root(root: Path, old_name: str) -> Path:
    return root / 'res' / 'train' / 'pred' / 'calibration' / MIGRATION[old_name]


def target_dir(root: Path, name: str) -> Path:
    if name == 'ENET3':
        return dest_root(root, 'ten_cnn_temperature_original873')
    if name in ('raw_raw', 'seg_seg'):
        return dest_root(root, 'ten_cnn_temperature_original873_alternatives') / name
    if name == 'five_cnn':
        return dest_root(root, 'five_cnn_temperature_original873')
    raise ValueError(f'Unknown target {name}')


def five_dir_name(label: str, seed: int) -> str:
    return f'{label.lower().replace(" ", "_")}_m{seed}'


def seed_dir(root: Path, target: str, seed: int, label: str | None = None) -> Path:
    return target_dir(root, target) / (five_dir_name(label, seed) if label is not None else f'm{seed}')


def _read_csv(path: Path, fields: set[str], expected_rows: int | None = None) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        if not r.fieldnames or not fields.issubset(r.fieldnames):
            raise ValueError(f'{path}: missing columns {sorted(fields - set(r.fieldnames or []))}')
        rows = list(r)
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f'{path}: expected {expected_rows} data rows, got {len(rows)}')
    return rows


def _positive_number(s: object, label: str) -> float:
    try:
        value = float(s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label}: invalid number {s!r}') from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label}: expected positive finite value, got {value!r}')
    return value


def _nonnegative_number(s: object, label: str) -> float:
    try:
        value = float(s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label}: invalid number {s!r}') from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{label}: expected nonnegative finite value, got {value!r}')
    return value


def validate_complete(path: Path, seed: int, kind: str) -> None:
    """Only skip a run after checking its outputs; never trust directory existence alone."""
    required = FIVE_FILES if kind == 'five_cnn' else TEN_FILES
    missing = [f for f in required if not (path / f).is_file()]
    if missing:
        raise ValueError(f'INCOMPLETE: {path}: missing {missing}; inspect manually (never auto-overwrite).')
    try:
        summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
        if int(summary['seed']) != seed:
            raise ValueError('summary seed differs from directory')
        if kind == 'five_cnn':
            n_test = summary['original_test_n']
            n_cal = summary['calibration_n']
            temp = summary['calibration_only_fitted_temperatures']
            trows = _read_csv(path / 'temperature_per_sign.csv', {'sign', 'temperature'}, 7)
        else:
            n_test = summary['n_test']
            n_cal = summary['n_calibration']
            temp = summary['temperatures']
            trows = _read_csv(path / 'temperatures_per_sign.csv', {'sign', 'temperature'}, 7)
            grows = _read_csv(path / 'group_metrics.csv', {'group', 'n_images', 'calibrated_rmse', 'uncalibrated_rmse'})
            recorded_groups = summary.get('group_metrics')
            if not isinstance(recorded_groups, list) or len(grows) != len(recorded_groups):
                raise ValueError('group_metrics.csv inconsistent with summary')
            if {r['group'] for r in grows} != {'All', 'Fairer I-III', 'Darker IV-VI'}:
                raise ValueError('unexpected group metric names')
            if int(next(r['n_images'] for r in grows if r['group'] == 'All')) != 873:
                raise ValueError('All group n_images != 873')
            recorded_by_name = {r['group']: r for r in recorded_groups}
            if set(recorded_by_name) != {r['group'] for r in grows}:
                raise ValueError('group names disagree with summary')
            for row in grows:
                reference = recorded_by_name[row['group']]
                if int(row['n_images']) != int(reference['n_images']):
                    raise ValueError(f"{row['group']}: group image count disagrees with summary")
                for field in ('uncalibrated_rmse', 'calibrated_rmse', 'uncalibrated_mae', 'calibrated_mae'):
                    if not math.isclose(float(row[field]), float(reference[field]), rel_tol=0, abs_tol=1e-5):
                        raise ValueError(f"{row['group']}: {field} disagrees with summary")
        if int(n_test) != 873 or int(n_cal) != 352:
            raise ValueError(f'wrong calibration/test sizes: {n_cal}/{n_test}')
        if not isinstance(temp, dict) or set(temp) != SIGNS:
            raise ValueError(f'expected exactly 7 named sign temperatures; got {temp}')
        if {r['sign'] for r in trows} != SIGNS:
            raise ValueError('temperature CSV sign names differ from summary')
        for r in trows:
            actual = _positive_number(r['temperature'], f'{path}/{r["sign"]} temperature')
            reference = _positive_number(temp[r['sign']], f'{path}/{r["sign"]} summary temperature')
            if not math.isclose(actual, reference, rel_tol=0, abs_tol=2e-5):
                raise ValueError(f'temperature disagreement for {r["sign"]}')
        _nonnegative_number(summary['uncalibrated_rmse'], 'uncalibrated RMSE')
        _nonnegative_number(summary['calibrated_rmse'], 'calibrated RMSE')
        pred = _read_csv(path / 'predictions_original_873.csv',
                         {'filename', 'css_target', 'css_pred_uncalibrated', 'css_pred_temperature_scaled'}, 873)
        filenames = [r['filename'].strip() for r in pred]
        if not all(filenames) or len(set(filenames)) != 873:
            raise ValueError('missing/duplicate test filenames')
        for col, ref_key in [('css_pred_uncalibrated', 'uncalibrated_rmse'),
                             ('css_pred_temperature_scaled', 'calibrated_rmse')]:
            squares = []
            for row in pred:
                y = float(row['css_target'])
                p = float(row[col])
                if not (math.isfinite(y) and math.isfinite(p)):
                    raise ValueError(f'nonfinite prediction/target in {col}')
                squares.append((y-p)**2)
            calculated = math.sqrt(sum(squares)/len(squares))
            if not math.isclose(calculated, float(summary[ref_key]), abs_tol=1e-5, rel_tol=0):
                raise ValueError(f'{ref_key} does not reproduce saved prediction CSV ({calculated:.7f})')
        if kind != 'five_cnn':
            if any('Fitzpatrick' not in row for row in pred):
                raise ValueError('ten-CNN predictions lack Fitzpatrick groups')
            for group in grows:
                name = group['group']
                subset = pred if name == 'All' else [row for row in pred if
                    row['Fitzpatrick'].strip().upper() in (
                        {'I', 'II', 'III'} if name == 'Fairer I-III' else {'IV', 'V', 'VI'})]
                if len(subset) != int(group['n_images']):
                    raise ValueError(f'{name}: group count differs from predictions')
                for column, prefix in [('css_pred_uncalibrated', 'uncalibrated'),
                                       ('css_pred_temperature_scaled', 'calibrated')]:
                    errors = [float(row[column]) - float(row['css_target']) for row in subset]
                    computed = {'rmse': math.sqrt(sum(e*e for e in errors) / len(errors)),
                                'mae': sum(abs(e) for e in errors) / len(errors)}
                    for metric, value in computed.items():
                        if not math.isclose(value, float(group[f'{prefix}_{metric}']), rel_tol=0, abs_tol=1e-5):
                            raise ValueError(f'{name}: {prefix}_{metric} differs from predictions')
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'INVALID EXISTING RESULT: {path}: {exc}') from exc



def candidate_results(root: Path, target: str, seed: int, label: str | None = None) -> tuple[Path, ...]:
    """New destination first; historical physical folders and links thereafter."""
    new = seed_dir(root, target, seed, label)
    old_name = {
        'five_cnn': 'five_cnn_temperature_original873',
        'ENET3': 'ten_cnn_temperature_original873',
        'raw_raw': 'ten_cnn_temperature_original873_alternatives',
        'seg_seg': 'ten_cnn_temperature_original873_alternatives',
    }[target]
    suffix = Path(five_dir_name(label, seed) if label else f'm{seed}')
    if target in ('raw_raw', 'seg_seg'):
        suffix = Path(target) / suffix
    return (new, *(base / suffix for base in old_sources(root, old_name)))


def resolve_result(root: Path, target: str, seed: int, label: str | None = None) -> Path:
    candidates = candidate_results(root, target, seed, label)
    existing = [p for p in candidates if p.exists() or p.is_symlink()]
    if not existing:
        return candidates[0]
    physical = {p.resolve() for p in existing if p.is_dir()}
    if len(physical) > 1:
        raise ValueError(f'Conflicting result locations: {existing}')
    if any(not p.is_dir() for p in existing):
        raise ValueError(f'Broken or non-directory result path: {existing}')
    return existing[0]


def inspect_result(path: Path, seed: int, kind: str) -> str:
    if not path.exists() and not path.is_symlink():
        return 'MISSING'
    if not path.is_dir():
        raise ValueError(f'INCOMPLETE: result path is not a directory: {path}')
    validate_complete(path, seed, kind)
    return 'COMPLETE'


def selected_tasks(args):
    tasks = []
    for target in args.targets or TARGETS:
        labels = args.five_configs or tuple(FIVE_CONFIGS) if target == 'five_cnn' else (None,)
        for label in labels:
            for seed in args.seeds:
                tasks.append((target, label, seed))
    return tasks


def command_for(root: Path, target: str, label: str | None, seed: int, device: str) -> list[str]:
    base = [sys.executable, '-m']
    if target == 'five_cnn':
        return base + ['ensembles.temperature_scaling.calibrate_5cnn',
                       '--experiment_name', FIVE_CONFIGS[label], '--model_seed', str(seed),
                       '--output_dir', str(target_dir(root, target)), '--device', device]
    if target == 'ENET3':
        return base + ['ensembles.temperature_scaling.calibrate_ENET3',
                       '--seeds', str(seed), '--output_dir', str(target_dir(root, target)), '--device', device]
    return base + ['ensembles.temperature_scaling.calibrate_10cnn_alternatives',
                   '--combination', target, '--seeds', str(seed),
                   '--output_dir', str(target_dir(root, target).parent), '--device', device]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='?', choices=('status', 'run'), default='status')
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--targets', nargs='+', choices=TARGETS)
    p.add_argument('--five-config', dest='five_configs', action='append', choices=tuple(FIVE_CONFIGS))
    p.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args(argv)
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 for s in args.seeds):
        p.error('--seeds must be distinct nonnegative integers')
    if args.five_configs and (args.targets is not None and 'five_cnn' not in args.targets):
        p.error('--five-config requires five_cnn target')
    if args.action == 'run' and args.targets is None:
        p.error('run requires explicit --targets')
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    pending = []
    for target, label, seed in selected_tasks(args):
        path = resolve_result(root, target, seed, label)
        state = inspect_result(path, seed, 'five_cnn' if target == 'five_cnn' else 'ten_cnn')
        print(f'{target:14s} {label or "":12s} m{seed}: {"SKIP (verified complete)" if state == "COMPLETE" else "MISSING"}  {path}', flush=True)
        if state == 'MISSING':
            pending.append((target, label, seed))
    print(f'{len(pending)} missing of {len(selected_tasks(args))} requested results', flush=True)
    if args.action == 'status' or args.check_only:
        return
    if not (root / 'ensembles/utils.py').is_file():
        raise RuntimeError(f'Not an ENET repository root: {root}')
    for target, label, seed in pending:
        command = command_for(root, target, label, seed, args.device)
        print('GENERATE:', ' '.join(command), flush=True)
        subprocess.run(command, cwd=root, check=True)
        output = seed_dir(root, target, seed, label)
        validate_complete(output, seed, 'five_cnn' if target == 'five_cnn' else 'ten_cnn')
        print(f'PASS newly generated: {output}', flush=True)


if __name__ == '__main__':
    main()
