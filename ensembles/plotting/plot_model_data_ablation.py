#!/usr/bin/env python3
"""Plot Figure S8: calibrated ENET3 model and data ablation.

Style adapted from the true ten-model logit ensemble figure:
light blue (#8ecae6), warm brown (#a66a2c), black-edged filled markers,
translucent small model points, restrained grid, framed legend.

Two held-out populations, each with a 2 (model pipelines) x 2 (training sets) design:
  1. DATA1 test only (152 images)
  2. Entire frozen test set (873 images, INCLUDING those 152 DATA1 images)

For legacy ENET, each point is the MEAN of five independently evaluated
MobileNetV1 model RMSEs, with sample SE. Small translucent dots show those five RMSEs.
For ENET3, each point is the mean calibrated RMSE across five independent ten-CNN
raw+seg logit ensembles, with sample SE and individual seed dots. DATA1-only
ensembles use temperatures fitted on 49 DATA1 images; expanded-data ensembles
use temperatures fitted on 352 calibration images. Previous ENET uses
its original uncalibrated predictions.
Paired patient-cluster bootstrap 95% CIs for RMSE improvements are saved in
the summary CSV but not drawn on the clean two-panel dumbbell plot.

Read-only inputs from the historical full_test_2x2.py run and ten-CNN sweeps:
  <run-dir>/matched_873_predictions.csv
  <run-dir>/rmse_by_test_cohort.csv
No GPU or retraining required after the five DATA1-only seeds are evaluated.

Usage from the repository root:
  python -u ensembles/plotting/plot_model_data_ablation.py \
      --bootstrap 10000

Default read-only analysis directory (automatically detected in project):
  res/ablation_2x2/full_873/final/
  or the single run_*/ directory in res/ablation_2x2/full_873/
Figure: Figures/Fig-S8/ablation_2x2_panels_AB.{png,pdf,svg}
Standalone panels: add --single-panels-only (no panel letters or CSV changes).
Metrics/manifest: res/analysis/fig_s8/
Use --run-dir PATH if your analysis was relocated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.analysis.s8_seed_sweep import (SEEDS, DATASET, BRANCHES,
                                        experiment, seed_dir, validate_fixed_splits,
                                        verify_branch)
from ensembles.plotting.utils import (require_columns, save_figure,
                               sha256_file as digest)

FOLD_A = [f'legacy_DATA1_easi_pred_fold{i}' for i in range(1, 6)]
FOLD_B = [f'legacy_combined_easi_pred_fold{i}' for i in range(1, 6)]
PRED_COLS = FOLD_A + FOLD_B + [f'ec3_{condition}_m{seed}' for condition in ('old', 'new') for seed in SEEDS]
MODELS = ('ENET2', 'ENET3')
TRAIN_LABELS = ('Earlier dataset', 'Expanded dataset')
BLUE, ORANGE, GRAY = '#8ecae6', '#a66a2c', '0.72'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, default=None,
                   help='Existing ablation results folder. Default: auto-detect final/ or one run_*/ folder')
    p.add_argument('--figure-dir', '--output-root', dest='figure_dir', type=Path,
                   default=None,
                   help='Destination for the Figure S8 PNG/PDF/SVG files')
    p.add_argument('--results-dir', type=Path,
                   default=None,
                   help='Destination for fixed CSV/JSON figure results')
    # Accept the old command; both calibrated inputs are always used now.
    p.add_argument('--expanded-calibrated', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--DATA149-calibrated', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--bootstrap', type=int, default=10000,
                   help='Patient bootstrap draws; 0 disables confidence intervals')
    p.add_argument('--seed', type=int, default=20261019)
    p.add_argument('--single-panels-only', action='store_true',
                   help='Save separate DATA1 and full-test plots without panel letters; keep existing combined figure and results')
    return p.parse_args()


def resolve_run_dir(requested: Path | None) -> Path:
    """Find the frozen full-test results without assuming the run ID survived a rename."""
    if requested is not None:
        requested = requested.expanduser()
        if not requested.is_absolute():
            requested = Path.cwd() / requested
        return requested.resolve()
    # Script lives at <project>/ensembles/plotting/plot_model_data_ablation.py.
    base = Path(__file__).resolve().parents[2] / 'res' / 'ablation_2x2' / 'full_873'
    final = base / 'final'
    if (final / 'matched_873_predictions.csv').is_file():
        return final.resolve()
    candidates = sorted(
        d for d in base.glob('run_*')
        if d.is_dir() and (d / 'matched_873_predictions.csv').is_file()
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f'Could not uniquely identify the full-test analysis in {base}. '
            'Pass --run-dir PATH explicitly.'
        )
    return candidates[0].resolve()


def load_full_predictions(run_dir: Path):
    file = run_dir / 'matched_873_predictions.csv'
    if not file.is_file():
        raise FileNotFoundError(f'Missing {file}. Run full_test_2x2.py first.')
    df = pd.read_csv(file, dtype={'filename': str, 'folder': str, 'refno': str})
    required = {'filename', 'folder', 'refno', 'patient_key', 'truth', *FOLD_A, *FOLD_B}
    require_columns(df, required, file)
    if len(df) != 873 or df.filename.isna().any() or df.filename.duplicated().any():
        raise ValueError('Expected 873 distinct frozen test images')
    df['folder'] = df.folder.str.strip().str.casefold()
    counts = df.folder.value_counts().to_dict()
    if counts != {'DATA1': 152, 'DATA2': 226, 'DATA3': 495}:
        raise ValueError(f'Unexpected test cohorts: {counts}')
    if df['refno'].isna().any() or df['refno'].str.strip().eq('').any():
        raise ValueError('Missing refno')
    correct_keys = df.folder + '/' + df.refno.str.strip()
    if not df.patient_key.astype(str).eq(correct_keys).all():
        raise ValueError('Patient keys disagree with (cohort, refno); refusing to bootstrap')
    if not np.isfinite(df[['truth', *FOLD_A, *FOLD_B]].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite labels or predictions')
    return df


def attach_five_seeds(df: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Require the correct training condition and identical held-out labels."""
    splits = validate_fixed_splits(root)
    inputs = []
    calibration_metadata = root / 'res/ablation_2x2/DATA1_only_folds/metadata_calibrate.csv'
    calibration = pd.read_csv(calibration_metadata, dtype={'filename': str})
    DATA1_filenames = calibration.loc[calibration.folder.str.casefold().eq('DATA1'), 'filename'].tolist()
    if len(DATA1_filenames) != 49 or len(set(DATA1_filenames)) != 49 or set(DATA1_filenames) & set(df.filename):
        raise ValueError(f'{calibration_metadata}: invalid DATA1 calibration image set')
    inputs.append(calibration_metadata)
    for condition in ('old', 'new'):
        for seed in SEEDS:
            if condition == 'old':
                folder = seed_dir(root, seed) / 'ten_cnn'
                path = folder / 'predictions_original_873.csv'
                manifest_path = folder / 'manifest.json'
                if not manifest_path.is_file():
                    raise FileNotFoundError(f'Missing verified DATA1-only m{seed}: {manifest_path}')
                manifest = json.loads(manifest_path.read_text())
                if (manifest.get('training_condition') != 'DATA1-only'
                        or manifest.get('model_seed') != seed
                        or manifest.get('split_sha256') != splits['split_sha256']
                        or manifest.get('prediction_sha256') != digest(path)):
                    raise ValueError(f'{manifest_path}: wrong condition, seed, split, or hash')
                for branch in BRANCHES:
                    source = verify_branch(root, seed, branch, splits)
                    if manifest.get('branch_prediction_sha256', {}).get(branch) != digest(source):
                        raise ValueError(f'{manifest_path}: {branch} checkpoint lineage changed')
                inputs.append(manifest_path)
                original_path = path
                folder = root / f'res/analysis/fig_s8/DATA149_calibration/m{seed}'
                path = folder / 'predictions_original_873.csv'
                calibrated_manifest_path = folder / 'manifest.json'
                if not calibrated_manifest_path.is_file():
                    raise FileNotFoundError(
                        f'Missing DATA149 calibration for m{seed}: {calibrated_manifest_path}. '
                        'Run ensembles/analysis/calibrate_s8_DATA149.py to generate the '
                        'seed-specific calibration outputs before plotting Figure S8.'
                    )
                calibrated_manifest = json.loads(calibrated_manifest_path.read_text())
                if (calibrated_manifest.get('training_condition') != 'DATA1-only'
                        or calibrated_manifest.get('calibration_condition') != 'DATA1-only'
                        or calibrated_manifest.get('model_seed') != seed
                        or calibrated_manifest.get('n_calibration') != 49
                        or calibrated_manifest.get('n_test') != 873
                        or calibrated_manifest.get('split_sha256') != splits['split_sha256']
                        or calibrated_manifest.get('calibration_filenames') != DATA1_filenames
                        or calibrated_manifest.get('calibration_metadata_sha256') != digest(calibration_metadata)
                        or calibrated_manifest.get('original_ten_cnn_prediction_sha256') != digest(original_path)
                        or calibrated_manifest.get('branch_prediction_sha256') != manifest.get('branch_prediction_sha256')):
                    raise ValueError(f'{calibrated_manifest_path}: DATA149 calibration provenance mismatch')
                for name, sha in calibrated_manifest.get('outputs_sha256', {}).items():
                    if digest(folder / name) != sha:
                        raise ValueError(f'{folder / name}: DATA149 calibration output hash mismatch')
                if set(calibrated_manifest.get('outputs_sha256', {})) != {
                        'predictions_original_873.csv', 'temperatures_per_sign.csv',
                        'calibration_predictions_DATA149.csv'}:
                    raise ValueError(f'{calibrated_manifest_path}: incomplete DATA149 calibration outputs')
                inputs.extend([original_path, calibrated_manifest_path,
                               folder / 'temperatures_per_sign.csv',
                               folder / 'calibration_predictions_DATA149.csv'])
            else:
                folder = root / f'res/train/pred/calibration/ENET3_10cnn/m{seed}'
                path = folder / 'predictions_original_873.csv'
                summary_path = folder / 'summary.json'
                summary = json.loads(summary_path.read_text())
                sources = summary.get('archived_prediction_csvs', {})
                if (summary.get('seed') != seed or summary.get('n_test') != 873
                        or set(sources) != {'Raw 1', 'Segmented 1'}):
                    raise ValueError(f'{summary_path}: wrong expanded dataset or seed')
                for branch, label in (('raw', 'Raw 1'), ('nnseg', 'Segmented 1')):
                    source = sources[label]
                    expected_run = Path('res/train/pred') / experiment(branch) / DATASET / f'run_0001_m{seed}'
                    if Path(source).parent != expected_run:
                        raise ValueError(f'{summary_path}: wrong expanded dataset or seed')
                    if not (root / source).is_file():
                        raise FileNotFoundError(root / source)
                    for fold in range(1, 6):
                        checkpoint = root / expected_run / 'models' / f'{experiment(branch)}_{DATASET}_fold{fold}.pt'
                        if not checkpoint.is_file():
                            raise FileNotFoundError(checkpoint)
                inputs.append(summary_path)
            frame = pd.read_csv(path, dtype={'filename': str})
            selected_col = 'css_pred_temperature_scaled'
            needed = {'filename', 'css_target', selected_col}
            if not needed <= set(frame) or len(frame) != 873 or not frame.filename.is_unique:
                raise ValueError(f'{path}: invalid frozen prediction table')
            if set(frame.filename) != set(df.filename):
                raise ValueError(f'{path}: held-out image set differs')
            aligned = frame.set_index('filename').loc[df.filename]
            if not np.allclose(aligned.css_target.to_numpy(float), df.truth.to_numpy(float), atol=1e-6, rtol=0):
                raise ValueError(f'{path}: held-out targets differ')
            values = aligned[selected_col].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f'{path}: non-finite {selected_col} predictions')
            if condition == 'new':
                temp_path = folder / 'temperatures_per_sign.csv'
                if not temp_path.is_file():
                    raise FileNotFoundError(f'Missing calibration temperatures: {temp_path}')
                temps = pd.read_csv(temp_path)
                expected_signs = {'lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed'}
                recorded = summary.get('temperatures', {})
                if (summary.get('n_calibration') != 352 or set(recorded) != expected_signs
                        or set(temps.columns) < {'sign', 'temperature'}
                        or len(temps) != 7 or set(temps.sign) != expected_signs
                        or not np.isfinite(temps.temperature.to_numpy(float)).all()
                        or (temps.temperature.to_numpy(float) <= 0).any()
                        or any(not np.isclose(float(row.temperature), float(recorded[row.sign]), atol=2e-5, rtol=0)
                               for row in temps.itertuples())
                        or not np.isclose(np.sqrt(np.mean((values - df.truth.to_numpy(float)) ** 2)),
                                          float(summary.get('calibrated_rmse', np.nan)), atol=1e-5, rtol=0)):
                    raise ValueError(f'{folder}: calibration provenance or calibrated RMSE mismatch')
                inputs.append(temp_path)
            if condition == 'old':
                for test_name, mask in [('full_873', np.ones(len(df), bool)),
                                        ('DATA1_152', df.folder.eq('DATA1').to_numpy())]:
                    expected_rmse = calibrated_manifest.get('metrics', {}).get(test_name, {}).get('calibrated_rmse')
                    actual_rmse = np.sqrt(np.mean((values[mask] - df.truth.to_numpy(float)[mask]) ** 2))
                    if not np.isclose(actual_rmse, float(expected_rmse or np.nan), atol=1e-6, rtol=0):
                        raise ValueError(f'{folder}: {test_name} DATA149 calibrated RMSE mismatch')
            df[f'ec3_{condition}_m{seed}'] = values
            inputs.append(path)
    return df, inputs


def estimate_from_error2(err2):
    individual = np.sqrt(err2.mean(axis=0))
    points = np.array([individual[:5].mean(), individual[5:10].mean(),
                       individual[10:15].mean(), individual[15:20].mean()])
    return points, individual


def bootstrap_gains(err2, patients, n_boot, seed):
    """Resample unique patients and preserve all their images within a draw."""
    if n_boot == 0:
        return np.full((2, 2), np.nan)
    codes, unique = pd.factorize(patients, sort=True)
    if len(unique) < 2:
        raise ValueError('Patient bootstrap requires at least two unique patients')
    n_patient = len(unique)
    sums = np.zeros((n_patient, err2.shape[1]), dtype=float)
    np.add.at(sums, codes, err2)
    counts = np.bincount(codes, minlength=n_patient).astype(float)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2), dtype=float)
    for start in range(0, n_boot, 200):
        end = min(n_boot, start + 200)
        draws = rng.integers(0, n_patient, size=(end - start, n_patient))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        rmse = np.sqrt(means)
        legacy_a, legacy_b = rmse[:, :5].mean(axis=1), rmse[:, 5:10].mean(axis=1)
        boot[start:end, 0] = legacy_a - legacy_b
        boot[start:end, 1] = rmse[:, 10:15].mean(axis=1) - rmse[:, 15:20].mean(axis=1)
    return np.quantile(boot, [.025, .975], axis=0).T


def analyze(df, n_boot, seed):
    output, details = [], {}
    for name, sub in [('DATA1 test', df.loc[df.folder.eq('DATA1')]),
                      ('Full test', df)]:
        y = sub.truth.to_numpy(float)
        x = sub[PRED_COLS].to_numpy(float)
        err2 = (x - y[:, None])**2
        points, individual = estimate_from_error2(err2)
        cis = bootstrap_gains(err2, sub.patient_key, n_boot,
                              seed + (0 if name == 'DATA1 test' else 1))
        gains = np.array([points[0] - points[1], points[2] - points[3]])
        legacy_se = np.array([individual[:5].std(ddof=1),
                              individual[5:10].std(ddof=1)]) / np.sqrt(5)
        seed_se = np.array([individual[10:15].std(ddof=1), individual[15:20].std(ddof=1)]) / np.sqrt(5)
        details[name] = {'points': points, 'single_models': individual,
                         'legacy_se': legacy_se, 'seed_se': seed_se,
                         'gains': gains, 'ci': cis, 'n': len(sub),
                         'patients': sub.patient_key.nunique()}
        for i, key in enumerate(['legacy_old', 'legacy_new', 'ec3_old', 'ec3_new']):
            output.append({'test_set': name, 'n_images': len(sub),
                           'n_patients': sub.patient_key.nunique(),
                           'configuration': key, 'rmse': points[i],
                           'sample_se': seed_se[i - 2] if i >= 2 else legacy_se[i],
                           **({f'seed_{s}_rmse': individual[10 + 5 * (i - 2) + k]
                               for k, s in enumerate(SEEDS)} if i >= 2 else {}),
                           'gain_old_minus_new': gains[0 if i < 2 else 1],
                           'gain_ci95_low': cis[0 if i < 2 else 1, 0],
                           'gain_ci95_high': cis[0 if i < 2 else 1, 1]})
    return pd.DataFrame(output), details


def crosscheck(run_dir, details):
    """Ensure results exactly match original full_873 reporting, no label mixups."""
    file = run_dir / 'rmse_by_test_cohort.csv'
    if not file.is_file():
        raise FileNotFoundError(f'Missing original results summary: {file}')
    reference = pd.read_csv(file).set_index('test_cohort', verify_integrity=True)
    keys = ['legacy_DATA1', 'legacy_combined']
    for group, cohort in [('DATA1 test', 'DATA1'), ('Full test', 'all')]:
        expected = reference.loc[cohort, keys].to_numpy(float)
        actual = details[group]['points'][:2]
        if not np.allclose(expected, actual, atol=1e-8, rtol=0):
            raise ValueError(f'RMSE mismatch for {group}: original={expected}, recomputed={actual}')
        print(f'PASS {group:9s} (n={details[group]["n"]}, patients={details[group]["patients"]}): '
              + ' / '.join(f'{v:.6f}' for v in actual), flush=True)


def plot(details, output: Path, *, single_panels_only=False):
    """Save the combined Figure S8 or its two standalone views."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 14,
        'text.color': 'black',
        'axes.labelcolor': 'black',
    })
    all_x = np.asarray([v for d in details.values() for v in d['single_models']], float)
    margin = max(0.08, float(np.ptp(all_x)) * 0.12)
    x_limits = (float(all_x.min() - margin), float(all_x.max() + margin))

    handles = [
        Line2D([0], [0], marker='o', linestyle='None',
               markerfacecolor=color, markeredgecolor='black',
               markeredgewidth=1.1, markersize=11, label=label)
        for color, label in zip((BLUE, ORANGE), TRAIN_LABELS)
    ]

    def draw_panel(ax, name, panel=None):
        d = details[name]
        ax.set_axisbelow(True)
        for y in (1., 0.):
            ax.axhline(y, color='0.92', linewidth=1.0, zorder=0)
        ax.grid(axis='x', linestyle='--', alpha=.30)

        for j, y in enumerate((1., 0.)):
            old, new = map(float, d['points'][2*j:2*j + 2])
            ax.plot([old, new], [y, y], color=GRAY, linewidth=1.8,
                    solid_capstyle='round', zorder=1)

            small_y = y + np.linspace(-.028, .028, 5)
            offset = 0 if j == 0 else 10
            for fold_values, color in ((d['single_models'][offset:offset+5], BLUE),
                                       (d['single_models'][offset+5:offset+10], ORANGE)):
                ax.scatter(fold_values, small_y, s=42, color=color,
                           alpha=.28, edgecolors='black', linewidths=.5, zorder=2)
            point_se = d['legacy_se'] if j == 0 else d['seed_se']
            ax.errorbar([old, new], [y, y], xerr=point_se, fmt='none',
                        ecolor='black', elinewidth=1.2, capsize=4, zorder=4)
            ax.scatter([old, new], [y, y], s=165, c=[BLUE, ORANGE],
                       edgecolors='black', linewidths=1.2, zorder=5)
            for k, (x, shift) in enumerate(((old, 17), (new, -20))):
                label = f'{x:.3f} ± {point_se[k]:.3f}'
                ax.annotate(label, xy=(x, y), xytext=(0, shift),
                            textcoords='offset points', ha='center', va='center',
                            fontsize=12.4, color='black',
                            bbox=dict(facecolor='white', edgecolor='none', pad=.7),
                            zorder=6)

        ax.set_xlim(*x_limits)
        ax.set_ylim(-.36, 1.36)
        ax.set_yticks([1., 0.])
        ax.set_yticklabels(MODELS, fontsize=14, fontweight='normal')
        if panel is not None:
            ax.text(-0.03, 1.115, panel, transform=ax.transAxes,
                    fontsize=23, fontweight='bold', ha='left', va='bottom',
                    clip_on=False)
        ax.tick_params(axis='both', labelsize=13)
        ax.set_xlabel('RMSE', fontsize=15, labelpad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def add_legend(fig, center_x=.5):
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(center_x, .985),
                   ncol=2, frameon=True, facecolor='white', edgecolor='0.85',
                   fontsize=14, columnspacing=1.5, handletextpad=.6)

    if single_panels_only:
        for name, stem in (('DATA1 test', 'ablation_2x2_DATA1_152'),
                           ('Full test', 'ablation_2x2_full_873')):
            fig, ax = plt.subplots(figsize=(8.2, 5.0), facecolor='white')
            draw_panel(ax, name)
            fig.subplots_adjust(left=.23, right=.97, bottom=.16, top=.73)
            add_legend(fig, center_x=(ax.get_position().x0 + ax.get_position().x1) / 2)
            save_figure(fig, output / stem, formats=('png', 'pdf', 'svg'),
                        dpi=320, facecolor='white', print_saved=True)
        return

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.0),
                             sharex=True, sharey=True, facecolor='white')
    for ax, name, panel in zip(axes, ('DATA1 test', 'Full test'), ('a', 'b')):
        draw_panel(ax, name, panel)
    axes[1].tick_params(axis='y', labelleft=True)
    add_legend(fig)
    fig.subplots_adjust(left=.125, right=.985, bottom=.15, top=.73, wspace=.55)
    save_figure(fig, output / 'ablation_2x2_panels_AB',
                formats=('png', 'pdf', 'svg'), dpi=320,
                facecolor='white', print_saved=True)


def main():
    args = parse_args()
    if args.bootstrap != 0 and args.bootstrap < 100:
        raise ValueError('--bootstrap must be 0 or >= 100')
    run = resolve_run_dir(args.run_dir)
    df = load_full_predictions(run)
    df, seed_inputs = attach_five_seeds(df, Path(__file__).resolve().parents[2])
    summary, details = analyze(df, 0 if args.single_panels_only else args.bootstrap, args.seed)
    summary['prediction_protocol'] = summary['configuration'].map({
        'legacy_old': 'uncalibrated', 'legacy_new': 'uncalibrated',
        'ec3_old': 'DATA149_temperature_scaled',
        'ec3_new': 'expanded352_temperature_scaled',
    })
    crosscheck(run, details)
    fig_dir = (args.figure_dir or Path('Figures/Fig-S8')).expanduser().resolve()
    results_dir = (args.results_dir or Path('res/analysis/fig_s8')).expanduser().resolve()
    # Only update the plot outputs; never write to, move, or overwrite the source run.
    if fig_dir == results_dir:
        raise ValueError('Figures and tabular results must be in different directories')
    if args.single_panels_only:
        standalone = [fig_dir / f'{stem}.{ext}'
                      for stem in ('ablation_2x2_DATA1_152', 'ablation_2x2_full_873')
                      for ext in ('png', 'pdf', 'svg')]
        if any(path.exists() for path in standalone):
            raise FileExistsError('Standalone Figure S8 outputs already exist; refusing to overwrite')
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot(details, fig_dir, single_panels_only=True)
        return
    figure_paths = [fig_dir / f'ablation_2x2_panels_AB.{ext}'
                    for ext in ('png', 'pdf', 'svg')]
    summary_path = results_dir / 'ablation_2x2_panels_AB_metrics.csv'
    manifest_path = results_dir / 'ablation_2x2_panels_AB_manifest.json'
    if summary_path.exists() or manifest_path.exists() or any(p.exists() for p in figure_paths):
        raise FileExistsError('Figure S8 outputs already exist; refusing to overwrite')
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    plot(details, fig_dir)
    input_files = [run / 'matched_873_predictions.csv',
                   run / 'rmse_by_test_cohort.csv', *seed_inputs]
    manifest_path.write_text(json.dumps({
        'panel_A': 'DATA1 subset of frozen test, n=152',
        'panel_B': 'Entire frozen test set, n=873, including the DATA1 subset',
        'input_analysis_directory': str(run),
        'read_only_input_files': {str(p): digest(p) for p in input_files},
        'figure_files': [str(p) for p in figure_paths],
        'metrics_csv': str(summary_path),
        'bootstrap_draws': args.bootstrap,
        'bootstrap_seed': args.seed,
        'prediction_protocol': {
            'legacy_old': 'uncalibrated', 'legacy_new': 'uncalibrated',
            'ec3_old': 'DATA149_temperature_scaled',
            'ec3_new': 'expanded352_temperature_scaled',
        },
        'definitions': 'ENET2: original mean RMSE ± sample SE of 5 individual CNNs; ENET3: mean RMSE ± sample SE of five independent ten-CNN logit ensembles (seeds 42–46)',
        'figure_note': ('DATA1-only ENET3 is temperature-scaled on 49 DATA1 calibration images; '
                        'expanded-dataset ENET3 is temperature-scaled on 352 calibration images. '
                        'Previous ENET remains uncalibrated. The ENET3 difference and bootstrap interval '
                        'vary both training dataset and calibration cohort size/composition. '
                        'Patient-bootstrap CIs are in the CSV and not drawn on the figure.')
    }, indent=2) + '\n')
    print('Read-only source directory:', run, flush=True)
    print('Figures only:', fig_dir, flush=True)
    print('CSV/JSON only:', results_dir, flush=True)
    print('Metrics:', summary_path, flush=True)
    print('Manifest:', manifest_path, flush=True)
    print('PASS: All original test images, results and checkpoints left untouched.', flush=True)


if __name__ == '__main__':
    main()
