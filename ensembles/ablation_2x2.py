#!/usr/bin/env python3
"""ENET 2x2 DATA1 ablation: unified, READ-ONLY analysis + safe helper archive.

Run from the repository root in the project's Apptainer SIF:
    python -u ensembles/ablation_2x2.py analyze
    python -u ensembles/ablation_2x2.py cleanup           # preview ONLY
    python -u ensembles/ablation_2x2.py cleanup --apply    # move, never delete

ANALYSIS
  A/B: mean of 5 INDIVIDUAL legacy MobileNetV1 RMSEs, no model averaging.
  C/D: one 10-model ENET3 raw+nnseg logit ensemble, seed 42.
  Identical frozen 152 DATA1 test images, patient IDs, and EASI targets.
  Confidence intervals: paired patient-cluster bootstrap on the *same*
  patients, conditional on the existing trained models. They do not quantify
  model-seed/training/split uncertainty and cannot replicate original 10-fold CV.

CLEANUP
  Only moves selected temporary helper scripts into a dated archive under
  ensembles/_archive. Retains training code, tests, dataset, model checkpoints,
  existing analysis CSVs/figures and Git history. Dry-run is the default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

# Files deliberately archived only on explicit --apply. TRAINING SCRIPTS STAY.
ARCHIVE_CANDIDATES = (
    "ensembles/evaluate_legacy_fold_test.py",
    "ensembles/evaluate_legacy_single_models_DATA1_v2.py",
    "ensembles/score_legacy_5_DATA1.py",
    "ensembles/score_ec3_10_from_csvs.py",
    "ensembles/plots/plot_2x2_data_ablation.py",
)
LEGACY_PREDS = (
    "DATA1_only_individual_predictions.csv",
    "combined_data_individual_predictions.csv",
)
EASI_SIGNS = ("lic", "ery", "exc", "oed")
FOLD_COLS = tuple(f"easi_pred_fold{i}" for i in range(1, 6))
LABELS = ("Legacy / DATA1 only", "Legacy / combined data",
          "ENET3 / DATA1 only", "ENET3 / combined data")


def latest_result(root: Path, folder: str, glob: str) -> Path:
    parent = root / folder
    hits = list(parent.glob(glob))
    if not hits:
        raise FileNotFoundError(
            f"No '{glob}' inside {parent}. Pass an explicit source folder with --help.")
    # Unique timestamped dirs; directory names contain the run timestamp.
    hits.sort(key=lambda f: (f.parent.name, str(f)))
    return hits[-1].parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_preds(path: Path, truth: pd.DataFrame, columns: tuple[str, ...], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype={'filename': str})
    need = {'filename', 'easi_target', *columns}
    if not need.issubset(df.columns):
        raise ValueError(f"{label}: missing columns {sorted(need - set(df.columns))}: {path}")
    if df['filename'].isna().any() or df['filename'].duplicated().any():
        raise ValueError(f"{label}: missing/duplicate filenames: {path}")
    df = df.set_index('filename').sort_index()
    if not df.index.equals(truth.index):
        missing = list(truth.index.difference(df.index))[:5]
        extra = list(df.index.difference(truth.index))[:5]
        raise ValueError(f"{label}: wrong frozen test membership. missing={missing} extra={extra}")
    for col in ('easi_target', *columns):
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: nonfinite {col}")
    if not np.allclose(df['easi_target'].to_numpy(float), truth['truth'].to_numpy(float),
                       rtol=0, atol=1e-5):
        raise ValueError(f"{label}: targets differ from frozen metadata")
    if 'refno' in df:
        got = df['refno'].astype(str).str.strip()
        expected = truth['refno'].astype(str).str.strip()
        if not got.equals(expected):
            raise ValueError(f"{label}: patient refno differs from frozen metadata")
    return df


def compute_metrics(squared_errors: np.ndarray) -> dict[str, float]:
    """Return one metric per condition. Last dimension is twelve prediction columns."""
    by_model = np.sqrt(np.mean(squared_errors, axis=-2))  # (..., 12)
    if by_model.shape[-1] != 12:
        raise ValueError(f"Expected ten legacy predictions plus C/D, got {by_model.shape}")
    a, b = by_model[..., :5], by_model[..., 5:10]
    c, d = by_model[..., 10], by_model[..., 11]
    legacy_a = a.mean(axis=-1)
    legacy_b = b.mean(axis=-1)
    return {
        'legacy_DATA1': legacy_a,
        'legacy_combined': legacy_b,
        'ec3_DATA1': c,
        'ec3_combined': d,
        'legacy_extra_data_gain': legacy_a - legacy_b,
        'ec3_extra_data_gain': c - d,
        'data_gain_difference_ec3_minus_legacy': (c - d) - (legacy_a - legacy_b),
        'legacy_vs_ec3_DATA1': legacy_a - c,
        'legacy_vs_ec3_combined': legacy_b - d,
        'legacy_extra_data_relative_pct': 100 * (legacy_a - legacy_b) / legacy_a,
        'ec3_extra_data_relative_pct': 100 * (c - d) / c,
    }


def bootstrap_patient(errs: np.ndarray, patient_ids: pd.Series,
                      n_boot: int, seed: int) -> tuple[dict, dict[str, np.ndarray]]:
    """Patient bootstrap: each replicate takes all images from each sampled patient."""
    ids, groups = pd.factorize(patient_ids, sort=True)
    n_patients = len(groups)
    counts = np.bincount(ids).astype(float)
    sums = np.zeros((n_patients, errs.shape[1]), dtype=float)
    np.add.at(sums, ids, errs ** 2)
    observed = compute_metrics((errs ** 2)[None, :, :])
    observed = {k: float(v[0]) for k, v in observed.items()}
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(n_boot, dtype=float) for name in observed}
    for lo in range(0, n_boot, 250):
        hi = min(lo + 250, n_boot)
        samples = rng.integers(n_patients, size=(hi - lo, n_patients))
        total_sq = sums[samples].sum(axis=1)
        n_images = counts[samples].sum(axis=1)
        rmses = np.sqrt(total_sq / n_images[:, None])
        a = rmses[:, :5].mean(axis=1)
        b = rmses[:, 5:10].mean(axis=1)
        c = rmses[:, 10]
        d = rmses[:, 11]
        repl = {
            'legacy_DATA1': a, 'legacy_combined': b,
            'ec3_DATA1': c, 'ec3_combined': d,
            'legacy_extra_data_gain': a-b, 'ec3_extra_data_gain': c-d,
            'data_gain_difference_ec3_minus_legacy': (c-d)-(a-b),
            'legacy_vs_ec3_DATA1': a-c, 'legacy_vs_ec3_combined': b-d,
            'legacy_extra_data_relative_pct': 100*(a-b)/a,
            'ec3_extra_data_relative_pct': 100*(c-d)/c,
        }
        for key, value in repl.items():
            draws[key][lo:hi] = value
    return observed, draws


def plot_figure(out: Path, metrics: dict[str, float], ci: dict,
                legacy_rmse_a: np.ndarray, legacy_rmse_b: np.ndarray):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blue, orange, gray = '#376F9B', '#CF8650', '#73808B'
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0),
                                  gridspec_kw={'width_ratios': [1.75, 1]},
                                  constrained_layout=True)
    y = [1.0, 0.0]
    for i, (s, c) in enumerate((('legacy_DATA1', 'legacy_combined'),
                                 ('ec3_DATA1', 'ec3_combined'))):
        a, b = metrics[s], metrics[c]
        ax.plot([a, b], [y[i], y[i]], color=gray, lw=2, zorder=1)
        ax.scatter([a, b], [y[i], y[i]], c=[blue, orange], s=100, zorder=4,
                   edgecolors='white', linewidths=1.25)
        # Vertical offsets prevent close values from overlapping labels.
        ax.annotate(f'{a:.3f}', (a, y[i]), xytext=(0, 13),
                    textcoords='offset points', ha='center', fontsize=10, color=blue)
        ax.annotate(f'{b:.3f}', (b, y[i]), xytext=(0, -20),
                    textcoords='offset points', ha='center', fontsize=10, color=orange)
    # Tiny, lightly colored dots show INDIVIDUAL legacy models, not uncertainty of a 10-model ensemble.
    offsets = np.linspace(-.065, .065, 5)
    ax.scatter(legacy_rmse_a, y[0] + offsets, marker='o', s=18, c=blue,
               alpha=.35, edgecolors='none', zorder=2)
    ax.scatter(legacy_rmse_b, y[0] + offsets, marker='o', s=18, c=orange,
               alpha=.35, edgecolors='none', zorder=2)
    ax.set_yticks(y, ['Legacy ENET\n5 individual models',
                      'ENET3\n10-model ensemble'])
    ax.set_ylim(-.55, 1.55)
    all_values = [*legacy_rmse_a, *legacy_rmse_b,
                  metrics['ec3_DATA1'], metrics['ec3_combined']]
    span = max(all_values) - min(all_values)
    pad = max(.09, .14 * span)
    ax.set_xlim(min(all_values)-pad, max(all_values)+pad)
    ax.set_xlabel('EASI RMSE · held-out DATA1 (lower is better)')
    ax.set_title('a  Test-set performance', loc='left', fontsize=12, weight='semibold')
    ax.grid(axis='x', color='#D9DDE1', alpha=.7)
    ax.set_axisbelow(True)
    for spine in ('top', 'right', 'left'): ax.spines[spine].set_visible(False)
    ax.tick_params(axis='y', length=0)
    legend = [Line2D([], [], marker='o', color='none', markerfacecolor=blue,
                     markeredgecolor='white', markersize=9, label='DATA1-only training'),
              Line2D([], [], marker='o', color='none', markerfacecolor=orange,
                     markeredgecolor='white', markersize=9, label='DATA1 + DATA2 + DATA3 training')]
    fig.legend(handles=legend, loc='outside upper center', ncol=2, frameon=False,
               bbox_to_anchor=(.52, 1.09))

    names = ['Legacy ENET', 'ENET3']
    keys = ['legacy_extra_data_gain', 'ec3_extra_data_gain']
    for j, key in enumerate(keys):
        val = metrics[key]
        lo, hi = ci[key]
        yy = 1-j
        ax2.plot([lo, hi], [yy, yy], color=gray, linewidth=3, zorder=2)
        ax2.scatter([val], [yy], s=85, c=orange, edgecolors='white', zorder=4)
        ax2.text(val, yy+.18, f'{val:+.3f}', ha='center', fontsize=10)
    ax2.axvline(0, color='#686868', ls='--', lw=1.1)
    ax2.set_yticks([1, 0], names)
    ax2.set_ylim(-.55, 1.55)
    ax2.set_xlabel('Reduction in RMSE with additional data')
    ax2.set_title('b  Paired improvement (95% CI)', loc='left', fontsize=12, weight='semibold')
    xvalues = [0, *[v for k in keys for v in (metrics[k], *ci[k])]]
    xspan = max(xvalues)-min(xvalues)
    ax2.set_xlim(min(xvalues)-max(.025, .12*xspan), max(xvalues)+max(.035, .12*xspan))
    ax2.grid(axis='x', color='#D9DDE1', alpha=.7)
    ax2.set_axisbelow(True)
    for spine in ('top','right','left'):ax2.spines[spine].set_visible(False)
    ax2.tick_params(axis='y', length=0)

    fig.suptitle('Effect of training dataset composition on EASI severity prediction',
                 fontsize=13, weight='semibold', y=1.16)
    # Footnote intentionally differentiates run-level SD and patient bootstrap CI.
    fig.text(.01, -.06,
             'Held-out DATA1: 152 images. Legacy: mean of 5 independently scored models (small dots); '
             'ENET3: 10-model logit ensemble (seed 42).\n'
             'Panel b: paired patient-cluster bootstrap 95% intervals, conditional on these fitted models; '
             'not training-seed uncertainty.', fontsize=8, color='#4E5964')
    for ext in ('png','pdf','svg'):
        path = out / f'DATA1_2x2_ablation.{ext}'
        fig.savefig(path, dpi=320, bbox_inches='tight', facecolor='white')
        print('Saved figure:', path, flush=True)
    plt.close(fig)


def analyze(args):
    root = args.project_root.resolve()
    base = root / args.ablation_root
    legacy_dir = ((root/args.legacy_predictions_dir).resolve()
                  if args.legacy_predictions_dir else latest_result(base, 'legacy_single_models',
                      'run_*/DATA1_only_individual_predictions.csv'))
    ec3_c_dir = ((root/args.ec3_DATA1_dir).resolve() if args.ec3_DATA1_dir else
                 latest_result(base, 'ec3_C_DATA1_evaluation', 'DATA1_10models_*/test_predictions.csv'))
    ec3_d_dir = ((root/args.ec3_combined_dir).resolve() if args.ec3_combined_dir else
                 latest_result(base, 'ec3_D_all_data_evaluation', 'DATA1_10models_*/test_predictions.csv'))
    meta_path = (root / args.metadata).resolve()
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    meta = pd.read_csv(meta_path, dtype={'filename': str, 'refno': str})
    required = {'filename','folder','refno',*EASI_SIGNS}
    if not required.issubset(meta.columns):
        raise ValueError(f'Frozen metadata missing: {sorted(required - set(meta.columns))}')
    if len(meta) != 873 or meta['filename'].isna().any() or meta['filename'].duplicated().any():
        raise ValueError('Expected 873 unique frozen test image filenames')
    meta = meta[meta['folder'].astype(str).str.strip().str.casefold().eq('DATA1')].copy()
    if len(meta) != 152: raise ValueError(f'Expected 152 DATA1 test images, got {len(meta)}')
    if meta['refno'].isna().any() or meta['refno'].astype(str).str.strip().eq('').any():
        raise ValueError('Cannot patient-bootstrap with missing DATA1 refno')
    meta['truth'] = meta[list(EASI_SIGNS)].apply(pd.to_numeric, errors='raise').sum(axis=1)
    meta = meta.set_index('filename').sort_index()
    loaded = [
        read_preds(legacy_dir / LEGACY_PREDS[0], meta, FOLD_COLS, LABELS[0]),
        read_preds(legacy_dir / LEGACY_PREDS[1], meta, FOLD_COLS, LABELS[1]),
        read_preds(ec3_c_dir / 'test_predictions.csv', meta, ('easi_pred',), LABELS[2]),
        read_preds(ec3_d_dir / 'test_predictions.csv', meta, ('easi_pred',), LABELS[3]),
    ]
    y = meta.truth.to_numpy(dtype=float)
    predcols = [*[frame[list(FOLD_COLS)].to_numpy(float) for frame in loaded[:2]],
                loaded[2][['easi_pred']].to_numpy(float),
                loaded[3][['easi_pred']].to_numpy(float)]
    predmat = np.hstack(predcols)
    errors = predmat - y[:, None]
    means = np.sqrt(np.mean(errors**2, axis=0))
    observed, boots = bootstrap_patient(errors, meta.refno, args.bootstrap, args.seed)
    ci = {k: tuple(float(x) for x in np.quantile(v, [.025, .975])) for k,v in boots.items()}

    print('\n'+'='*76, flush=True)
    print(f'2×2 DATA1 ABLATION | {len(meta)} images | {meta.refno.nunique()} independent refno IDs', flush=True)
    print('PASS: four prediction files have exactly identical frozen test membership and truth', flush=True)
    print('LEGACY: mean of five single-model RMSEs, NOT the five-model probability ensemble',flush=True)
    print('ENET3: seed-42 ten-model logit ensemble, NOT mean of ten RMSEs',flush=True)
    print('-'*76, flush=True)
    for label, key, fold in ((LABELS[0], 'legacy_DATA1', means[:5]),
                              (LABELS[1], 'legacy_combined', means[5:10])):
        print(f'{label:<37} {observed[key]:.6f} ± {np.std(fold,ddof=1):.6f} (across 5 individual models)',flush=True)
    for label,key in ((LABELS[2], 'ec3_DATA1'), (LABELS[3], 'ec3_combined')):
        print(f'{label:<37} {observed[key]:.6f}',flush=True)
    print('-'*76, flush=True)
    for key in ('legacy_extra_data_gain','ec3_extra_data_gain',
                'data_gain_difference_ec3_minus_legacy', 'legacy_vs_ec3_combined'):
        lo, hi = ci[key]
        print(f'{key}: {observed[key]:+.6f} | patient bootstrap 95% CI [{lo:+.6f}, {hi:+.6f}]',flush=True)
    print('CAUTION: patient sampling CIs exclude model-training seed and protocol uncertainty.',flush=True)
    print('READ-ONLY inputs:', flush=True)
    for tag, source in zip(('A legacy','B legacy','C ENET3','D ENET3'),
                           (legacy_dir/LEGACY_PREDS[0], legacy_dir/LEGACY_PREDS[1],
                            ec3_c_dir/'test_predictions.csv', ec3_d_dir/'test_predictions.csv')):
        print(f'  {tag}: {source}', flush=True)

    out_root = (root / args.output_root).resolve()
    out = out_root / f'run_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}'
    out.mkdir(parents=True, exist_ok=False)
    rows = [{'metric': k, 'estimate': float(observed[k]), 'ci95_low': ci[k][0],
             'ci95_high': ci[k][1]} for k in observed]
    pd.DataFrame(rows).to_csv(out/'paired_patient_bootstrap_summary.csv',index=False)
    pd.DataFrame({'model': [*['Legacy DATA1']*5, *['Legacy combined']*5],
                  'fold': list(range(1,6))*2, 'rmse': means[:10]}).to_csv(
                      out/'legacy_individual_model_rmses.csv',index=False)
    cols = [*['legacy_DATA1_fold'+str(i) for i in range(1,6)],
            *['legacy_combined_fold'+str(i) for i in range(1,6)],
            'ec3_DATA1_10model', 'ec3_combined_10model']
    frame = meta[['refno', 'folder', 'truth']].copy()
    frame[cols] = predmat
    frame.reset_index().to_csv(out/'matched_152_DATA1_predictions.csv',index=False)
    sources = [legacy_dir / LEGACY_PREDS[0], legacy_dir/LEGACY_PREDS[1],
               ec3_c_dir/'test_predictions.csv', ec3_d_dir/'test_predictions.csv',meta_path]
    report = {
        'source_files': [{'path':str(s), 'sha256':sha256_file(s)} for s in sources],
        'n_test_images':len(meta), 'n_test_patients':int(meta.refno.nunique()),
        'n_bootstrap': args.bootstrap, 'bootstrap_seed':args.seed,
        'legacy_protocol':'mean RMSE of 5 separately trained single-model MobileNetV1 on SAME 152 DATA1 test images',
        'ec3_protocol':'one seed-42 ten-model (5 raw+5 segmented) uncalibrated logit ensemble',
        'not_original_cv':'Not the published original ENET 10-fold out-of-fold CV.',
        'inference':'Paired patient-cluster bootstrap conditional on fitted models; cannot infer training-seed uncertainty.',
        'observed': observed,
    }
    (out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    plot_figure(out, observed, ci, means[:5], means[5:10])
    print(f'New analysis: {out}', flush=True)
    print('Input files and historical results left untouched.',flush=True)


def cleanup(args):
    root = args.project_root.resolve()
    archive = (root/'ensembles'/'_archive'/'ablation_2x2_helpers_20261019').resolve()
    if not (root / 'ensembles' / 'train_ensemble.py').is_file():
        raise FileNotFoundError('Run cleanup from the ENET repo root: ensembles/train_ensemble.py missing')
    moves = [(root / rel, archive / rel.removeprefix('ensembles/')) for rel in ARCHIVE_CANDIDATES]
    print('TEMPORARY HELPER SCRIPT ARCHIVE — NEVER DELETE',flush=True)
    print('Protected: all results, metadata, checkpoints, core training scripts, parity checks.',flush=True)
    print(f'Archive destination: {archive}',flush=True)
    for source, dest in moves:
        print(f'  {"MOVE" if source.is_file() else "SKIP absent"}: {source.relative_to(root)} -> {dest.relative_to(root)}',flush=True)
        if source.is_file() and dest.exists():
            raise FileExistsError(f'Will not overwrite archived helper: {dest}')
    if not args.apply:
        print('\nDRY RUN ONLY. Nothing moved. Add --apply to archive the listed files.',flush=True)
        return
    # Archive only after the unified analysis has successfully saved a manifest.
    reports = list((root/'ensembles'/'plots'/'ablation_2x2/final_analysis').glob('run_*/manifest.json'))
    if not reports:
        raise ValueError('Run `analyze` successfully before archiving analysis helpers.')
    manifest = archive / 'moved_files.json'
    if manifest.exists():
        raise FileExistsError(f'Archive already has a move manifest: {manifest}')
    completed=[]
    for src,dst in moves:
        if not src.is_file(): continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(src),str(dst))
        completed.append({'source':str(src.relative_to(root)), 'archive':str(dst.relative_to(root))})
    if completed:
        manifest.write_text(json.dumps(completed,indent=2)+'\n')
    print(f'Archived {len(completed)} scripts. None deleted.',flush=True)
    print('RESTORE: mv ensembles/_archive/ablation_2x2_helpers_20261019/<relative-file> ensembles/<relative-file>',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root',type=Path,default=Path.cwd())
    sub=parser.add_subparsers(dest='command', required=True)
    p=sub.add_parser('analyze', help='Recompute corrected 2x2, patient bootstrap and publication figure')
    p.add_argument('--ablation-root',type=Path,default=Path('res/ablation_2x2'))
    p.add_argument('--legacy-predictions-dir',type=Path,default=None,
                   help='Folder containing DATA1_ONLY/COMBINED individual legacy prediction CSVs')
    p.add_argument('--ec3-DATA1-dir',type=Path,default=None, help='Folder containing DATA1-trained EC3 test_predictions.csv')
    p.add_argument('--ec3-combined-dir',type=Path,default=None, help='Folder containing combined-trained EC3 test_predictions.csv')
    p.add_argument('--metadata',type=Path,default=Path('data/DATA1_DATA2_DATA3_20241110/metadata_folds_historical/metadata_test.csv'))
    p.add_argument('--output-root',type=Path,default=Path('res/ablation_2x2/final_analysis'))
    p.add_argument('--bootstrap',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261019)
    p=sub.add_parser('cleanup',help='Preview archiving temporary helper scripts (never deletes outputs)')
    p.add_argument('--apply',action='store_true',help='Actually move listed helper scripts to archive')
    args=parser.parse_args()
    if args.command=='analyze':
        if args.bootstrap < 100:
            parser.error('--bootstrap must be >= 100')
        analyze(args)
    else:cleanup(args)


if __name__=='__main__':
    try: main()
    except (FileNotFoundError, FileExistsError, ValueError) as err:
        print(f'ERROR: {err}',file=sys.stderr,flush=True)
        raise SystemExit(2)
