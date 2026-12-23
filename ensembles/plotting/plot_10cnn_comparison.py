#!/usr/bin/env python3
"""Rebuild the three calibrated ENET3-style TEN-CNN comparisons from canonical five-CNN CSVs.

Run from the repository root. Does not retrain models, refit temperatures, or edit
any `res/train/pred` or original Fig-5 results.

For each of 3 pairings and each seed m42-m46:
  - read 5+5 original per-CNN [7,4] test logits from migrated canonical CSVs;
  - average all TEN CNN logits (not five-CNN probabilities/scores);
  - apply the seven temperatures already fitted to those TEN averaged logits on the
    independent 352-image calibration split;
  - REQUIRE per-image parity against the existing independently saved ten-CNN
    uncalibrated AND calibrated predictions, and against all reference group RMSEs;
  - create original-style per-seed predictions/metrics, aggregate metrics and plot.

Example:
  python ensembles/plotting/plot_10cnn_comparison.py \\
      --output_dir Figures/Fig-5 \\
      --results_dir res/train/pred/ten_cnn_comparison \\
      --analysis_dir res/analysis/fig_5

Validate saved inputs without writing:
  python ensembles/plotting/plot_10cnn_comparison.py --check_only
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ensembles.plotting.utils import (ALL_SKIN_COLOR, DARK_SKIN_COLOR,
                               DEFAULT_DATASET as DATASET, LIGHT_SKIN_COLOR,
                               SEEDS, compare_arrays as assert_close,
                               parse_logits, rmse, save_figure, softmax)

SIGNS = ('lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed')
EASI_IDX = (0, 2, 3, 6)
MODEL_COLS = tuple(f'model{i}_logits' for i in range(1, 6))
EXP = {
    'Raw 1': 'raw_standardaug_efficientnetv2s_3fc_doubledrop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Raw 2': 'raw_standardaug_ascorad_2fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Segmented 1': 'nnseg_standardaug_ascorad_1fc_drop_AdamW_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
    'Segmented 2': 'nnseg_standardaug_efficientnetv2s_1fc_doubledrop_Lion_lr1em4_noschedule_wd1em4_bs32_CE_ensemble',
}
# Label, first branch, second branch, prior fitted calibration location,
# subfolder for generated files, y-position in original-style comparison plot
PAIRINGS = (
    ('Raw1 + Raw2', 'Raw 1', 'Raw 2',
     'res/train/pred/calibration/single_input_10cnn/raw_raw', 'Fig-5-only-raw', 2.),
    ('Segmented1 + Segmented2', 'Segmented 1', 'Segmented 2',
     'res/train/pred/calibration/single_input_10cnn/seg_seg', 'Fig-5-only-seg', 1.),
    ('ENET3 (Raw1 + Segmented1)', 'Raw 1', 'Segmented 1',
     'res/train/pred/calibration/ENET3_10cnn', 'Fig-5', 0.),
)
GROUPS = (('All Skin Tones', '', 'All'),
          ('Lighter skin', '_fitzpatrick_I_III', 'Fairer I-III'),
          ('Darker skin', '_fitzpatrick_IV_VI', 'Darker IV-VI'))
COLORS = {'All Skin Tones': ALL_SKIN_COLOR,
          'Lighter skin': LIGHT_SKIN_COLOR, 'Darker skin': DARK_SKIN_COLOR}


def predictions(mean_z, temperatures):
    probs = softmax(mean_z / temperatures[None, :, None])
    scores = (probs * np.arange(4, dtype=np.float64)[None, None, :]).sum(axis=-1)
    css = scores[:, EASI_IDX].sum(axis=-1)
    return css, scores, probs


def read_metadata(root):
    path = root / 'data' / DATASET / 'metadata_folds' / 'metadata_test.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Cannot verify seven sign truths without {path}')
    meta = pd.read_csv(path)
    required = {'filename', 'EASI_truth', 'Fitzpatrick', *SIGNS}
    if (missing := required - set(meta.columns)):
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    meta.filename = meta.filename.astype(str)
    if len(meta) != 873 or not meta.filename.is_unique:
        raise ValueError(f'{path}: require 873 unique test images')
    meta = meta.sort_values('filename').set_index('filename', verify_integrity=True)
    truth = meta[list(SIGNS)].to_numpy(float)
    assert_close(truth[:, EASI_IDX].sum(axis=1), meta.EASI_truth, label='test EASI truth', atol=1e-6)
    if not np.isin(truth, [0, 1, 2, 3]).all():
        raise ValueError('Test sign targets must be 0,1,2,3')
    fitz = meta.Fitzpatrick.astype(str).str.strip().str.upper()
    if not fitz.isin(['I','II','III','IV','V','VI']).all():
        raise ValueError('Unexpected Fitzpatrick values in frozen 873 metadata')
    return meta


def read_source(root, exp_name, seed, meta):
    run_dir = root / 'res/train/pred' / exp_name / DATASET / f'run_0001_m{seed}'
    prefix = f'{exp_name}_{DATASET}'
    source = run_dir / f'{prefix}_ensemble_predictions.csv'
    manifest = run_dir / 'ensemble_temperature_scaling_manifest.json'
    if not source.is_file() or not manifest.is_file():
        raise FileNotFoundError(f'{run_dir}: require canonical predictions and calibration manifest')
    df = pd.read_csv(source)
    required = {'filename', 'easi_target', 'easi_pred', *MODEL_COLS}
    if (missing := required - set(df.columns)):
        raise ValueError(f'{source}: missing {sorted(missing)}')
    df.filename = df.filename.astype(str)
    if len(df) != 873 or not df.filename.is_unique or set(df.filename) != set(meta.index):
        raise ValueError(f'{source}: wrong frozen 873-image set')
    df = df.set_index('filename', verify_integrity=True).loc[meta.index]
    assert_close(df.easi_target, meta.EASI_truth, label=f'{exp_name} m{seed} targets', atol=1e-6)
    # Raw model logits are intentionally unchanged by the five-CNN migration.
    folds = np.stack([
        np.stack([parse_logits(cell, source, fn, col) for fn, cell in zip(meta.index, df[col])])
        for col in MODEL_COLS
    ], axis=0)
    if folds.shape != (5, 873, 7, 4):
        raise ValueError(f'{source}: unexpected fold-logit shape {folds.shape}')
    scalar_pred = pd.to_numeric(df.easi_pred, errors='raise').to_numpy(float)
    return folds, scalar_pred


def masks_from_metadata(meta):
    fitz = meta.Fitzpatrick.astype(str).str.strip().str.upper().to_numpy()
    return {
        'All Skin Tones': np.ones(len(meta), dtype=bool),
        'Lighter skin': np.isin(fitz, ['I','II','III']),
        'Darker skin': np.isin(fitz, ['IV','V','VI']),
    }


def rebuild_one(root, meta, label, a, b, source_dir, seed, match_atol, cache):
    def source(name):
        key = (name, seed)
        if key not in cache:
            cache[key] = read_source(root, EXP[name], seed, meta)
        return cache[key]

    (a_logits, a_pred), (b_logits, b_pred) = source(a), source(b)
    mean10 = (a_logits.sum(axis=0) + b_logits.sum(axis=0)) / 10.0
    ref_dir = root / source_dir / f'm{seed}'
    ref_sum_path = ref_dir / 'summary.json'
    ref_pred_path = ref_dir / 'predictions_original_873.csv'
    if not ref_sum_path.is_file() or not ref_pred_path.is_file():
        raise FileNotFoundError(f'Missing fitted ten-CNN calibration results: {ref_dir}')
    summary = json.loads(ref_sum_path.read_text())
    if int(summary.get('seed', -1)) != seed or int(summary.get('n_test', -1)) != 873 or int(summary.get('n_calibration', -1)) != 352:
        raise ValueError(f'{ref_sum_path}: seed or calibration/test population mismatch')
    fitted = summary.get('temperatures')
    if not isinstance(fitted, dict) or set(fitted) != set(SIGNS):
        raise ValueError(f'{ref_sum_path}: missing or wrongly ordered seven temperatures')
    temps = np.array([fitted[s] for s in SIGNS], dtype=np.float64)
    if not np.isfinite(temps).all() or np.any(temps <= 0):
        raise ValueError(f'{ref_sum_path}: invalid fitted temperatures')

    uncal_css, _, _ = predictions(mean10, np.ones(7, dtype=float))
    calibrated_css, sign_pred, sign_probs = predictions(mean10, temps)
    ref = pd.read_csv(ref_pred_path)
    cols = {'filename','css_target','css_pred_uncalibrated','css_pred_temperature_scaled'}
    if (missing := cols - set(ref.columns)):
        raise ValueError(f'{ref_pred_path}: missing {sorted(missing)}')
    ref.filename = ref.filename.astype(str)
    if len(ref) != 873 or not ref.filename.is_unique or set(ref.filename) != set(meta.index):
        raise ValueError(f'{ref_pred_path}: reference images mismatch test metadata')
    ref = ref.set_index('filename', verify_integrity=True).loc[meta.index]
    y = meta.EASI_truth.to_numpy(float)
    assert_close(y, ref.css_target, label=f'{label} m{seed} truth', atol=1e-6)
    delta_unc = assert_close(uncal_css, ref.css_pred_uncalibrated,
                             label=f'{label} m{seed} uncalibrated logit10 parity', atol=match_atol)
    delta_cal = assert_close(calibrated_css, ref.css_pred_temperature_scaled,
                             label=f'{label} m{seed} calibrated logit10 parity', atol=match_atol)
    assert_close(rmse(y, uncal_css), float(summary['uncalibrated_rmse']),
                 label=f'{label} m{seed} baseline RMSE', atol=match_atol)
    assert_close(rmse(y, calibrated_css), float(summary['calibrated_rmse']),
                 label=f'{label} m{seed} calibrated RMSE', atol=match_atol)

    masks = masks_from_metadata(meta)
    ref_groups = {g['group']: g for g in summary['group_metrics']}
    for display, _suffix, ref_name in GROUPS:
        mask = masks[display]
        if not mask.any() or ref_name not in ref_groups:
            raise ValueError(f'{label} m{seed}: missing or empty group {ref_name}')
        g = ref_groups[ref_name]
        if int(g['n_images']) != int(mask.sum()):
            raise ValueError(f'{label} m{seed}: {ref_name} size mismatch')
        for field, pred in [('uncalibrated_rmse', uncal_css),('calibrated_rmse', calibrated_css)]:
            assert_close(rmse(y[mask], pred[mask]), float(g[field]),
                         label=f'{label} m{seed} {ref_name} {field}', atol=match_atol)

    score_avg = (a_pred + b_pred) / 2.0  # calibrated five-CNN scores (not ten-CNN calibration!)
    frame = pd.DataFrame({
        'filename': meta.index.to_numpy(),
        'easi_target': y,
        'easi_pred_branch1_5model': a_pred,
        'easi_pred_branch2_5model': b_pred,
        'easi_pred_score_average': score_avg,
        'easi_pred_logit10_uncalibrated': uncal_css,
        'easi_pred_logit10': calibrated_css,
        'easi_pred': calibrated_css,
        'css_pred_temperature_scaled': calibrated_css,
        'easi_ae': np.abs(calibrated_css-y),
        'easi_se': (calibrated_css-y)**2,
        'Fitzpatrick': meta.Fitzpatrick.to_numpy(),
    })
    for i, sign in enumerate(SIGNS):
        frame[f'{sign}_target'] = meta[sign].to_numpy(float)
        frame[f'{sign}_pred'] = sign_pred[:,i]
        frame[f'{sign}_pred_logit10'] = sign_pred[:,i]
        frame[f'{sign}_probs'] = [json.dumps(v.tolist()) for v in sign_probs[:,i,:]]
    # Original composite score PMF: convolution of four 4-class sign distributions.
    frame['easi_pmf'] = [json.dumps(np.convolve(np.convolve(np.convolve(
        sign_probs[j,EASI_IDX[0]], sign_probs[j,EASI_IDX[1]]),
        sign_probs[j,EASI_IDX[2]]),sign_probs[j,EASI_IDX[3]]).tolist())
        for j in range(len(frame))]
    # Preserve the original legacy aliases ONLY where branch 1 actually is Raw
    # and branch 2 is Segmented. For raw/raw and seg/seg those names would mislead.
    if a == 'Raw 1' and b == 'Segmented 1':
        frame['easi_pred_raw_5model'] = a_pred
        frame['easi_pred_segmented_5model'] = b_pred
    # Keep the same ten-logit metric name as the original evaluator.
    metrics = {
        'seed': seed, 'n': len(meta),
        'logit10_rmse': rmse(y, calibrated_css),
        'logit10_rmse_uncalibrated': rmse(y, uncal_css),
        'branch1_rmse': rmse(y, a_pred),
        'branch2_rmse': rmse(y, b_pred),
        'score_average_rmse': rmse(y, score_avg),
    }
    for display, suffix, _ref in GROUPS[1:]:
        mask = masks[display]
        for key, pred in (('logit10_rmse', calibrated_css),
                          ('logit10_rmse_uncalibrated', uncal_css),
                          ('branch1_rmse', a_pred), ('branch2_rmse', b_pred),
                          ('score_average_rmse', score_avg)):
            metrics[key+suffix] = rmse(y[mask], pred[mask])
        metrics['n'+suffix] = int(mask.sum())
    if a == 'Raw 1' and b == 'Segmented 1':
        metrics['raw_rmse'] = metrics['branch1_rmse']
        metrics['segmented_rmse'] = metrics['branch2_rmse']
        for _display, suffix, _ref in GROUPS[1:]:
            metrics['raw_rmse'+suffix] = metrics['branch1_rmse'+suffix]
            metrics['segmented_rmse'+suffix] = metrics['branch2_rmse'+suffix]
    return frame, metrics, temps, delta_unc, delta_cal


def aggregate(all_metrics):
    keys = sorted({key for row in all_metrics for key in row
                   if key not in {'seed','n'} and not key.startswith('n_')})
    rows = []
    for key in keys:
        values = np.array([float(row[key]) for row in all_metrics], float)
        if len(values) != len(SEEDS) or not np.isfinite(values).all():
            raise ValueError(f'{key}: require exactly five finite seed RMSEs')
        rows.append({
            'metric': key, 'mean': float(values.mean()),
            'sd': float(values.std(ddof=1)),
            'se': float(values.std(ddof=1) / np.sqrt(len(values))),
            'n_seeds': len(values),
            **{f'm{s}':float(v) for s,v in zip(SEEDS,values)},
        })
    return pd.DataFrame(rows)


def plot_three(aggregates, output_dir):
    # Reproduce the historical three-pairing/Fitzpatrick visual style.
    fig, ax = plt.subplots(figsize=(11, 4.6))
    all_x = []
    for label, _a, _b, _source, folder, y in PAIRINGS:
        data = aggregates[folder].set_index('metric')
        for display, suffix, _ref in GROUPS:
            m = data.loc[f'logit10_rmse{suffix}']
            values = np.array([m[f'm{s}'] for s in SEEDS], float)
            jitter = np.linspace(-.025,.025,len(values))
            ax.scatter(values,np.full(len(values),y)+jitter,s=42,color=COLORS[display],
                       alpha=.28,edgecolors='black',linewidths=.5,zorder=1)
            ax.errorbar(float(m['mean']), y, xerr=float(m['se']), fmt='o',ms=13,
                        capsize=5,elinewidth=2,color=COLORS[display],
                        markerfacecolor=COLORS[display],markeredgecolor='black',
                        markeredgewidth=1.2,zorder=4)
            all_x.extend(list(values)+[float(m['mean'])-float(m['se']),float(m['mean'])+float(m['se'])])
        ax.axhline(y,color='0.92',linewidth=1,zorder=0)
    ax.set_yticks([2.,1.,0.])
    ax.set_yticklabels([row[0] for row in PAIRINGS],fontsize=15,fontweight='normal')
    ax.set_xlabel('RMSE',fontsize=16)
    ax.tick_params(axis='x', labelsize=13)
    ax.grid(axis='x',linestyle='--',alpha=.30)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    handles = [plt.Line2D([0],[0],marker='o',linestyle='None',markerfacecolor=c,
                          markeredgecolor='black',markersize=11,label=name)
               for name,c in COLORS.items()]
    ax.legend(handles=handles,frameon=True,facecolor='white',edgecolor='0.85',
              loc='upper center',bbox_to_anchor=(.5,1.08),ncol=3,fontsize=15,
              columnspacing=1.5,handletextpad=.6)
    lo,hi=min(all_x),max(all_x)
    pad=max(.03,(hi-lo)*.12)
    ax.set_xlim(lo-pad,hi+pad)
    ax.set_ylim(-.35,2.35)
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=False)
    name = output_dir / 'three_10model_logit_easi_rmse_comparison_calibrated'
    save_figure(fig, name, formats=('png', 'svg', 'pdf'))
    print(f'Figure: {name.with_suffix(".png")} (SVG and PDF also saved)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output_dir',type=Path,default=Path('Figures/Fig-5'))
    p.add_argument('--results_dir',type=Path,default=Path('res/train/pred/ten_cnn_comparison'),
                   help='Derived per-image predictions, per-seed metrics and temperature copies')
    p.add_argument('--analysis_dir',type=Path,default=Path('res/analysis/fig_5'),
                   help='Figure 5 aggregate comparison metrics and parity audit')
    p.add_argument('--match_atol',type=float,default=2e-3,
                   help='Maximum per-image difference relative to saved independent ten-CNN result (default 0.002)')
    p.add_argument('--check_only',action='store_true',
                   help='Validate all 15 saved ensembles without writing figures or results')
    args = p.parse_args()
    root = args.root.resolve()
    if args.match_atol <= 0 or args.match_atol > .01:
        p.error('--match_atol must be in (0, 0.01]')
    out = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    results = args.results_dir if args.results_dir.is_absolute() else root / args.results_dir
    analysis = args.analysis_dir if args.analysis_dir.is_absolute() else root / args.analysis_dir
    if len({out.resolve(), results.resolve(), analysis.resolve()}) != 3:
        raise ValueError('Figure, prediction and analysis directories must differ')
    if not args.check_only:
        for directory in (results, analysis):
            if directory.exists() and any(directory.iterdir()):
                raise FileExistsError(f'Refusing to overwrite existing result directory: {directory}')
    meta = read_metadata(root)
    print(f'Figure 5: {len(meta)} test images, 352 calibration images; validating 15 ensembles...')
    all_files, aggregates, cache, report = {}, {}, {}, []
    for label,a,b,source_dir,folder,ypos in PAIRINGS:
        per_seed_frames, seed_metrics, temperatures = {}, [], {}
        for seed in SEEDS:
            df, m, temps, du, dc = rebuild_one(root,meta,label,a,b,source_dir,seed,
                                                 args.match_atol,cache)
            per_seed_frames[seed] = df
            seed_metrics.append(m)
            temperatures[seed] = temps
            report.append({'ensemble':label,'seed':seed,'rmse':m['logit10_rmse'],
                           'parity_uncal_max':du,'parity_cal_max':dc})
        agg = aggregate(seed_metrics)
        aggregates[folder] = agg
        all_files[folder] = (per_seed_frames, seed_metrics, temperatures)
        row = agg.set_index('metric').loc['logit10_rmse']
        print(f'  {label}: {row["mean"]:.3f} ± {row["se"]:.3f} RMSE (5 seeds)', flush=True)
    print('Validation passed: 15/15 ensembles match the saved calibrated predictions.')
    if args.check_only:
        print('Check only: no files written.')
        return

    results.mkdir(parents=True, exist_ok=True)
    analysis.mkdir(parents=True, exist_ok=True)
    for label,a,b,source_dir,folder,ypos in PAIRINGS:
        path = results / folder
        path.mkdir(exist_ok=False)
        analysis_name = {'Fig-5-only-raw':'raw_raw',
                         'Fig-5-only-seg':'seg_seg',
                         'Fig-5':'ENET3'}[folder]
        analysis_path = analysis / analysis_name
        analysis_path.mkdir(exist_ok=False)
        frames, metrics, temperatures = all_files[folder]
        for seed in SEEDS:
            frames[seed].to_csv(path/f'true_logit_ensemble_predictions_test_m{seed}.csv', index=False)
            (path/f'true_logit_ensemble_metrics_test_m{seed}.json').write_text(
                json.dumps(next(x for x in metrics if x['seed']==seed),indent=2))
            pd.DataFrame({'sign':SIGNS,'temperature':temperatures[seed]}).to_csv(
                path/f'temperatures_per_sign_m{seed}.csv',index=False)
        agg = aggregates[folder]
        agg.to_csv(analysis_path/'aggregated_true_logit_metrics_5seeds.csv',index=False)
        base = frames[SEEDS[0]][['filename','easi_target','Fitzpatrick']].copy()
        columns=[]
        for seed in SEEDS:
            col = f'easi_pred_logit10_m{seed}'
            base[col] = frames[seed]['easi_pred'].to_numpy(float)
            columns.append(col)
        base['easi_pred_logit10_mean_across_seeds'] = base[columns].mean(axis=1)
        base['easi_pred_logit10_sd_across_seeds'] = base[columns].std(axis=1,ddof=1)
        base['easi_pred'] = base['easi_pred_logit10_mean_across_seeds']
        base.to_csv(path/'true_logit_ensemble_predictions_test_mean_5seeds.csv',index=False)
    pd.DataFrame(report).to_csv(analysis/'verification_all_15_tencnn_runs.csv',index=False)
    plot_three(aggregates,out)
    print(f'Predictions: {results}')
    print(f'Metrics and audit: {analysis}')


if __name__=='__main__':
    main()
