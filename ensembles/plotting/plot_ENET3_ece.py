#!/usr/bin/env python3
"""Compare ENET3 10-CNN top-label ECE before/after fitted temperature scaling.

Requires `plot_ENET3_reliability.py` in the SAME directory.
Run from the repository root; no training, inference, or temperature fitting.

For each seed m42..m46, sum the original logits of 5 Raw1 + 5 Segmented1
CNNs, average all TEN logits, and create uncalibrated and temperature-scaled
four-class severity probabilities. All temperatures were fitted previously on
352 independent calibration images. Verify full 873-image frozen-test parity
against both saved uncalibrated and calibrated 10-CNN CSS predictions.

Report two DIFFERENT kinds of ECE, for both before and after scaling:
 (1) ECE of probabilities averaged over the selected seeds, and
 (2) mean +/- sample SE of separately computed seed-level ECEs.
Same top-label ECE definition, test examples, 20 equal-width bins, and group
membership throughout. Positive reduction = improved calibration.

Example:
  python ensembles/plotting/plot_ENET3_ece.py \\
    --output_dir Figures/Fig-S7/review \
    --results_dir res/analysis/fig_s7/review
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
from ensembles.plotting.utils import save_figure as save_plot

try:
    import plot_ENET3_reliability as base
except ImportError as exc:
    raise ImportError('Place this file next to plot_ENET3_reliability.py') from exc

SEEDS = (42, 43, 44, 45, 46)
STAGES = ('Before temperature scaling', 'After temperature scaling')
PLOT_SIGN_CODES = tuple(code for code, _ in base.PLOT_SIGNS)
SIGN_LABELS = {
    'lic': 'Lichenification', 'dry': 'Dryness', 'ery': 'Erythema',
    'exc': 'Excoriation', 'exu': 'Exudation', 'cra': 'Cracking', 'oed': 'Oedema',
}
COLORS = {'Before temperature scaling': '#B4B2A9', 'After temperature scaling': '#4169E1'}


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output_dir', type=Path,
                   default=Path('Figures/Fig-S7'))
    p.add_argument('--results_dir', type=Path,
                   default=Path('res/analysis/fig_s7'))
    p.add_argument('--ten_dir', type=Path,
                   default=Path('res/train/pred/calibration/ENET3_10cnn'))
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--bins', type=int, default=20)
    p.add_argument('--parity_atol', type=float, default=2e-3)
    p.add_argument('--check_only', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if not 2 <= args.bins <= 100:
        p.error('bins must be 2..100')
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        p.error('seeds must be unique, nonempty')
    if not 0 < args.parity_atol <= .01:
        p.error('parity_atol must be in (0, 0.01]')
    return args


def reconstruct(root, ten_dir, meta, seeds, atol):
    all_before, all_after, audits = [], [], []
    ycss = meta.EASI_truth.to_numpy(float)
    scores = np.arange(4, dtype=float)
    for seed in seeds:
        print(f'm{seed}: reconstructing 10-CNN logits, checking both references...', flush=True)
        ten_sum = np.zeros((base.N_TEST, 7, 4), dtype=np.float64)
        for exp in base.EXP.values():
            ten_sum += base.read_branch_logits(root, exp, seed, meta)
        mean10 = ten_sum / 10.0
        temps, summary, ref = base.load_temps_and_reference(ten_dir, seed, meta)
        uncal = base.softmax(mean10)
        cal = base.softmax(mean10 / temps[None, :, None])
        css_uncal = (uncal * scores).sum(axis=-1)[:, base.EASI_IDX].sum(axis=1)
        css_cal = (cal * scores).sum(axis=-1)[:, base.EASI_IDX].sum(axis=1)
        delta_unc = base.compare(css_uncal, ref.css_pred_uncalibrated,
                                 f'm{seed} uncalibrated prediction', atol)
        delta_cal = base.compare(css_cal, ref.css_pred_temperature_scaled,
                                 f'm{seed} calibrated prediction', atol)
        rmse_uncal = base.rmse(ycss, css_uncal)
        rmse_cal = base.rmse(ycss, css_cal)
        if 'uncalibrated_rmse' in summary:
            base.compare(rmse_uncal, summary['uncalibrated_rmse'],
                         f'm{seed} uncalibrated RMSE', atol)
        base.compare(rmse_cal, summary['calibrated_rmse'],
                     f'm{seed} calibrated RMSE', atol)
        all_before.append(uncal)
        all_after.append(cal)
        audits.append({'seed': seed, 'n_test': base.N_TEST,
                       'n_calibration_fitted_elsewhere': 352,
                       'max_abs_uncalibrated_css_difference': delta_unc,
                       'max_abs_calibrated_css_difference': delta_cal,
                       'uncalibrated_css_rmse': rmse_uncal,
                       'calibrated_css_rmse': rmse_cal})
        print(f'  PASS: uncalibrated CSS RMSE={rmse_uncal:.6f}; '
              f'temperature-scaled CSS RMSE={rmse_cal:.6f}', flush=True)
    return np.stack(all_before), np.stack(all_after), pd.DataFrame(audits)


def add_metrics(probs, truth, group, n_bins):
    info, bins = base.ece_metrics(probs, truth, group, n_bins)
    # Negative log-likelihood is a useful secondary check, not the same as ECE.
    indices = np.arange(len(truth))
    info['nll'] = float(-np.log(np.maximum(probs[indices, truth.astype(int)], 1e-15)).mean())
    return info, bins


def evaluate(before, after, meta, seeds, n_bins):
    true = meta[list(base.SIGNS)].to_numpy(dtype=int)
    masks = {base.GROUPS[0]: np.ones(len(meta), bool)}
    masks.update({group: meta.skin_group.eq(group).to_numpy() for group in base.GROUPS[1:]})
    seed_rows, mean_rows, bin_rows = [], [], []
    stage_probs = {STAGES[0]: before, STAGES[1]: after}
    for code in base.SIGNS:
        sidx = base.SIGNS.index(code)
        targets = true[:, sidx]
        for group in base.GROUPS:
            mask = masks[group]
            if not mask.any():
                raise ValueError(f'Empty test group {group}')
            for stage, arr in stage_probs.items():
                # ECE after averaging probability vectors across the selected seeds.
                p_mean = arr.mean(axis=0)[mask, sidx, :]
                metrics, bins = add_metrics(p_mean, targets[mask], group, n_bins)
                metrics.update({'sign': SIGN_LABELS[code], 'sign_code': code,
                                'stage': stage, 'n_seeds': len(seeds),
                                'aggregation': 'ECE of mean seed probabilities'})
                mean_rows.append(metrics)
                bins = bins.assign(sign=SIGN_LABELS[code], sign_code=code,
                                   skin_group=group, stage=stage,
                                   aggregation='ECE of mean seed probabilities')
                bin_rows.append(bins)
                # Independently evaluated per seed for uncertainty across seeds.
                for seed, seed_arr in zip(seeds, arr):
                    one, _ = add_metrics(seed_arr[mask, sidx, :], targets[mask], group, n_bins)
                    one.update({'sign': SIGN_LABELS[code], 'sign_code': code,
                                'stage': stage, 'seed': seed})
                    seed_rows.append(one)
    return pd.DataFrame(mean_rows), pd.DataFrame(seed_rows), pd.concat(bin_rows, ignore_index=True)


def compare_tables(mean, seed, seeds):
    rows = []
    for code in base.SIGNS:
        for group in base.GROUPS:
            bm = mean[(mean.sign_code == code) & (mean.skin_group == group)]
            bs = seed[(seed.sign_code == code) & (seed.skin_group == group)]
            if len(bm) != 2 or len(bs) != 2 * len(seeds):
                raise ValueError(f'Incomplete ECE comparison {code}/{group}')
            before = bm.set_index('stage').loc[STAGES[0]]
            after = bm.set_index('stage').loc[STAGES[1]]
            bseed = bs[bs.stage == STAGES[0]].set_index('seed').loc[sorted(seeds)]
            aseed = bs[bs.stage == STAGES[1]].set_index('seed').loc[sorted(seeds)]
            delta = bseed.ece.to_numpy(float) - aseed.ece.to_numpy(float)
            sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')
            se = lambda x: sd(x) / np.sqrt(len(x)) if len(x) > 1 else float('nan')
            row = {
                'sign': SIGN_LABELS[code], 'sign_code': code, 'skin_group': group,
                'n_images': int(before.n_images), 'n_seeds': len(seeds),
                'ece_mean5_before': float(before.ece),
                'ece_mean5_after': float(after.ece),
                'ece_mean5_reduction': float(before.ece - after.ece),
                'ece_mean5_relative_reduction_pct': (
                    float((before.ece - after.ece) / before.ece * 100)
                    if before.ece > 0 else float('nan')),
                'ece_seed_mean_before': float(bseed.ece.mean()),
                'ece_seed_sd_before': sd(bseed.ece), 'ece_seed_se_before': se(bseed.ece),
                'ece_seed_mean_after': float(aseed.ece.mean()),
                'ece_seed_sd_after': sd(aseed.ece), 'ece_seed_se_after': se(aseed.ece),
                'ece_seed_paired_mean_reduction': float(delta.mean()),
                'ece_seed_paired_se_reduction': se(delta),
                'accuracy_mean5_before': float(before.accuracy),
                'accuracy_mean5_after': float(after.accuracy),
                'confidence_mean5_before': float(before.mean_confidence),
                'confidence_mean5_after': float(after.mean_confidence),
                'brier_mean5_before': float(before.brier_multiclass),
                'brier_mean5_after': float(after.brier_multiclass),
                'nll_mean5_before': float(before.nll),
                'nll_mean5_after': float(after.nll),
            }
            row['ece_mean5_comparison'] = (f'{before.ece:.3f} → {after.ece:.3f} '
                                           f'(Δ={before.ece-after.ece:+.3f})')
            row['ece_seed_comparison_mean_se'] = (
                f'{bseed.ece.mean():.3f} ± {se(bseed.ece):.3f} → '
                f'{aseed.ece.mean():.3f} ± {se(aseed.ece):.3f}'
                if len(seeds) > 1 else 'N/A (one seed)')
            rows.append(row)
    return pd.DataFrame(rows)


def plot_ece_comparison(table, out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    x = np.arange(len(PLOT_SIGN_CODES))
    width = 0.36
    for ax, group, display_group in zip(axs, base.GROUPS, base.DISPLAY_GROUPS):
        sel = table[(table.skin_group == group) & table.sign_code.isin(PLOT_SIGN_CODES)]
        sel = sel.set_index('sign_code').loc[list(PLOT_SIGN_CODES)]
        ax.bar(x - width/2, sel.ece_mean5_before, width,
               color=COLORS[STAGES[0]], edgecolor='0.3', linewidth=.65,
               label='Before temperature scaling')
        ax.bar(x + width/2, sel.ece_mean5_after, width,
               color=COLORS[STAGES[1]], edgecolor='0.3', linewidth=.65,
               label='After temperature scaling')
        ax.set_xticks(x)
        ax.set_xticklabels(['Ery', 'Exc', 'Lic', 'Oed'])
        ax.set_title(f'{display_group}\n({int(sel.n_images.iloc[0])} images)', fontsize=13)
        ax.tick_params(axis='both', labelsize=12)
        ax.grid(axis='y', alpha=.2, linestyle='--')
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Top-label expected calibration error (ECE)', fontsize=14)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,-.06), ncol=2,
               frameon=False, fontsize=13)
    fig.tight_layout(w_pad=1.5)
    save_plot(fig, out / 'ENET3_ece_before_after_4sign',
              formats=('png', 'pdf', 'svg'), dpi=300, facecolor='white', print_saved=True)


def plot_reliability_before_after(bins, comparison, out):
    fig, axes = plt.subplots(4, 2, figsize=(11.5, 15), sharex=True, sharey=True)
    for i, code in enumerate(PLOT_SIGN_CODES):
        for j, stage in enumerate(STAGES):
            ax = axes[i, j]
            sub = bins[(bins.sign_code == code) & (bins.skin_group == base.GROUPS[0]) &
                       (bins.stage == stage)].sort_values('bin_index')
            occupied = sub.n_images.to_numpy(int) > 0
            ax.bar(sub.bin_center.to_numpy(float)[occupied],
                   sub.accuracy.to_numpy(float)[occupied], width=.95/len(sub),
                   color=COLORS[stage], edgecolor='0.25', linewidth=.7)
            ax.plot([0,1], [0,1], 'k--', linewidth=1.2, alpha=.6)
            ax.set_xlim(0,1)
            ax.set_ylim(0,1)
            ax.grid(alpha=.18, linestyle=':')
            r = comparison[(comparison.sign_code == code) &
                           (comparison.skin_group == base.GROUPS[0])].iloc[0]
            number = r.ece_mean5_before if stage == STAGES[0] else r.ece_mean5_after
            ax.set_title(f'{SIGN_LABELS[code]} — {"Before" if j==0 else "After"} '
                         f'(ECE={number:.3f})', fontsize=14)
            ax.tick_params(axis='both', labelsize=12)
            if j == 0:
                ax.set_ylabel('Exact-class accuracy', fontsize=13)
            if i == len(PLOT_SIGN_CODES)-1:
                ax.set_xlabel('Top-label confidence', fontsize=13)
    fig.tight_layout()
    save_plot(fig, out / 'ENET3_reliability_before_after_4sign',
              formats=('png', 'pdf', 'svg'), dpi=300, facecolor='white', print_saved=True)


def main():
    args = args_parser()
    root = args.root.expanduser().resolve()
    ten_dir = base.resolve(root, args.ten_dir).resolve()
    out = base.resolve(root, args.output_dir).resolve()
    results = base.resolve(root, args.results_dir).resolve()
    if out == results:
        raise ValueError('Figure and result directories must differ')
    meta = base.read_meta(root)
    before, after, parity = reconstruct(root, ten_dir, meta, args.seeds, args.parity_atol)
    mean, seed, bins = evaluate(before, after, meta, args.seeds, args.bins)
    tab = compare_tables(mean, seed, args.seeds)
    primary = tab[tab.sign_code.isin(PLOT_SIGN_CODES)].copy()
    primary['sign_order'] = primary.sign_code.map({c: k for k, c in enumerate(PLOT_SIGN_CODES)})
    primary['group_order'] = primary.skin_group.map({c: k for k, c in enumerate(base.GROUPS)})
    primary = primary.sort_values(['sign_order','group_order']).drop(columns=['sign_order','group_order'])
    print('\nECE of mean five probability vectors (before → after), 20 equal-width bins by default:')
    print(primary[['sign','skin_group','n_images','ece_mean5_comparison']].to_string(index=False))
    print('\nPositive ECE reduction = improvement. Mean5 ECE != mean +/- SE of seed ECEs.')
    if args.check_only:
        print('CHECK ONLY: no output files written.')
        return
    names = [f'ENET3_{stem}.{ext}' for stem in
             ('ece_before_after_4sign', 'reliability_before_after_4sign')
             for ext in ('png','pdf','svg')]
    names += ['ece_before_after_paper_table_4sign.csv',
              'ece_before_after_all7signs_by_group.csv',
              'ece_before_after_per_seed.csv',
              'ece_before_after_mean5_probabilities.csv',
              'ece_before_after_reliability_bins_mean5.csv',
              'ece_before_after_parity.csv',
              'ece_before_after_manifest.json']
    conflicts = [p for p in (out / name for name in names[:6]) if p.exists()]
    conflicts += [p for p in (results / name for name in names[6:]) if p.exists()]
    if conflicts and not args.overwrite:
        raise FileExistsError(f'Output already exists: {conflicts[:3]}; choose new --output_dir or --overwrite')
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    primary.to_csv(results / 'ece_before_after_paper_table_4sign.csv', index=False)
    tab.to_csv(results / 'ece_before_after_all7signs_by_group.csv', index=False)
    seed.to_csv(results / 'ece_before_after_per_seed.csv', index=False)
    mean.to_csv(results / 'ece_before_after_mean5_probabilities.csv', index=False)
    bins.to_csv(results / 'ece_before_after_reliability_bins_mean5.csv', index=False)
    parity.to_csv(results / 'ece_before_after_parity.csv', index=False)
    (results / 'ece_before_after_manifest.json').write_text(json.dumps({
        'model': 'ENET3 ten CNNs (5 Raw1 + 5 Segmented1)',
        'seeds': args.seeds, 'n_test': base.N_TEST, 'n_independent_calibration': 352,
        'n_bins': args.bins, 'binning': 'equal width in [0,1]; confidence=maximum class probability',
        'accuracy': 'correct argmax severity class (0,1,2,3)',
        'ece': 'sum over bins of bin fraction times absolute confidence-accuracy gap',
        'stages': list(STAGES),
        'important': 'ECE(mean five probability vectors) differs from mean(seed ECE). '
                     'Temperature scaling may worsen test ECE even when it improves NLL.',
        'parity': 'reconstructed CSS verified against both saved before/after reference per seed',
        'source_data_unchanged': True,
    }, indent=2) + '\n')
    plot_ece_comparison(primary, out)
    plot_reliability_before_after(bins, primary, out)
    print('\nDONE:', out)

if __name__ == '__main__':
    main()
