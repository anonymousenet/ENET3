#!/usr/bin/env python3
"""Alternative ten-CNN ensembles on original 873: calibrated vs uncalibrated.

Reuses the historical 5-CNN inference module and the validated 5-CNN LBFGS fit.
- Correct historic PIL RGB -> ToTensor -> ImageNet Normalize; NO resize.
- Historical segmented images: pre-generated img_nnseg, NOT paired preprocessing.
- Mandatory archive-vs-checkpoint parity gate for BOTH five-fold ensembles.
- Reads 873 archived per-CNN logits, runs CNNs only on 352 calibration images
  (+ 12 parity images per five-CNN ensemble).
- ONE temperature per sign optimized on the averaged TEN-CNN calibration logits;
  not temperatures fitted to each five-CNN ensemble separately.
- Does not modify original training runs, utils.py, CSVs or checkpoints.

Run from repository root as a package module.

Example:
    python -m ensembles.temperature_scaling.calibrate_10cnn_alternatives --combination raw_raw --seeds 42 43 44 45 46
    python -m ensembles.temperature_scaling.calibrate_10cnn_alternatives --combination seg_seg --seeds 42 43 44 45 46
    python -m ensembles.temperature_scaling.calibrate_10cnn_alternatives --compare-all-only
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ensembles.temperature_scaling import historical_inference as hist
from ensembles.temperature_scaling import calibrate_5cnn as five
from ensembles.temperature_scaling.calibrate_ENET3 import validate_meta, rmse, mae, score_groups, check_paths

DATASET = 'DATA1_DATA2_DATA3_20241110'


def args_parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--combination', choices=['raw_raw','seg_seg'], default='raw_raw', help='raw_raw = Raw 1 + Raw 2; seg_seg = Segmented 1 + Segmented 2')
    p.add_argument('--seeds', type=int, nargs='+', default=[42], help='Model seeds (default 42)')
    p.add_argument('--metadata_dir', type=Path, default=Path('data')/DATASET/'metadata_folds')
    p.add_argument('--output_dir', type=Path, default=Path('res/train/pred/calibration/single_input_10cnn'), help='Base output directory; combination subfolder is added automatically')
    p.add_argument('--ENET3_dir', type=Path, default=Path('res/train/pred/calibration/ENET3_10cnn'), help='Existing Raw 1 + Segmented 1 results for comparison')
    p.add_argument('--compare-all-only', action='store_true', help='Compare available results from all 3 combinations without inference')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--parity_images_per_source', type=int, default=4)
    p.add_argument('--parity_atol', type=float, default=0.05)
    p.add_argument('--archive_css_atol', type=float, default=0.02)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--summarize-only', action='store_true', help='Summarise existing per-seed results; no inference')
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        p.error('--seeds must be unique nonnegative integers')
    if args.batch_size < 1 or args.parity_images_per_source < 1 or args.parity_atol <= 0:
        p.error('Batch size and parity image count must be positive; parity tolerance > 0')
    return args













def summarise(out):
    paths = sorted(out.glob('m*/summary.json'))
    if not paths: raise FileNotFoundError(f'No m*/summary.json files in {out}')
    seed_rows=[]; group_rows=[]
    for f in paths:
        v=json.loads(f.read_text())
        seed_rows.append({k:v[k] for k in ['seed','uncalibrated_rmse','calibrated_rmse','rmse_change','uncalibrated_mae','calibrated_mae']})
        for row in v['group_metrics']:
            group_rows.append({'seed':v['seed'],**row})
    df=pd.DataFrame(seed_rows).sort_values('seed')
    if df.seed.duplicated().any():raise RuntimeError('Duplicate seeds')
    print(f'\n===== {out.name} ten-CNN across existing seeds =====')
    print(df.to_string(index=False,float_format=lambda z:f'{z:.6f}'))
    for field in ('uncalibrated_rmse','calibrated_rmse','rmse_change'):
        vals=df[field].to_numpy(float)
        se=vals.std(ddof=1)/np.sqrt(len(vals)) if len(vals)>1 else float('nan')
        print(f'  {field:23s} mean={vals.mean():.6f}  SE={se:.6f}  n={len(vals)}')
    outfile=out/'summary_all_existing_seeds.csv'
    if outfile.exists():
        raise FileExistsError(f'Refusing overwrite: {outfile}')
    df.to_csv(outfile,index=False)
    pd.DataFrame(group_rows).to_csv(out/'group_metrics_all_existing_seeds.csv',index=False)
    print(f'Saved summary: {outfile}')



def compare_three_combinations(alternative_base: Path, eczema_base: Path):
    """Read existing JSON files only; compare matched seeds. Never alter prior evaluations."""
    configs = [
        ('Raw 1 + Segmented 1', eczema_base),
        ('Raw 1 + Raw 2', alternative_base/'raw_raw'),
        ('Segmented 1 + Segmented 2', alternative_base/'seg_seg'),
    ]
    collected={}
    for name, folder in configs:
        rows={}
        for f in folder.glob('m*/summary.json'):
            d=json.loads(f.read_text())
            seed=int(d['seed'])
            if seed in rows:
                raise RuntimeError(f'Duplicate seed {seed} for {name}')
            if d.get('n_test') != 873 or d.get('n_calibration') != 352:
                raise RuntimeError(f'Unexpected split sizes: {f}')
            rows[seed]=d
        if not rows:
            raise FileNotFoundError(f'No results for {name} under {folder}')
        collected[name]=rows
    matched = sorted(set.intersection(*(set(v) for v in collected.values())))
    if not matched:
        raise RuntimeError('No common seeds across three models')
    print('\n===== All 3 models: calibrated / uncalibrated on original 873 =====')
    print('Matched seeds:', ', '.join(f'm{s}' for s in matched),
          '(full five-seed comparison)' if len(matched)==5 else '(PARTIAL comparison, do not report as full five-seed result)')
    matrix={}
    for name,_ in configs:
        d=collected[name]
        a=np.array([d[s]['uncalibrated_rmse'] for s in matched],float)
        b=np.array([d[s]['calibrated_rmse'] for s in matched],float)
        matrix[name]=b
        se=lambda v: v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else float('nan')
        print(f'  {name:27s}  uncal RMSE={a.mean():.6f} +/- {se(a):.6f} SE'
              f'  calibrated RMSE={b.mean():.6f} +/- {se(b):.6f} SE'
              f'  calibration change={np.mean(b-a):+.6f}')
    for name,_ in configs[1:]:
        delta=matrix[name]-matrix['Raw 1 + Segmented 1']
        print(f'  Paired per-seed calibrated RMSE difference ({name} minus ENET3):'
              f'  mean={delta.mean():+.6f}; per seed '+', '.join(f'm{s}:{d:+.6f}' for s,d in zip(matched,delta)))
    print('NOTE: Comparisons are descriptive; no performance ordering is imposed.')
    return collected


def main():
    args=args_parse()
    if args.compare_all_only:
        return compare_three_combinations(args.output_dir, args.ENET3_dir)
    args.output_dir = args.output_dir / args.combination
    if args.summarize_only:
        return summarise(args.output_dir)
    if not Path('ensembles/utils.py').is_file():
        raise RuntimeError('Run from ENET repository root.')
    choices = {'raw_raw': ('Raw 1', 'Raw 2'), 'seg_seg': ('Segmented 1', 'Segmented 2')}
    cfg_labels = choices[args.combination]
    cfgs=[]
    for label in cfg_labels:
        match=[cfg for cfg in hist.CONFIGS if cfg.label==label]
        if len(match)!=1:raise RuntimeError(f'Expected exactly one configuration {label}')
        cfgs.append(match[0])
    test_path=args.metadata_dir/'metadata_test.csv'
    cal_path=args.metadata_dir/'metadata_calibrate.csv'
    test=pd.read_csv(test_path)
    cal=pd.read_csv(cal_path)
    validate_meta(hist,test,cal)
    check_paths(hist,test,cal,args.seeds,cfgs,args.output_dir)
    if args.check_only:
        return
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('--device cuda but CUDA is unavailable')
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
    print('Historical preprocessing: RGB -> ToTensor -> ImageNet Normalize; NO resize; pre-generated nnseg',flush=True)
    print('Calibration: one set of 7 sign temperatures AFTER average of all 10 CNN logits',flush=True)
    print(f'Device: {device}',flush=True)
    test_y=test[list(hist.SIGNS)].to_numpy(np.int64)
    cal_y=cal[list(hist.SIGNS)].to_numpy(np.int64)
    truth=test.EASI_truth.to_numpy(float)
    sample=hist.original_parity_sample(test,args.parity_images_per_source)
    order=test.set_index('filename').index.get_indexer(sample.filename)
    if np.any(order < 0):raise RuntimeError('Parity sample alignment error')
    for seed in args.seeds:
        print(f'\n===== {args.combination} m{seed}: {cfg_labels[0]} + {cfg_labels[1]} (10 CNNs) =====',flush=True)
        z_test_sum=np.zeros((len(test),7,4),dtype=np.float64)
        z_cal_sum=np.zeros((len(cal),7,4),dtype=np.float64)
        parity={}
        sources={}
        for cfg in cfgs:
            archive,ckpts=hist.source_paths(cfg,seed)
            archived, archive_css=hist.read_original_logits(archive,test)
            z_archived_five=archived.astype(np.float64).mean(axis=0)
            css_rebuilt=hist.css_from_logits(z_archived_five)
            css_max=float(np.max(np.abs(css_rebuilt-archive_css)))
            if css_max>args.archive_css_atol:
                raise RuntimeError(f'{cfg.label} m{seed}: archived CSS mismatch {css_max}')
            print(f'  {cfg.label}: archive CSS max delta={css_max:.7f}',flush=True)
            fresh=hist.run_inference(cfg,ckpts,sample,sample[list(hist.SIGNS)].to_numpy(np.int64),args.batch_size,device)
            pmax=float(np.max(np.abs(fresh.astype(np.float64)-archived[:,order].astype(np.float64))))
            print(f'  {cfg.label}: checkpoint vs archived per-fold max logit delta={pmax:.6f}',flush=True)
            if pmax > args.parity_atol:
                raise RuntimeError(f'{cfg.label} m{seed}: checkpoint/archive mismatch! '
                                   f'{pmax:.6f} > {args.parity_atol}; refusing to calibrate')
            cal_logits=hist.run_inference(cfg,ckpts,cal,cal_y,args.batch_size,device)
            if cal_logits.shape!=(5,len(cal),7,4):
                raise RuntimeError(f'{cfg.label} calibration shape wrong: {cal_logits.shape}')
            z_test_sum+=archived.astype(np.float64).sum(axis=0)
            z_cal_sum+=cal_logits.astype(np.float64).sum(axis=0)
            parity[cfg.label]=pmax
            sources[cfg.label]=str(archive)
        z_test=z_test_sum/10.0
        z_cal=z_cal_sum/10.0
        temps=five.fit_historical_temperatures(z_cal,cal_y)
        css_unscaled=five.predict_signs(z_test,np.ones(7))[0][:,list(hist.CSS_IDX)].sum(axis=1)
        css_scaled=five.predict_signs(z_test,temps)[0][:,list(hist.CSS_IDX)].sum(axis=1)
        base_rmse=rmse(truth,css_unscaled)
        scaled_rmse=rmse(truth,css_scaled)
        print('  Temperatures: '+', '.join(f'{key}={t:.5f}' for key,t in zip(hist.SIGNS,temps)),flush=True)
        print(f'  {args.combination} 873 RMSE  uncalibrated={base_rmse:.6f}  calibrated={scaled_rmse:.6f}  change={scaled_rmse-base_rmse:+.6f}',flush=True)
        print(f'  {args.combination} 873 MAE   uncalibrated={mae(truth,css_unscaled):.6f}  calibrated={mae(truth,css_scaled):.6f}',flush=True)
        groups=score_groups(test,truth,css_unscaled,css_scaled)
        # Isolated new directory per seed. Never change any original archive.
        destination=args.output_dir/f'm{seed}'
        destination.mkdir(parents=True,exist_ok=False)
        fitz=test.Fitzpatrick.astype(str).str.strip().to_numpy() if 'Fitzpatrick' in test else ['']*len(test)
        pd.DataFrame(dict(filename=test.filename.astype(str).to_numpy(),Fitzpatrick=fitz,
                          css_target=truth,css_pred_uncalibrated=css_unscaled,
                          css_pred_temperature_scaled=css_scaled)).to_csv(destination/'predictions_original_873.csv',index=False)
        pd.DataFrame(dict(sign=hist.SIGNS,temperature=temps)).to_csv(destination/'temperatures_per_sign.csv',index=False)
        pd.DataFrame(groups).to_csv(destination/'group_metrics.csv',index=False)
        (destination/'summary.json').write_text(json.dumps(dict(seed=seed,model=f'{cfg_labels[0]} + {cfg_labels[1]}',
            n_test=873,n_calibration=352,uncalibrated_rmse=base_rmse,calibrated_rmse=scaled_rmse,
            rmse_change=scaled_rmse-base_rmse,uncalibrated_mae=mae(truth,css_unscaled),
            calibrated_mae=mae(truth,css_scaled), temperatures={k:float(v) for k,v in zip(hist.SIGNS,temps)},
            parity_max_by_branch=parity,archived_prediction_csvs=sources,
            test_metadata=str(test_path),calibration_metadata=str(cal_path),
            group_metrics=groups),indent=2))
        print(f'  Saved isolated results: {destination}',flush=True)


if __name__=='__main__':main()
