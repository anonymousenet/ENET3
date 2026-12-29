#!/usr/bin/env python3
"""ENET3 original-873: fit temperatures on TEN averaged CNN logits; evaluate held-out 873.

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
    python -m ensembles.temperature_scaling.calibrate_ENET3 --seeds 42
    python -m ensembles.temperature_scaling.calibrate_ENET3 --seeds 43 44 45 46
    python -m ensembles.temperature_scaling.calibrate_ENET3 --summarize-only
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

DATASET = 'DATA1_DATAA_DATAB_20241110'


def args_parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seeds', type=int, nargs='+', default=[42], help='Model seeds (default 42); run others separately')
    p.add_argument('--metadata_dir', type=Path, default=Path('data')/DATASET/'metadata_folds')
    p.add_argument('--output_dir', type=Path, default=Path('res/train/pred/calibration/ENET3_10cnn'))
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



def validate_meta(hist, test, cal):
    for name, frame, n in (('test',test,873),('calibration',cal,352)):
        required = {'filename','filepath','EASI_truth',*hist.SIGNS}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f'{name}: missing columns {sorted(missing)}')
        if len(frame) != n or not frame.filename.is_unique:
            raise ValueError(f'{name}: expected {n} unique rows, got {len(frame)}')
        scores = frame[list(hist.SIGNS)].to_numpy(float)
        if not np.isfinite(scores).all() or not np.isin(scores,[0,1,2,3]).all():
            raise ValueError(f'{name}: labels must be 0-3 integers for each sign')
        if not np.allclose(scores[:,list(hist.CSS_IDX)].sum(axis=1),
                           frame.EASI_truth.to_numpy(float),atol=1e-6,rtol=0):
            raise ValueError(f'{name}: composite score != four EASI sign sum')
    if set(test.filename.astype(str)) & set(cal.filename.astype(str)):
        raise ValueError('Calibration/test image overlap')
    if 'patient_key' in test and 'patient_key' in cal:
        common = set(test.patient_key.dropna().astype(str)) & set(cal.patient_key.dropna().astype(str))
        if common:
            raise ValueError(f'Calibration/test patient overlap: {list(common)[:5]}')
    elif {'folder','refno'}.issubset(test.columns) and {'folder','refno'}.issubset(cal.columns):
        test_ids = set(zip(test.folder.astype(str),test.refno.astype(str)))
        cal_ids = set(zip(cal.folder.astype(str),cal.refno.astype(str)))
        if test_ids & cal_ids:
            raise ValueError('Calibration/test patient overlap (folder+refno)')


def rmse(a,b):
    return float(np.sqrt(np.mean(np.square(np.asarray(a)-np.asarray(b)))))


def mae(a,b):
    return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))


def score_groups(frame, truth, baseline, calibrated):
    labels = frame['Fitzpatrick'].astype(str).str.strip().str.upper().to_numpy() if 'Fitzpatrick' in frame else np.array([''] * len(truth))
    groups = [('All', np.ones(len(truth),dtype=bool)),
              ('Fairer I-III',np.isin(labels, ['I','II','III'])),
              ('Darker IV-VI',np.isin(labels,['IV','V','VI']))]
    rows=[]
    for name,mask in groups:
        if mask.sum() == 0:
            if name == 'All': raise RuntimeError('Empty test set')
            print(f'  {name}: no images; skipping')
            continue
        b=rmse(truth[mask],baseline[mask]); c=rmse(truth[mask],calibrated[mask])
        print(f'  {name:17s} n={mask.sum():4d}  RMSE unscaled={b:.6f}  scaled={c:.6f}  delta={c-b:+.6f}',flush=True)
        rows.append(dict(group=name,n_images=int(mask.sum()),uncalibrated_rmse=b,calibrated_rmse=c,
                         rmse_change=c-b,uncalibrated_mae=mae(truth[mask],baseline[mask]),
                         calibrated_mae=mae(truth[mask],calibrated[mask])))
    return rows


def check_paths(hist, test, cal, seeds, cfgs, out):
    for seed in seeds:
        if (out/f'm{seed}').exists():
            raise FileExistsError(f'Refusing to overwrite existing seed outputs: {out/f"m{seed}"}')
        for cfg in cfgs:
            archive, ckpts = hist.source_paths(cfg, seed)
            if not archive.is_file() or any(not f.is_file() for f in ckpts):
                raise FileNotFoundError(f'Missing source data for {cfg.label} m{seed}')
    print(f'Preflight PASS: {len(seeds)} seed(s), both five-CNN ensembles, 873 test and 352 calibration images',flush=True)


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
    print('\n===== ENET3 ten-CNN across existing seeds =====')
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


def main():
    args=args_parse()
    if args.summarize_only:
        return summarise(args.output_dir)
    if not Path('ensembles/utils.py').is_file():
        raise RuntimeError('Run from ENET repository root.')
    cfgs=[]
    for label in ('Raw 1','Segmented 1'):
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
        print(f'\n===== ENET3 m{seed}: Raw 1 + Segmented 1 (10 CNNs) =====',flush=True)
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
        print(f'  ENET3 873 RMSE  uncalibrated={base_rmse:.6f}  calibrated={scaled_rmse:.6f}  change={scaled_rmse-base_rmse:+.6f}',flush=True)
        print(f'  ENET3 873 MAE   uncalibrated={mae(truth,css_unscaled):.6f}  calibrated={mae(truth,css_scaled):.6f}',flush=True)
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
        (destination/'summary.json').write_text(json.dumps(dict(seed=seed,model='ENET3 Raw 1 + Segmented 1',
            n_test=873,n_calibration=352,uncalibrated_rmse=base_rmse,calibrated_rmse=scaled_rmse,
            rmse_change=scaled_rmse-base_rmse,uncalibrated_mae=mae(truth,css_unscaled),
            calibrated_mae=mae(truth,css_scaled), temperatures={k:float(v) for k,v in zip(hist.SIGNS,temps)},
            parity_max_by_branch=parity,archived_prediction_csvs=sources,
            test_metadata=str(test_path),calibration_metadata=str(cal_path),
            group_metrics=groups),indent=2))
        print(f'  Saved isolated results: {destination}',flush=True)


if __name__=='__main__':main()
