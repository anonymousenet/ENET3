#!/usr/bin/env python3
"""Historical ENET five-CNN temperature experiment on original 873.

Run from repository root as ``python -m ensembles.temperature_scaling.calibrate_5cnn``.
- Historical PIL RGB -> ToTensor -> ImageNet normalize; NO resizing.
- Historical pre-generated img_nnseg images, NOT paired preprocessing.
- Checks checkpoint/archived-logit parity on representative original test images.
- Reuses archived original 873 per-fold logits after passing parity gate.
- Runs only 352 calibration images through 5 CNNs with historical preprocessing.
- Fits 7 temperatures on calibration labels ONLY, matches historical LBFGS setup.
- Compares scaled vs unscaled CSS on original held-out 873; no source changes.
- NO writes to any original run dirs, no CSV overwrites, no training.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ensembles.temperature_scaling import historical_inference as hist

DATASET = 'DATA1_DATA2_DATA3_20241110'

def args_parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--experiment_name', type=str, required=True)
    p.add_argument('--model_seed', type=int, default=42)
    p.add_argument('--metadata_dir', type=Path, default=Path('data')/DATASET/'metadata_folds')
    p.add_argument('--output_dir', type=Path, default=Path('res/train/pred/calibration/five_cnn'))
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--parity_images', type=int, default=12)
    p.add_argument('--parity_atol', type=float, default=0.05)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--check-only', action='store_true')
    return p.parse_args()

def predict_signs(mean_logits, temperatures):
    z = mean_logits.astype(np.float64) / np.asarray(temperatures, dtype=np.float64)[None,:,None]
    z = z - z.max(axis=-1,keepdims=True)
    ez = np.exp(z)
    p = ez / ez.sum(axis=-1,keepdims=True)
    return (p * np.arange(4,dtype=np.float64)[None,None,:]).sum(axis=-1),p

def fit_historical_temperatures(cal_z, cal_y):
    # Match utils.EnsembleWithTemp.set_temperature:
    # seven directly optimized scalar temperatures, initialized to 1.5;
    # LBFGS(lr=.01,max_iter=100), sum of seven sign cross-entropies.
    z = torch.from_numpy(cal_z.astype(np.float32))
    y = torch.from_numpy(cal_y.astype(np.int64))
    t = torch.nn.Parameter(torch.ones(7,dtype=torch.float32)*1.5)
    optimizer = torch.optim.LBFGS([t],lr=0.01,max_iter=100)
    def closure():
        optimizer.zero_grad()
        scaled=z/t.view(1,7,1)
        loss=sum(F.cross_entropy(scaled[:,s,:],y[:,s]) for s in range(7))
        loss.backward()
        return loss
    optimizer.step(closure)
    temperatures = t.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(temperatures).all() or np.any(temperatures<=0):
        raise RuntimeError(f'Invalid fitted temperatures: {temperatures}')
    return temperatures

def main():
    args = args_parse()
    if not Path('ensembles/utils.py').is_file():
        raise RuntimeError('Run from ENET repository root (ensembles/utils.py missing).')
    matches=[c for c in hist.CONFIGS if c.experiment==args.experiment_name]
    if len(matches)!=1:
        raise ValueError(f'Unknown experiment {args.experiment_name!r}; known: '+', '.join(c.experiment for c in hist.CONFIGS))
    cfg=matches[0]
    test_path=args.metadata_dir/'metadata_test.csv'
    cal_path=args.metadata_dir/'metadata_calibrate.csv'
    test=pd.read_csv(test_path)
    cal=pd.read_csv(cal_path)
    for label,df,n in [('test',test,873),('calibration',cal,352)]:
        required=['filename','filepath','EASI_truth',*hist.SIGNS]
        for col in required:
            if col not in df.columns: raise ValueError(f'{label}: missing column {col}')
        if len(df)!=n or not df.filename.is_unique:
            raise ValueError(f'{label}: expected {n} unique images, got {len(df)}')
        expected=df[list(hist.SIGNS)].to_numpy(float)[:,list(hist.CSS_IDX)].sum(axis=1)
        if not np.allclose(expected,df.EASI_truth.to_numpy(float),rtol=0,atol=1e-6):
            raise ValueError(f'{label}: CSS labels do not match four-sign sum')
    if set(test.filename)&set(cal.filename): raise ValueError('Calibration/test filename overlap')
    if 'patient_key' in test and 'patient_key' in cal:
        if set(test.patient_key.dropna().astype(str)) & set(cal.patient_key.dropna().astype(str)):
            raise ValueError('Calibration/test patient overlap')
    archive,checkpoints=hist.source_paths(cfg,args.model_seed)
    output=args.output_dir/f'{cfg.label.lower().replace(" ","_")}_m{args.model_seed}'
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing results: {output}')
    print(f'Config: {cfg.label}; seed m{args.model_seed}; original test 873; calibration 352',flush=True)
    print('Historical inputs: PIL RGB -> ToTensor -> ImageNet Normalize; NO resizing',flush=True)
    print('Original archive:',archive,flush=True)
    print('Output (new, isolated):',output,flush=True)
    if args.check_only:
        print('PASS input validation and all five checkpoint paths.')
        return
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
    archived, archived_css=hist.read_original_logits(archive,test)
    z_test=archived.astype(np.float64).mean(axis=0)
    pred_baseline,probs_before=predict_signs(z_test,np.ones(7))
    css_before=pred_baseline[:,list(hist.CSS_IDX)].sum(axis=1)
    max_stored_delta=float(np.max(np.abs(css_before-archived_css)))
    print(f'Baseline archive CSV CSS max difference = {max_stored_delta:.6f}',flush=True)
    if max_stored_delta>0.02:
        raise RuntimeError('Baseline CSS does not match the historical archived prediction CSV')

    # Important gate: do not trust the archived test logits together with
    # incompatible, modern checkpoints when fitting calibration temperatures.
    sample=test.iloc[:args.parity_images].copy()
    if not len(sample): raise ValueError('No parity images')
    fresh=hist.run_inference(cfg,checkpoints,sample,sample[list(hist.SIGNS)].to_numpy(np.int64),args.batch_size,device)
    zold=archived[:,:len(sample)]
    delta=np.abs(fresh.astype(np.float64)-zold.astype(np.float64))
    parity_max=float(delta.max())
    print(f'Checkpoint/archive sample parity: max |logit difference|={parity_max:.6f}',flush=True)
    if parity_max>args.parity_atol:
        raise RuntimeError(f'Checkpoint/archive mismatch (> {args.parity_atol}); cannot calibrate this checkpoint using archived test logits.')

    # Calibrate ONLY on the former calibration cohort, NOT on test 873.
    z_cal_folds=hist.run_inference(cfg,checkpoints,cal,cal[list(hist.SIGNS)].to_numpy(np.int64),args.batch_size,device)
    z_cal=z_cal_folds.astype(np.float64).mean(axis=0)
    cal_y=cal[list(hist.SIGNS)].to_numpy(np.int64)
    temps=fit_historical_temperatures(z_cal,cal_y)
    print('Optimized temperatures:',dict(zip(hist.SIGNS,np.round(temps,5))),flush=True)

    pred_scaled,probs_after=predict_signs(z_test,temps)
    css_after=pred_scaled[:,list(hist.CSS_IDX)].sum(axis=1)
    truth=test.EASI_truth.to_numpy(float)
    rmse=lambda a,b:float(np.sqrt(np.mean((a-b)**2)))
    mae=lambda a,b:float(np.mean(np.abs(a-b)))
    base_rmse=rmse(css_before,truth)
    scaled_rmse=rmse(css_after,truth)
    print(f'Original 873 five-CNN RMSE:  UNCALIBRATED={base_rmse:.6f}  CALIBRATED={scaled_rmse:.6f}  delta={scaled_rmse-base_rmse:+.6f}',flush=True)
    print(f'                           UNCALIBRATED MAE={mae(css_before,truth):.6f}  CALIBRATED MAE={mae(css_after,truth):.6f}',flush=True)
    output.mkdir(parents=True,exist_ok=False)
    if 'Fitzpatrick' in test:
        fitz=test.Fitzpatrick.astype(str).to_numpy()
    else:
        fitz=np.repeat('',len(test))
    out=pd.DataFrame(dict(filename=test.filename.astype(str).to_numpy(),Fitzpatrick=fitz,css_target=truth,
                         css_pred_uncalibrated=css_before,css_pred_temperature_scaled=css_after))
    out.to_csv(output/'predictions_original_873.csv',index=False)
    pd.DataFrame(dict(sign=hist.SIGNS,temperature=temps)).to_csv(output/'temperature_per_sign.csv',index=False)
    (output/'summary.json').write_text(json.dumps(dict(config=cfg.label,seed=args.model_seed,
        original_test_n=873,calibration_n=352,parity_max_delta=parity_max,archive_css_max_delta=max_stored_delta,
        uncalibrated_rmse=base_rmse,calibrated_rmse=scaled_rmse,rmse_change=scaled_rmse-base_rmse,
        uncalibrated_mae=mae(css_before,truth),calibrated_mae=mae(css_after,truth),
        calibration_only_fitted_temperatures=dict(zip(hist.SIGNS,temps.tolist())),
        original_archive=str(archive),calibration_metadata=str(cal_path),test_metadata=str(test_path)),indent=2))
    print('Saved isolated results:',output,flush=True)

if __name__=='__main__':main()
