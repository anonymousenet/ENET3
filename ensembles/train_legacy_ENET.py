#!/usr/bin/env python3
"""Run original-architecture ENET severity baseline on frozen DATA1+DATAA splits.

This is a SEPARATE experiment runner. No edits to train_ensemble* or utils*.
It is an adaptation of the older ENET SEVERITY network, not the U-Net
AD/skin detector central to Attar et al. (2023).
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from legacy_ENET_model import LegacyENET, ordinal_categorical, ordinal_targets

TARGETS_7 = ["lic", "dry", "ery", "exc", "exu", "cra", "oed"]
TARGETS_4 = ["lic", "ery", "exc", "oed"]
EASI_COLUMNS = ["lic", "ery", "exc", "oed"]


def args_parse():
    p = argparse.ArgumentParser(description="Separate older ENET MobileNetV1 ordinal severity baseline")
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--dataset", default="DATA1_DATAA_DATAB_20241110")
    p.add_argument("--metadata-dir", type=Path, default=None,
                   help="Defaults to data/DATASET/metadata_folds_historical (read-only)")
    p.add_argument("--task", choices=["all7", "easi4"], default="all7")
    p.add_argument("--img-type", choices=["raw", "nnseg"], default="raw")
    p.add_argument("--folds", default="1", help="Comma-separated fold IDs, e.g. 1 or 1,2,3,4,5")
    p.add_argument("--weights", choices=["imagenet", "random"], default="imagenet",
                   help="ImageNet pretrained MobileNetV1 via timm; random for smoke test only")
    p.add_argument("--input-scale", choices=["legacy255", "minus1_1"], default="legacy255",
                   help="Original public helper did not preprocess loaded 0..255 images; minus1_1 is a MODERN ablation")
    p.add_argument("--augmentation", choices=["none", "simple", "standardaug"], default="none",
                   help="The original severity training helper used no generator augmentation")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--optimizer", choices=["SGD", "AdamW"], default="SGD")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output-root", type=Path, default=Path("res/legacy_paper_baselines"))
    p.add_argument("--evaluate-test", action="store_true",
                   help="Only for complete 5-fold ensembles; untouched frozen 873-image test")
    p.add_argument("--dry-run", action="store_true", help="Inspect metadata and execute one forward/backward batch without writing results")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_init(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def path_resolve(project, path):
    path = Path(str(path))
    return path if path.is_absolute() else project / path


class FrozenSeverityDataset(Dataset):
    def __init__(self, csv_path, project_root, task, img_type, augmentation, input_scale, train=False):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.root = Path(project_root)
        self.task = task
        self.img_type = img_type
        self.train = train
        self.augmentation = augmentation
        self.input_scale = input_scale
        self.columns = TARGETS_7 if task == "all7" else TARGETS_4
        required = {"filepath", "filename", *self.columns}
        if not required.issubset(self.df.columns):
            raise ValueError(f"{csv_path} missing columns: {sorted(required-set(self.df.columns))}")
        for c in self.columns:
            x = pd.to_numeric(self.df[c], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(x).all() or not np.isin(x, [0, 1, 2, 3]).all():
                raise ValueError(f"Invalid 0..3 severity labels in column {c}")
        aug = []
        if train and augmentation == "simple":
            aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
        elif train and augmentation == "standardaug":
            aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                   transforms.RandomAffine(degrees=90, scale=(0.75, 1.25)),
                   transforms.ColorJitter(brightness=0.25, contrast=0.25)]
        self.raw_transform = transforms.Compose([
            transforms.Resize((224,224), interpolation=InterpolationMode.NEAREST),
            *aug,
            transforms.ToTensor(),
        ])
        if img_type == "nnseg":
            # Uses the exact newer ENET image+mask method BEFORE resizing to
            # 224. This is NOT the paper's RoI / U-Net crop generator.
            from utils import SegmentationPreprocessor
            self.paired = SegmentationPreprocessor(
                target_size=(512,512),
                augmentation="standardaug" if augmentation == "standardaug" else "reducedaug",
                is_train=train and augmentation != "none",
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = path_resolve(self.root, row["filepath"])
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        if self.img_type == "raw":
            x = self.raw_transform(image)
        else:
            sp = str(image_path)
            if "train_img/" in sp:
                sp = sp.replace("train_img/", "train_labels/")
            elif "test_img/" in sp:
                sp = sp.replace("test_img/", "test_labels/")
            else:
                raise ValueError(f"Cannot infer mask path: {image_path}")
            mask_path = Path(sp).with_suffix(".png")
            with Image.open(mask_path) as m:
                mask = m.convert("L")
            x, _ = self.paired(image, mask)
            x = F.interpolate(x[None], size=(224,224), mode="bilinear", align_corners=False)[0]
        if self.input_scale == "legacy255":
            x = x * 255.0
        elif self.input_scale == "minus1_1":
            x = 2.0 * x - 1.0
        y = torch.tensor(row[self.columns].to_numpy(dtype=np.float32), dtype=torch.float32)
        return x, y


def get_frozen_splits(meta_dir, fold, task, img_type, aug, input_scale, root):
    t = meta_dir / f"metadata_train_fold{fold}.csv"
    v = meta_dir / f"metadata_val_fold{fold}.csv"
    for csv_path in [t,v]:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Frozen split not found: {csv_path}")
    tr = FrozenSeverityDataset(t, root, task, img_type, aug, input_scale, train=True)
    va = FrozenSeverityDataset(v, root, task, img_type, "none", input_scale, train=False)
    if "refno" in tr.df.columns and "refno" in va.df.columns:
        a, b = set(tr.df.refno.astype(str)), set(va.df.refno.astype(str))
        if a & b:
            raise AssertionError(f"Leakage: {len(a&b)} historical refno groups occur in both train and val")
    print(f"Frozen fold {fold}: train={len(tr)}, val={len(va)} images, no cross-fold refno overlap", flush=True)
    return tr, va


def make_loader(ds, batch, train, seed, workers):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=train, generator=g,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=worker_init if workers else None)


def loss_fn(logits, y):
    targets = ordinal_targets(y)
    # Matches Keras loss='binary_crossentropy' on each of seven output heads,
    # followed by the SUM of per-head losses.
    return F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=(0,2)).sum()


def metrics_from_predictions(probabilities, df):
    # probabilities: [N,signs,4]
    task = "all7" if probabilities.shape[1] == 7 else "easi4"
    cols = TARGETS_7 if task == "all7" else TARGETS_4
    p = probabilities.detach().cpu()
    value = torch.arange(4, dtype=p.dtype)
    sign_expectation = (p * value).sum(dim=-1).numpy()
    pred_df = df.copy().reset_index(drop=True)
    for i, name in enumerate(cols):
        pred_df[f"pred_{name}"] = sign_expectation[:,i]
    idx = [cols.index(s) for s in EASI_COLUMNS]
    pred_df["easi_pred"] = sign_expectation[:,idx].sum(axis=1)
    pred_df["easi_target"] = df[EASI_COLUMNS].to_numpy(dtype=float).sum(axis=1)
    err = pred_df["easi_pred"].to_numpy()-pred_df["easi_target"].to_numpy()
    m = {"n":int(len(df)),"rmse":float(np.sqrt(np.mean(err**2))),
         "mae":float(np.mean(np.abs(err))),"within_1":float(np.mean(np.abs(err)<=1)),
         "within_2":float(np.mean(np.abs(err)<=2))}
    return m, pred_df


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    arr = []
    for x, _ in loader:
        arr.append(ordinal_categorical(model(x.to(device))).cpu())
    return torch.cat(arr, dim=0)


def run_epoch(model, loader, optimizer, device, train):
    model.train(train)
    total = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                model.apply_keras_maxnorm()
        total += float(loss.item()) * len(y)
        n += len(y)
    return total/max(1,n)


def main():
    a = args_parse()
    a.project_root = a.project_root.expanduser().resolve()
    a.metadata_dir = path_resolve(a.project_root, a.metadata_dir) if a.metadata_dir else (
        a.project_root/"data"/a.dataset/"metadata_folds_historical"
    )
    folds = [int(z.strip()) for z in a.folds.split(",")]
    if not folds or len(set(folds)) != len(folds) or any(f not in [1,2,3,4,5] for f in folds):
        raise ValueError("--folds must contain unique fold numbers in 1..5")
    if a.evaluate_test and set(folds) != set(range(1,6)):
        raise ValueError("--evaluate-test requires all five folds to avoid treating one model as the complete ensemble")
    if a.img_type == "nnseg" and a.augmentation == "simple":
        raise ValueError("For nnseg choose none or standardaug, not simple")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(a.seed)
    print(f"LEGACY SEVERITY BASELINE: device={device} task={a.task} img={a.img_type} weights={a.weights}",flush=True)
    print(f"Frozen metadata, READ ONLY: {a.metadata_dir}",flush=True)
    print("Architecture: MobileNetV1, 2x512+dropout heads, 3 ordinal sigmoid thresholds / sign",flush=True)
    print("Original source defaults: SGD momentum=.9, lr=1e-4, no augmentation, 50 epochs, patience=3",flush=True)
    if a.weights == "random":
        print("WARNING: random weights are NOT an ImageNet-pretrained replication.",flush=True)
    if a.input_scale == "minus1_1":
        print("WARNING: minus1_1 is conventional preprocessing, NOT the original public helper's image scaling.",flush=True)
    if a.img_type == "nnseg":
        print("WARNING: nnseg masks are MODERN preprocessing, NOT Attar et al. U-Net RoI crops.",flush=True)
    if a.augmentation != "none":
        print("WARNING: augmentation differs from original severity training default.",flush=True)
    if a.dry_run:
        ds,_ = get_frozen_splits(a.metadata_dir,folds[0],a.task,a.img_type,a.augmentation,a.input_scale,a.project_root)
        loader = make_loader(ds,a.batch_size,True,a.seed,a.num_workers)
        x,y = next(iter(loader))
        model = LegacyENET(num_signs=len(TARGETS_7 if a.task=="all7" else TARGETS_4),pretrained=a.weights).to(device)
        logits = model(x.to(device))
        loss = loss_fn(logits,y.to(device))
        loss.backward()
        print(f"DRY RUN PASS: x={tuple(x.shape)}, y={tuple(y.shape)}, logits={tuple(logits.shape)}, loss={loss.item():.6f}")
        print("Dry run: no experiment directory, checkpoint or metric file written.")
        return
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_root = path_resolve(a.project_root,a.output_root) / f"{a.task}_{a.img_type}_mobilenetv1_{run_id}"
    run_root.mkdir(parents=True, exist_ok=False)
    cfg = vars(a).copy()
    cfg.update({"run_root":str(run_root), "device":str(device), "folds":folds})
    cfg = {k:(str(v) if isinstance(v,Path) else v) for k,v in cfg.items()}
    (run_root/"config.json").write_text(json.dumps(cfg,indent=2))
    print(f"NEW experiment folder: {run_root}",flush=True)
    all_metrics = []
    test_prob = []
    for fold in folds:
        seed_everything(a.seed)
        tra,vad = get_frozen_splits(a.metadata_dir,fold,a.task,a.img_type,a.augmentation,a.input_scale,a.project_root)
        tr_loader = make_loader(tra,a.batch_size,True,a.seed,a.num_workers)
        va_loader = make_loader(vad,a.batch_size,False,a.seed,a.num_workers)
        torch.manual_seed(a.seed)
        model = LegacyENET(num_signs=len(tra.columns),pretrained=a.weights).to(device)
        if a.optimizer == "SGD":
            optimizer = torch.optim.SGD(model.parameters(),lr=a.lr,momentum=a.momentum,weight_decay=a.weight_decay)
        else:
            optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
        best_loss=math.inf
        best_state=None
        patience_count=0
        history=[]
        for epoch in range(1,a.epochs+1):
            t0=time.time()
            train_loss=run_epoch(model,tr_loader,optimizer,device,train=True)
            val_loss=run_epoch(model,va_loader,optimizer,device,train=False)
            improved=val_loss < best_loss
            if improved:
                best_loss=val_loss
                best_state=copy.deepcopy(model.state_dict())
                patience_count=0
            else:
                patience_count+=1
            history.append(dict(epoch=epoch,train_loss=train_loss,val_loss=val_loss,improved=improved))
            print(f"fold={fold} epoch={epoch:03d} train={train_loss:.6f} val={val_loss:.6f} best={best_loss:.6f} wait={patience_count}/{a.patience} seconds={time.time()-t0:.1f}",flush=True)
            if patience_count >= a.patience:
                print(f"Early stopped fold={fold} at epoch={epoch}",flush=True)
                break
        if best_state is None:
            raise RuntimeError(f"No best checkpoint for fold {fold}")
        model.load_state_dict(best_state)
        fold_dir=run_root / f"fold{fold}"
        fold_dir.mkdir(exist_ok=False)
        torch.save(dict(model_state=best_state,config=cfg,best_val_loss=best_loss),fold_dir/"best_model.pt")
        pd.DataFrame(history).to_csv(fold_dir/"training_history.csv",index=False)
        prob = predict(model,va_loader,device)
        metrics,pred = metrics_from_predictions(prob,vad.df)
        pred.to_csv(fold_dir/"validation_predictions.csv",index=False)
        (fold_dir/"validation_metrics.json").write_text(json.dumps(metrics,indent=2))
        print(f"fold={fold} VALIDATION EASI RMSE={metrics['rmse']:.6f} MAE={metrics['mae']:.6f} n={metrics['n']}",flush=True)
        all_metrics.append(dict(fold=fold,**metrics))
        if a.evaluate_test:
            test_ds=FrozenSeverityDataset(a.metadata_dir/"metadata_test.csv", a.project_root, a.task,a.img_type,"none",a.input_scale,train=False)
            if len(test_ds)!=873:
                raise AssertionError(f"Expected frozen 873 test images, got {len(test_ds)}")
            test_loader=make_loader(test_ds,a.batch_size,False,a.seed,a.num_workers)
            test_prob.append(predict(model,test_loader,device))
        del model,optimizer
        if device.type=="cuda":torch.cuda.empty_cache()
    metrics_file=run_root/"cross_validation_metrics.csv"
    pd.DataFrame(all_metrics).to_csv(metrics_file,index=False)
    summary={"n_folds":len(folds),"validation_rmse_mean":float(np.mean([m["rmse"] for m in all_metrics])),
             "validation_rmse_sd":float(np.std([m["rmse"] for m in all_metrics],ddof=1)) if len(folds)>1 else None}
    if test_prob:
        ens=torch.stack(test_prob,dim=0).mean(dim=0)
        scores,preds=metrics_from_predictions(ens,test_ds.df)
        preds.to_csv(run_root/"ensemble_test_predictions.csv",index=False)
        (run_root/"ensemble_test_metrics.json").write_text(json.dumps(scores,indent=2))
        summary["frozen_test"]=scores
    (run_root/"summary.json").write_text(json.dumps(summary,indent=2))
    print("="*70,flush=True)
    print("COMPLETE LEGACY EXPERIMENT",json.dumps(summary,indent=2),flush=True)
    print("Saved to:",run_root,flush=True)
    print("Historical checkpoints, original training scripts and frozen CSVs were not written.",flush=True)


if __name__ == "__main__":
    main()
