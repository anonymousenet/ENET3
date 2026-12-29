import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from contextlib import nullcontext
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageFile
import argparse
import time
import random
import getpass
import socket
import tempfile
import re
import sys
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Import from utils.py
from utils import (
    DoubleDropoutModel,
    DropoutModel,
    SigmoidModel,
    Img_Dataset,
    EnsembleWithTemp,
    Lion,
    ClassDistanceWeightedCELoss,
    stratified_calibration_split_dynamic,
    add_patient_key_if_missing,
    SegmentationPreprocessor, IMAGENET_MEAN, IMAGENET_STD,
    EASI4_SIGN_LABELS,
)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
    
def get_system_type():
    """Detect system type and return appropriate data directory."""
    hostname = socket.gethostname()
    print(f"Detected hostname: {hostname}")

    # Try multiple possible paths
    possible_paths = [
        f'/home/{getpass.getuser()}/ENET-PYTORCH-25-V3/',  # Legacy project location
        os.getcwd(),                                    # Current project location
        f'/home/{getpass.getuser()}/',                    # Legacy data location
    ]
    
    # Check each path to see if it contains the dataset
    for path in possible_paths:
        test_path = os.path.join(path, 'data', 'DATAA_DATAB_20241110', 'train_img')
        print(f"Checking for data at: {test_path}")
        if os.path.exists(test_path):
            print(f"Found data at: {path}")
            return path
    
    # If no path contains the data, add an explicit error message
    print("ERROR: Could not find dataset in any of these locations:")
    for path in possible_paths:
        print(f"  - {path}/DATAA_DATAB_20241110/train_img")
    print("\nRun from a project root containing data/DATAA_DATAB_20241110/train_img.")
    sys.exit(1)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train ensemble models for eczema severity assessment')
    parser.add_argument('--no-imagenet-normalization', dest='imagenet_normalize', action='store_false',
                        help='Reproduce historical training with RGB values in [0, 1]')
    parser.add_argument('--task', choices=['all7', 'easi4'], default='all7',
                        help='all7 (historical default) or easi4 (four EASI signs)')

    parser.add_argument(
        '--img_type', 
        type=str, 
        choices=['raw', 'nnseg'],
        default='raw',
        help='Image type for the training run (default: raw)'
    )

    parser.add_argument(
        '--use_amp',
        action='store_true',
        default=False,
        help='Enable mixed precision (AMP) training if running on CUDA'
    )

    parser.add_argument(
        '--augmentation', 
        type=str, 
        choices=['standardaug', 'reducedaug'],
        default='standardaug',
        help='Data augmentation strategy to use (default: standardaug)'
    )

    parser.add_argument(
        '--base_model', 
        type=str, 
        choices=['ascorad', 'mobilenetv3large', 'efficientnetv2s'],
        default='ascorad',
        help='Base model architecture to use (default: ascorad)'
    )

    parser.add_argument(
        '--num_fc', 
        type=str, 
        choices=['1fc', '2fc', '3fc'],
        default='1fc',
        help='Number of fully connected layers (default: 1fc)'
    )
    
    parser.add_argument(
        '--dropout_type', 
        type=str, 
        choices=['doubledrop', 'drop', 'nodrop'],
        default='doubledrop',
        help='Dropout type for the training run (default: doubledrop)'
    )
    
    parser.add_argument(
        '--optimizer_type', 
        type=str, 
        choices=['Adam', 'AdamW', 'Lion'],
        default='AdamW',
        help='Optimizer type for the training run (default: AdamW)'
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Learning rate for optimizer (default: 1e-4, must be in format Xe-Y)'
    )

    parser.add_argument(
        '--lr_scheduler', 
        type=str, 
        choices=['noschedule'],
        default='noschedule',
        help='Learning rate scheduler to use (default: noschedule)'
    )

    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-4,
        help='Weight decay for optimizer (default: 1e-4, must be in format Xe-Y)'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training (default: 32), size 64 recommended for Lion optimizer'
    )

    parser.add_argument(
        '--loss_fn', 
        type=str, 
        choices=['CE', 'CDWCE'],
        default='CE',
        help='Loss function to use (default: CE)'
    )
    
    parser.add_argument(
        '--dataset', 
        type=str, 
        default='DATA1_DATAA_DATAB_20241110',
        help='Dataset to use (default: DATA1_DATAA_DATAB_20241110)'
    )
    
    parser.add_argument(
        '--split_mode', type=str, choices=['dynamic', 'presplit'],
        default='dynamic',
        help='Use presplit with --folds_dir for reproduction from fixed CSVs. Dynamic mode supports reference reconstruction or alternative splits (default: dynamic, retained for compatibility).'
    )
    parser.add_argument('--folds_dir', type=str, default=None,
                        help='Directory containing fixed train/val/calibration/test CSVs; requires --split_mode presplit')
    parser.add_argument('--output_base_dir', type=str, default=None,
                        help='Isolated parent for this seed run; default is res/train/pred/<experiment>/<dataset>')
    
    parser.add_argument(
        '--n_folds',
        type=int,
        default=5,
        help='Number of cross-validation folds for dynamic split mode (default: 5)'
    )
    
    parser.add_argument(
        '--test_split_ratio',
        type=float,
        default=0.25,
        help='Test/calibration split ratio for dynamic split mode (default: 0.25)'
    )
    
    parser.add_argument(
        '--pipeline_seed',
        type=int,
        default=42,
        help='Seed for training-time randomness (shuffle/augs/dropout)'
    )

    parser.add_argument(
        '--model_seed',
        type=int,
        default=42,
        help='Random seed for reproducible model training (default: 42)'
    )

    parser.add_argument(
        '--trainval_seed',
        type=int,
        default=42,
        help='Seed for train/val partitioning (fold assignment)'
    )

    parser.add_argument(
        '--test_seed',
        type=int,
        default=42,
        help='Seed for test vs. calibration split'
    )

    parser.add_argument(
        '--split_identity',
        type=str,
        choices=['historical_refno', 'patient_key'],
        default='historical_refno',
        help=(
            'Grouping used for dynamic split assignment. '
            'historical_refno reconstructs the reference raw-refno assignment; '
            'patient_key generates an alternative split using folder||refno.'
        )
    )

    parser.add_argument(
        '--resume', 
        action='store_true', 
        help='Resume interrupted training job'
        )

    
    return parser.parse_args()

def worker_init_fn(worker_id, pipeline_seed=42):
    """
    Ensure deterministic behavior for each DataLoader worker.
    """
    # You can pass the base seed as a global or argument if needed.
    # Here, we use a fixed seed for demonstration; you can use your pipeline_seed variable.
    seed = pipeline_seed + worker_id
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)  # NEW: make torchvision transforms deterministic per worker


def get_transforms(img_type="raw", augmentation="standardaug", target_size=(512, 512), *, imagenet_normalize=True):
    if img_type == "nnseg":
        options = dict(target_size=target_size, augmentation=augmentation, imagenet_normalize=imagenet_normalize)
        return (None, None, SegmentationPreprocessor(**options, is_train=True),
                SegmentationPreprocessor(**options, is_train=False))
    if img_type != "raw":
        raise ValueError(f"Unknown img_type: {img_type}")
    augment = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    if augmentation == "standardaug":
        augment.extend([transforms.RandomAffine(degrees=90, scale=(0.75, 1.25)),
                        transforms.ColorJitter(brightness=0.25, contrast=0.25)])
    elif augmentation != "reducedaug":
        raise ValueError(f"Unknown augmentation type: {augmentation}")
    resize = transforms.Resize(target_size)
    tensor = [transforms.ToTensor()]
    if imagenet_normalize:
        tensor.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose([resize, *augment, *tensor]), transforms.Compose([resize, *tensor]), None, None


def get_data_paths(data_working_dir, dataset, folds_dir=None):
    """Define data paths for different datasets."""
    folds = os.path.abspath(folds_dir) if folds_dir is not None else os.path.join(
        data_working_dir, f'data/{dataset}/metadata_folds')
    paths = {
        'metadata_folds_dir': folds,
        'test_csv': os.path.join(folds, 'metadata_test.csv'),
        'calibrate_csv': os.path.join(folds, 'metadata_calibrate.csv')
    }
    return paths

def create_fold_data_loaders(paths, fold_k, img_type, train_transform, test_transform, train_paired_transform, test_paired_transform, pipeline_seed, batch_size=32, num_signs=7):
    """Create data loaders for a specific fold in cross-validation."""
    train_csv_path = os.path.join(paths['metadata_folds_dir'], f'metadata_train_fold{fold_k}.csv')
    val_csv_path = os.path.join(paths['metadata_folds_dir'], f'metadata_val_fold{fold_k}.csv')
    
    train_data = Img_Dataset(
        num_signs=num_signs,
        csv_path=train_csv_path,
        img_type=img_type,
        transform=train_transform,
        paired_transform=train_paired_transform
    )

    val_data = Img_Dataset(
        num_signs=num_signs,
        csv_path=val_csv_path,
        img_type=img_type,
        transform=test_transform,
        paired_transform=test_paired_transform
    )

    g = torch.Generator()
    g.manual_seed(pipeline_seed)

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, pipeline_seed),
        generator=g
    )
        
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader

def create_test_data_loader(paths, img_type, test_transform, test_paired_transform, batch_size=32, num_signs=7):
    """Create test data loader for final evaluation."""
    test_data = Img_Dataset(
        num_signs=num_signs,
        csv_path=paths['test_csv'],
        img_type=img_type,
        transform=test_transform,
        paired_transform=test_paired_transform
    )
    
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False)
    
    return test_loader, test_data

def create_calibrate_data_loader(paths, img_type, test_transform, test_paired_transform, batch_size=32, num_signs=7):
    """Create calibrate data loader for final evaluation."""
    calibrate_data = Img_Dataset(
        num_signs=num_signs,
        csv_path=paths['calibrate_csv'],
        img_type=img_type,
        transform=test_transform,
        paired_transform=test_paired_transform
    )

    calibrate_loader = DataLoader(
        calibrate_data, batch_size=batch_size, shuffle=False)
    
    return calibrate_loader

def split_list(a, n, trainval_seed=42):
    """Split a list into n approximately equal parts."""
    random.seed(trainval_seed)
    random.shuffle(a)
    k, m = divmod(len(a), n)
    return [a[i*k+min(i, m):(i+1)*k+min(i+1, m)] for i in range(n)]

def generate_dynamic_splits(data_working_dir, dataset, n_folds=5, test_split_ratio=0.25, trainval_seed=42, test_seed=42, img_type="raw", split_identity="historical_refno"):
    """
    Generate split data in memory for reconstruction or alternative splitting.

    For DATA1_DATAA_DATAB_20241110 with historical_refno, reconstruct the
    reference raw-refno protocol, then assign additional eligible images
    without reshuffling the reference pool.

    With patient_key, generate an alternative assignment using folder||refno.
    Use presplit mode with frozen reference CSVs for manuscript reproduction.

    Returns a dictionary of train/validation folds, calibration, and final test.
    """
    print(
        f"Generating dynamic splits with {n_folds} folds "
        f"(trainval_seed={trainval_seed}, test_seed={test_seed}, "
        f"split_identity={split_identity})..."
    )
    
    # Read metadata
    if dataset == "DATAA_DATAB_20241110" or dataset == "DATA1_DATAA_DATAB_20241110":
        metadata_path = os.path.join(data_working_dir, f'data/{dataset}/metadata_exc_nnunet.csv')
        print(f"  Loading metadata from: {metadata_path}")
        df = pd.read_csv(metadata_path)  # <-- load first!
    elif dataset == "DATA1_2025":
        metadata_path = os.path.join(data_working_dir, f'data/{dataset}/metadata_all.csv')
        print(f"  Loading metadata from: {metadata_path}")
        df = pd.read_csv(metadata_path)  # <-- load first!
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Supported datasets are: DATAA_DATAB_20241110, DATA1_DATAA_DATAB_20241110, DATA1_2025")

    df = add_patient_key_if_missing(df)
    # Reconstruct valid filepaths per image using the 'folder' column
    def construct_filepath(row, img_type):
        folder = row['folder']
        split = row['split']

        # raw AND nnseg both load the raw image
        if img_type in ["raw", "nnseg"]:
            img_folder = "train_img" if split == "train" else "test_img"
        else:
            raise ValueError(f"Unknown img_type: {img_type}")

        if folder in ['DATA1', 'DATA1']:
            return os.path.join('data', 'DATA1_2025', img_folder, row['filename'])
        elif folder in ['DATAA', 'DATAA', 'DATAB', 'DATAA_DATAB_20241110']:
            return os.path.join('data', 'DATAA_DATAB_20241110', img_folder, row['filename'])
        else:
            raise ValueError(f"Unexpected folder name: {folder}")

    df['filepath'] = df.apply(lambda row: construct_filepath(row, img_type), axis=1)

    # Filter train and test data
    train_df = df[df['split'] == 'train'].copy()
    # Exclude test rows where 'Fitzpatrick' column is empty
    test_df = df[(df['split'] == 'test') & (df['Fitzpatrick'].notna()) & (df['Fitzpatrick'] != '')].copy()
    
    print(f"  Training samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")
    
    # Split assignment identity.
    # Reference reconstruction MUST use raw refno without casting to string.
    if split_identity == "historical_refno":
        split_group_col = "refno"
    elif split_identity == "patient_key":
        split_group_col = "patient_key"
    else:
        raise ValueError(f"Unknown split_identity: {split_identity}")

    print(f"  Split assignment grouping: {split_group_col}")
    print(f"  Training split groups: {train_df[split_group_col].nunique()}")
    print(f"  Training REAL patients (folder||refno): {train_df['patient_key'].nunique()}")

    train_patients = [x for _, x in train_df.groupby(split_group_col)]
    
    # Assign held-out groups to calibration and final test using EASI-bin stratification.
    print("  Performing calibration/test split...")

    if split_identity == "historical_refno" and dataset == "DATA1_DATAA_DATAB_20241110":

        # Preserve the reference calibration/test assignment after the completed
        # metadata update: split the reference pool first, then assign these three
        # additional eligible images to their existing refno-group partitions.
        restored_filenames = {
            "02109_wk04_2.jpg",  # -> test
            "03052_wk04.jpg",    # -> calibration
            "05048_wk00.jpg",    # -> test
        }

        # Recreate the reference 1222-image pool before assigning additional images.
        # Include additional images without changing the reference assignment.
        old_test_df = test_df[
            ~test_df["filename"].isin(restored_filenames)
        ].copy()

        restored_df = test_df[
            test_df["filename"].isin(restored_filenames)
        ].copy()

        assert len(old_test_df) == 1222
        assert len(restored_df) == 3

        # Apply the reference calibration/test assignment to the reference pool.
        final_test_df, calibrate_df = stratified_calibration_split_dynamic(
            old_test_df,
            test_split_ratio=test_split_ratio,
            random_seed=test_seed,
            grouping_col="refno",
        )

        assert len(calibrate_df) == 351
        assert len(final_test_df) == 871

        # Include additional images without changing the reference assignment.
        cal_refnos = set(calibrate_df["refno"])
        test_refnos = set(final_test_df["refno"])

        restored_cal = restored_df[
            restored_df["refno"].isin(cal_refnos)
        ]

        restored_test = restored_df[
            restored_df["refno"].isin(test_refnos)
        ]

        calibrate_df = pd.concat(
            [calibrate_df, restored_cal],
            ignore_index=True
        )

        final_test_df = pd.concat(
            [final_test_df, restored_test],
            ignore_index=True
        )

    else:
        # Generate an alternative split using the chosen grouping identifier.
        final_test_df, calibrate_df = stratified_calibration_split_dynamic(
            test_df,
            test_split_ratio=test_split_ratio,
            random_seed=test_seed,
            grouping_col=split_group_col,
        )

    print(f"  Final test samples: {len(final_test_df)}")
    print(f"  Calibration samples: {len(calibrate_df)}")
    print(f"  Final test REAL patients: {final_test_df['patient_key'].nunique()}")
    print(f"  Calibration REAL patients: {calibrate_df['patient_key'].nunique()}")
    
    # Create folds using the reference shuffled-group algorithm, not GroupKFold.
    folds = split_list(train_patients, n_folds, trainval_seed)
    
    fold_data = {}
    fold_sizes = []
    
    for fold_idx in range(n_folds):
        # Validation fold
        val_patients = folds[fold_idx]
        # Training folds (all others)
        train_patients_fold = []
        for i in range(n_folds):
            if i != fold_idx:
                train_patients_fold.extend(folds[i])
        
        # Convert to dataframes
        fold_train_df = pd.concat(train_patients_fold) if train_patients_fold else pd.DataFrame()
        fold_val_df = pd.concat(val_patients) if val_patients else pd.DataFrame()
        
        fold_sizes.append((
            len(fold_train_df),
            len(fold_val_df),
            fold_train_df["patient_key"].nunique(),
            fold_val_df["patient_key"].nunique(),
        ))
        
        # Store fold data
        fold_data[f'train_fold_{fold_idx+1}'] = fold_train_df
        fold_data[f'val_fold_{fold_idx+1}'] = fold_val_df
    
    # Store test and calibrate data
    fold_data['test'] = final_test_df
    fold_data['calibrate'] = calibrate_df
    print("  Fold sizes (train/val):")
    for i, (train_size, val_size, train_pts, val_pts) in enumerate(fold_sizes):
        print(
            f"    Fold {i+1}: "
            f"{train_size}/{val_size} images, "
            f"{train_pts}/{val_pts} real patients"
        )
    
    return fold_data

def create_fold_data_loaders_dynamic(split_data, fold_k, img_type, train_transform, test_transform, train_paired_transform, test_paired_transform, pipeline_seed, batch_size=32, num_signs=7):
    """Create data loaders for a specific fold using dynamic split data."""
    fold_train_df = split_data[f'train_fold_{fold_k}']
    fold_val_df = split_data[f'val_fold_{fold_k}']
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_train:
        fold_train_df.to_csv(tmp_train.name, index=False)
        train_csv_path = tmp_train.name
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_val:
        fold_val_df.to_csv(tmp_val.name, index=False)
        val_csv_path = tmp_val.name
    
    try:
        train_data = Img_Dataset(
            num_signs=num_signs,
            csv_path=train_csv_path,
            img_type=img_type,
            transform=train_transform,
            paired_transform=train_paired_transform
        )

        val_data = Img_Dataset(
            num_signs=num_signs,
            csv_path=val_csv_path,
            img_type=img_type,
            transform=test_transform,
            paired_transform=test_paired_transform
        )
        
        g = torch.Generator()
        g.manual_seed(pipeline_seed)

        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            prefetch_factor=2,
            worker_init_fn=lambda worker_id: worker_init_fn(worker_id, pipeline_seed),
            generator=g
        )
        
        val_loader = DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False
        )
        
        return train_loader, val_loader
    
    finally:
        try:
            os.unlink(train_csv_path)
            os.unlink(val_csv_path)
        except:
            pass

def create_test_data_loader_dynamic(split_data, img_type, test_transform, test_paired_transform, batch_size=32, num_signs=7):
    """Create test data loader using dynamic split data."""
    test_df = split_data['test']
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_test:
        test_df.to_csv(tmp_test.name, index=False)
        test_csv_path = tmp_test.name
    
    try:
        test_data = Img_Dataset(
            num_signs=num_signs,
            csv_path=test_csv_path,
            img_type=img_type,
            transform=test_transform,
            paired_transform=test_paired_transform
        )
        
        test_loader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False)
        
        return test_loader, test_data
    
    finally:
        try:
            os.unlink(test_csv_path)
        except:
            pass

def create_calibrate_data_loader_dynamic(split_data, img_type, test_transform, test_paired_transform, batch_size=32, num_signs=7):
    """Create calibrate data loader using dynamic split data."""
    calibrate_df = split_data['calibrate']
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_calibrate:
        calibrate_df.to_csv(tmp_calibrate.name, index=False)
        calibrate_csv_path = tmp_calibrate.name
    
    try:
        calibrate_data = Img_Dataset(
            num_signs=num_signs,
            csv_path=calibrate_csv_path,
            img_type=img_type,
            transform=test_transform,
            paired_transform=test_paired_transform
        )

        calibrate_loader = DataLoader(
            calibrate_data, batch_size=batch_size, shuffle=False)
        
        return calibrate_loader
    
    finally:
        try:
            os.unlink(calibrate_csv_path)
        except:
            pass

def get_ensemble_predictions(models, test_loader):
    """Get ensemble predictions by averaging predictions from all models."""
    all_predictions = []
    all_targets = []
    
    # Collect targets once
    targets_collected = False
    
    for model in models:
        model.eval()
        model_predictions = []
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)  # Shape: [batch_size, num_signs, 4]
                model_predictions.append(output.cpu())
                if not targets_collected:  # Only collect targets once
                    all_targets.append(target.cpu())
        
        # Mark targets as collected after first model
        if not targets_collected:
            targets_collected = True
        
        # Concatenate all batches for this model
        model_pred_tensor = torch.cat(model_predictions, dim=0)
        all_predictions.append(model_pred_tensor)
    
    # Stack predictions from all models and compute mean
    ensemble_predictions = torch.stack(all_predictions, dim=0).mean(dim=0)  # Shape: [n_samples, 7, 4]
    all_targets = torch.cat(all_targets, dim=0)  # Shape: [n_samples, 7]
    
    return ensemble_predictions, all_targets

def evaluate_ensemble(ensemble_predictions, targets, num_signs=7):
    """Evaluate ensemble predictions."""
    correct = torch.zeros(num_signs)
    total = targets.size(0)
    
    for i in range(num_signs):  # Loop over each characteristic
        _, predicted = torch.max(ensemble_predictions[:, i, :], 1)
        correct[i] += (predicted == targets[:, i]).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy.mean().item()

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler=None, epochs=100, patience=20, use_amp=False, num_signs=7):
    """Train a single model with validation monitoring, best model saving, and early stopping."""
    model.train()

    scaler = GradScaler("cuda") if (use_amp and device.type == "cuda") else None # For mixed precision training - speeds up training and reduces memory usage
    
    # Initialize tracking variables
    train_losses = []
    val_losses = []
    epoch_times = []
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    print(f"Training with early stopping (patience={patience}, monitor=val_loss, mode=min)")
    model_start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            amp_ctx = autocast("cuda") if (use_amp and device.type == "cuda") else nullcontext()
            with amp_ctx:  # Mixed precision (CUDA)
                output = model(data)  # Shape: [batch_size, num_signs, 4]
                loss = 0
                for i in range(num_signs):  # Loop over each characteristic
                    loss += criterion(output[:, i, :], target[:, i].long()) 
                loss /= num_signs  # Average the loss
            if use_amp and device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1
        
        epoch_loss /= batch_count
        train_losses.append(epoch_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_batch_count = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = 0
                for i in range(num_signs):  # Loop over each characteristic
                    loss += criterion(output[:, i, :], target[:, i].long())
                loss /= num_signs  # Average the loss
                val_loss += loss.item()
                val_batch_count += 1
        
        val_loss /= val_batch_count
        val_losses.append(val_loss)
        
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_duration)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Time: {epoch_duration:.2f}s")
        
        # Step the scheduler if it exists
        if scheduler is not None:
            scheduler.step()
            print(f"  → LR adjusted to: {scheduler.get_last_lr()[0]:.6f}")
        
        # Model checkpoint: save best model based on validation loss (lower is better)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"  → New best validation loss: {best_val_loss:.4f} (saved)")
        else:
            patience_counter += 1
            print(f"  → No improvement (patience: {patience_counter}/{patience})")
        
        # Early stopping check
        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            print(f"Best validation loss: {best_val_loss:.4f}")
            break
    
    model_end_time = time.time()
    total_model_time = model_end_time - model_start_time
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0
    
    print(f"Model training completed in {total_model_time:.2f}s (avg {avg_epoch_time:.2f}s per epoch)")
    
    # Load best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Loaded best model with validation loss: {best_val_loss:.4f}")
    else:
        print("Warning: No improvement found, using final model state")
    
    return train_losses, val_losses, best_val_loss, total_model_time, avg_epoch_time

def train_ensemble(dataset, models_dir, results_dir, plots_dir, output_filename, img_type, augmentation, base_model, num_fc, dropout_type, optimizer_type, lr, lr_scheduler, weight_decay, batch_size, loss_fn, split_mode='dynamic', n_folds=5, test_split_ratio=0.25, pipeline_seed=42, model_seed=42, trainval_seed=42, test_seed=42, split_identity='historical_refno', folds_to_train=list(range(1, 6)), num_epochs=100, dropout_value=0.5, patience=20, use_amp=False, num_signs=7, folds_dir=None, imagenet_normalize=True):
    """Train an ensemble of models using 5-fold cross-validation."""
    print(f'Training ensemble with {n_folds}-fold cross-validation, dropout p={dropout_value}')
    print(f'Split mode: {split_mode}')
    print(f'Early stopping patience: {patience} epochs')
    
    overall_start_time = time.time()
    
    # Get data transformations and paths
    train_transform, test_transform, train_paired_transform, test_paired_transform = get_transforms(
        img_type=img_type,
        augmentation=augmentation, imagenet_normalize=imagenet_normalize,
    )
    data_working_dir = get_system_type()  # Detect system and get appropriate data directory
    paths = get_data_paths(data_working_dir, dataset, folds_dir=folds_dir)

    print(paths)
    
    # Generate splits or use pre-split files
    if split_mode == 'dynamic':
        split_data = generate_dynamic_splits(data_working_dir, dataset, n_folds, test_split_ratio, trainval_seed, test_seed, img_type, split_identity)

        # Save exact split used for this run
        save_split_metadata(
            split_data=split_data,
            results_dir=results_dir,
            n_folds=n_folds,
            split_identity=split_identity,
            trainval_seed=trainval_seed,
            test_seed=test_seed,
        )

        test_loader, test_data = create_test_data_loader_dynamic(
            split_data, img_type, test_transform, test_paired_transform, batch_size, num_signs=num_signs
        )
        calibrate_loader = create_calibrate_data_loader_dynamic(
            split_data, img_type, test_transform, test_paired_transform, batch_size, num_signs=num_signs
        )
    else:
        test_loader, test_data = create_test_data_loader(
            paths, img_type, test_transform, test_paired_transform, batch_size, num_signs=num_signs
        )
        calibrate_loader = create_calibrate_data_loader(
            paths, img_type, test_transform, test_paired_transform, batch_size, num_signs=num_signs
        )
        split_data = None
    
    # Train models using cross-validation
    trained_models = []
    fold_losses = []
    training_history = {}  # To store training history for all folds
    timing_data = []  # To store timing information

    for fold_k in range(min(folds_to_train), max(folds_to_train) + 1):  # Folds to train (excluding already-trained folds)
        print(f"\n=== Training Fold {fold_k}/{n_folds} ===")
        fold_start_time = time.time()
        
        # Create data loaders for this fold
        if split_mode == 'dynamic':
            train_loader, val_loader = create_fold_data_loaders_dynamic(
                split_data, fold_k, img_type,
                train_transform, test_transform,
                train_paired_transform, test_paired_transform,
                pipeline_seed, batch_size, num_signs=num_signs
            )
        else:
            train_loader, val_loader = create_fold_data_loaders(
                paths, fold_k, img_type,
                train_transform, test_transform,
                train_paired_transform, test_paired_transform,
                pipeline_seed, batch_size, num_signs=num_signs
            )

        # Create and train model for this fold
        def model_factory():
            if dropout_type == "doubledrop":
                return DoubleDropoutModel(base_model=base_model, num_fc=num_fc, dropout_rate=dropout_value, num_signs=num_signs).to(device)
            elif dropout_type == "drop":
                return DropoutModel(base_model=base_model, num_fc=num_fc, dropout_rate=dropout_value, num_signs=num_signs).to(device)
            elif dropout_type == "nodrop":
                return SigmoidModel(base_model=base_model, num_fc=num_fc, num_signs=num_signs).to(device)
            else:
                raise ValueError(f"Unknown dropout_type: {dropout_type}")

        # initialise weights using model_seed (identical for all folds in this run)
        model = build_with_model_seed(model_seed=model_seed, pipeline_seed=pipeline_seed, factory=model_factory)
            
        # Create optimizer based on the selected type
        if optimizer_type == 'Adam':
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'AdamW':
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'Lion':
            optimizer = Lion(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer_type: {optimizer_type}")

        # Add scheduler here
        if lr_scheduler == 'noschedule':
            scheduler = None
            
        # Create criterion based on the selected loss function
        if loss_fn == 'CE':
            criterion = nn.CrossEntropyLoss()
        elif loss_fn == 'CDWCE':
            criterion = ClassDistanceWeightedCELoss(alpha=5.0, reduction="mean")
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")
        
        print(f"Training model for fold {fold_k}...")
        # Reduce epochs for sample dataset to speed up testing
        current_epochs = 2 if "sample" in dataset else num_epochs
        
        train_losses, val_losses, best_val_loss, model_training_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=current_epochs, patience=patience, use_amp=use_amp, num_signs=num_signs
        )
        
        fold_end_time = time.time()
        fold_total_time = fold_end_time - fold_start_time
        
        # Store timing data for this fold
        timing_data.append({
            'fold': fold_k,
            'model_training_time_seconds': model_training_time,
            'avg_epoch_time_seconds': avg_epoch_time,
            'fold_total_time_seconds': fold_total_time,
            'epochs_completed': len(train_losses)
        })
        
        # Store the best validation loss for this fold
        fold_losses.append(best_val_loss)
        print(f"Fold {fold_k} Best Validation Loss: {best_val_loss:.4f}")
        print(f"Fold {fold_k} Total Time: {fold_total_time:.2f}s")
        
        # Save model for this fold
        model_path = os.path.join(models_dir, f"{output_filename}_fold{fold_k}.pt")
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to: {model_path}")
        
        # Keep model in memory for ensemble evaluation
        model.eval()  # Set to evaluation mode
        trained_models.append(model)
        
        # Store training history
        training_history[f'fold_{fold_k}'] = {
            'train_losses': train_losses,
            'val_losses': val_losses
        }
                        
        # Clean up optimizer and criterion
        del optimizer
        del criterion
        torch.cuda.empty_cache()

    overall_end_time = time.time()
    overall_training_time = overall_end_time - overall_start_time
    
    # Calculate aggregate timing statistics
    total_model_training_time = sum([fold['model_training_time_seconds'] for fold in timing_data])
    avg_model_training_time = total_model_training_time / len(timing_data)
    avg_epoch_time_overall = sum([fold['avg_epoch_time_seconds'] for fold in timing_data]) / len(timing_data)
    
    # Add overall statistics to timing data
    timing_data.append({
        'fold': 'overall',
        'model_training_time_seconds': total_model_training_time,
        'avg_epoch_time_seconds': avg_epoch_time_overall,
        'fold_total_time_seconds': overall_training_time,
        'epochs_completed': sum([fold['epochs_completed'] for fold in timing_data[:-1]])
    })
    
    # Save timing data to CSV
    save_timing_data(timing_data, results_dir, output_filename)
    
    # Save training history to CSV
    save_training_history(training_history, results_dir, output_filename, folds_to_train)

    # Plot training curves
    plot_training_curves(training_history, plots_dir, output_filename, folds_to_train)

    # Print cross-validation results
    mean_cv_loss = sum(fold_losses) / len(fold_losses)
    std_cv_loss = (sum((loss - mean_cv_loss) ** 2 for loss in fold_losses) / len(fold_losses)) ** 0.5
    print(f"\n=== Cross-Validation Results ===")
    print(f"Individual fold losses: {[f'{loss:.4f}' for loss in fold_losses]}")
    print(f"Mean CV Loss: {mean_cv_loss:.4f} ± {std_cv_loss:.4f}")
    print(f"\n=== Timing Summary ===")
    print(f"Overall training time: {overall_training_time:.2f}s ({overall_training_time/60:.1f} min)")
    print(f"Average model training time: {avg_model_training_time:.2f}s ({avg_model_training_time/60:.1f} min)")
    print(f"Average epoch time: {avg_epoch_time_overall:.2f}s")
    print("\nTraining completed successfully!")
    
    # Don't clean up models from memory yet since they're needed for CSV generation
    # Return all required variables for main function
    
    return mean_cv_loss, trained_models, test_loader, test_data, calibrate_loader, split_data, paths

def create_results_directory(
    working_dir,
    experiment_name,
    dataset,
    model_seed=None,
    create_latest_symlink=True,
    output_base_dir=None,
):
    """
    Creates:
      res/train/pred/<experiment_name>/<dataset>/run_0001_seeds_p<P>_m<M>_tv<TV>_ts<TS>/
    If seeds are None, falls back to plain run_0001.
    """
    base_dir = os.fspath(output_base_dir) if output_base_dir is not None else os.path.join(
        working_dir, f"res/train/pred/{experiment_name}/{dataset}")
    os.makedirs(base_dir, exist_ok=True)

    # Build seed suffix if all present (keeps backward-compat if some are None)
    seed_suffix = f"m{model_seed}" if (model_seed is not None) else None

    n = 1
    while True:
        run_dir = os.path.join(base_dir, f"run_{n:04d}" + (f"_{seed_suffix}" if seed_suffix else ""))
        try:
            os.makedirs(run_dir, exist_ok=False)
            break
        except FileExistsError:
            n += 1

    plots_dir = os.path.join(run_dir, "plots")
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    if create_latest_symlink:
        # Optional "latest" symlink
        try:
            latest_link = os.path.join(base_dir, "latest")
            if os.path.islink(latest_link) or os.path.exists(latest_link):
                try:
                    if os.path.islink(latest_link):
                        os.unlink(latest_link)
                except Exception:
                    pass
            if hasattr(os, "symlink"):
                os.symlink(run_dir, latest_link)
        except Exception:
            pass

    return run_dir, plots_dir, models_dir

def plot_training_curves(training_history, plots_dir, output_filename, folds_to_train=list(range(1, 6))):
    """Plot and save training/validation curves for all folds with shared y-axis limits."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Training History - {output_filename}', fontsize=16)

    # First pass: find global min and max loss values
    all_losses = []
    for fold_k in range(min(folds_to_train), max(folds_to_train) + 1):
        fold_data = training_history[f'fold_{fold_k}']
        all_losses.extend(fold_data['train_losses'])
        all_losses.extend(fold_data['val_losses'])

    min_loss = min(all_losses)
    max_loss = max(all_losses)

    # Add a small buffer for visual spacing
    y_margin = 0.05 * (max_loss - min_loss)
    y_lower = min_loss - y_margin
    y_upper = max_loss + y_margin

    # Second pass: plot with consistent y-limits
    for fold_k in range(min(folds_to_train), max(folds_to_train) + 1):
        row = (fold_k - 1) // 3
        col = (fold_k - 1) % 3

        fold_data = training_history[f'fold_{fold_k}']
        epochs = range(1, len(fold_data['train_losses']) + 1)

        ax = axes[row, col]
        ax.plot(epochs, fold_data['train_losses'], 'b-', label='Train Loss', alpha=0.7)
        ax.plot(epochs, fold_data['val_losses'], 'r-', label='Val Loss', alpha=0.7)

        best_epoch = np.argmin(fold_data['val_losses']) + 1
        best_loss = min(fold_data['val_losses'])
        ax.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5)
        ax.scatter([best_epoch], [best_loss], color='g', s=50, zorder=5)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(f'Fold {fold_k} (Best Val Loss: {best_loss:.4f} at Epoch {best_epoch})')
        ax.set_ylim(y_lower, y_upper)
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Remove unused subplot (2,3)
    fig.delaxes(axes[1, 2])

    plt.tight_layout()
    plot_path = os.path.join(plots_dir, f'{output_filename}_training_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to: {plot_path}")

def save_split_metadata(
    split_data,
    results_dir,
    n_folds,
    split_identity,
    trainval_seed,
    test_seed,
):
    """Save the exact train/val/calibration/test split used for this run."""

    split_dir = os.path.join(results_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)

    summary = []

    # Save train + validation folds
    for fold_k in range(1, n_folds + 1):
        for split_name in ["train", "val"]:
            key = f"{split_name}_fold_{fold_k}"
            df = split_data[key].copy()

            filename = f"metadata_{split_name}_fold{fold_k}.csv"
            df.to_csv(
                os.path.join(split_dir, filename),
                index=False,
            )

            summary.append({
                "split": split_name,
                "fold": fold_k,
                "n_images": len(df),
                "n_real_patients": df["patient_key"].nunique(),
                "n_refno_groups": df["refno"].nunique(),
            })

    # Save calibration + final test
    for split_name in ["calibrate", "test"]:
        df = split_data[split_name].copy()

        df.to_csv(
            os.path.join(
                split_dir,
                f"metadata_{split_name}.csv",
            ),
            index=False,
        )

        summary.append({
            "split": split_name,
            "fold": None,
            "n_images": len(df),
            "n_real_patients": df["patient_key"].nunique(),
            "n_refno_groups": df["refno"].nunique(),
        })

    # Save summary
    summary_df = pd.DataFrame(summary)
    summary_df["split_identity"] = split_identity
    summary_df["trainval_seed"] = trainval_seed
    summary_df["test_seed"] = test_seed

    summary_df.to_csv(
        os.path.join(split_dir, "split_summary.csv"),
        index=False,
    )

    print(f"Saved exact data splits to: {split_dir}")

def save_timing_data(timing_data, results_dir, output_filename):
    """Save timing data to CSV."""
    df = pd.DataFrame(timing_data)
    csv_path = os.path.join(results_dir, f'{output_filename}_train_time_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"Timing data saved to: {csv_path}")

def save_training_history(training_history, results_dir, output_filename, folds_to_train=list(range(1, 6))):
    """Save training history to CSV."""
    # Flatten training history for CSV
    rows = []
    for fold_k in range(min(folds_to_train), max(folds_to_train) + 1):
        fold_data = training_history[f'fold_{fold_k}']
        for epoch, (train_loss, val_loss) in enumerate(zip(fold_data['train_losses'], fold_data['val_losses'])):
            rows.append({
                'fold': fold_k,
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss
            })
    
    df = pd.DataFrame(rows)
    csv_path = os.path.join(results_dir, f'{output_filename}_training_history.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nTraining history saved to: {csv_path}")

def generate_ensemble_predictions_csv(models, test_loader, test_data, calibrate_loader, results_dir, output_filename, working_dir, dataset, plots_dir, num_signs=7):
    """Generate comprehensive predictions CSV."""
    print(f"\n=== Final Ensemble Evaluation with Temperature Scaling ===")    
    
    # Create ensemble with temperature scaling
    ensemble_temp = EnsembleWithTemp(models, num_signs=num_signs)
    
    # Use calibrate loader for temperature scaling
    cal_metrics = ensemble_temp.set_temperature(calibrate_loader)
    
    # Generate comprehensive metrics
    stats, easi_metrics = ensemble_temp.compute_metrics(test_loader, device, test_data)
    
    # Convert tensors to numpy and lists for CSV compatibility
    def to_numpy_list(value):
        if hasattr(value, 'cpu'):  # PyTorch tensor
            result = value.cpu().numpy()
            if result.ndim > 1:
                return [item.tolist() if hasattr(item, 'tolist') else item for item in result]
            else:
                return result.tolist()
        elif isinstance(value, (list, np.ndarray)):
            return [item.tolist() if hasattr(item, 'tolist') else item for item in value]
        else:
            return value

    # Process all stats
    stats_processed = {}
    for key, value in stats.items():
        stats_processed[key] = to_numpy_list(value)
    
    # Create DataFrame
    df = pd.DataFrame(stats_processed)
    
    # Save ensemble predictions to CSV
    csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_predictions.csv')
    df.to_csv(csv_path, index=False)
    print(f"Ensemble predictions saved to: {csv_path}")
    
    # Save ensemble metrics to CSV
    save_ensemble_metrics(cal_metrics, easi_metrics, results_dir, output_filename, working_dir, dataset, df, plots_dir, num_signs=num_signs)

def save_ensemble_metrics(cal_metrics, easi_metrics, results_dir, output_filename, working_dir, dataset, predictions_df, plots_dir, num_signs=7):
    """Save detailed ensemble metrics (calibration and EASI) to CSV."""
    metrics_data = []
    
    # Add per-sign temperature calibration metrics
    sign_labels = EASI4_SIGN_LABELS if num_signs == 4 else ['Lichenification', 'Dryness', 'Erythema', 'Excoriation', 'Exudation', 'Cracking', 'Oedema']
    for i, sign in enumerate(sign_labels):
        metrics_data.append({
            'metric_type': 'calibration',
            'metric_name': f'{sign}_optimal_temperature',
            'value': cal_metrics['optimal_temperatures'][i]
        })
        metrics_data.append({
            'metric_type': 'calibration',
            'metric_name': f'{sign}_before_temp_nll',
            'value': cal_metrics['before_temp_nll'][i]
        })
        metrics_data.append({
            'metric_type': 'calibration',
            'metric_name': f'{sign}_before_temp_ece',
            'value': cal_metrics['before_temp_ece'][i]
        })
        metrics_data.append({
            'metric_type': 'calibration',
            'metric_name': f'{sign}_after_temp_nll',
            'value': cal_metrics['after_temp_nll'][i]
        })
        metrics_data.append({
            'metric_type': 'calibration',
            'metric_name': f'{sign}_after_temp_ece',
            'value': cal_metrics['after_temp_ece'][i]
        })
    
    # Add EASI metrics
    # Add individual model EASI RMSE
    for i, rmse in enumerate(easi_metrics['individual_easi_rmse']):
        metrics_data.append({
            'metric_type': 'easi',
            'metric_name': f'model_{i+1}_easi_rmse',
            'value': rmse
        })
    
    # Add aggregate EASI metrics
    metrics_data.extend([
        {
            'metric_type': 'easi',
            'metric_name': 'mean_easi_rmse',
            'value': easi_metrics['mean_easi_rmse']
        },
        {
            'metric_type': 'easi',
            'metric_name': 'se_easi_rmse',
            'value': easi_metrics['se_easi_rmse']
        },
        {
            'metric_type': 'easi',
            'metric_name': 'ensemble_easi_rmse',
            'value': easi_metrics['ensemble_easi_rmse']
        },
        {
            'metric_type': 'easi',
            'metric_name': 'ensemble_pmf_easi_rmse',
            'value': easi_metrics['ensemble_pmf_easi_rmse']
        },
        {
            'metric_type': 'easi',
            'metric_name': 'ensemble_easi_severe_rmse',
            'value': easi_metrics['ensemble_easi_severe_rmse']
        },
        {
            'metric_type': 'easi',
            'metric_name': 'ensemble_pmf_easi_severe_rmse',
            'value': easi_metrics['ensemble_pmf_easi_severe_rmse']
        }
    ])

    # Compute and plot EASI RMSE per Fitzpatrick type
    easi_rmse_light, easi_rmse_dark = plot_easi_rmse_by_fitzpatrick(working_dir, dataset, predictions_df, output_filename, plots_dir)

    # Add EASI RMSE by Fitzpatrick type
    metrics_data.append({
        'metric_type': 'easi',
        'metric_name': 'ensemble_easi_rmse_fitzpatrick_I_III',
        'value': easi_rmse_light
    })
    metrics_data.append({
        'metric_type': 'easi',
        'metric_name': 'ensemble_easi_rmse_fitzpatrick_IV_VI',
        'value': easi_rmse_dark
    })

    # Create DataFrame and save
    df = pd.DataFrame(metrics_data)
    csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"Ensemble evaluation metrics saved to: {csv_path}")

def plot_easi_rmse_by_fitzpatrick(working_dir, dataset, predictions_df, output_filename, plots_dir):
    # Load metadata
    metadata_path = os.path.join(working_dir, f'data/{dataset}/metadata_exc_nnunet.csv')
    metadata_df = pd.read_csv(metadata_path)

    # Get filenames for each Fitzpatrick group
    light_skin_types = ['I', 'II', 'III']
    dark_skin_types = ['IV', 'V', 'VI']

    if 'Fitzpatrick' in metadata_df.columns:
        light_skin_imgs = metadata_df[metadata_df['Fitzpatrick'].isin(light_skin_types)]['filename'].tolist()
        dark_skin_imgs = metadata_df[metadata_df['Fitzpatrick'].isin(dark_skin_types)]['filename'].tolist()
    else:
        return None, None  # If Fitzpatrick data is not available, return None

    # Get indices in predictions for each group
    filenames = predictions_df['filename'].tolist()
    light_indices = [i for i, fname in enumerate(filenames) if fname in light_skin_imgs]
    dark_indices = [i for i, fname in enumerate(filenames) if fname in dark_skin_imgs]

    # Calculate EASI RMSE for each group
    easi_pred = predictions_df['easi_pred'].values
    easi_target = predictions_df['easi_target'].values

    easi_rmse_all = np.sqrt(np.mean((easi_pred - easi_target) ** 2))
    easi_rmse_light = np.sqrt(np.mean((easi_pred[light_indices] - easi_target[light_indices]) ** 2)) if light_indices else np.nan
    easi_rmse_dark = np.sqrt(np.mean((easi_pred[dark_indices] - easi_target[dark_indices]) ** 2)) if dark_indices else np.nan

    print(f'Ensemble EASI RMSE (Fitzpatrick I-III): {easi_rmse_light}')
    print(f'Ensemble EASI RMSE (Fitzpatrick IV-VI): {easi_rmse_dark}')

    # Plot
    labels = [output_filename]
    x_vals = [easi_rmse_all, easi_rmse_light, easi_rmse_dark]

    plt.figure(figsize=(6,2.5))
    plt.scatter([easi_rmse_all], [0], color='skyblue', s=80, label='Fitzpatrick All', edgecolor='black', linewidth=1.2)
    plt.scatter([easi_rmse_light], [0], color='#deb48b', s=80, label='Fitzpatrick I-III', edgecolor='black', linewidth=1.2)
    plt.scatter([easi_rmse_dark], [0], color='#9c612b', s=80, label='Fitzpatrick IV-VI', edgecolor='black', linewidth=1.2)

    plt.yticks([0], labels, fontsize=12)
    plt.xlabel('EASI_rmse_ensemble', fontsize=15)
    plt.xlim(min(x_vals) - 0.1, max(x_vals) + 0.1)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tick_params(axis='x', labelsize=15)
    plt.legend(fontsize=11)

    # Save the plot
    plot_file_path = os.path.join(plots_dir, f"{output_filename}_easi_rmse_by_fitzpatrick.png")
    plt.tight_layout()
    plt.savefig(plot_file_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"EASI RMSE plot by Fitzpatrick Type saved at {plot_file_path}")

    return easi_rmse_light, easi_rmse_dark

def save_cv_results(mean_cv_loss, ensemble_accuracy, results_dir, output_filename):
    """Save cross-validation and ensemble results to CSV."""
    results_data = {
        'metric': ['mean_cv_loss', 'ensemble_accuracy'],
        'value': [mean_cv_loss, ensemble_accuracy]
    }
    
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(results_dir, f'{output_filename}_cv_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nCV results saved to: {csv_path}")

def add_evaluation_timing_to_metrics(evaluation_time, results_dir, output_filename):
    """Add evaluation timing to ensemble metrics CSV."""
    metrics_csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_metrics.csv')
    
    if os.path.exists(metrics_csv_path):
        # Read existing metrics
        df = pd.read_csv(metrics_csv_path)
        
        # Add evaluation timing
        new_row = pd.DataFrame([{
            'metric_type': 'timing',
            'metric_name': 'evaluation_time_seconds',
            'value': evaluation_time
        }])
        
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(metrics_csv_path, index=False)
        print(f"Added evaluation timing to: {metrics_csv_path}")
    else:
        print(f"Warning: Ensemble metrics CSV not found at {metrics_csv_path}")

def plot_easi_scatter(easi_pred, easi_target, working_dir, dataset, plots_dir, output_filename):
    """Plot EASI scatter diagram with train/test distribution per score."""
    font_size = 12  # Adjust this value as needed
    plt.rcParams.update({
        'font.size': font_size,
        'axes.labelsize': font_size,
        'axes.titlesize': font_size,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'legend.fontsize': font_size
    })
    x_categories = np.arange(13)

    # Load dataset metadata and count occurrences
    metadata_path = os.path.join(working_dir, f'data/{dataset}/metadata_exc_nnunet.csv')
    df = pd.read_csv(metadata_path)
    train_values = df[df['split']=='train']['EASI_truth'].value_counts().sort_index().reindex(range(13), fill_value=0).values
    test_values = df[df['split']=='test']['EASI_truth'].value_counts().sort_index().reindex(range(13), fill_value=0).values

    # Create the plot
    fig, ax1 = plt.subplots(figsize=(12, 8))
    ax2 = ax1.twinx()

    # Turn off grid for both axes
    ax1.grid(False)
    ax2.grid(False)

    width = 0.3
    ax1.bar(x_categories - width/2, train_values, alpha=0.5, width=width, color='green', label='Train')
    ax1.bar(x_categories + width/2, test_values, alpha=0.5, width=width, color='tab:orange', label='Test')
    ax1.set_xticks(x_categories)

    # Plot scatter
    ax2.scatter(easi_target, easi_pred, color='tab:blue', s=20)

    x_vals = np.linspace(0, 12, 100)
    ax1.set_xlabel('Actual', fontweight='bold')
    ax1.set_ylabel('Number of Images', color='tab:orange', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='tab:orange')
    ax1.tick_params(axis='x')

    # Plot reference lines
    ax2.plot(x_vals, x_vals, 'r', alpha=0.5, label='Perfect Prediction')  # Solid red line
    ax2.plot(x_vals, x_vals + 1.324, 'r--', alpha=0.5, label='±1.324')
    ax2.plot(x_vals, x_vals - 1.324, 'r--', alpha=0.5)
    ax2.plot(x_vals, x_vals + 2.0, 'b-.', alpha=0.5, label='±2.0')
    ax2.plot(x_vals, x_vals - 2.0, 'b-.', alpha=0.5)

    ax2.set_ylabel('Prediction', color='tab:blue', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.set_ylim(0, 14)
    ax2.set_yticks([0,1,2,3,4,5,6,7,8,9,10,11,12,13])

    for label in ax1.get_xticklabels() + ax1.get_yticklabels() + ax2.get_yticklabels():
        label.set_fontweight('bold')

    ax1.legend(loc='upper left')
    ax1.set_title('Sum of Erythema, Excoriation, Lichenification, and Oedema', fontweight='bold')

    # Save the plot
    plot_file_path = os.path.join(plots_dir, f"{output_filename}_easi_scatter.png")
    plt.tight_layout()
    plt.savefig(plot_file_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"EASI scatter plot saved to: {plot_file_path}")

    # Compute % of predictions within targets
    within_1_324 = {}
    within_2 = {}

    # Convert to numpy arrays if not already
    easi_target = np.array(easi_target)
    easi_pred = np.array(easi_pred)

    for gt_class in range(13):
        # Get indices where ground truth equals this class
        mask = easi_target == gt_class
        if np.sum(mask) == 0:
            within_1_324[gt_class] = np.nan 
            within_2[gt_class] = np.nan
            continue

        # Get predictions for this ground truth class
        preds_for_class = easi_pred[mask]

        # Calculate how many predictions are within the thresholds
        count_within_1_324 = np.sum(np.abs(preds_for_class - gt_class) <= 1.324)
        count_within_2 = np.sum(np.abs(preds_for_class - gt_class) <= 2)

        total = len(preds_for_class)
        within_1_324[gt_class] = 100 * count_within_1_324 / total
        within_2[gt_class] = 100 * count_within_2 / total

    # Print results
    print("\n=== EASI Prediction Accuracy by Score ===")
    for gt_class in range(13):
        if not np.isnan(within_1_324[gt_class]):
            print(f"EASI Score {gt_class}: "
                  f"{within_1_324[gt_class]:.1f}% within ±1.324, "
                  f"{within_2[gt_class]:.1f}% within ±2")

def set_seeds(pipeline_seed):
    """Initialise random seeds for reproducibility."""
    # Python built-in random module.
    random.seed(pipeline_seed)  

    # Numpy module.
    np.random.seed(pipeline_seed)

    # PyTorch seed for CPU.
    torch.manual_seed(pipeline_seed)

    # PyTorch seed for GPU.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(pipeline_seed)  # if you are using multi-GPU.

    # Disable CuDNN's non-deterministic optimisations.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_with_model_seed(model_seed, pipeline_seed, factory):
    """
    Temporarily set RNGs to model_seed to initialise weights, then restore the previous
    RNG state (so training randomness remains controlled by pipeline_seed).
    """
    # Save current RNG states
    torch_state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    py_state = random.getstate()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    # Seed for model init
    torch.manual_seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)
    np.random.seed(model_seed)
    random.seed(model_seed)

    # Build the model under the model_seed
    model = factory()

    # --- DEBUG / LOGGING: show which seed initialized the model ---
    print(f"[Debug] Model initialized with model_seed={model_seed} (training randomness uses pipeline_seed={pipeline_seed})")

    # Optional: quick weight fingerprint (same across folds for same model_seed; different across runs if model_seed changes)
    with torch.no_grad():
        fp = 0.0
        cnt = 0
        for p in model.parameters():
            if p.dtype.is_floating_point:
                v = p.flatten()
                take = min(v.numel(), 4096)  # small, fast checksum
                fp += v[:take].float().sum().item()
                cnt += take
        print(f"[Debug] Weight fingerprint (sum of first {cnt} floats): {fp:.6f}")

    # Restore previous RNG states (preserving pipeline_seed–controlled training)
    torch.random.set_rng_state(torch_state)
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)
    np.random.set_state(np_state)
    random.setstate(py_state)

    return model


def main():
    """Main function to orchestrate the training process."""
    # Parse command line arguments
    args = parse_args()
    num_signs = 4 if args.task == "easi4" else 7
    img_type = args.img_type
    augmentation = args.augmentation
    base_model = args.base_model
    num_fc = args.num_fc
    dropout_type = args.dropout_type
    optimizer_type = args.optimizer_type
    lr = args.lr
    lr_scheduler = args.lr_scheduler
    weight_decay = args.weight_decay
    batch_size = args.batch_size
    loss_fn = args.loss_fn
    dataset = args.dataset
    split_mode = args.split_mode
    if args.folds_dir is not None and split_mode != 'presplit':
        raise ValueError('--folds_dir requires --split_mode presplit')
    if (args.output_base_dir is not None
            and 'ec3_DATA1_only/five_seed/' in os.path.abspath(args.output_base_dir).replace('\\', '/')
            and args.pipeline_seed != 42):
        raise ValueError('This fixed-pipeline seed sweep requires --pipeline_seed 42; only --model_seed varies')
    n_folds = args.n_folds
    test_split_ratio = args.test_split_ratio
    pipeline_seed = args.pipeline_seed
    model_seed = args.model_seed
    trainval_seed = args.trainval_seed
    test_seed = args.test_seed
    split_identity = args.split_identity
    use_amp = args.use_amp

    # Set random seed for reproducibility
    set_seeds(pipeline_seed)

    # Define directories and output filename
    working_dir = os.getcwd()

    def alphanum(val):
        """
        Convert float to alphanum string (e.g., 1e-4 -> 1em4, 1e-08 -> 1em8).
        Removes leading zeros in the exponent.
        """
        if val < 1:
            s = f"{val:.0e}"       # e.g., '1e-04'
            s = s.replace("e-", "em")  # e.g., '1em04'
            s = re.sub(r'em0*([1-9][0-9]*)', r'em\1', s)  # remove leading zeros
        else:
            s = str(val)
        return s

    lr_alphanum = alphanum(lr)
    weight_decay_alphanum = alphanum(weight_decay)
    experiment_name = f"{img_type}_{augmentation}_{base_model}_{num_fc}_{dropout_type}_{optimizer_type}_lr{lr_alphanum}_{lr_scheduler}_wd{weight_decay_alphanum}_bs{batch_size}_{loss_fn}_ensemble"
    if num_signs == 4:
        experiment_name = experiment_name.replace('_ensemble', '_easi4_ensemble')
    if args.imagenet_normalize:
        experiment_name = experiment_name.replace('_ensemble', '_imagenet_ensemble')
    output_filename = f"{experiment_name}_{dataset}"
    results_dir, plots_dir, models_dir = create_results_directory(
        working_dir,
        experiment_name,
        dataset,
        model_seed=model_seed,
        create_latest_symlink=(num_signs == 7 and args.output_base_dir is None),
        output_base_dir=args.output_base_dir,
    )

    print(f"Starting {n_folds}-fold cross-validation training:")
    print(f"  - task: {args.task}")
    print(f"  - img_type: {img_type}")
    print(f"  - augmentation: {augmentation}")
    print(f"  - base_model: {base_model}")
    print(f"  - num_fc: {num_fc}")
    print(f"  - dropout_type: {dropout_type}")
    print(f"  - optimizer_type: {optimizer_type}")
    print(f"  - learning_rate: {lr}")
    print(f"  - lr_scheduler: {lr_scheduler}")
    print(f"  - weight_decay: {weight_decay}")
    print(f"  - batch_size: {batch_size}")
    print(f"  - loss_fn: {loss_fn}")
    print(f"  - dataset: {dataset}")
    print(f"  - split_mode: {split_mode}")
    if split_mode == 'dynamic':
        print(f"  - n_folds: {n_folds}")
        print(f"  - test_split_ratio: {test_split_ratio}")
        print(f"  - pipeline_seed (Training RNG): {pipeline_seed}")
        print(f"  - model_seed (Model RNG): {model_seed}")
        print(f"  - trainval_seed (Train/Val RNG): {trainval_seed}")
        print(f"  - test_seed (Test RNG): {test_seed}")
        print(f"  - split_identity: {split_identity}")
    print(f"  - results will be saved to: {results_dir}")
    print(f"  - plots will be saved to: {plots_dir}")
    print(f"  - models will be saved to: {models_dir}")

    # Check for resume mode and existing models
    existing_models = []
    if args.resume:
        folds_to_train = []
        for fold_k in range(1, n_folds + 1):
            model_path = os.path.join(models_dir, f"{output_filename}_fold{fold_k}.pt")
            if os.path.exists(model_path):
                print(f"Loading pre-trained model for fold {fold_k} from {model_path}")
                if dropout_type == "doubledrop":
                        model = DoubleDropoutModel(base_model=base_model, num_fc=num_fc, num_signs=num_signs).to(device)
                elif dropout_type == "drop":
                        model = DropoutModel(base_model=base_model, num_fc=num_fc, num_signs=num_signs).to(device)
                elif dropout_type == "nodrop":
                        model = SigmoidModel(base_model=base_model, num_fc=num_fc, num_signs=num_signs).to(device)
                else:
                    raise ValueError(f"Unknown dropout_type: {dropout_type}")
                model.load_state_dict(torch.load(model_path, map_location=device))
                existing_models.append(model)
            else:
                folds_to_train.append(fold_k)
    else:
        folds_to_train = list(range(1, n_folds + 1))

    # Train ensemble with cross-validation
    mean_cv_loss, trained_models, test_loader, test_data, calibrate_loader, split_data, paths = train_ensemble(
        dataset, models_dir, results_dir, plots_dir, output_filename, 
        img_type, augmentation, base_model, num_fc, dropout_type, optimizer_type, lr, lr_scheduler, 
        weight_decay, batch_size, loss_fn, split_mode, n_folds, test_split_ratio, pipeline_seed, 
        model_seed, trainval_seed, test_seed, split_identity, folds_to_train, use_amp=use_amp, num_signs=num_signs,
        folds_dir=args.folds_dir, imagenet_normalize=args.imagenet_normalize,
    )

    # Append existing models to trained_models if any
    if existing_models:
        trained_models = existing_models + trained_models
        print(f"Loaded {len(existing_models)} existing models for ensemble evaluation")
    
    # Evaluate ensemble on held-out test set
    print(f"\n=== Ensemble Evaluation on Test Set ===")
    eval_start_time = time.time()
    
    ensemble_predictions, test_targets = get_ensemble_predictions(trained_models, test_loader)
    ensemble_accuracy = evaluate_ensemble(ensemble_predictions, test_targets, num_signs=num_signs)
    print(f"Ensemble Test Accuracy: {ensemble_accuracy:.2f}%")
    
    # Save cross-validation results to CSV
    save_cv_results(mean_cv_loss, ensemble_accuracy, results_dir, output_filename)
    
    # Generate ensemble predictions CSV (includes ensemble metrics)
    generate_ensemble_predictions_csv(trained_models, test_loader, test_data, calibrate_loader, results_dir, output_filename, working_dir, dataset, plots_dir, num_signs=num_signs)

    eval_end_time = time.time()
    evaluation_time = eval_end_time - eval_start_time
    
    # Add evaluation timing to ensemble metrics
    add_evaluation_timing_to_metrics(evaluation_time, results_dir, output_filename)
    
    print(f"Ensemble evaluation completed in {evaluation_time:.2f}s ({evaluation_time/60:.1f} min)")
    
    # Plot EASI scatter diagram
    predictions_csv_path = os.path.join(results_dir, f"{output_filename}_ensemble_predictions.csv")
    if os.path.exists(predictions_csv_path):
        predictions_df = pd.read_csv(predictions_csv_path)
        easi_pred = predictions_df['easi_pred'].values
        easi_target = predictions_df['easi_target'].values
        plot_easi_scatter(easi_pred, easi_target, working_dir, dataset, plots_dir, output_filename)
    else:
        print(f"Warning: Predictions CSV not found at {predictions_csv_path}, skipping EASI scatter plot")

    # Evaluate on training data
    print(f"\n=== Post-Training Evaluation on Training Data ===")
    train_eval_start_time = time.time()

    _, test_transform, _, test_paired_transform = get_transforms(
        img_type=img_type,
        augmentation=augmentation, imagenet_normalize=args.imagenet_normalize,
    )
    
    # Create training data loader
    if split_mode == 'dynamic':
        train_loader, train_data = create_train_data_loader_dynamic(
            split_data, img_type, test_transform, test_paired_transform, batch_size, num_signs=num_signs
        )
    else:
        train_loader, train_data = create_train_data_loader(
            paths, img_type, test_transform, test_paired_transform, batch_size, num_signs=num_signs
        )
    
    if train_loader is not None:
        # Generate training predictions and metrics
        generate_ensemble_train_predictions_csv(trained_models, train_loader, train_data, results_dir, output_filename, working_dir, dataset, plots_dir, num_signs=num_signs)
        
        train_eval_end_time = time.time()
        train_evaluation_time = train_eval_end_time - train_eval_start_time
        print(f"Training evaluation completed in {train_evaluation_time:.2f}s ({train_evaluation_time/60:.1f} min)")
    else:
        print("Warning: Could not create training data loader, skipping training evaluation")
    
    # Clean up models from memory
    for model in trained_models:
        del model
    torch.cuda.empty_cache()
    
    print("\nEvaluation completed successfully!")
    
    # Clean up models from memory
    for model in trained_models:
        del model
    torch.cuda.empty_cache()
    
    print("\nEvaluation completed successfully!")

def create_train_data_loader(paths, img_type, test_transform, test_paired_transform, batch_size=32, num_signs=7):
    """Create train data loader for post-training evaluation."""
    train_dfs = []
    for fold_k in range(1, 6):
        fold_path = os.path.join(paths['metadata_folds_dir'], f'metadata_train_fold{fold_k}.csv')
        if os.path.exists(fold_path):
            train_dfs.append(pd.read_csv(fold_path))
    
    if not train_dfs:
        print("Warning: No training fold files found!")
        return None, None
        
    combined_train_df = pd.concat(train_dfs, ignore_index=True)
    combined_train_df = combined_train_df.drop_duplicates(subset='filename')
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_train:
        combined_train_df.to_csv(tmp_train.name, index=False)
        train_csv_path = tmp_train.name
    
    train_data = Img_Dataset(
        num_signs=num_signs,
        csv_path=train_csv_path,
        img_type=img_type,
        transform=test_transform,
        paired_transform=test_paired_transform
    )
    
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=False)
    
    return train_loader, train_data

def create_train_data_loader_dynamic(split_data, img_type, test_transform, test_paired_transform, batch_size=32, num_signs=7):
    """Create train data loader using dynamic split data."""
    train_dfs = []
    for fold_k in range(1, 6):
        if f'train_fold_{fold_k}' in split_data:
            train_dfs.append(split_data[f'train_fold_{fold_k}'])
    
    if not train_dfs:
        print("Warning: No training fold data found!")
        return None, None
    
    combined_train_df = pd.concat(train_dfs, ignore_index=True)

    if "filepath" in combined_train_df.columns:
        combined_train_df = combined_train_df.drop_duplicates(subset="filepath")
    elif {"folder", "filename"}.issubset(combined_train_df.columns):
        combined_train_df = combined_train_df.drop_duplicates(subset=["folder", "filename"])
    else:
        combined_train_df = combined_train_df.drop_duplicates(subset="filename")
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_train:
        combined_train_df.to_csv(tmp_train.name, index=False)
        train_csv_path = tmp_train.name
    
    try:
        train_data = Img_Dataset(
            num_signs=num_signs,
            csv_path=train_csv_path,
            img_type=img_type,
            transform=test_transform,
            paired_transform=test_paired_transform
        )
        
        train_loader = DataLoader(
            train_data, batch_size=batch_size, shuffle=False)
        
        return train_loader, train_data
    
    finally:
        try:
            os.unlink(train_csv_path)
        except:
            pass

def generate_ensemble_train_predictions_csv(models, train_loader, train_data, results_dir, output_filename, working_dir, dataset, plots_dir, num_signs=7):
    """Generate comprehensive predictions CSV for training data."""
    print(f"\n=== Ensemble Evaluation on Training Set ===")
    
    # Create ensemble with temperature scaling (but don't recalibrate)
    ensemble_temp = EnsembleWithTemp(models, num_signs=num_signs)
    
    # Generate comprehensive metrics on training data
    train_stats, train_easi_metrics = ensemble_temp.compute_metrics(train_loader, device, train_data)
    
    # Convert tensors to numpy and lists for CSV compatibility
    def to_numpy_list(value):
        if hasattr(value, 'cpu'):  # PyTorch tensor
            result = value.cpu().numpy()
            if result.ndim > 1:
                return [item.tolist() if hasattr(item, 'tolist') else item for item in result]
            else:
                return result.tolist()
        elif isinstance(value, (list, np.ndarray)):
            return [item.tolist() if hasattr(item, 'tolist') else item for item in value]
        else:
            return value

    # Process all stats
    stats_processed = {}
    for key, value in train_stats.items():
        stats_processed[key] = to_numpy_list(value)
    
    # Create DataFrame
    df = pd.DataFrame(stats_processed)
    
    # Save ensemble predictions to CSV with _train suffix
    csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_predictions_train.csv')
    df.to_csv(csv_path, index=False)
    print(f"Training ensemble predictions saved to: {csv_path}")
    
    # Save train ensemble metrics to CSV
    save_train_ensemble_metrics(train_easi_metrics, results_dir, output_filename, working_dir, dataset, df, plots_dir)
    
    # Plot EASI scatter for training data
    easi_pred = df['easi_pred'].values
    easi_target = df['easi_target'].values
    plot_easi_scatter_train(easi_pred, easi_target, working_dir, dataset, plots_dir, output_filename)
    
    return df        

def save_train_ensemble_metrics(train_easi_metrics, results_dir, output_filename, working_dir, dataset, predictions_df, plots_dir):
    """Save detailed ensemble metrics for training data."""
    metrics_data = []
    
    # Add individual model EASI RMSE on training data
    for i, rmse in enumerate(train_easi_metrics['individual_easi_rmse']):
        metrics_data.append({
            'metric_type': 'easi_train',
            'metric_name': f'model_{i+1}_easi_rmse_train',
            'value': rmse
        })
    
    # Add aggregate EASI metrics on training data
    metrics_data.extend([
        {
            'metric_type': 'easi_train',
            'metric_name': 'mean_easi_rmse_train',
            'value': train_easi_metrics['mean_easi_rmse']
        },
        {
            'metric_type': 'easi_train',
            'metric_name': 'ensemble_easi_rmse_train',
            'value': train_easi_metrics['ensemble_easi_rmse']
        },
        {
            'metric_type': 'easi_train',
            'metric_name': 'ensemble_pmf_easi_rmse_train',
            'value': train_easi_metrics['ensemble_pmf_easi_rmse']
        }
    ])

    # Create DataFrame and save
    df = pd.DataFrame(metrics_data)
    csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_metrics_train.csv')
    df.to_csv(csv_path, index=False)
    print(f"Training ensemble evaluation metrics saved to: {csv_path}")

def plot_easi_scatter_train(easi_pred, easi_target, working_dir, dataset, plots_dir, output_filename):
    """Plot EASI scatter diagram for training data."""
    font_size = 12
    plt.rcParams.update({
        'font.size': font_size,
        'axes.labelsize': font_size,
        'axes.titlesize': font_size,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'legend.fontsize': font_size
    })
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(easi_target, easi_pred, color='tab:blue', s=20, alpha=0.5)
    
    # Plot reference lines
    x_vals = np.linspace(0, 12, 100)
    ax.plot(x_vals, x_vals, 'r', alpha=0.5, label='Perfect Prediction')
    ax.plot(x_vals, x_vals + 1.324, 'r--', alpha=0.5, label='±1.324')
    ax.plot(x_vals, x_vals - 1.324, 'r--', alpha=0.5)
    ax.plot(x_vals, x_vals + 2.0, 'b-.', alpha=0.5, label='±2.0')
    ax.plot(x_vals, x_vals - 2.0, 'b-.', alpha=0.5)
    
    ax.set_xlabel('Actual', fontweight='bold')
    ax.set_ylabel('Prediction', fontweight='bold')
    ax.set_ylim(0, 14)
    ax.set_xlim(0, 12)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend()
    ax.set_title('Training Data: Sum of Erythema, Excoriation, Lichenification, and Oedema', fontweight='bold')
    
    # Save the plot
    plot_file_path = os.path.join(plots_dir, f"{output_filename}_easi_scatter_train.png")
    plt.tight_layout()
    plt.savefig(plot_file_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training EASI scatter plot saved to: {plot_file_path}")

if __name__ == "__main__":
    main()
