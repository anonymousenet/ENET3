import torch
import os
import argparse
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image, ImageFile
import numpy as np
import matplotlib.pyplot as plt
import time
import socket
import getpass
import shutil

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Import from utils.py
from utils import DoubleDropoutModel, DropoutModel, SigmoidModel, Img_Dataset, EnsembleWithTemp

def get_system_type():
    """Detect system type and return appropriate data directory."""
    hostname = socket.gethostname()
    print(f"Detected hostname: {hostname}")

    if "WORKSTATION" in hostname:  # Workstation
        print("Running on workstation - using /home/<user>/data/ path")
        return f'/home/{getpass.getuser()}'
    else:  # HPC/DATA_DIR
        print("Running on HPC/DATA_DIR - using current working directory")
        return os.getcwd()

def parse_args():
    """Parse command line arguments for corrected seed-run evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate one trained ensemble seed run on the corrected 352/873 split"
    )

    parser.add_argument(
        '--experiment_name',
        type=str,
        required=True,
        help='Experiment/configuration name'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default='DATA1_DATA2_DATA3_20241110',
        help='Dataset to use for evaluation (default: DATA1_DATA2_DATA3_20241110)'
    )

    parser.add_argument(
        '--model_seed',
        type=int,
        required=True,
        help='Model seed/run to evaluate, e.g. 44 for run_0001_m44'
    )

    return parser.parse_args()


def get_transforms():
    """Define data transformations for testing."""
    test_transform = transforms.Compose([
        # transforms.Resize((512, 512)),  # Remove if dataset already resized
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    return test_transform

def get_data_paths(data_working_dir, dataset, img_type):
    """Define data paths for different datasets and image types."""
    if img_type == "raw":
        test_suffix = "test_img"
    elif img_type == "nnseg":
        test_suffix = "test_img_nnseg"
    else:
        raise ValueError(f"Unknown img_type: {img_type}")
    
    paths = {
        'test_images': os.path.join(
            data_working_dir,
            f'data/DATA2_DATA3_20241110/{test_suffix}'
        ),
        'metadata_folds_dir': os.path.join(
            data_working_dir,
            f'data/{dataset}/metadata_folds_historical'
        ),
        'test_csv': os.path.join(
            data_working_dir,
            f'data/{dataset}/metadata_folds_historical/metadata_test.csv'
        ),
        'calibrate_csv': os.path.join(
            data_working_dir,
            f'data/{dataset}/metadata_folds_historical/metadata_calibrate.csv'
        )
    }
    return paths

class HistoricalEvalDataset(Dataset):
    """
    Historical ENET evaluation dataset.

    raw:
        loads filepath directly

    nnseg:
        loads the PRE-GENERATED segmented image by replacing
        img/ -> img_nnseg/

    This intentionally reproduces the historical evaluation behaviour
    and does NOT use the newer paired image/mask preprocessing pipeline.
    """

    def __init__(self, csv_path, img_type, transform=None):
        self.df = pd.read_csv(csv_path).copy()
        self.img_type = img_type
        self.transform = transform

        if img_type not in ["raw", "nnseg"]:
            raise ValueError(
                f"Unknown img_type: {img_type}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        labels = row[
            ['lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed']
        ].values.astype(float)

        label = torch.tensor(
            labels,
            dtype=torch.float32
        )

        image_path = row['filepath']

        # Historical nnseg behaviour:
        # use PRE-GENERATED segmented images
        if self.img_type == 'nnseg':
            image_path = image_path.replace(
                'img/',
                'img_nnseg/'
            )

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Image not found:\n{image_path}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label
    
def create_test_data_loader(paths, img_type, test_transform, batch_size=32):
    """Create test data loader for final evaluation."""

    test_data = HistoricalEvalDataset(
        csv_path=paths['test_csv'],
        img_type=img_type,
        transform=test_transform
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False
    )

    return test_loader, test_data

def create_calibrate_data_loader(paths, img_type, test_transform, batch_size=32):
    """Create calibration data loader."""

    calibrate_data = HistoricalEvalDataset(
        csv_path=paths['calibrate_csv'],
        img_type=img_type,
        transform=test_transform
    )

    calibrate_loader = DataLoader(
        calibrate_data,
        batch_size=batch_size,
        shuffle=False
    )

    return calibrate_loader

def load_ensemble_models(models_dir, output_filename, base_model, num_fc, dropout_type, device):
    """Load trained models for the ensemble."""
    trained_models = []
    for fold_k in range(1, 6):
        model_path = os.path.join(models_dir, f"{output_filename}_fold{fold_k}.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Recreate the model architecture
        if dropout_type == "doubledrop":
            model = DoubleDropoutModel(
                base_model=base_model,
                num_fc=num_fc
            )

        elif dropout_type == "drop":
            model = DropoutModel(
                base_model=base_model,
                num_fc=num_fc
            )

        elif dropout_type == "nodrop":
            model = SigmoidModel(
                base_model=base_model,
                num_fc=num_fc
            )

        else:
            raise ValueError(
                f"Unknown dropout_type: {dropout_type}"
            )

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        trained_models.append(model)
        print(f"Loaded model from: {model_path}")
        
    return trained_models

def generate_ensemble_predictions_csv(models, test_loader, test_data, calibrate_loader, results_dir, output_filename, device):
    """Generate comprehensive predictions CSV."""
    print(f"\n=== Final Ensemble Evaluation with Temperature Scaling ===")    
    
    # Create ensemble with temperature scaling
    ensemble_temp = EnsembleWithTemp(models)
    
    # Use calibrate loader for temperature scaling
    cal_metrics = ensemble_temp.set_temperature(calibrate_loader, device=device)
    
    # Generate comprehensive metrics
    stats, easi_metrics = ensemble_temp.compute_metrics(test_loader, device, test_data, calibrated=True)
    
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

    # Add Fitzpatrick type from the exact test set used for prediction
    assert len(df) == len(test_data.df), (
        f"Prediction/test metadata mismatch: {len(df)} vs {len(test_data.df)}"
    )

    df['Fitzpatrick'] = (
        test_data.df['Fitzpatrick']
        .astype(str)
        .str.strip()
        .values
    )

    # Compute Fitzpatrick-group EASI RMSE
    light_mask = df['Fitzpatrick'].isin(['I', 'II', 'III'])
    dark_mask = df['Fitzpatrick'].isin(['IV', 'V', 'VI'])

    easi_rmse_light = np.sqrt(
        np.mean(
            (
                df.loc[light_mask, 'easi_pred']
                - df.loc[light_mask, 'easi_target']
            ) ** 2
        )
    )

    easi_rmse_dark = np.sqrt(
        np.mean(
            (
                df.loc[dark_mask, 'easi_pred']
                - df.loc[dark_mask, 'easi_target']
            ) ** 2
        )
    )

    easi_metrics['ensemble_easi_rmse_fitzpatrick_I_III'] = easi_rmse_light
    easi_metrics['ensemble_easi_rmse_fitzpatrick_IV_VI'] = easi_rmse_dark

    print(
        f"Ensemble EASI RMSE (Fitzpatrick I-III): "
        f"{easi_rmse_light} (n={light_mask.sum()})"
    )

    print(
        f"Ensemble EASI RMSE (Fitzpatrick IV-VI): "
        f"{easi_rmse_dark} (n={dark_mask.sum()})"
    )

    # Save ensemble predictions to CSV
    csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_predictions.csv')
    df.to_csv(csv_path, index=False)
    print(f"Ensemble predictions saved to: {csv_path}")
    
    # Save ensemble metrics to CSV
    save_ensemble_metrics(cal_metrics, easi_metrics, results_dir, output_filename)
    
    return cal_metrics

def save_ensemble_metrics(cal_metrics, easi_metrics, results_dir, output_filename):
    """Save detailed ensemble metrics (calibration and EASI) to CSV."""
    metrics_data = []
    
    # Add per-sign temperature calibration metrics
    sign_labels = ['Lichenification', 'Dryness', 'Erythema', 'Excoriation', 'Exudation', 'Cracking', 'Oedema']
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
        },
        {
            'metric_type': 'easi',
            'metric_name': 'ensemble_easi_rmse_fitzpatrick_I_III',
            'value': easi_metrics['ensemble_easi_rmse_fitzpatrick_I_III']
        },
        {
            'metric_type': 'easi',
            'metric_name': 'ensemble_easi_rmse_fitzpatrick_IV_VI',
            'value': easi_metrics['ensemble_easi_rmse_fitzpatrick_IV_VI']
        }
    ])
    # Create DataFrame and save
    df = pd.DataFrame(metrics_data)
    csv_path = os.path.join(results_dir, f'{output_filename}_ensemble_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"Ensemble evaluation metrics saved to: {csv_path}")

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

def plot_easi_scatter(easi_pred, easi_target, working_dir, dataset, plots_dir, output_filename, frozen_test_df):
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

    # Training distribution from the full training metadata.
    metadata_path = os.path.join(
        working_dir,
        f'data/{dataset}/metadata_exc_nnunet.csv'
    )
    df = pd.read_csv(metadata_path)

    train_values = (
        df[df['split'] == 'train']['EASI_truth']
        .value_counts()
        .sort_index()
        .reindex(range(13), fill_value=0)
        .values
    )

    # IMPORTANT: Test bars use the exact frozen 873-image test set,
    # not every row labelled split == 'test' in metadata_exc_nnunet.csv.
    assert len(frozen_test_df) == 873
    test_values = (
        frozen_test_df['EASI_truth']
        .value_counts()
        .sort_index()
        .reindex(range(13), fill_value=0)
        .values
    )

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

def main():
    """Evaluate one canonical model-seed run on the corrected frozen test split."""
    args = parse_args()

    # ============================================================
    # DIRECTORIES
    # ============================================================
    working_dir = os.getcwd()
    data_working_dir = working_dir

    dataset_dir = os.path.join(
        working_dir,
        'res',
        'train',
        'pred',
        args.experiment_name,
        args.dataset
    )

    run_name = f"run_0001_m{args.model_seed}"

    run_dir = os.path.join(
        dataset_dir,
        run_name
    )

    if not os.path.isdir(run_dir):
        raise FileNotFoundError(
            f"Seed run directory not found:\n{run_dir}"
        )

    # Load the trained fold checkpoints from this exact seed run.
    models_dir = os.path.join(
        run_dir,
        'models'
    )

    if not os.path.isdir(models_dir):
        raise FileNotFoundError(
            f"Models directory not found:\n{models_dir}"
        )

    # Corrected canonical predictions/metrics will live directly in run_dir.
    results_dir = run_dir

    # Preserve any previous evaluation CSVs here.
    old_eval_dir = os.path.join(
        run_dir,
        'old_eval'
    )

    # Preserve old plots by writing the corrected plots separately.
    plots_dir = os.path.join(
        run_dir,
        'plots_corrected_352cal_873test'
    )

    if os.path.exists(plots_dir):
        raise FileExistsError(
            f"\nCorrected plot directory already exists:\n"
            f"{plots_dir}\n\n"
            "Nothing was changed. This usually means this seed "
            "has already been corrected."
        )

    # ============================================================
    # EXPERIMENT CONFIGURATION
    # ============================================================
    experiment_parts = args.experiment_name.split('_')

    if len(experiment_parts) < 5:
        raise ValueError(
            f"Unexpected experiment name format: {args.experiment_name}"
        )

    img_type = experiment_parts[0]
    augmentation = experiment_parts[1]
    base_model = experiment_parts[2]
    num_fc = experiment_parts[3]
    dropout_type = experiment_parts[4]

    output_filename = f"{args.experiment_name}_{args.dataset}"

    # ============================================================
    # DEVICE
    # ============================================================
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    print("\n=== Starting Corrected Seed-Run Evaluation ===")
    print(f"Experiment:          {args.experiment_name}")
    print(f"Model seed:          {args.model_seed}")
    print(f"Run:                 {run_name}")
    print(f"Loading checkpoints: {models_dir}")
    print(f"Canonical outputs:   {results_dir}")
    print(f"Old eval archive:    {old_eval_dir}")
    print(f"Corrected plots:     {plots_dir}")

    eval_start_time = time.time()

    # ============================================================
    # DATA
    # ============================================================
    test_transform = get_transforms()

    paths = get_data_paths(
        data_working_dir,
        args.dataset,
        img_type
    )

    for key in ['calibrate_csv', 'test_csv']:
        if not os.path.exists(paths[key]):
            raise FileNotFoundError(
                f"Required split file not found:\n{paths[key]}"
            )

    cal_df = pd.read_csv(
        paths['calibrate_csv']
    )

    test_df = pd.read_csv(
        paths['test_csv']
    )

    print(f"Calibration images: {len(cal_df)}")
    print(f"Test images:        {len(test_df)}")

    # Exact corrected historical split.
    assert len(cal_df) == 352, (
        f"Expected 352 calibration images, got {len(cal_df)}"
    )

    assert len(test_df) == 873, (
        f"Expected 873 test images, got {len(test_df)}"
    )

    assert cal_df['filename'].nunique() == 352, (
        "Calibration set contains duplicate filenames"
    )

    assert test_df['filename'].nunique() == 873, (
        "Test set contains duplicate filenames"
    )

    assert set(
        cal_df['filename'].astype(str)
    ).isdisjoint(
        set(test_df['filename'].astype(str))
    ), "ERROR: calibration/test overlap detected!"

    print("Correct frozen 352/873 split verified.")

    # ============================================================
    # CHECK ALL 5 CHECKPOINTS BEFORE CHANGING ANY EVALUATION FILE
    # ============================================================
    model_paths = []

    for fold_k in range(1, 6):
        model_path = os.path.join(
            models_dir,
            f"{output_filename}_fold{fold_k}.pt"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Missing checkpoint:\n{model_path}"
            )

        model_paths.append(model_path)

    print("All 5 fold checkpoints found.")

    # ============================================================
    # IDENTIFY OLD ROOT-LEVEL EVALUATION FILES
    # ============================================================
    # These are evaluation outputs, not models/training histories.
    old_eval_files = [
        os.path.join(
            run_dir,
            f"{output_filename}_ensemble_predictions.csv"
        ),
        os.path.join(
            run_dir,
            f"{output_filename}_ensemble_metrics.csv"
        ),
        os.path.join(
            run_dir,
            f"{output_filename}_cv_results.csv"
        ),
    ]

    old_eval_files = [
        p for p in old_eval_files
        if os.path.isfile(p)
    ]

    # Check archive collisions BEFORE moving anything.
    if old_eval_files:
        for source in old_eval_files:
            destination = os.path.join(
                old_eval_dir,
                os.path.basename(source)
            )

            if os.path.exists(destination):
                raise FileExistsError(
                    "\nRefusing to overwrite an already archived evaluation file:\n"
                    f"{destination}\n\n"
                    "Nothing was changed."
                )

    # ============================================================
    # ARCHIVE OLD EVALUATION CSVs
    # ============================================================
    if old_eval_files:
        os.makedirs(
            old_eval_dir,
            exist_ok=True
        )

        print("\nArchiving old evaluation files:")

        for source in old_eval_files:
            destination = os.path.join(
                old_eval_dir,
                os.path.basename(source)
            )

            print(
                f"  {source}\n"
                f"    -> {destination}"
            )

            shutil.move(
                source,
                destination
            )
    else:
        print(
            "\nNo previous root-level evaluation CSVs found to archive."
        )

    # Corrected plots go in a new folder; historical plots remain untouched.
    os.makedirs(
        plots_dir,
        exist_ok=False
    )

    # ============================================================
    # DATA LOADERS
    # ============================================================
    if 'imagenet' in experiment_parts:
        import train_ensemble as training
        _, rgb, _, paired = training.get_transforms(img_type, augmentation)
        test_loader, test_data = training.create_test_data_loader(paths, img_type, rgb, paired)
        calibrate_loader = training.create_calibrate_data_loader(paths, img_type, rgb, paired)
    else:
        test_loader, test_data = create_test_data_loader(paths, img_type, test_transform)
        calibrate_loader = create_calibrate_data_loader(paths, img_type, test_transform)

    assert len(test_data.df) == 873, (
        f"Evaluation dataset has {len(test_data.df)} rows, expected 873"
    )

    assert set(
        test_data.df['filename'].astype(str)
    ) == set(
        test_df['filename'].astype(str)
    ), (
        "Evaluation dataset filenames do not match "
        "the frozen 873-image test set."
    )

    # ============================================================
    # LOAD THIS SEED'S TRAINED MODELS
    # ============================================================
    trained_models = load_ensemble_models(
        models_dir,
        output_filename,
        base_model,
        num_fc,
        dropout_type,
        device
    )

    # ============================================================
    # CORRECTED EVALUATION
    # ============================================================
    generate_ensemble_predictions_csv(
        trained_models,
        test_loader,
        test_data,
        calibrate_loader,
        results_dir,
        output_filename,
        device
    )

    eval_end_time = time.time()
    evaluation_time = (
        eval_end_time - eval_start_time
    )

    add_evaluation_timing_to_metrics(
        evaluation_time,
        results_dir,
        output_filename
    )

    print(
        f"Ensemble evaluation completed in "
        f"{evaluation_time:.2f}s "
        f"({evaluation_time / 60:.1f} min)"
    )

    # ============================================================
    # VERIFY NEW PREDICTIONS + CREATE CORRECTED SCATTER
    # ============================================================
    predictions_csv_path = os.path.join(
        results_dir,
        f"{output_filename}_ensemble_predictions.csv"
    )

    if not os.path.exists(
        predictions_csv_path
    ):
        raise FileNotFoundError(
            f"Predictions CSV was not created:\n"
            f"{predictions_csv_path}"
        )

    predictions_df = pd.read_csv(
        predictions_csv_path
    )

    assert len(predictions_df) == 873, (
        f"Saved predictions contain "
        f"{len(predictions_df)} rows, expected 873"
    )

    assert 'filename' in predictions_df.columns, (
        "Saved predictions do not contain filename column"
    )

    assert predictions_df[
        'filename'
    ].nunique() == 873, (
        "Saved predictions contain duplicate filenames"
    )

    assert set(
        predictions_df['filename'].astype(str)
    ) == set(
        test_df['filename'].astype(str)
    ), (
        "Saved prediction filenames do not exactly match "
        "the frozen 873-image test set"
    )

    # Also verify EASI target values against frozen metadata by filename.
    if 'EASI_truth' in test_df.columns:
        truth_map = pd.Series(
            pd.to_numeric(
                test_df['EASI_truth'],
                errors='raise'
            ).to_numpy(),
            index=test_df['filename'].astype(str)
        )

        pred_targets = pd.Series(
            pd.to_numeric(
                predictions_df['easi_target'],
                errors='raise'
            ).to_numpy(),
            index=predictions_df['filename'].astype(str)
        )

        expected_targets = truth_map.loc[
            pred_targets.index
        ]

        assert np.allclose(
            pred_targets.to_numpy(dtype=float),
            expected_targets.to_numpy(dtype=float),
            equal_nan=True
        ), (
            "Saved easi_target values do not match "
            "the frozen test metadata."
        )

    easi_pred = predictions_df[
        'easi_pred'
    ].values

    easi_target = predictions_df[
        'easi_target'
    ].values

    plot_easi_scatter(
        easi_pred,
        easi_target,
        working_dir,
        args.dataset,
        plots_dir,
        output_filename,
        frozen_test_df=test_df
    )

    print("\n" + "=" * 80)
    print("CORRECTED EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Run:              {run_dir}")
    print(f"Model seed:       {args.model_seed}")
    print("Calibration set:  352 images")
    print("Test set:         873 images")
    print(f"Predictions:      {predictions_csv_path}")
    print(
        "Metrics:          "
        f"{os.path.join(results_dir, output_filename + '_ensemble_metrics.csv')}"
    )
    print(f"Corrected plots:  {plots_dir}")

    if old_eval_files:
        print(f"Previous eval:    {old_eval_dir}")

    print("\nModel checkpoints and training artifacts were NOT modified.")


if __name__ == '__main__':
    main()
