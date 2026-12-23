# Ensemble Training for ENET

This system provides a complete pipeline for training and evaluating ensemble ENET models with flexible data splitting and comprehensive metric tracking.

## Overview

The system consists of five main components:
- **`create_metadata_splits.py`**: Script for creating pre-split cross-validation fold metadata and sample datasets
- **`train_ensemble.py`**: Main training and evaluation script with optional dynamic data splitting
- **`eval_ensemble.py`**: Standalone post-training evaluation script
- **`utils.py`**: Model architectures, dataset handling, and ensemble utilities
- **`compute_metrics.ipynb`**: Jupyter notebook for comprehensive post-training analysis and visualisation

## Quick Start

### Getting the Data

To begin, follow these steps to copy the resized data to your data folder
```bash
python python_scripts/creation/create_database.py
```
This script will ask you which dataset do you want. It will ensure that all the data is correctly copied from the group's shared `projects/` DATA_DIR folder to your designated data folder.

### Metadata Preparation
If you wish to generate pre-split CSV files instead of generating splits dynamically, run one of the following:
```bash
# Create cross-validation folds for main dataset
python ensembles/create_metadata_splits.py --dataset DATA2_DATA3_20241110

# Create sample dataset and folds for testing
python ensembles/create_metadata_splits.py --dataset DATA2_DATA3_20241110 --create_sample

# Custom configuration
python ensembles/create_metadata_splits.py \
    --dataset DATA2_DATA3_20241110 \
    --create_sample \
    --train_refnos 10 \
    --test_refnos 5 \
    --n_folds 3
```

### Training and Evaluation
```bash
# Basic usage with default settings (dynamic split generation)
python ensembles/train_ensemble.py

# Using pre-split CSV files
python ensembles/train_ensemble.py --split_mode pre_split

# Custom configuration
python ensembles/train_ensemble.py \
    --img_type nnseg \
    --base_model mobilenetv3large \
    --frozen_base freeze \
    --num_fc 2fc \
    --dropout_type drop \
    --dataset DATA2_DATA3_20241110 \
    --split_mode dynamic \
    --n_folds 10 \
    --test_split_ratio 0.2 \
    --random_seed 123
```

### Evaluation Only
```bash
# Evaluate a previously trained ensemble
python ensembles/eval_ensemble.py \
    --experiment_name "raw_ascorad_nofreeze_1fc_doubledrop_ensemble" \
    --dataset "DATA2_DATA3_20241110"
```

### Visualisation and Analysis
```bash
# Open the Jupyter notebook for comprehensive analysis (must have Jupyter installed in your current environment)
jupyter notebook ensembles/compute_metrics.ipynb
```

## Command Line Arguments

### Metadata Creation Script (`create_metadata_splits.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `DATA2_DATA3_20241110` | Dataset to use |
| `--create_sample` | `False` | Create sample metadata dataset |
| `--train_refnos` | `15` | Number of training reference numbers for sample |
| `--test_refnos` | `8` | Number of test reference numbers for sample |
| `--n_folds` | `5` | Number of cross-validation folds |
| `--test_split` | `0.25` | Test/calibration split ratio |
| `--random_seed` | `42` | Random seed for reproducibility |

### Training Script (`train_ensemble.py`)

| Argument | Choices | Default | Description |
|----------|---------|---------|-------------|
| `--img_type` | `raw`, `nnseg` | `raw` | Image type for training |
| `--base_model` | `ascorad`, `mobilenetv3large`, `efficientnetv2s` | `ascorad` | Base model architecture |
| `--frozen_base` | `nofreeze`, `freeze` | `nofreeze` | Whether to freeze base model weights |
| `--num_fc` | `1fc`, `2fc`, `3fc` | `1fc` | Number of fully connected layers |
| `--dropout_type` | `doubledrop`, `drop`, `nodrop` | `doubledrop` | Dropout configuration |
| `--dataset` | | `DATA2_DATA3_20241110` | Dataset to use |
| `--split_mode` | `dynamic`, `pre_split` | `dynamic` | Data splitting method |
| `--n_folds` | | `5` | Number of cross-validation folds (dynamic mode) |
| `--test_split_ratio` | | `0.25` | Test/calibration split ratio (dynamic mode) |
| `--random_seed` | | `42` | Random seed for reproducible splits (dynamic mode) |

### Evaluation Script (`eval_ensemble.py`)

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--experiment_name` | Yes | - | Name of the experiment directory (e.g.,<br>`{img_type}_{base_model}_{frozen_base}_{num_fc}_{dropout_type}_ensemble`) |
| `--dataset` | No | `DATA2_DATA3_20241110` | Dataset to use for evaluation |

**Note**: The evaluation script automatically extracts model architecture parameters from the experiment name.

## Model Architecture Options

### Base Models
- **`ascorad`**: EfficientNet-B0 (1280 features) - Default
- **`mobilenetv3large`**: MobileNet V3 Large (960 features)
- **`efficientnetv2s`**: EfficientNet V2 Small (1280 features)

### Dropout Types
- **`doubledrop`**: Double hidden units with dropout (e.g., 1280 → 2560 → 4) - Default
- **`drop`**: Standard dropout layers
- **`nodrop`**: No dropout (uses sigmoid activation)

### Fully Connected Layers
- **`1fc`**: Single linear layer - Default
- **`2fc`**: Two linear layers with ReLU activation
- **`3fc`**: Three linear layers with ReLU activation

### Weight Freezing
- **`nofreeze`**: All parameters trainable - Default
- **`freeze`**: Base model parameters frozen, only train classification heads

## Data Requirements

### Initial Setup (after running `python_scripts/creation/create_database.py`)
```
data/
├── DATA2_DATA3_20241110/
│   ├── metadata_exc_nnunet.csv     # Base metadata file
│   ├── train_img/                  # Raw training images
│   ├── train_img_nnseg/            # nnU-Net segmented training images
│   ├── test_img/                   # Raw test images
│   └── test_img_nnseg/             # nnU-Net segmented test images
```

### Generated Structure (after running `create_metadata_splits.py`)
```
data/
├── DATA2_DATA3_20241110/
│   ├── metadata_exc_nnunet.csv
│   ├── train_img/
│   ├── train_img_nnseg/
│   ├── test_img/
│   ├── test_img_nnseg/
│   └── metadata_folds/             # Generated by create_metadata_splits.py
│       ├── metadata_train_fold1.csv
│       ├── metadata_val_fold1.csv
│       ├── metadata_train_fold2.csv
│       ├── metadata_val_fold2.csv
│       ├── ...
│       ├── metadata_train_fold5.csv
│       ├── metadata_val_fold5.csv
│       ├── metadata_test.csv
│       └── metadata_calibrate.csv
├── DATA2_DATA3_20241110_sample/        # Optional sample dataset
│   ├── metadata_exc_nnunet.csv     # Smaller sample metadata
│   └── metadata_folds/             # Sample fold splits
│       └── ...
```

## Features

### Metadata Preparation
- **Cross-validation setup**: Creates k-fold cross-validation splits using GroupKFold to ensure reference numbers (patients) stay together
- **Test/calibration split**: Automatically splits test data into final test set and calibration set (default 75:25 ratio)
- **Sample dataset creation**: Optional creation of smaller sample datasets for testing and development
- **Reproducible splits**: Uses fixed random seeds to ensure reproducible data splits
- **Group-based splitting**: Ensures no data leakage by keeping all images from the same patient in the same split

### Training Process
- Uses pre-split CSV files for reproducible results
- k-fold cross-validation: Each fold trains on (k-1) folds, validates on 1 fold
- Early stopping based on validation loss (patience=20)
- Best model checkpointing
- Comprehensive timing tracking: Records overall training time, per-model training time, and average epoch time

### Evaluation Process
- Loads saved model checkpoints from disk
- Reconstructs ensemble from individual fold models
- Performs temperature scaling calibration: Optimises temperature parameters per sign using LBFGS
- Averages predictions from all 5 models and generates comprehensive evaluation metrics including EASI score calculation
- Saves prediction and metrics CSVs
- Evaluation timing tracking: Records total evaluation time and adds to metrics
- EASI scatter plot generation: Creates comprehensive EASI scatter plot with tolerance bands and accuracy statistics

## Outputs

### Directory Structure
```
results/{experiment_name}/{dataset}/
├── plots/
│   ├── {experiment_name}_{dataset}_training_curves.png
│   ├── {experiment_name}_{dataset}_entropy_all_signs.png
│   ├── {experiment_name}_{dataset}_reliability_diagram_all_signs.png
│   ├── {experiment_name}_{dataset}_easi_scatter.png
│   ├── {experiment_name}_{dataset}_acc_per_severity_all_signs.png
│   ├── {experiment_name}_{dataset}_js_divergence_all_signs.png
│   ├── {experiment_name}_{dataset}_most_disagreed_imgs_all_signs.png
│   └── {experiment_name}_{dataset}_uncertainty_stats_all_signs.png
├── models/
│   ├── {experiment_name}_{dataset}_fold1.pt
│   ├── {experiment_name}_{dataset}_fold2.pt
│   ├── {experiment_name}_{dataset}_fold3.pt
│   ├── {experiment_name}_{dataset}_fold4.pt
│   └── {experiment_name}_{dataset}_fold5.pt
├── {experiment_name}_{dataset}_training_history.csv
├── {experiment_name}_{dataset}_train_time_metrics.csv
├── {experiment_name}_{dataset}_cv_results.csv
├── {experiment_name}_{dataset}_ensemble_predictions.csv
└── {experiment_name}_{dataset}_ensemble_metrics.csv
```

### Training and Evaluation Outputs

#### 1. `{experiment_name}_{dataset}_training_history.csv`
Training progression for all folds:
```csv
fold,epoch,train_loss,val_loss
1,1,2.456,2.123
1,2,2.234,2.045
...
```

#### 2. `{experiment_name}_{dataset}_train_time_metrics.csv`
Training timing analysis with comprehensive performance metrics:
```csv
fold,model_training_time_seconds,avg_epoch_time_seconds,fold_total_time_seconds,epochs_completed
1,245.67,12.34,267.89,20
2,198.45,11.87,221.33,17
3,223.12,13.45,245.78,18
4,189.34,10.98,212.56,18
5,234.56,12.89,258.44,19
overall,1091.14,12.31,1205.00,92
```

#### 3. `{experiment_name}_{dataset}_cv_results.csv`
Cross-validation summary:
```csv
metric,value
mean_cv_loss,1.234
ensemble_accuracy,78.56
```

#### 4. `{experiment_name}_{dataset}_ensemble_predictions.csv`
Comprehensive prediction data (ready for further analysis):
```csv
filename,lic_target,lic_pred,lic_probs,dry_target,dry_pred,...
image1.jpg,2,2.15,"[0.1,0.2,0.5,0.2]",1,1.23,...
image2.jpg,1,0.98,"[0.3,0.4,0.2,0.1]",3,2.87,...
```

#### 5. `{experiment_name}_{dataset}_ensemble_metrics.csv`
Detailed calibration, performance, and timing metrics:
```csv
metric_type,metric_name,value
calibration,Lichenification_optimal_temperature,1.234
calibration,Lichenification_before_temp_nll,0.567
calibration,Lichenification_before_temp_ece,0.123
easi,model_1_easi_rmse,2.345
easi,ensemble_easi_rmse,2.123
timing,evaluation_time_seconds,45.67
```

#### 6. `{experiment_name}_training_curves.png`
Visualisation showing training/validation loss curves for all 5 folds with best epoch markers.

#### 7. `{experiment_name}_{dataset}_easi_scatter.png`
EASI score scatter plot comparing predicted vs actual values with train/test distribution histograms, tolerance bands (±1.324, ±2.0), and detailed accuracy statistics showing percentage of predictions within tolerance for each EASI score.

### Additional Visualisations

`compute_metrics.ipynb` generates comprehensive visualisations for model analysis (see notebook for visual examples):

#### 1. `{experiment_name}_{dataset}_entropy_all_signs.png`
Entropy distribution analysis showing prediction uncertainty for correct vs incorrect predictions across all signs.

#### 2. `{experiment_name}_{dataset}_reliability_diagram_all_signs.png`
Reliability diagrams with calibration metrics (ECE, MCE, ACE) showing how well predicted confidences match actual accuracies.

#### 3. `{experiment_name}_{dataset}_acc_per_severity_all_signs.png`
Accuracy analysis broken down by severity level (0-3) for each sign, showing prediction performance across different severity grades.

#### 4. `{experiment_name}_{dataset}_js_divergence_all_signs.png`
Jensen-Shannon divergence analysis showing model disagreement distributions, helping identify cases where ensemble models disagree most.

#### 5. `{experiment_name}_{dataset}_most_disagreed_imgs_all_signs.png`
Visualisation of images with highest ensemble disagreement, showing individual model predictions and confidence scores.

#### 6. `{experiment_name}_{dataset}_uncertainty_stats_all_signs.png`
Uncertainty quantification plot showing mean predictions with epistemic uncertainty error bars compared to true values for all signs.
## Calibrated manuscript figures

Current figure commands and the figure-to-result directory map are in
`ensembles/plotting/FIGURE_REPRODUCTION.md`. Plotting code is in `ensembles/plotting/`;
calibration results are in `res/train/pred/calibration/`. The reconstructed
calibrated ten-CNN predictions and per-seed metrics are in
`res/train/pred/ten_cnn_comparison/`; Figure 5 comparison tables are in
`res/analysis/fig_5/`. Other derived figure tables are in `res/analysis/`.
Final PNG/SVG/PDF files are in `ensembles/Figures/`.
Figure S6 retains its original `res/ablation_2x2/full_873/final/` input.
