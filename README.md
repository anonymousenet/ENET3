> ⚠️ **Anonymous Peer Review:** Author information is withheld for blind review.
> This repository will be made public upon acceptance.

<div align="center">

# Skin Severity Assessment Framework

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
</div>

<br>

## Project Structure

```
├── ensembles/                    <- Ensemble training, evaluation, calibration, and plotting
│   ├── temperature_scaling/         <- Temperature calibration scripts and CLI runner
│   │   ├── calibrate_5cnn.py
│   │   ├── calibrate_10cnn_alternatives.py
│   │   ├── historical_inference.py
│   │   ├── runner.py
│   │   └── README.md
│   ├── plotting/                    <- Figure reproduction scripts
│   │   ├── FIGURE_REPRODUCTION.md
│   │   └── README.md
│   ├── analysis/                    <- Post-hoc analysis utilities
│   ├── data_prep/                   <- Historical data-split generation
│   ├── create_metadata_splits.py    <- Generate cross-validation fold metadata CSVs
│   ├── train_ensemble.py            <- Main ensemble training script
│   ├── eval_ensemble.py             <- Standalone post-training evaluation
│   ├── ablation_2x2.py              <- 2×2 model/data ablation
│   ├── print_metrics.py
│   ├── legacy_model.py              <- Legacy CNN architecture (historical reference)
│   └── utils.py                     <- Shared model architectures and dataset utilities
│
├── gradcam/                      <- Grad-CAM and Fused-CAM spatial attention evaluation
│   ├── gradcam.py
│   └── README.md
│
├── scripts/                      <- HPC job submission scripts
│   ├── submit_5runs.sh
│   ├── submit_easi4_seeds.sh
│   ├── train_easi4_seed.pbs
│   ├── train_nnUnet_5folds.pbs
│   └── train_pred_ensemble_5x.pbs
│
├── environment.yml               <- Conda environment specification
├── pyproject.toml                <- Package configuration and linting options
└── README.md
```

---

# Setting up the Framework

## Step 1: Installing the Virtual Environment

You can install the environment either on an **HPC cluster** or a **local workstation**.

- **For a local workstation**, ensure you have **Miniconda** installed.
- **For HPC**, consult your institution's HPC documentation for setup instructions.

### Installation Steps

- If you are using an **HPC cluster**, follow all steps from **Step 1**.
- If you are using a **local machine** or **workstation**, start from **Step 3**.

#### Step 1: Enable Conda on HPC
```bash
module load anaconda3   # use the appropriate module name for your HPC system
```

#### Step 2: Install Anaconda (if not already installed)
```bash
anaconda-setup
```

#### Step 3: Create the Conda Environment
```bash
conda env create -f environment.yml
```

#### Step 4: Activate the Conda Environment
For HPC:
```bash
source activate ENV_NAME
```

For a local workstation:
```bash
conda activate ENV_NAME
```

---

## Step 2: WandB (Weights & Biases) Registration

`wandb` is used for logging metrics, model weights, and tracking experiments in **PyTorch Lightning**. To set it up:

1. **Create an account:** Sign up for a free account at [Weights & Biases](https://wandb.ai/site) and log in.
2. **Install WandB in your Conda environment:**
   ```bash
   pip install wandb
   ```
3. **Log in to WandB:**
   ```bash
   wandb login
   ```
4. **Provide your API key when prompted.** You can find it on the [Authorize page](https://wandb.ai/authorize).

> ✅ **Note:** The WandB login step only needs to be performed **once**. After logging in, WandB will work seamlessly whenever you use this Conda environment.

---

## Step 3: Getting the Data

To begin, follow these steps to copy the data to your data folder:
```bash
python python_scripts/creation/create_database.py
```
This script will prompt you to select a dataset and ensure all data is correctly copied to your designated data folder.

If you want to train the segmentation network, you can also obtain the segmentation data here.

Once these 3 steps are complete, you are ready to go!

---

# Project Execution Guide

# 1. Segmentation Network

The dataset should already be available after running `python python_scripts/creation/create_dataset.py`.

### 1. Setting Up nnU-Net Environment Variables

Before training, set the following environment variables:

```bash
export nnUNet_raw="$PWD/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"
export nnUNet_results="$PWD/nnUNet_results"
```

These must be set every time you open a new terminal session.

### Persisting Environment Variables (Optional)

To avoid setting these variables manually each time, add them permanently to your shell configuration file:

```bash
echo 'export nnUNet_raw="$PWD/nnUNet_raw"' >> ~/.bashrc
echo 'export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"' >> ~/.bashrc
echo 'export nnUNet_results="$PWD/nnUNet_results"' >> ~/.bashrc
source ~/.bashrc
```

### 2. Preprocessing the Dataset

Before training, `nnU-Net` must preprocess the dataset. Replace `xxx` with the index of your dataset:
```bash
nnUNetv2_plan_and_preprocess -d xxx --verify_dataset_integrity
```

This step:
- Checks if the dataset structure is correct
- Generates dataset fingerprints
- Rescales and normalises images

Ensure no errors appear during this process.

### 3. Training the Model

Once preprocessing is complete, start training:

```bash
nnUNetv2_train xxx 2d 0 --npz
```

This command trains **Fold 0** for the **2D nnU-Net** model. To train all 5 folds sequentially:

```bash
for FOLD in {0..4}; do
    nnUNetv2_train xxx 2d $FOLD --npz
done
```

#### Running on HPC with a PBS Script

To train on an HPC cluster using PBS, use the provided script `train_nnUnet.pbs`. Submit the job with:

```bash
qsub train_nnUnet_1fold.pbs   # For 1 fold only
qsub train_nnUnet_5folds.pbs  # For all 5 folds
```

### 4. Evaluating the Model

After training, run inference to generate segmentations:
```bash
nnUNetv2_predict -d xxx -i nnUNet_raw/Datasetxxx_SkinSeg/imagesTs -o predictions/Datasetxxx_SkinSeg/ -f all -c 2d
```

Parameters:
- `-d xxx` — dataset ID
- `-i` — folder containing test images
- `-o` — output folder for segmentations
- `-f all` — averages all folds for prediction (a specific fold can also be chosen)
- `-c 2d` — uses the 2D model

To evaluate segmentation predictions:

```bash
python src/eval_seg.py --dataset Datasetxxx_SkinSeg --fold x --predictions_dir predictions/
```

Parameters:
- `dataset` — name of the dataset folder (e.g., `Datasetxxx_SkinSeg`)
- `fold` — which fold to evaluate (`all` evaluates all folds)
- `predictions_dir` — path to the folder containing predicted segmentation masks

The script generates two CSV files stored in `nnUNet_results/Datasetxxx_SkinSeg/nnUNetTrainer__nnUNetPlans__2d/fold_x`:
- `summary_metrics.csv` — average evaluation metrics
- `detailed_metrics.csv` — per-image evaluation metrics

To aggregate results across all folds:
```bash
python src/evaluate_predictions.py --dataset Dataset001_SkinSeg --aggregate_folds on
```
Results are saved to `nnUNet_results/{dataset}/summary.csv`.

---

# 2. Prediction Network

### 1. Train / Evaluate

1. Write or modify the Lightning module/model
2. Write or modify the Lightning datamodule
3. Write or modify an experiment config `.yaml` in [configs/experiment](configs/experiment)
4. Write or modify a `.pbs` script in [scripts](scripts) with the chosen experiment config:

   Example PBS script for training:
   ```bash
   #PBS -N train_pred
   #PBS -l walltime=72:00:00
   #PBS -l select=1:ncpus=<N>:mem=<M>gb:ngpus=1:gpu_type=<GPU_TYPE>

   nvidia-smi
   module load anaconda3   # use the appropriate module name for your HPC system
   source activate ENV_NAME
   cd $PBS_O_WORKDIR

   python src/train_pred.py experiment=train/pred/{type_of_img}/{dataset}/{model}/{experiment_name}.yaml
   ```

5. Submit or run the script:

   On HPC:
   ```bash
   qsub scripts/train_pred.pbs
   # or
   qsub scripts/eval_pred.pbs
   ```

   On a local workstation:
   ```bash
   python src/train_pred.py experiment=train/pred/{type_of_img}/{dataset}/{model}/{experiment_name}.yaml
   ```

### 2. Get Performance

Once your prediction network has been trained, compute and visualise performance metrics:

```bash
python src/compute_metrics.py <dataset> [--subdataset <subdataset>]
```

- `dataset` — name of the dataset (e.g. `<dataset_name>`)
- `subdataset` — *(optional)* name of a subfolder under the dataset

Example:
```bash
python src/compute_metrics.py <dataset_name>
```

Saves a CSV summary to:
```
res/pred/{dataset}/stats.csv
```

Generates a figure with EASI RMSE ± standard error bars at:
```
res/pred/{dataset}/figures/easi_rmse_errorbar.png
```

---

# 3. Ensemble Pipeline

The `ensembles/` directory provides a complete pipeline for training, evaluating, and calibrating CNN ensembles with cross-validation and comprehensive metric tracking.

### 3.1 Metadata Preparation

Generate cross-validation fold CSVs before training:

```bash
# Create cross-validation folds for a dataset
python ensembles/create_metadata_splits.py --dataset <dataset_name>

# Create a small sample dataset for testing
python ensembles/create_metadata_splits.py --dataset <dataset_name> --create_sample

# Custom configuration
python ensembles/create_metadata_splits.py \
    --dataset <dataset_name> \
    --create_sample \
    --train_refnos 10 \
    --test_refnos 5 \
    --n_folds 3
```

### 3.2 Training

```bash
# Basic usage with dynamic split generation
python ensembles/train_ensemble.py

# Using pre-split CSV files
python ensembles/train_ensemble.py --split_mode pre_split

# Custom configuration
python ensembles/train_ensemble.py \
    --img_type nnseg \
    --base_model efficientnetv2s \
    --frozen_base freeze \
    --num_fc 2fc \
    --dropout_type drop \
    --dataset <dataset_name> \
    --split_mode dynamic \
    --n_folds 10 \
    --test_split_ratio 0.2 \
    --random_seed 42
```

**Key training arguments:**

| Argument | Choices | Default | Description |
|---|---|---|---|
| `--img_type` | `raw`, `nnseg` | `raw` | Image type |
| `--base_model` | `ascorad`, `mobilenetv3large`, `efficientnetv2s` | `ascorad` | Backbone architecture |
| `--frozen_base` | `nofreeze`, `freeze` | `nofreeze` | Freeze backbone weights |
| `--num_fc` | `1fc`, `2fc`, `3fc` | `1fc` | Number of FC layers |
| `--dropout_type` | `doubledrop`, `drop`, `nodrop` | `doubledrop` | Dropout configuration |
| `--split_mode` | `dynamic`, `pre_split` | `dynamic` | Data splitting method |
| `--n_folds` | | `5` | Number of CV folds |
| `--random_seed` | | `42` | Random seed |

### 3.3 Evaluation

```bash
python ensembles/eval_ensemble.py \
    --experiment_name "<img_type>_<base_model>_<frozen_base>_<num_fc>_<dropout_type>_ensemble" \
    --dataset "<dataset_name>"
```

### 3.4 Outputs

```
results/{experiment_name}/{dataset}/
├── plots/
│   ├── training_curves.png
│   ├── easi_scatter.png
│   ├── reliability_diagram_all_signs.png
│   └── uncertainty_stats_all_signs.png
├── models/
│   ├── fold1.pt … fold5.pt
├── training_history.csv
├── cv_results.csv
├── ensemble_predictions.csv
└── ensemble_metrics.csv
```

---

# 4. Temperature Calibration

The `ensembles/temperature_scaling/` package provides a CLI for fitting and validating temperature scaling on saved ensemble predictions. It does **not** retrain models.

```bash
# Check status of saved calibration results
python -m ensembles.temperature_scaling status

# Validate existing calibration results (read-only)
python -m ensembles.temperature_scaling run \
    --targets five_cnn ten_cnn --seeds 42 43 44 45 46 --check-only

# Fit temperatures for a target
python -m ensembles.temperature_scaling run \
    --targets ten_cnn --seeds 42 43 44 45 46
```

Calibration results are written to `res/train/pred/calibration/`. Plotting scripts read these results without modifying them.

---

# 5. Figure Reproduction

All manuscript figures can be reproduced from saved predictions and fitted temperatures — no retraining or recalibration is required. Run commands from the repository root.

Final images are written to `ensembles/Figures/`; derived CSV/JSON outputs go to `res/analysis/` or `res/train/pred/`. See `ensembles/plotting/FIGURE_REPRODUCTION.md` for the full command list and output paths.
| Figure | Description | Plot script | Derived results |
| --- | --- | --- | --- |
| Fig-1 | Skin-tone distribution | `plot_skin_tone_distribution.py` | `res/analysis/fig_1/` |
| Fig-4 | Calibrated five-CNN seed sweep (m42–m46) | `plot_5cnn_seed_sweep.py` | `res/analysis/fig_4/` |
| Fig-5 | Calibrated ten-CNN ensemble comparison | `plot_10cnn_comparison.py` | `res/analysis/fig_5/` (comparison); `res/train/pred/ten_cnn_comparison/` (predictions) |
| Fig-6 | Calibrated CSS scatter (mean of five ten-CNN seeds) | `plot_css_scatter.py` | `res/train/pred/derived/ENET3_mean5/` (prepared predictions) |
| Fig-S1 | Dataset age, gender and ethnicity distributions | `plot_data_distributions.py` | `res/analysis/fig_s1/` |
| Fig-S2 | Selected model backbones by skin tone | `plot_models_backbone.py` | `res/analysis/fig_s2/` |
| Fig-S3 | Calibrated seven-sign RMSE | `plot_ENET3_sign_rmse.py` | `res/analysis/fig_s3/` |
| Fig-S6 | Calibrated reliability | `plot_ENET3_reliability.py` | `res/analysis/fig_s6/` |
| Fig-S7 | ECE before and after temperature scaling | `plot_ENET3_ece.py` | `res/analysis/fig_s7/` |
| Fig-S8 | Model and training-data ablation | `plot_model_data_ablation.py` | `res/analysis/fig_s8/` |
| Fig-S9 | Calibrated five-CNN m42 ranking | `plot_5cnn_topk.py` | `res/analysis/fig_s9/` |
| Fig-S10 | Calibrated five-CNN versus ten-CNN comparison | `plot_5cnn_vs_10cnn.py` | `res/analysis/fig_s10/` |

Each script supports a `--check_only` flag to validate saved inputs before rendering.

---

# 6. Grad-CAM Evaluation

`gradcam/gradcam.py` evaluates spatial attention and feature localisation using Grad-CAM and Fused-CAM across an ensemble of model checkpoints.

```bash
python gradcam/gradcam.py \
    --image_dir data/<dataset>/test_img \
    --mask_dir data/<dataset>/test_img_nnseg_masks \
    --checkpoints logs/ensemble/epoch_1.ckpt logs/ensemble/epoch_2.ckpt \
    --method gradcam \
    --img_type nnseg \
    --use_percentile_norm \
    --clip_percentile 99.0
```

**Key arguments:**

| Argument | Description |
|---|---|
| `--image_dir` | Directory of resized test images |
| `--mask_dir` | Ground-truth segmentation masks (binary or ternary) |
| `--checkpoints` | One or more trained model `.ckpt` files |
| `--method` | `gradcam` (final conv layer) or `fused` (multi-stage average) |
| `--img_type` | `raw` or `nnseg` (mask-multiplied inputs) |
| `--use_percentile_norm` | Enable 2-pass global percentile normalisation |
| `--clip_percentile` | Clipping percentile for normalisation (e.g. `99.0`) |

**Outputs** are written to `gradcam_output/`:

```
gradcam_output/
├── gradcam_metrics.csv         <- Row-by-row quantitative metrics
└── plots/
    ├── image_001/
    │   ├── erythema_overlay.png
    │   ├── excoriation_overlay.png
    │   ├── lichenification_overlay.png
    │   ├── oedema_overlay.png
    │   └── easi_composite_overlay.png
    └── image_002/
        └── ...
```