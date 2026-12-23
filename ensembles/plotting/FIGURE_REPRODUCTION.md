# ENET figure reproduction

Run the commands below from the repository root in the project's existing
Apptainer environment. They read saved predictions and fitted temperatures;
they do not train or calibrate models. Figure images go to `ensembles/Figures/`.
Derived CSV/JSON output goes to `res/`.

## Figure 1: skin-tone distribution

```bash
python ensembles/plotting/plot_skin_tone_distribution.py \
  --out_dir Figures/Fig-1/ \
  --results_dir res/analysis/fig_1
```

## Figure 4: five-CNN seed sweep

```bash
python ensembles/plotting/plot_5cnn_seed_sweep.py \
  --plot_dir Figures/Fig-4/ \
  --results_dir res/analysis/fig_4
```

The script ranks complete calibrated m42–m46 configurations by m42 RMSE and plots the five-seed results.

## Figure 5: calibrated ten-CNN comparison

Read-only validation:

```bash
python ensembles/plotting/plot_10cnn_comparison.py --check_only
```

Render:

```bash
python ensembles/plotting/plot_10cnn_comparison.py \
  --output_dir Figures/Fig-5 \
  --results_dir res/train/pred/ten_cnn_comparison \
  --analysis_dir res/analysis/fig_5
```

This is the fitted ten-CNN Raw+Raw, Seg+Seg and ENET3 comparison. The
three aggregate tables and the 15-run parity audit are in `res/analysis/fig_5/`.
Per-image predictions remain in `res/train/pred/ten_cnn_comparison/`. The
calibrated ENET3 aggregate used by Figure S8 is at
`res/analysis/fig_5/ENET3/aggregated_true_logit_metrics_5seeds.csv`.

## Figure 6: calibrated CSS scatter

Make sure you ran the derived score before plotting to get the input:

```bash
python ensembles/analysis/prepare_ENET3_calibrated_mean5_scatter.py
```

The existing prepared input is therefore saved here:
`res/train/pred/derived/ENET3_mean5/ENET3_calibrated_mean5seeds_predictions.csv`.
The preparation script checks all five saved ten-CNN calibration summaries.

```bash
python ensembles/plotting/plot_css_scatter.py \
  --predictions_csv res/train/pred/derived/ENET3_mean5/ENET3_calibrated_mean5seeds_predictions.csv \
  --metadata_csv data/DATA1_DATA2_DATA3_20241110/metadata_exc_nnunet.csv \
  --model_name ENET3_Logit10_Calibrated_Mean5Seeds \
  --out_root Figures/Fig-6
```

The image-wise mean of five calibrated predictions has a different RMSE from
the mean of five seed RMSEs. The preparation summary records both.

## Supplementary Figure S1: dataset age, gender and ethnicity

This plot reads the complete 6,113-image metadata, including the nnU-Net
images, and saves figures under `Figures/Fig-S1/` and aggregate tables under
`res/analysis/fig_s1/`:

```bash
python ensembles/plotting/plot_data_distributions.py \
  --metadata_csv data/DATA1_DATA2_DATA3_20241110/metadata_inc_nnunet_with_DoB_gender.csv
```

## Supplementary Figure S2: selected models by skin tone

```bash
python ensembles/plotting/plot_models_backbone.py \
  --out_dir Figures/Fig-S2 \
  --results_dir res/analysis/fig_s2
```

## Supplementary Figure S3: calibrated seven-sign RMSE

```bash
python ensembles/plotting/plot_ENET3_sign_rmse.py --check_only
python ensembles/plotting/plot_ENET3_sign_rmse.py \
  --output_dir Figures/Fig-S3 \
  --results_dir res/analysis/fig_s3
```

The shorter filename still means the saved, temperature-calibrated ENET3
ten-CNN ensemble. The script verifies the saved prediction and RMSE parity.

The shorter filename still means the saved, temperature-calibrated ENET3
ten-CNN ensemble. The script verifies the saved prediction and RMSE parity.

## Supplementary Figure S6: calibrated reliability

```bash
python ensembles/plotting/plot_ENET3_reliability.py --check_only
python ensembles/plotting/plot_ENET3_reliability.py \
  --output_dir Figures/Fig-S6 \
  --results_dir res/analysis/fig_s6
```

## Supplementary Figure S7: ECE before and after calibration

```bash
python ensembles/plotting/plot_ENET3_ece.py --check_only
python ensembles/plotting/plot_ENET3_ece.py \
  --output_dir Figures/Fig-S7\
  --results_dir res/analysis/fig_s7
```

Both scripts apply the previously fitted seven sign-specific temperatures and
check saved uncalibrated and calibrated ten-CNN references. The ECE script
compares before versus after scaling; it does not refit temperatures.

## Supplementary Figure S6: model and training-data ablation

```bash
python ensembles/plotting/plot_model_data_ablation.py \
  --run-dir res/ablation_2x2/full_873/final \
  --bootstrap 10000 \
  --figure-dir ensembles/Figures/Fig-S6/figures/review \
  --results-dir res/analysis/fig_s6/review
```

Figure S6 retains the original `final/` analysis. The separate calibrated C/D
analysis under `res/ablation_2x2/full_873/calibrated_c_and_d/` is not switched
into this figure. Existing Figure S6 result files remain in their original
location.

## Supplementary Figure S7: calibrated m42 ranking

```bash
python ensembles/plotting/plot_5cnn_m42_ranking.py \
  --plot_dir ensembles/Figures/Fig-S7/review \
  --results_dir res/analysis/fig_s7/review
```

This ranks the calibrated m42 five-CNN results. It is a separate analysis from
the complete five-seed sweep in Figure 4.

## Supplementary Figure S8: model and training-data ablation

ENET3 uses five ten-CNN seeds (42–46) for each training dataset. The
DATA1-only models are calibrated on 49 DATA1 images; the expanded-data models
are calibrated on 352 images. Previous ENET retains its original results.
The plot validates the saved predictions and frozen test sets.

```bash
python ensembles/plotting/plot_model_data_ablation.py --bootstrap 10000
```

For single panels only:

```bash
python ensembles/plotting/plot_model_data_ablation.py --single-panels-only
```

## Supplementary Figure S9: calibrated m42 ranking

```bash
python ensembles/plotting/plot_5cnn_topk.py \
  --plot_dir Figures/Fig-S9 \
  --results_dir res/analysis/fig_s9
```

This ranks the calibrated m42 five-CNN results. It is a separate analysis from
the complete five-seed sweep in Figure 4.

## Supplementary Figure S10: calibrated five-CNN versus ten-CNN

```bash
python ensembles/plotting/plot_5cnn_vs_10cnn.py --check_only
python ensembles/plotting/plot_5cnn_vs_10cnn.py \
  --output_dir Figures/Fig-S10 \
  --results_dir res/analysis/fig_s10
```

This verifies the Raw1 and Segmented1 calibration manifests and checks the
ENET3 ten-CNN aggregate against all five saved calibration summaries,
including skin-tone subgroup RMSEs.
