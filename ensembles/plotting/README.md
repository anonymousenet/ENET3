# Plotting scripts

Run all commands from the repository root in the project's configured Python
environment (Conda or Apptainer). The figure reproduction commands write
images to `Figures/Fig-*/` relative to the repository root. Derived CSV/JSON
outputs are stored under `res/analysis/` or `res/train/pred/`.

Plotting reads existing predictions, calibration temperatures and metadata;
it does not train models or refit temperatures. The original calibration
sources under `res/train/pred/calibration/` are read-only inputs. See
[FIGURE_REPRODUCTION.md](FIGURE_REPRODUCTION.md) for the reproduction commands
and detailed input and output paths. The table below uses the current figure
numbering.

## Figure map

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

## Read-only validation

Run the five calibrated figure validators with `--check_only` before rendering:

```bash
python ensembles/plotting/plot_10cnn_comparison.py --check_only
python ensembles/plotting/plot_ENET3_sign_rmse.py --check_only
python ensembles/plotting/plot_ENET3_reliability.py --check_only
python ensembles/plotting/plot_ENET3_ece.py --check_only
python ensembles/plotting/plot_5cnn_vs_10cnn.py --check_only
```

The reliability and ECE scripts use previously fitted sign-specific
temperatures and verify the saved calibrated and uncalibrated ten-CNN
references. Keep the ECE script next to the reliability script because it
imports that module.

## Prepared inputs and ablation panels

Figure 6 requires the prepared image-wise mean of the five calibrated ten-CNN
seed predictions:

```bash
python ensembles/analysis/prepare_ENET3_calibrated_mean5_scatter.py
```

The prepared CSV is located at
`res/train/pred/derived/ENET3_mean5/ENET3_calibrated_mean5seeds_predictions.csv`.
Its RMSE is distinct from the mean of the five individual seed RMSEs.

Figure S8 uses the frozen 873-image test set, with the 152-image DATA1 subset
shown separately. ENET3 uses five ten-CNN seed ensembles for each training
dataset; temperatures are fitted separately on 49 DATA1 or 352 expanded-data
calibration images. Previous ENET results remain uncalibrated. The
historical full-test analysis and the calibrated seed-sweep inputs are read
without modification. Paired patient-cluster bootstrap confidence intervals
are included in the summary CSV.

```bash
# Combined panels A and B, with summary CSV and manifest
python ensembles/plotting/plot_model_data_ablation.py --bootstrap 10000

# Separate panels A and B, without panel letters or bootstrap
python ensembles/plotting/plot_model_data_ablation.py --single-panels-only
```

Figure S9 ranks calibrated configurations using m42 only; it is distinct from
the complete five-seed sweep in Figure 4.

## Supporting analyses

The following support jobs are located outside the plotting directory:

- `ensembles/analysis/prepare_ENET3_calibrated_mean5_scatter.py`
- `ensembles/analysis/audit_easi4_vs_all7_raw1_calibrated.py`
- `ensembles/temperature_scaling/calibrate_DATA1_only_ec3_and_prepare_2x2.py`
- `ensembles/data_prep/generate_historical_splits.py`

The historical uncalibrated ten-CNN evaluator is archived at
`ensembles/archive/true_10_model_logit_ensemble_uncalibrated.py`.
Plotting scripts validate their required inputs and saved calibration
provenance rather than automatically fitting new temperatures.
