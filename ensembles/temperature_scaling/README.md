# Historical temperature scaling

Run commands from the repository root. Importing this package does not load models or fit temperatures.

```bash
python -m ensembles.temperature_scaling status
python -m ensembles.temperature_scaling run --targets five_cnn ENET3 raw_raw seg_seg --seeds 42 43 44 45 46 --check-only
python -m ensembles.temperature_scaling run --targets ENET3 --seeds 42 43 44 45 46
python -m ensembles.temperature_scaling run --targets five_cnn --five-config 'Raw 1' --seeds 42
```

`status` and `--check-only` read saved results and recompute their RMSE; they do not run inference or write files. Explicit `run` validates all requested existing results before generating missing ones. A malformed or incomplete result stops the command. Existing folders are never overwritten. Run the inference command in the project's scientific container with a suitable device; `--device cpu` is available for small checks.

The result location is `res/train/pred/calibration/`: `five_cnn/<label>_m<seed>`, `ENET3_10cnn/m<seed>`, and `single_input_10cnn/{raw_raw,seg_seg}/m<seed>`. The runner also recognizes historical calibration folders if they are still present. Plotting reads these results without changing them. Rebuilt ten-CNN per-image predictions and per-seed metrics are in `res/train/pred/ten_cnn_comparison/`; Figure 5 aggregate comparison tables are in `res/analysis/fig_5/`; final images are in `ensembles/Figures/`. No migration command is offered. Canonical `res/train/pred/` predictions and manuscript figures are separate from these original calibration outputs.

`historical_inference.py` loads the original uncalibrated `_ensemble_predictions_old.csv` when a migration manifest exists, checks its SHA-256 against the manifest, and refuses to use a calibrated canonical CSV as the baseline. It validates five checkpoints, frozen metadata and filename order. Inference uses PIL RGB, ToTensor, ImageNet normalization, no resizing, and pre-generated `img_nnseg` images. Each checkpoint is loaded with strict state-dict matching; an archived-logit parity check runs before fitting. The seven sign temperatures are fitted on 352 calibration images with the historical float32 LBFGS settings and evaluated on the separate 873-image test set.

The original migration implementation and its m42 batch calibration source are absent from this checkout. Migration is deliberately outside this CLI. Existing original and canonical m42 predictions have small documented differences; neither is rewritten by these commands. Numerical equivalence of a full recalibration has not been established without a checkpoint-level and full-cohort rerun.

The original calibration trees were moved intact from `ensembles/Figures/`:

| Former folder | Current results folder |
| --- | --- |
| `five_cnn_temperature_original873` | `res/train/pred/calibration/five_cnn` |
| `ten_cnn_temperature_original873` | `res/train/pred/calibration/ENET3_10cnn` |
| `ten_cnn_temperature_original873_alternatives` | `res/train/pred/calibration/single_input_10cnn` |

Some older migration manifests retain their original source path strings. Their source-path prefixes should be interpreted using this table; the manifests and result files themselves were left byte-for-byte unchanged. Plotting scripts use the current paths. These three calibration result trees no longer reside under `ensembles/Figures/`. The separate DATA1-only ENET3 calibration helper now lives at `ensembles/temperature_scaling/calibrate_DATA1_only_ec3_and_prepare_2x2.py`; it is not run by a plotting command.
