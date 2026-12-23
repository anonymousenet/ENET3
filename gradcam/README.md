# ENET Grad-CAM Evaluation

This repository contains the standalone pipeline for evaluating the spatial attention and feature localization of the ENET model using Grad-CAM and Fused-CAM.

It systematically processes datasets to generate class-specific heatmaps for four clinical signs contributing to the EASI score (Erythema, Excoriation, Lichenification, Oedema) and evaluates how accurately the model focuses on relevant skin vs. background pathology.

## Features
* **Ensemble Support:** Averages gradients across multiple model checkpoints for robust attention maps.
* **Fused-CAM:** Extracts features across multiple target stages of the EfficientNet base to yield higher-fidelity heatmaps.
* **Global Percentile Normalization (2-Pass):** Ensures heatmap intensities are strictly comparable across the entire dataset by calculating global statistics, rather than normalizing every image independently to its own local maximum.
* **Spatial Evaluation:** Automatically calculates quantitative metrics:
    * **Skin Coverage:** Proportion of the predicted attention falling inside the skin region.
    * **Eczema IoU (Skin-Normalized):** Calculates the overlap between the highest activations and ground-truth eczema lesions (requires ternary masks).
* **NNSeg Support:** Native capacity to accept masked input images (`nnseg`) to analyze how background removal alters model attention.

## Usage

Run the analysis by providing directories for your images, corresponding segmentation masks, and your trained checkpoints.

```bash
python gradcam/gradcam.py \
    --image_dir data/DATA1_2025/test_img \
    --mask_dir data/DATA1_2025/test_img_nnseg_masks \
    --checkpoints logs/ensemble/epoch_1.ckpt logs/ensemble/epoch_2.ckpt \
    --method gradcam \
    --img_type nnseg \
    --use_percentile_norm \
    --clip_percentile 99.0
```

## Arguments
- `--image_dir`: Path to the directory containing resized test images.

- `--mask_dir`: Path to the corresponding ground-truth segmentation masks. Supports binary (skin/background) or ternary (eczema/healthy/background) masks.

- `--checkpoints`: One or more paths to trained ENET `.ckpt` files.

- `--method`: `gradcam` (targets final conv layer) or `fused` (averages features across stages 3, 5, and 6).

- `--img_type`: Select `raw` for standard evaluation, or `nnseg` if the inputs should be multiplied against binary masks prior to forward passes.

- `--use_percentile_norm`: Flag to enable the 2-pass global percentile normalization.

- `--clip_percentile`: The percentile value to use for clipping during normalization (e.g., `99.0`). Only active if `--use_percentile_norm` is provided.

## Output Structure
The script generates outputs in a `gradcam_output/` directory:

```bash
gradcam_output/
├── gradcam_metrics.csv         # Detailed row-by-row quantitative metrics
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