"""
Grad-CAM Analysis Script for ENET
Generates class-specific heatmaps for clinical signs and computes spatial evaluation metrics.
"""

import os
import sys
import argparse
import glob
import warnings
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from scipy.stats import pearsonr
import scipy.stats as stats
from tqdm import tqdm
import cv2

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.components.ensemble_models import DoubleDropoutModel

warnings.filterwarnings('ignore')

# ============================================================================
# Configuration and Constants
# ============================================================================

CLINICAL_SIGNS = ['erythema', 'excoriation', 'lichenification', 'oedema']
CLINICAL_SIGN_BRANCH_INDICES = {'erythema': 2, 'excoriation': 3, 'lichenification': 5, 'oedema': 6}
NUM_CLASSES_PER_SIGN = 4

TARGET_LAYERS = {
    'single': 'model.base_model.features.6',
    'fused': [
        'model.base_model.features.3',
        'model.base_model.features.5',
        'model.base_model.features.6'
    ]
}

# ============================================================================
# Dataset & Loading
# ============================================================================

class ImageMaskDataset(Dataset):
    def __init__(self, image_dir: str, mask_dir: str, transform=None, img_type: str = 'raw'):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.img_type = img_type
        self.target_size = 512
        
        image_exts = ["*.jpg", "*.jpeg", "*.png"]
        self.image_paths = sorted([f for ext in image_exts for f in glob.glob(os.path.join(image_dir, ext), recursive=True)])
        self.mask_map = self._create_mask_mapping()
        self.valid_indices = [i for i, path in enumerate(self.image_paths) if self.mask_map.get(path) is not None]
        
        print(f"Found {len(self.valid_indices)} images with valid masks.")

    def _create_mask_mapping(self) -> Dict[str, str]:
        mask_exts = ["*.jpg", "*.jpeg", "*.png"]
        mask_paths = [f for ext in mask_exts for f in glob.glob(os.path.join(self.mask_dir, ext), recursive=True)]
        
        mask_lookup_exact = {}
        mask_lookup_suffix = {}
        for path in mask_paths:
            name_no_ext = os.path.splitext(os.path.basename(path))[0].lower()
            if name_no_ext.endswith('_mask'):
                mask_lookup_suffix[name_no_ext[:-5]] = path
            else:
                mask_lookup_exact[name_no_ext] = path

        mask_map = {}
        for img_path in self.image_paths:
            img_name_no_ext = os.path.splitext(os.path.basename(img_path))[0].lower()
            if img_name_no_ext in mask_lookup_exact:
                mask_map[img_path] = mask_lookup_exact[img_name_no_ext]
            elif img_name_no_ext in mask_lookup_suffix:
                mask_map[img_path] = mask_lookup_suffix[img_name_no_ext]
        return mask_map

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        img_path = self.image_paths[self.valid_indices[idx]]
        mask_path = self.mask_map[img_path]
        
        image = Image.open(img_path).convert('RGB')
        original_image = image.copy()
        
        mask = Image.open(mask_path).convert('RGB')
        mask_resized = mask.resize((self.target_size, self.target_size), Image.BILINEAR)
        
        if self.transform:
            image_tensor = self.transform(image)
            
        if self.img_type == 'nnseg':
            mask_gray = mask.convert('L').resize((self.target_size, self.target_size), Image.BILINEAR)
            mask_np = (np.array(mask_gray) > 127).astype(np.float32)
            mask_torch = torch.from_numpy(mask_np).unsqueeze(0).expand(3, -1, -1)
            image_tensor = image_tensor * mask_torch

        return {
            'image': image_tensor,
            'mask': mask_resized,
            'image_path': img_path,
            'original_image': original_image
        }

class FlattenedOutputModel(torch.nn.Module):
    def __init__(self, model: DoubleDropoutModel):
        super().__init__()
        self.model = model
    def forward(self, x):
        output = self.model(x)
        return output.view(output.shape[0], -1)

def load_ensemble_models(checkpoint_paths: List[str], device: torch.device) -> List[DoubleDropoutModel]:
    models = []
    for path in checkpoint_paths:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = DoubleDropoutModel(base_model='efficientnetv2s', num_fc='3fc', dropout_rate=0.5, weights='DEFAULT')
        
        state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items()}
        model.load_state_dict(state_dict)
        model = model.to(device)
        
        for param in model.base_model.parameters():
            param.requires_grad = True
            
        model.eval()
        models.append(model)
    return models

# ============================================================================
# Grad-CAM Core & Statistics Collector
# ============================================================================

class CAMStatisticsCollector:
    """Collects raw CAM statistics before normalization for global percentile analysis"""
    def __init__(self):
        self.raw_cams = {sign: [] for sign in CLINICAL_SIGNS}
        self.raw_cams['easi_composite'] = []
    
    def add_cam(self, sign_name: str, cam: np.ndarray):
        if sign_name in self.raw_cams:
            self.raw_cams[sign_name].append(cam.flatten())
            
    def compute_percentiles(self, p: float) -> Dict[str, float]:
        results = {}
        for sign_name, cam_list in self.raw_cams.items():
            if cam_list:
                all_values = np.concatenate(cam_list)
                results[sign_name] = np.percentile(all_values, p)
        return results

def normalize_cam(cam: np.ndarray, cam_max: Optional[float] = None) -> np.ndarray:
    cam_min = 0.0  # ReLU guarantees minimum is 0
    c_max = cam_max if cam_max is not None else cam.max()
    if c_max - cam_min < 1e-8:
        return np.zeros_like(cam)
    cam_clipped = np.clip(cam, cam_min, c_max)
    return (cam_clipped - cam_min) / (c_max - cam_min)

def _resolve_module(module: torch.nn.Module, path: str) -> torch.nn.Module:
    current = module
    for part in path.split('.'):
        current = current[int(part)] if part.isdigit() else getattr(current, part)
    return current

def _manual_gradcam_single_layer(image_tensor: torch.Tensor, wrapped_model: torch.nn.Module, class_idx: int, target_layer: str) -> np.ndarray:
    activations, gradients = {}, {}
    module = _resolve_module(wrapped_model, target_layer)

    def fwd_hook(_, __, output): activations['value'] = output.detach()
    def bwd_hook(_, __, grad_output): gradients['value'] = grad_output[0].detach()

    f_handle = module.register_forward_hook(fwd_hook)
    b_handle = module.register_full_backward_hook(bwd_hook)

    try:
        wrapped_model.zero_grad(set_to_none=True)
        output = wrapped_model(image_tensor)
        score = output[:, class_idx].sum()
        score.backward()

        weights = gradients['value'].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations['value']).sum(dim=1)).squeeze(0).cpu().numpy()
    finally:
        f_handle.remove()
        b_handle.remove()

    return cam

def generate_fused_gradcam(image_tensor: torch.Tensor, model: DoubleDropoutModel, class_idx: int, method: str) -> np.ndarray:
    """Returns RAW unnormalized CAM"""
    wrapped = FlattenedOutputModel(model).to(image_tensor.device).eval()
    layers = TARGET_LAYERS['fused'] if method == 'fused' else [TARGET_LAYERS['single']]
    
    cams = [_manual_gradcam_single_layer(image_tensor, wrapped, class_idx, layer) for layer in layers]
    return np.mean(cams, axis=0)

def get_ensemble_cam(image_tensor: torch.Tensor, models: List[DoubleDropoutModel], sign_name: str, method: str) -> np.ndarray:
    """Returns RAW unnormalized ensemble CAM"""
    branch_idx = CLINICAL_SIGN_BRANCH_INDICES[sign_name]
    cams = []
    
    for model in models:
        with torch.no_grad():
            output = model(image_tensor)
            pred_class = output[0, branch_idx, :].argmax().item()
            
        class_idx = branch_idx * NUM_CLASSES_PER_SIGN + pred_class
        with torch.enable_grad():
            img_clone = image_tensor.clone().detach().requires_grad_(True)
            cam = generate_fused_gradcam(img_clone, model, class_idx, method)
        cams.append(cam)
        
    return np.mean(cams, axis=0)

# ============================================================================
# Metrics & Visualization
# ============================================================================

def classify_mask_pixels(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask_gray = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY) if len(mask.shape) == 3 else mask
    bg_mask = (mask_gray < 50).astype(np.uint8)
    eczema_mask = (mask_gray > 190).astype(np.uint8)
    healthy_mask = ((mask_gray >= 50) & (mask_gray <= 190)).astype(np.uint8)
    return bg_mask, healthy_mask, eczema_mask

def compute_metrics(cam: np.ndarray, mask: np.ndarray) -> Dict:
    """Assumes `cam` is already normalized to [0, 1]"""
    cam_resized = cv2.resize(cam, (mask.shape[1], mask.shape[0]))
    cam_binary = (cam_resized > 0.5 * cam_resized.max()).astype(np.uint8)
    
    bg_mask, healthy_mask, eczema_mask = classify_mask_pixels(mask)
    skin_mask = healthy_mask | eczema_mask
    mask_type = 'ternary' if np.any(healthy_mask) else 'binary'
    
    total_cam = np.sum(cam_binary)
    total_skin = np.sum(skin_mask)
    
    metrics = {
        'skin_coverage': np.sum(cam_binary & skin_mask) / total_skin if total_skin > 0 else 0,
        'cam_on_bg_pct': (np.sum(cam_binary & bg_mask) / total_cam * 100) if total_cam > 0 else 0,
        'cam_on_skin_pct': (np.sum(cam_binary & skin_mask) / total_cam * 100) if total_cam > 0 else 0,
    }
    
    if mask_type == 'ternary':
        metrics['cam_on_eczema_pct'] = (np.sum(cam_binary & eczema_mask) / total_cam * 100) if total_cam > 0 else 0
        cam_on_skin = cam_binary & skin_mask
        eczema_on_skin = eczema_mask & skin_mask
        union = np.sum(cam_on_skin | eczema_on_skin)
        metrics['eczema_iou_skin_norm'] = np.sum(cam_on_skin & eczema_on_skin) / union if union > 0 else 0
        
    return metrics

def create_overlay(cam: np.ndarray, original: Image.Image) -> Image.Image:
    """Assumes `cam` is already normalized to [0, 1]"""
    cam_resized = cv2.resize(cam, (original.width, original.height))
    cam_colored = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cam_colored = cv2.cvtColor(cam_colored, cv2.COLOR_BGR2RGB)
    
    alpha_channel = np.where(cam_resized < 0.3, 0, (cam_resized - 0.3) / 0.7 * 0.6 * 255).astype(np.uint8)
    cam_rgba = Image.fromarray(np.dstack([cam_colored, alpha_channel]), 'RGBA')
    
    return Image.alpha_composite(original.convert('RGBA'), cam_rgba).convert('RGB')

# ============================================================================
# Main Pipeline
# ============================================================================

def process_dataset(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = load_ensemble_models(args.checkpoints, device)
    
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ImageMaskDataset(args.image_dir, args.mask_dir, transform, args.img_type)
    
    output_dir = Path('gradcam_output')
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    percentile_clip = None
    
    # ---------------------------------------------------------
    # PASS 1: Global Percentile Statistics Collection
    # ---------------------------------------------------------
    if args.use_percentile_norm:
        print(f"\nPASS 1: Collecting raw CAM statistics from {len(dataset)} images...")
        stats_collector = CAMStatisticsCollector()
        
        for i in tqdm(range(len(dataset)), desc="Pass 1: Statistics"):
            img_tensor = dataset[i]['image'].unsqueeze(0).to(device)
            easi_cams = []
            
            for sign in CLINICAL_SIGNS:
                raw_cam = get_ensemble_cam(img_tensor, models, sign, args.method)
                stats_collector.add_cam(sign, raw_cam)
                easi_cams.append(raw_cam)
                
            raw_comp_cam = np.mean(easi_cams, axis=0)
            stats_collector.add_cam('easi_composite', raw_comp_cam)
            
        percentile_clip = stats_collector.compute_percentiles(args.clip_percentile)
        print(f"✓ Using {args.clip_percentile}th percentile for clipping:")
        for sign, clip_val in percentile_clip.items():
            print(f"   {sign}: {clip_val:.6f}")
    else:
        print("\nRunning with individual (per-image) min-max normalization...")

    # ---------------------------------------------------------
    # PASS 2: Generation, Normalization, Metrics & Saving
    # ---------------------------------------------------------
    print(f"\nPASS 2: Processing and saving {len(dataset)} images...")
    all_results = []
    
    for i in tqdm(range(len(dataset)), desc="Pass 2: Processing Images"):
        sample = dataset[i]
        img_tensor = sample['image'].unsqueeze(0).to(device)
        img_name = os.path.splitext(os.path.basename(sample['image_path']))[0]
        
        img_out_dir = plots_dir / img_name
        img_out_dir.mkdir(exist_ok=True)
        
        row = {'image': img_name}
        
        # Calculate composite EASI prediction
        with torch.no_grad():
            mean_logits = torch.mean(torch.stack([m(img_tensor) for m in models]), dim=0)
            probs = F.softmax(mean_logits, dim=2)
            preds = torch.sum(probs * torch.arange(4).to(device), dim=2)
            row['easi_sum'] = sum([preds[0, CLINICAL_SIGN_BRANCH_INDICES[s]].item() for s in CLINICAL_SIGNS])
            
        easi_cams = []
        for sign in CLINICAL_SIGNS:
            raw_cam = get_ensemble_cam(img_tensor, models, sign, args.method)
            easi_cams.append(raw_cam)
            
            # Normalize utilizing global percentile if active
            cam_max = percentile_clip[sign] if percentile_clip else None
            norm_cam = normalize_cam(raw_cam, cam_max=cam_max)
            
            # Sign-specific metrics
            metrics = compute_metrics(norm_cam, np.array(sample['mask']))
            for k, v in metrics.items(): row[f"{sign}_{k}"] = v
                
            # Save overlays
            overlay = create_overlay(norm_cam, sample['original_image'])
            overlay.save(img_out_dir / f"{sign}_overlay.png")
            
        # Composite EASI CAM
        raw_comp_cam = np.mean(easi_cams, axis=0)
        comp_cam_max = percentile_clip['easi_composite'] if percentile_clip else None
        norm_comp_cam = normalize_cam(raw_comp_cam, cam_max=comp_cam_max)
        
        metrics = compute_metrics(norm_comp_cam, np.array(sample['mask']))
        for k, v in metrics.items(): row[f"easi_composite_{k}"] = v
            
        comp_overlay = create_overlay(norm_comp_cam, sample['original_image'])
        comp_overlay.save(img_out_dir / "easi_composite_overlay.png")
        
        all_results.append(row)
        
    pd.DataFrame(all_results).to_csv(output_dir / 'gradcam_metrics.csv', index=False)
    print(f"\nAnalysis complete! Results saved to {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Grad-CAM for ENET')
    parser.add_argument('--image_dir', type=str, required=True, help='Directory of input images')
    parser.add_argument('--mask_dir', type=str, required=True, help='Directory of corresponding masks')
    parser.add_argument('--checkpoints', type=str, nargs='+', required=True, help='Path(s) to model checkpoints')
    parser.add_argument('--method', type=str, choices=['gradcam', 'fused'], default='gradcam', help='CAM method')
    parser.add_argument('--img_type', type=str, choices=['raw', 'nnseg'], default='raw', help='Input type')
    parser.add_argument('--use_percentile_norm', action='store_true', help='Enable 2-pass global percentile normalization')
    parser.add_argument('--clip_percentile', type=float, default=99.0, help='Percentile to use for clipping (e.g., 99.0)')
    
    process_dataset(parser.parse_args())