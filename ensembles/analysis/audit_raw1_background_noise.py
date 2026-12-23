#!/usr/bin/env python3
"""Evaluate Raw1 five-CNN ensembles after background-only Gaussian noise.

The frozen test masks define skin (>0) and background (0). One deterministic
N(0, 25) draw per RGB channel and background pixel is shared across model
seeds; values are clipped to [0, 255]. Saved calibration-only temperatures
are applied to the mean logits of each seed's five CNNs. No fitting occurs.

Run from the repository root:
  CUDA_VISIBLE_DEVICES=0 python -u src/analysis/audit_raw1_background_noise.py --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.temperature_scaling import historical_inference as hist
from src.utils import DoubleDropoutModel

SEEDS = (42, 43, 44, 45, 46)
DEFAULT_OUTPUT = Path('res/analysis/audit_raw1_background_noise')
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def mask_path(image_path: Path) -> Path:
    if image_path.parent.name != 'test_img':
        raise ValueError(f'Expected frozen test_img path: {image_path}')
    return image_path.parent.parent / 'test_labels' / f'{image_path.stem}.png'


def image_noise_seed(noise_seed: int, filename: str) -> int:
    return int.from_bytes(hashlib.sha256(f'{noise_seed}:{filename}'.encode()).digest()[:8], 'big')


def add_background_noise(image: np.ndarray, mask: np.ndarray, sd: float, seed: int) -> np.ndarray:
    """Keep skin pixel values exact; draw independently for all three RGB channels."""
    if image.ndim != 3 or image.shape[2] != 3 or mask.shape != image.shape[:2]:
        raise ValueError('RGB image and mask geometry differ')
    if sd < 0 or not np.isfinite(sd):
        raise ValueError('Noise standard deviation must be finite and nonnegative')
    result = image.astype(np.float32, copy=True)
    if sd:
        background = mask == 0
        noise = np.random.default_rng(seed).normal(0, sd, size=image.shape).astype(np.float32)
        result[background] = np.clip(result[background] + noise[background], 0, 255)
    return result


def scaled_css(mean_logits: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    temperatures = np.asarray(temperatures, dtype=np.float64)
    if temperatures.shape != (7,) or not np.isfinite(temperatures).all() or (temperatures <= 0).any():
        raise ValueError('Expected seven positive finite calibration temperatures')
    return hist.css_from_logits(np.asarray(mean_logits, dtype=np.float64) / temperatures[None, :, None])


class TestImages(Dataset):
    def __init__(self, frame: pd.DataFrame, sd: float, noise_seed: int):
        self.rows = frame[['filename', 'filepath']].to_dict('records')
        self.sd = sd
        self.noise_seed = noise_seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = ROOT / row['filepath']
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
        if self.sd:
            with Image.open(mask_path(path)) as source:
                mask = np.asarray(source.convert('L'))
            rgb = add_background_noise(rgb, mask, self.sd,
                                       image_noise_seed(self.noise_seed, row['filename']))
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)) / 255
        return TF.normalize(tensor, NORMALIZE_MEAN, NORMALIZE_STD)


def infer_seed(frame: pd.DataFrame, checkpoints: tuple[Path, ...], archived: np.ndarray,
               sd: float, noise_seed: int, batch_size: int, device: torch.device,
               workers: int = 0, parity_images: int = 12,
               parity_atol: float = .05) -> tuple[np.ndarray, float]:
    clean = DataLoader(TestImages(frame.iloc[:parity_images], 0, noise_seed), batch_size=batch_size)
    noisy = DataLoader(TestImages(frame, sd, noise_seed), batch_size=batch_size,
                       num_workers=workers, pin_memory=device.type == 'cuda')
    outputs, largest_delta = [], 0.0
    for fold, checkpoint in enumerate(checkpoints):
        model = DoubleDropoutModel(base_model='efficientnetv2s', num_fc='3fc', weights=None)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model.to(device).eval()
        with torch.inference_mode():
            sample = np.concatenate([model(batch.to(device)).cpu().numpy() for batch in clean])
            delta = float(np.max(np.abs(sample - archived[fold, :parity_images])))
            if delta > parity_atol:
                raise ValueError(f'{checkpoint}: clean checkpoint/archive logit parity failed ({delta:.6f})')
            largest_delta = max(largest_delta, delta)
            chunks = [model(batch.to(device)).cpu().numpy() for batch in noisy]
        logits = np.concatenate(chunks)
        if logits.shape != (len(frame), 7, 4) or not np.isfinite(logits).all():
            raise ValueError(f'{checkpoint}: invalid noisy forward pass')
        outputs.append(logits)
        print(f'  fold {fold + 1}/5: {len(frame)} noisy images; clean parity {delta:.6f}', flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return np.stack(outputs).astype(np.float64).mean(axis=0), largest_delta


def validate_inputs(root: Path, frame: pd.DataFrame) -> None:
    if len(frame) != 873 or not frame.filename.is_unique:
        raise ValueError('Expected exactly 873 unique frozen test images')
    for row in frame.itertuples():
        image = root / row.filepath
        mask = mask_path(image)
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f'Missing image or skin mask: {image}, {mask}')
        with Image.open(image) as source, Image.open(mask) as segmentation:
            if source.size != segmentation.size:
                raise ValueError(f'{mask}: image/mask dimensions differ')


def seed_inputs(root: Path, seed: int, test: pd.DataFrame):
    cfg = next(c for c in hist.CONFIGS if c.label == 'Raw1')
    archive, checkpoints = hist.source_paths(cfg, seed, root)
    archived, _ = hist.read_original_logits(archive, test)
    calibration_dir = root / f'res/train/pred/calibration/five_cnn/raw_1_m{seed}'
    summary_path = calibration_dir / 'summary.json'
    temp_path = calibration_dir / 'temperature_per_sign.csv'
    prediction_path = calibration_dir / 'predictions_original_873.csv'
    summary = json.loads(summary_path.read_text())
    temperatures = pd.read_csv(temp_path)
    if (summary.get('config') != 'Raw1' or summary.get('seed') != seed
            or summary.get('calibration_n') != 352 or summary.get('original_test_n') != 873
            or temperatures.sign.tolist() != list(hist.SIGNS)):
        raise ValueError(f'{calibration_dir}: wrong model, seed, or calibration protocol')
    temps = temperatures.temperature.to_numpy(float)
    if not np.allclose(temps, [summary['calibration_only_fitted_temperatures'][s] for s in hist.SIGNS],
                       rtol=0, atol=1e-6):
        raise ValueError(f'{temp_path}: fitted temperatures disagree with summary')
    saved = pd.read_csv(prediction_path, dtype={'filename': str})
    if len(saved) != 873 or not saved.filename.is_unique or set(saved.filename) != set(test.filename):
        raise ValueError(f'{prediction_path}: wrong held-out image set')
    saved = saved.set_index('filename').loc[test.filename]
    clean_logits = archived.astype(np.float64).mean(axis=0)
    truth = test.EASI_truth.to_numpy(float)
    clean = scaled_css(clean_logits, temps)
    if (not np.allclose(saved.css_target, truth, atol=1e-6, rtol=0)
            or not np.allclose(clean, saved.css_pred_temperature_scaled, atol=2e-4, rtol=0)
            or not np.isclose(rmse(clean, truth), summary['calibrated_rmse'], atol=2e-4, rtol=0)):
        raise ValueError(f'{calibration_dir}: saved clean calibrated baseline does not match archived logits')
    return archive, checkpoints, archived, temps, clean, (summary_path, temp_path, prediction_path)


def rmse(prediction, target) -> float:
    return float(np.sqrt(np.mean((np.asarray(prediction) - np.asarray(target)) ** 2)))


def save_seed(output: Path, seed: int, frame: pd.DataFrame, clean: np.ndarray,
              noisy: np.ndarray, provenance: dict) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    path = output / 'predictions.csv'
    pd.DataFrame({'filename': frame.filename, 'css_target': frame.EASI_truth,
                  'clean_temperature_scaled': clean,
                  'noisy_temperature_scaled': noisy}).to_csv(path, index=False)
    (output / 'manifest.json').write_text(json.dumps({
        **provenance, 'seed': seed, 'n_test': len(frame),
        'clean_rmse': rmse(clean, frame.EASI_truth),
        'noisy_rmse': rmse(noisy, frame.EASI_truth),
        'predictions_sha256': digest(path),
    }, indent=2) + '\n')


def summarize(base: Path, test: pd.DataFrame, seeds: tuple[int, ...]) -> None:
    if tuple(seeds) != SEEDS:
        return
    rows = []
    for seed in seeds:
        folder = base / f'm{seed}'
        manifest = json.loads((folder / 'manifest.json').read_text())
        path = folder / 'predictions.csv'
        if manifest.get('seed') != seed or digest(path) != manifest.get('predictions_sha256'):
            raise ValueError(f'{folder}: result provenance mismatch')
        pred = pd.read_csv(path, dtype={'filename': str})
        if len(pred) != 873 or not pred.filename.is_unique or set(pred.filename) != set(test.filename):
            raise ValueError(f'{path}: wrong held-out test set')
        aligned = pred.set_index('filename').loc[test.filename]
        if not np.allclose(aligned.css_target, test.EASI_truth, atol=1e-6, rtol=0):
            raise ValueError(f'{path}: held-out targets differ')
        rows.append({'seed': seed, 'clean_rmse': rmse(aligned.clean_temperature_scaled, aligned.css_target),
                     'noisy_rmse': rmse(aligned.noisy_temperature_scaled, aligned.css_target)})
    per_seed = pd.DataFrame(rows)
    per_seed['noisy_minus_clean'] = per_seed.noisy_rmse - per_seed.clean_rmse
    for column in ('clean_rmse', 'noisy_rmse', 'noisy_minus_clean'):
        values = per_seed[column]
        print(f'{column}: {values.mean():.6f} ± {values.std(ddof=1) / np.sqrt(5):.6f} (sample SE)', flush=True)
    output = base / 'per_seed_metrics.csv'
    if output.exists():
        if output.read_text() != per_seed.to_csv(index=False):
            raise ValueError(f'{output}: saved summary differs from verified per-seed results')
        print('SKIP verified summary:', output, flush=True)
        return
    per_seed.to_csv(output, index=False)
    print('Saved:', output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--noise-sd', type=float, default=25)
    parser.add_argument('--noise-seed', type=int, default=20261202)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=0,
                        help='DataLoader workers for noisy image preparation (deterministic per image)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    if not seeds or any(s not in SEEDS for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error('Seeds must be distinct values from 42–46')
    if args.noise_sd <= 0 or not np.isfinite(args.noise_sd) or args.batch_size < 1 or args.workers < 0:
        parser.error('Expected positive finite noise SD and batch size, and nonnegative workers')
    root = ROOT
    test = pd.read_csv(root / f'data/{hist.DATASET}/metadata_folds/metadata_test.csv', dtype={'filename': str})
    calibration = pd.read_csv(root / f'data/{hist.DATASET}/metadata_folds/metadata_calibrate.csv', dtype={'filename': str})
    hist.validate_metadata(test, calibration)
    validate_inputs(root, test)
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    if output.exists() and not output.is_dir():
        raise ValueError(f'Output is not a directory: {output}')
    if args.device == 'cuda' and not torch.cuda.is_available() and not args.check_only:
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device == 'cuda' or args.device == 'auto' and torch.cuda.is_available() else 'cpu')
    print(f'Frozen test: {len(test)} images; calibration: {len(calibration)} separate images', flush=True)
    print(f'Noise: N(0,{args.noise_sd:g}) per RGB background channel, clipped [0,255]; seed {args.noise_seed}', flush=True)
    for seed in seeds:
        archive, checkpoints, archived, temps, clean, calibration_files = seed_inputs(root, seed, test)
        folder = output / f'm{seed}'
        if folder.exists():
            manifest = json.loads((folder / 'manifest.json').read_text())
            if (manifest.get('noise_sd') != args.noise_sd or manifest.get('noise_seed') != args.noise_seed
                    or manifest.get('seed') != seed or manifest.get('n_test') != 873
                    or manifest.get('predictions_sha256') != digest(folder / 'predictions.csv')):
                raise ValueError(f'{folder}: existing result differs from requested protocol')
            print(f'SKIP verified m{seed}: {folder}', flush=True)
            continue
        print(f'm{seed}: clean calibrated baseline RMSE {rmse(clean, test.EASI_truth):.6f}', flush=True)
        if args.check_only:
            print(f'CHECK ONLY m{seed}: five checkpoints and saved temperatures available', flush=True)
            continue
        mean_noisy_logits, parity = infer_seed(test, checkpoints, archived, args.noise_sd,
                                               args.noise_seed, args.batch_size, device,
                                               workers=args.workers)
        noisy = scaled_css(mean_noisy_logits, temps)
        provenance = {
            'protocol': 'Raw1 five-CNN mean-logit ensemble, original no-resize ImageNet normalization',
            'mask': 'frozen test_labels binary skin masks; background is mask == 0',
            'noise_sd': args.noise_sd, 'noise_seed': args.noise_seed,
            'noise_definition': 'independent Gaussian draw per RGB channel and background pixel, same corrupted image for every model seed; clip float pixel intensity to [0,255] before normalization',
            'temperature_scaling': 'seven saved Raw1 seed-specific temperatures fitted on 352 calibration images; applied to mean of five CNN logits, no refitting',
            'clean_checkpoint_archive_parity_max_abs': parity,
            'source_sha256': {str(path.relative_to(root)): digest(path) for path in
                              (archive, *checkpoints, *calibration_files,
                               root / f'data/{hist.DATASET}/metadata_folds/metadata_test.csv')},
        }
        save_seed(folder, seed, test, clean, noisy, provenance)
        print(f'm{seed}: noisy calibrated RMSE {rmse(noisy, test.EASI_truth):.6f}; saved {folder}', flush=True)
    if not args.check_only:
        summarize(output, test, seeds)


if __name__ == '__main__':
    main()
