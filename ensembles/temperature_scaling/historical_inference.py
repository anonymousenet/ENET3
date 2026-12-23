"""Historical, no-resize inference for the frozen 873-image calibration study.

Only this study's five configurations are supported. Importing this module does
not load a checkpoint, download weights, or run inference.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .runner import FIVE_CONFIGS

DATASET = 'DATA1_DATA2_DATA3_20241110'
SIGNS = ('lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed')
CSS_IDX = (0, 2, 3, 6)


@dataclass(frozen=True)
class Configuration:
    label: str
    experiment: str
    image_type: str
    backbone: str
    head: str
    dropout: str


def _configuration(label: str, experiment: str) -> Configuration:
    parts = experiment.split('_')
    image_type = parts[0]
    backbone = next(x for x in ('ascorad', 'efficientnetv2s') if x in parts)
    head = next(x for x in ('1fc', '2fc', '3fc') if x in parts)
    dropout = next(x for x in ('doubledrop', 'drop', 'nodrop') if x in parts)
    return Configuration(label, experiment, image_type, backbone, head, dropout)


CONFIGS = tuple(_configuration(label, experiment) for label, experiment in FIVE_CONFIGS.items())


def source_paths(cfg: Configuration, seed: int, root: Path = Path('.')) -> tuple[Path, tuple[Path, ...]]:
    run = Path(root) / 'res/train/pred' / cfg.experiment / DATASET / f'run_0001_m{seed}'
    prefix = f'{cfg.experiment}_{DATASET}'
    current = run / f'{prefix}_ensemble_predictions.csv'
    backup = run / f'{prefix}_ensemble_predictions_old.csv'
    manifest = run / 'ensemble_temperature_scaling_manifest.json'
    if manifest.exists():
        if not backup.is_file():
            raise FileNotFoundError(f'{run}: migrated run lacks original uncalibrated backup')
        record = json.loads(manifest.read_text())
        if record.get('experiment') != cfg.experiment or record.get('dataset') != DATASET:
            raise ValueError(f'{manifest}: experiment or dataset mismatch')
        recorded_seed = record.get('seed', record.get('model_seed'))
        if recorded_seed != seed:
            raise ValueError(f'{manifest}: seed mismatch')
        expected_hash = record.get('original_predictions_sha256', record.get('old_prediction_sha256'))
        if not expected_hash:
            raise ValueError(f'{manifest}: no original prediction backup hash')
        actual_hash = hashlib.sha256(backup.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f'{backup}: original prediction backup hash mismatch')
        archive = backup
    else:
        archive = backup if backup.is_file() else current
    if not archive.is_file():
        raise FileNotFoundError(f'Original archived predictions missing: {archive}')
    checkpoints = tuple(run / 'models' / f'{prefix}_fold{i}.pt' for i in range(1, 6))
    missing = [p for p in checkpoints if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing five checkpoints: {missing}')
    return archive, checkpoints


def validate_metadata(test: pd.DataFrame, calibration: pd.DataFrame,
                      expected_test: int = 873, expected_calibration: int = 352) -> None:
    for name, frame, count in [('test', test, expected_test), ('calibration', calibration, expected_calibration)]:
        required = {'filename', 'filepath', 'EASI_truth', *SIGNS}
        if missing := required - set(frame):
            raise ValueError(f'{name}: missing columns {sorted(missing)}')
        if len(frame) != count or frame.filename.isna().any() or not frame.filename.is_unique:
            raise ValueError(f'{name}: expected {count} unique filenames')
        labels = frame[list(SIGNS)].to_numpy(float)
        if not np.isfinite(labels).all() or not np.isin(labels, [0, 1, 2, 3]).all():
            raise ValueError(f'{name}: invalid sign labels')
        if not np.allclose(labels[:, CSS_IDX].sum(axis=1), frame.EASI_truth.to_numpy(float), atol=1e-6, rtol=0):
            raise ValueError(f'{name}: CSS labels differ from four-sign sum')
    if set(test.filename) & set(calibration.filename):
        raise ValueError('Calibration/test filename overlap')
    if 'patient_key' in test and 'patient_key' in calibration:
        if set(test.patient_key.dropna().astype(str)) & set(calibration.patient_key.dropna().astype(str)):
            raise ValueError('Calibration/test patient overlap')
    elif {'folder', 'refno'} <= set(test) and {'folder', 'refno'} <= set(calibration):
        if set(zip(test.folder, test.refno)) & set(zip(calibration.folder, calibration.refno)):
            raise ValueError('Calibration/test patient overlap')


def read_original_logits(path: Path, metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path, dtype={'filename': str})
    required = {'filename', 'easi_pred', 'easi_target', *(f'model{i}_logits' for i in range(1, 6))}
    if missing := required - set(frame):
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    if len(frame) != len(metadata) or not frame.filename.is_unique or set(frame.filename) != set(metadata.filename.astype(str)):
        raise ValueError(f'{path}: archived filenames do not match test metadata')
    frame = frame.set_index('filename').loc[metadata.filename.astype(str)]
    if 'EASI_truth' in metadata and not np.allclose(frame.easi_target.to_numpy(float), metadata.EASI_truth.to_numpy(float), atol=1e-6, rtol=0):
        raise ValueError(f'{path}: archived targets differ from frozen metadata')
    try:
        logits = np.stack([np.stack([np.asarray(json.loads(cell), dtype=np.float32)
                                      for cell in frame[f'model{i}_logits']]) for i in range(1, 6)])
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f'{path}: invalid archived logits') from exc
    if logits.shape != (5, len(metadata), 7, 4) or not np.isfinite(logits).all():
        raise ValueError(f'{path}: expected finite logits shaped (5,{len(metadata)},7,4)')
    archived_css = frame.easi_pred.to_numpy(float)
    if not np.isfinite(archived_css).all():
        raise ValueError(f'{path}: nonfinite original CSS')
    return logits, archived_css


def css_from_logits(mean_logits: np.ndarray) -> np.ndarray:
    z = np.asarray(mean_logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    probabilities = np.exp(z)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    scores = (probabilities * np.arange(4)[None, None, :]).sum(axis=-1)
    return scores[:, CSS_IDX].sum(axis=1)


def original_parity_sample(test: pd.DataFrame, n: int) -> pd.DataFrame:
    if n < 1 or n > len(test):
        raise ValueError('Invalid parity sample size')
    return test.iloc[:n].copy()


def image_path(filepath: str, image_type: str) -> Path:
    if image_type == 'raw':
        return Path(filepath)
    if image_type != 'nnseg' or 'img/' not in filepath:
        raise ValueError(f'Cannot locate historical segmented input: {filepath}')
    return Path(filepath.replace('img/', 'img_nnseg/', 1))


class _Images(Dataset):
    def __init__(self, frame: pd.DataFrame, image_type: str):
        self.paths = [image_path(str(x), image_type) for x in frame.filepath]
        for path in self.paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert('RGB'))


def run_inference(cfg: Configuration, checkpoints: tuple[Path, ...], frame: pd.DataFrame,
                  labels: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    from ensembles.utils import DoubleDropoutModel, DropoutModel, SigmoidModel

    if len(checkpoints) != 5 or batch_size < 1 or np.asarray(labels).shape != (len(frame), 7):
        raise ValueError('Expected five checkpoints, positive batch size and seven labels per image')
    loader = DataLoader(_Images(frame, cfg.image_type), batch_size=batch_size, shuffle=False)
    model_class = {'doubledrop': DoubleDropoutModel, 'drop': DropoutModel, 'nodrop': SigmoidModel}[cfg.dropout]
    outputs = []
    for path in checkpoints:
        model = model_class(base_model=cfg.backbone, num_fc=cfg.head, weights=None)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        model.to(device).eval()
        fold = []
        with torch.no_grad():
            for images in loader:
                z = model(images.to(device))
                if z.ndim != 3 or z.shape[1:] != (7, 4):
                    raise ValueError(f'{path}: output shape {tuple(z.shape)} is not (N,7,4)')
                fold.append(z.cpu().numpy())
        outputs.append(np.concatenate(fold))
        del model
    return np.stack(outputs)
