import os
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import torch.nn.functional as F
from torchmetrics.functional import mean_absolute_error, mean_squared_error
import torch.optim as optim
from torch.optim.optimizer import Optimizer
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
import numpy as np
import random

# Task-specific target orders. The original 7-sign order and EASI4 order
# are intentionally kept unchanged for checkpoint/result compatibility.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEVEN_TARGET_COLUMNS = ['lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed']
SEVEN_SIGN_LABELS = ['Lichenification', 'Dryness', 'Erythema', 'Excoriation', 'Exudation', 'Cracking', 'Oedema']
EASI4_TARGET_COLUMNS = ['lic', 'ery', 'exc', 'oed']
EASI4_SIGN_LABELS = ['Lichenification', 'Erythema', 'Excoriation', 'Oedema']

class Branch(nn.Module):

    def __init__(self, in_channels, num_classes, num_fc="1fc"):
        super().__init__()
        
        if num_fc == "1fc":
            self.classifier = nn.Sequential(
                nn.Linear(in_channels, num_classes)
            )
        elif num_fc == "2fc":
            self.classifier = nn.Sequential(
                nn.Linear(in_channels, in_channels),
                nn.ReLU(),
                nn.Linear(in_channels, num_classes)
            )
        elif num_fc == "3fc":
            self.classifier = nn.Sequential(
                nn.Linear(in_channels, in_channels),
                nn.ReLU(),
                nn.Linear(in_channels, in_channels),
                nn.ReLU(),
                nn.Linear(in_channels, num_classes)
            )
        else:
            raise ValueError(f"Unknown num_fc: {num_fc}")

    def forward(self, x):
        output = self.classifier(x)
        return output
    
    
class SigmoidModel(nn.Module):
    def __init__(self, base_model='ascorad', num_fc='1fc', weights='DEFAULT', num_signs=7):
        super(SigmoidModel, self).__init__()
        if num_signs not in (4, 7):
            raise ValueError("num_signs must be 4 or 7")
        self.num_signs = num_signs
        
        # Set up base model
        if base_model == 'ascorad':
            self.base_model = torchvision.models.efficientnet_b0(weights=weights)
            feature_dim = 1280
        elif base_model == 'mobilenetv3large':
            self.base_model = torchvision.models.mobilenet_v3_large(weights=weights)
            feature_dim = 960
        elif base_model == 'efficientnetv2s':
            self.base_model = torchvision.models.efficientnet_v2_s(weights=weights)
            feature_dim = 1280
        else:
            raise ValueError(f"Unknown base_model: {base_model}")
        
        # Create branches
        self.branch0 = Branch(feature_dim, 4, num_fc) 
        self.branch1 = Branch(feature_dim, 4, num_fc) 
        self.branch2 = Branch(feature_dim, 4, num_fc) 
        self.branch3 = Branch(feature_dim, 4, num_fc) 
        if self.num_signs == 7:
            self.branch4 = Branch(feature_dim, 4, num_fc) 
            self.branch5 = Branch(feature_dim, 4, num_fc) 
            self.branch6 = Branch(feature_dim, 4, num_fc) 
        self.activation = nn.Sigmoid()

    def forward(self, x):        
        x = self.base_model.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        if self.num_signs == 7:
            x4 = self.branch4(x)
            x5 = self.branch5(x)
            x6 = self.branch6(x)
        if self.num_signs == 4:
            return torch.stack([x0, x1, x2, x3], dim=1)
        return torch.stack([x0, x1, x2, x3, x4, x5, x6], axis=1)
    

class DropoutBranch(torch.nn.Module): # Default dropout 
    def __init__(self, in_channels, num_classes, dropout_rate=0.5, num_fc="1fc"):
        super().__init__()
        
        if num_fc == "1fc":
            self.classifier = torch.nn.Sequential(
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, num_classes)
            )
        elif num_fc == "2fc":
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_channels, in_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, num_classes)
            )
        elif num_fc == "3fc":
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_channels, in_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, in_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, num_classes)
            )
        else:
            raise ValueError(f"Unknown num_fc: {num_fc}")
            
    def forward(self, x):
        output = self.classifier(x)
        return output


class DropoutModel(nn.Module):
    def __init__(self, base_model='ascorad', num_fc='1fc', dropout_rate=0.5, weights='DEFAULT', num_signs=7):
        super(DropoutModel, self).__init__()
        if num_signs not in (4, 7):
            raise ValueError("num_signs must be 4 or 7")
        self.num_signs = num_signs
        
        # Set up base model
        if base_model == 'ascorad':
            self.base_model = torchvision.models.efficientnet_b0(weights=weights)
            feature_dim = 1280
        elif base_model == 'mobilenetv3large':
            self.base_model = torchvision.models.mobilenet_v3_large(weights=weights)
            feature_dim = 960
        elif base_model == 'efficientnetv2s':
            self.base_model = torchvision.models.efficientnet_v2_s(weights=weights)
            feature_dim = 1280
        else:
            raise ValueError(f"Unknown base_model: {base_model}")
                
        self.dropout = torch.nn.Dropout(p=dropout_rate)
        # Create branches with the specified dropout rate
        self.branch0 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        self.branch1 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        self.branch2 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        self.branch3 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        if self.num_signs == 7:
            self.branch4 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
            self.branch5 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
            self.branch6 = DropoutBranch(feature_dim, 4, dropout_rate, num_fc)
    
    def forward(self, x):        
        x = self.base_model.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        # Apply global dropout before branching
        x = self.dropout(x)  
        
        # Forward through individual branches
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        if self.num_signs == 7:
            x4 = self.branch4(x)
            x5 = self.branch5(x)
            x6 = self.branch6(x)
        
        if self.num_signs == 4:
            return torch.stack([x0, x1, x2, x3], dim=1)
        return torch.stack([x0, x1, x2, x3, x4, x5, x6], axis=1)
    
    
class DoubleDropoutBranch(torch.nn.Module): # Double hidden units with dropout
    def __init__(self, in_channels, num_classes, dropout_rate=0.5, num_fc="1fc"):
        super().__init__()
        
        if num_fc == "1fc":
            self.classifier = torch.nn.Sequential(
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, in_channels * 2), 
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels * 2, num_classes)
            )
        elif num_fc == "2fc":
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_channels, in_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, in_channels * 2), 
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels * 2, num_classes)
            )
        elif num_fc == "3fc":
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_channels, in_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, in_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels, in_channels * 2), 
                torch.nn.ReLU(),
                torch.nn.Dropout(p=dropout_rate),
                torch.nn.Linear(in_channels * 2, num_classes)
            )
        else:
            raise ValueError(f"Unknown num_fc: {num_fc}")
            
    def forward(self, x):
        output = self.classifier(x)
        return output


class DoubleDropoutModel(nn.Module):
    def __init__(self, base_model='ascorad', num_fc='1fc', dropout_rate=0.5, weights='DEFAULT', num_signs=7):
        super(DoubleDropoutModel, self).__init__()
        if num_signs not in (4, 7):
            raise ValueError("num_signs must be 4 or 7")
        self.num_signs = num_signs
        
        # Set up base model
        if base_model == 'ascorad':
            self.base_model = torchvision.models.efficientnet_b0(weights=weights)
            feature_dim = 1280
        elif base_model == 'mobilenetv3large':
            self.base_model = torchvision.models.mobilenet_v3_large(weights=weights)
            feature_dim = 960
        elif base_model == 'efficientnetv2s':
            self.base_model = torchvision.models.efficientnet_v2_s(weights=weights)
            feature_dim = 1280
        else:
            raise ValueError(f"Unknown base_model: {base_model}")
                
        self.dropout = torch.nn.Dropout(p=dropout_rate)
        # Create branches with the specified dropout rate
        self.branch0 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        self.branch1 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        self.branch2 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        self.branch3 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
        if self.num_signs == 7:
            self.branch4 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
            self.branch5 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
            self.branch6 = DoubleDropoutBranch(feature_dim, 4, dropout_rate, num_fc)
    
    def forward(self, x):        
        x = self.base_model.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        # Apply global dropout before branching
        x = self.dropout(x)  
        
        # Forward through individual branches
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        if self.num_signs == 7:
            x4 = self.branch4(x)
            x5 = self.branch5(x)
            x6 = self.branch6(x)
        
        if self.num_signs == 4:
            return torch.stack([x0, x1, x2, x3], dim=1)
        return torch.stack([x0, x1, x2, x3, x4, x5, x6], axis=1)

class Img_Dataset(Dataset):
    def __init__(self, csv_path, img_type, transform=None, paired_transform=None, num_signs=7):
        self.df = pd.read_csv(csv_path)

        # If this is the test split, drop rows with empty Fitzpatrick
        if "split" in self.df.columns:
            self.df = self.df[~(
                (self.df["split"] == "test") & (
                    self.df["Fitzpatrick"].isna() |
                    (self.df["Fitzpatrick"].astype(str).str.strip() == "")
                )
            )]

        if num_signs not in (4, 7):
            raise ValueError("num_signs must be 4 or 7")
        self.num_signs = num_signs
        self.img_type = img_type
        self.transform = transform
        self.paired_transform = paired_transform

    def __len__(self):
        return len(self.df)

    def _get_mask_path(self, image_path):
        """
        Convert:
          .../train_img/xxx.jpg -> .../train_img_labels/xxx.png
          .../test_img/xxx.jpg  -> .../test_img_labels/xxx.png
        """
        if "train_img/" in image_path:
            mask_path = image_path.replace("train_img/", "train_labels/")
        elif "test_img/" in image_path:
            mask_path = image_path.replace("test_img/", "test_labels/")
        else:
            raise ValueError(f"Could not infer mask path from image path: {image_path}")

        base, _ = os.path.splitext(mask_path)
        mask_path = base + ".png"

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        return mask_path

    def __getitem__(self, index):
        row = self.df.iloc[index]
        labels = row[EASI4_TARGET_COLUMNS].values.astype(float) if self.num_signs == 4 else row[['lic', 'dry', 'ery', 'exc', 'exu', 'cra', 'oed']].values.astype(float)
        label = torch.tensor(labels, dtype=torch.float32)

        image_path = row['filepath']
        image = Image.open(image_path).convert("RGB")

        if self.img_type == "raw":
            if self.transform:
                image = self.transform(image)
            return image, label

        elif self.img_type == "nnseg":
            mask_path = self._get_mask_path(image_path)
            mask = Image.open(mask_path).convert("L")

            if self.paired_transform is None:
                raise ValueError("paired_transform must be provided when img_type='nnseg'")

            image, _ = self.paired_transform(image, mask)
            return image, label

        else:
            raise ValueError(f"Unknown img_type: {self.img_type}")


class SegmentationPreprocessor:
    """
    Preprocessing pipeline for raw image + segmentation mask.

    Order:
    1. Resize longest side to 512 and pad to 512x512
    2. Apply appearance transforms to image only
    3. Apply synchronized geometric transforms to image and mask
    4. Convert to tensors
    5. Binarize mask
    6. Multiply image by mask
    """

    def __init__(
        self,
        target_size=(512, 512),
        augmentation="standardaug",
        is_train=True,
        imagenet_normalize=True,
    ):
        self.target_size = target_size
        self.augmentation = augmentation
        self.imagenet_normalize = imagenet_normalize
        self.is_train = is_train

    def _resize(self, image, mask):
        target_h, target_w = self.target_size
        target_size = max(target_h, target_w)

        w, h = image.size
        scale = target_size / max(w, h)

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        image = TF.resize(image, [new_h, new_w], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [new_h, new_w], interpolation=InterpolationMode.NEAREST)

        pad_w = target_w - new_w
        pad_h = target_h - new_h

        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top

        image = TF.pad(image, [left, top, right, bottom], fill=0)
        mask = TF.pad(mask, [left, top, right, bottom], fill=0)

        return image, mask

    def _apply_appearance(self, image):
        if not self.is_train:
            return image

        if self.augmentation == "standardaug":
            if random.random() < 0.5:
                image = TF.gaussian_blur(image, kernel_size=3)

            brightness_factor = 1.0 + random.uniform(-0.25, 0.25)
            contrast_factor = 1.0 + random.uniform(-0.25, 0.25)

            image = TF.adjust_brightness(image, brightness_factor)
            image = TF.adjust_contrast(image, contrast_factor)

        elif self.augmentation == "reducedaug":
            pass

        return image

    def _apply_geometric(self, image, mask):
        if not self.is_train:
            return image, mask

        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if random.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        if self.augmentation == "standardaug":
            angle = random.uniform(-90, 90)
            scale = random.uniform(0.75, 1.25)

            image = TF.affine(
                image,
                angle=angle,
                translate=[0, 0],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            mask = TF.affine(
                mask,
                angle=angle,
                translate=[0, 0],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )

        return image, mask


    def __call__(self, image, mask):
        # Resize
        image, mask = self._resize(image, mask)

        # Appearance (image only)
        image = self._apply_appearance(image)

        # Geometric (image + mask)
        image, mask = self._apply_geometric(image, mask)

        # To tensor
        image = TF.to_tensor(image)
        if self.imagenet_normalize:
            image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)
        mask = TF.to_tensor(mask)

        # Ensure single channel mask
        if mask.shape[0] > 1:
            mask = mask[:1, :, :]

        # Binarize mask
        mask = (mask > 0).float()

        # Apply mask (keep only skin)
        image = image * mask

        return image, mask

    
def convolve_many(arrays):
    """
    Convolve a list of 1d float arrays together, using FFTs.
    The arrays need not have the same length, but each array should
    have length at least 1.

    """
    result_length = 1 + sum((len(array) - 1) for array in arrays)

    # Copy each array into a 2d array of the appropriate shape.
    rows = torch.zeros((len(arrays), result_length))
    for i, array in enumerate(arrays):
        rows[i, :len(array)] = array

    # Transform, take the product, and do the inverse transform
    # to get the convolution.
    fft_of_rows = torch.fft.fft(rows)
    fft_of_convolution = fft_of_rows.prod(axis=0)
    convolution = torch.fft.ifft(fft_of_convolution)

    # Assuming real inputs, the imaginary part of the output can
    # be ignored.
    return convolution.real

def calculate_sem(tensor, dim=None):
    """
    Calculate the standard error of the mean (SEM) for a PyTorch tensor.

    Args:
        tensor (torch.Tensor): Input tensor.
        dim (int or tuple, optional): Dimension(s) along which to calculate SEM. 
                                      If None, SEM is calculated for the entire tensor.

    Returns:
        torch.Tensor: SEM value(s).
    """
    if dim is None:
        # Calculate SEM for the entire tensor
        n = tensor.numel()  # Total number of elements
        std = torch.std(tensor)  # Standard deviation
    else:
        # Calculate SEM along specified dimension(s)
        n = tensor.shape[dim]  # Number of elements along the dimension
        std = torch.std(tensor, dim=dim)  # Standard deviation along the dimension

    # Calculate SEM
    sem = std / torch.sqrt(torch.tensor(n, dtype=torch.float32))
    return sem


class EnsembleWithTemp(nn.Module):
    def __init__(self, models, num_signs=7):
        """
        models: list of PyTorch models
        """
        super(EnsembleWithTemp, self).__init__()
        self.models = nn.ModuleList(models)
        if num_signs not in (4, 7):
            raise ValueError("num_signs must be 4 or 7")
        self.num_signs = num_signs
        # Temperature parameters for each sign
        self.temp = nn.Parameter(torch.ones(self.num_signs) * 1.5)  # One temperature per sign

    def forward(self, input):
        # Scales output logits by temperature when models are called
        logits_list = [model(input) for model in self.models]
        # Average ensemble logits
        ensemble_logits = torch.mean(torch.stack(logits_list), dim=0)
        return self.temperature_scale(ensemble_logits)

    def temperature_scale(self, logits):
        # Apply the corresponding temperature to each sign
        temperature = self.temp.unsqueeze(0).unsqueeze(2) 
        return logits / temperature  

    def set_temperature(self, valid_loader, device="cuda"):
        # Calculates the temperature value for the ensemble
        self.to(device)
        nll_criterion = nn.CrossEntropyLoss().to(device)
        ece_criterion = _ECELoss().to(device)

        logits_list = []
        labels_list = []

        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs = inputs.to(device)
                logits_per_model = [model(inputs) for model in self.models]  # Shape [num_models, batch_size, 7, 4]
                # Average logits across the ensemble
                ensemble_logits = torch.mean(torch.stack(logits_per_model), dim=0)  # Shape [batch_size, 7, 4]
                logits_list.append(ensemble_logits)  # Shape [num_samples, 7, 4]
                labels_list.append(labels)  # Shape [num_samples, 7]

        logits = torch.cat(logits_list)
        labels = torch.cat(labels_list).to(device)

        # Calculate NLL and ECE before temperature scaling (per sign)
        before_temp_nll = torch.zeros(7, device=logits.device)
        before_temp_ece = torch.zeros(7, device=logits.device)
        for i in range(self.num_signs):
            before_temp_nll[i] = nll_criterion(logits[:, i, :], labels[:, i].to(torch.long))
            before_temp_ece[i] = ece_criterion(logits[:, i, :], labels[:, i])
        print(f'Before temperature - NLL: {before_temp_nll.cpu().numpy()}')
        print(f'Before temperature - ECE: {before_temp_ece.cpu().numpy()}')

        # Optimize temperature parameters independently for each sign
        optimizer = optim.LBFGS([self.temp], lr=0.01, max_iter=100)

        def eval():
            optimizer.zero_grad()
            scaled_logits = self.temperature_scale(logits)
            # Compute NLL for each sign independently and sum them
            loss = sum(nll_criterion(scaled_logits[:, i, :], labels[:, i].long()) for i in range(self.num_signs))
            loss.backward()
            return loss

        optimizer.step(closure=eval)

        # Calculate NLL and ECE after temperature scaling (per sign)
        after_temp_nll = torch.zeros(7, device=logits.device)
        after_temp_ece = torch.zeros(7, device=logits.device)
        for i in range(self.num_signs):
            after_temp_nll[i] = nll_criterion(self.temperature_scale(logits)[:, i, :], labels[:, i].to(torch.long))
            after_temp_ece[i] = ece_criterion(self.temperature_scale(logits)[:, i, :], labels[:, i])
        print(f'Optimal temperatures: {self.temp.detach().cpu().numpy()}')
        print(f'After temperature - NLL: {after_temp_nll.detach().cpu().numpy()}')
        print(f'After temperature - ECE: {after_temp_ece.detach().cpu().numpy()}')

        # Store metrics for later saving
        calibration_metrics = {
            'optimal_temperatures': self.temp.detach().cpu().numpy(),
            'before_temp_nll': before_temp_nll.cpu().numpy(),
            'before_temp_ece': before_temp_ece.cpu().numpy(),
            'after_temp_nll': after_temp_nll.detach().cpu().numpy(),
            'after_temp_ece': after_temp_ece.detach().cpu().numpy()
        }

        return calibration_metrics
    
    def _ensemble_probs(self, mean_logits, calibrated):
        if calibrated:
            temperatures = self.temp.detach()
            if not torch.isfinite(temperatures).all() or (temperatures <= 0).any():
                raise ValueError("Expected positive finite fitted temperatures for every sign")
            mean_logits = mean_logits / temperatures.view(1, -1, 1)
        return F.softmax(mean_logits, dim=2)

    def compute_metrics(self, data_loader, device, test_data, *, calibrated=False):
        """Set calibrated=True after fitting temperatures to scale ensemble predictions."""
        if self.num_signs == 4:
            return self._compute_metrics_easi4(data_loader, device, test_data, calibrated)
        for model in self.models:
            model.eval()
        targets = []
        outputs = [[] for _ in self.models]
        # Collect predictions
        with torch.no_grad():
            for data, target in data_loader:
                targets.append(target.to(device))
                for i, model in enumerate(self.models):
                    output = model(data.to(device))
                    outputs[i].append(output)
        targets = torch.cat(targets, dim=0)  # Shape: [num_samples, 7]
        outputs = torch.stack([torch.cat(output, dim=0) for output in outputs])  # Shape: [num_models, num_samples, 7, 4]
        probabilities = torch.stack([F.softmax(output, dim=2) for output in outputs])  # Shape: [num_models, num_samples, 7, 4]
        # Average the logits
        mean_logits = torch.mean(outputs, dim=0) #Shape [num_samples, 7, 4]
        ensemble_probs = self._ensemble_probs(mean_logits, calibrated)
        store = ensemble_probs.clone()
        labels = ['Lichenification', 'Dryness', 'Erythema', 'Excoriation', 'Exudation', 'Cracking', 'Oedema']
        easi_pmf = []
        sassad_pmf = []
        tiss_pmf = []
        # Calculate the probability mass functions for different severity metrics
        for i in range(mean_logits.shape[0]):
            easi_pmf_temp = convolve_many([store[i,0,:], store[i,2,:], store[i,3,:], store[i,6,:]]) 
            easi_pmf.append(easi_pmf_temp)
            sassad_pmf_temp = convolve_many([store[i,0,:], store[i,1,:], store[i,2,:], store[i,3,:], store[i,4,:], store[i,5,:]]) 
            sassad_pmf.append(sassad_pmf_temp)
            tiss_pmf_temp = convolve_many([store[i,3,:], store[i,4,:], store[i,6,:]]) 
            tiss_pmf.append(tiss_pmf_temp)
        easi_pmf = torch.stack(easi_pmf).to(device)
        easi_pmf_pred = torch.sum(easi_pmf * torch.arange(13).to(device), dim=1)
        sassad_pmf = torch.stack(sassad_pmf).to(device)
        sassad_pmf_pred = torch.sum(sassad_pmf * torch.arange(19).to(device), dim=1)
        tiss_pmf = torch.stack(tiss_pmf).to(device)
        tiss_pmf_pred = torch.sum(tiss_pmf * torch.arange(10).to(device), dim=1)


        # Multiply each probability by severity level and sum to get predictions
        predictions = torch.sum(probabilities * torch.arange(4).to(device), dim=3) # Shape: [num_modles, num_samples, 7]
        ensemble_preds = torch.sum(ensemble_probs * torch.arange(4).to(device), dim=2) # Shape: [num_samples, 7]

        # Calculate EASI predictions and targets
        easi_pred = predictions[:, :, 0] + predictions[:, :, 2] + predictions[:, :, 3] + predictions[:, :, 6]
        easi_mean_pred = ensemble_preds[:, 0] + ensemble_preds[:, 2] + ensemble_preds[:, 3] + ensemble_preds[:, 6]
        easi_target = targets[:, 0] + targets[:, 2] + targets[:, 3] + targets[:, 6]

        # Calculate average and square error
        easi_ae = []
        easi_se = []
        for i in range(ensemble_preds.shape[0]):
            easi_ae.append(mean_absolute_error(easi_mean_pred[i], easi_target[i]))
            easi_se.append(mean_squared_error(easi_mean_pred[i], easi_target[i]))
        easi_ae = torch.tensor(easi_ae)
        easi_se = torch.tensor(easi_se)

        # Calculate ensemble EASI RMSE
        ensemble_easi = torch.sqrt(torch.mean((easi_mean_pred - easi_target) ** 2))
        pmf_easi = torch.sqrt(torch.mean((easi_pmf_pred - easi_target) ** 2))
        
        # Calculate ensemble EASI RMSE for severe cases (easi_target >= 9)
        severe_mask = easi_target >= 9
        if severe_mask.sum() > 0:  # Check if there are any severe cases
            severe_easi_pred = easi_mean_pred[severe_mask]
            severe_easi_target = easi_target[severe_mask]
            ensemble_easi_severe = torch.sqrt(torch.mean((severe_easi_pred - severe_easi_target) ** 2))
            pmf_easi_severe = torch.sqrt(torch.mean((easi_pmf_pred[severe_mask] - severe_easi_target) ** 2))
        else:
            ensemble_easi_severe = torch.tensor(float('nan'))
            pmf_easi_severe = torch.tensor(float('nan'))
        
        # Calculate RMSE for each model
        easi_rmse = []
        for i in range(len(self.models)):
            differences = easi_pred[i] - easi_target
            rmse = torch.sqrt(torch.mean(differences ** 2))
            easi_rmse.append(rmse.item())
            print(f'EASI RMSE for model {i+1}: {easi_rmse[i]}')

        # Print mean and ensemble RMSE
        print(f'Mean EASI RMSE: {torch.mean(torch.tensor(easi_rmse))}')
        print(f'SE EASI RMSE: {calculate_sem(torch.tensor(easi_rmse))}')
        print(f'Ensemble EASI RMSE: {ensemble_easi}')
        print(f'Ensemble PMF EASI RMSE: {pmf_easi}')
        
        # Print severe cases RMSE
        if severe_mask.sum() > 0:
            print(f'Ensemble EASI RMSE (ground-truth EASI 9-12): {ensemble_easi_severe} (n={severe_mask.sum()})')
            print(f'Ensemble PMF EASI RMSE (ground-truth EASI 9-12): {pmf_easi_severe} (n={severe_mask.sum()})')
        else:
            print('No samples with ground-truth EASI >= 9 found in test set')

        # Store EASI metrics for later saving
        easi_metrics = {
            'individual_easi_rmse': easi_rmse,
            'mean_easi_rmse': torch.mean(torch.tensor(easi_rmse)).item(),
            'se_easi_rmse': calculate_sem(torch.tensor(easi_rmse)).item(),
            'ensemble_easi_rmse': ensemble_easi.item(),
            'ensemble_pmf_easi_rmse': pmf_easi.item(),
            'ensemble_easi_severe_rmse': ensemble_easi_severe.item(),
            'ensemble_pmf_easi_severe_rmse': pmf_easi_severe.item()
        }

        filenames = test_data.df['filename'].values

        return {
            'filename': filenames,
            'lic_target': targets[:,0],
            'dry_target': targets[:,1],
            'ery_target': targets[:,2],
            'exc_target': targets[:,3],
            'exu_target': targets[:,4],
            'cra_target': targets[:,5],
            'oed_target': targets[:,6],
            'lic_pred': ensemble_preds[:,0],
            'dry_pred': ensemble_preds[:,1],
            'ery_pred': ensemble_preds[:,2],
            'exc_pred': ensemble_preds[:,3],
            'exu_pred': ensemble_preds[:,4],
            'cra_pred': ensemble_preds[:,5],
            'oed_pred': ensemble_preds[:,6],
            'easi_pred': easi_mean_pred,
            'easi_target': easi_target,
            'easi_ae': easi_ae,
            'easi_se': easi_se,
            'lic_probs': store[:,0,:],
            'dry_probs': store[:,1,:],
            'ery_probs': store[:,2,:],
            'exc_probs': store[:,3,:],
            'exu_probs': store[:,4,:],
            'cra_probs': store[:,5,:],
            'oed_probs': store[:,6,:],
            'easi_pmf': easi_pmf,
            'tiss_pmf': tiss_pmf,
            'sassad_pmf': sassad_pmf,
            'model1_logits': outputs[0],
            'model2_logits': outputs[1],
            'model3_logits': outputs[2],
            'model4_logits': outputs[3],
            'model5_logits': outputs[4],
        }, easi_metrics



    def _compute_metrics_easi4(self, data_loader, device, test_data, calibrated=False):
        """
        Compute ensemble metrics for the four EASI signs only.

        Fixed branch/target order:
            0 = Lichenification
            1 = Erythema
            2 = Excoriation
            3 = Oedema
        """
        for model in self.models:
            model.eval()

        targets = []
        outputs = [[] for _ in self.models]

        with torch.no_grad():
            for data, target in data_loader:
                targets.append(target.to(device))

                for i, model in enumerate(self.models):
                    output = model(data.to(device))

                    expected_shape = (self.num_signs, 4)
                    if output.ndim != 3 or tuple(output.shape[1:]) != expected_shape:
                        raise ValueError(
                            "EASI4 output must have shape "
                            f"[batch, {self.num_signs}, {4}], got {tuple(output.shape)}"
                        )

                    outputs[i].append(output)

        targets = torch.cat(targets, dim=0)

        if targets.ndim != 2 or targets.shape[1] != self.num_signs:
            raise ValueError(
                f"EASI4 targets must have shape [N, {self.num_signs}], "
                f"got {tuple(targets.shape)}"
            )

        outputs = torch.stack([
            torch.cat(output, dim=0)
            for output in outputs
        ])  # [models, samples, 4 signs, 4 classes]

        probabilities = torch.stack([
            F.softmax(output, dim=2)
            for output in outputs
        ])

        # Preserve the original ensemble rule: average logits first, then softmax.
        mean_logits = torch.mean(outputs, dim=0)
        ensemble_probs = self._ensemble_probs(mean_logits, calibrated)
        store = ensemble_probs.clone()

        # EASI-sign sum PMF (0-12).
        easi_pmf = []

        for sample_i in range(mean_logits.shape[0]):
            easi_pmf.append(
                convolve_many([
                    store[sample_i, 0, :],  # lichenification
                    store[sample_i, 1, :],  # erythema
                    store[sample_i, 2, :],  # excoriation
                    store[sample_i, 3, :],  # oedema
                ])
            )

        easi_pmf = torch.stack(easi_pmf).to(device)
        easi_pmf_pred = torch.sum(
            easi_pmf * torch.arange(13, device=device),
            dim=1,
        )

        severity_levels = torch.arange(4, device=device)

        predictions = torch.sum(
            probabilities * severity_levels,
            dim=3,
        )  # [models, samples, 4]

        ensemble_preds = torch.sum(
            ensemble_probs * severity_levels,
            dim=2,
        )  # [samples, 4]

        # All four branches are EASI signs.
        easi_pred = predictions.sum(dim=2)
        easi_mean_pred = ensemble_preds.sum(dim=1)
        easi_target = targets.sum(dim=1)

        easi_ae = torch.abs(easi_mean_pred - easi_target)
        easi_se = (easi_mean_pred - easi_target) ** 2

        ensemble_easi = torch.sqrt(
            torch.mean((easi_mean_pred - easi_target) ** 2)
        )

        pmf_easi = torch.sqrt(
            torch.mean((easi_pmf_pred - easi_target) ** 2)
        )

        severe_mask = easi_target >= 9

        if severe_mask.sum() > 0:
            severe_easi_pred = easi_mean_pred[severe_mask]
            severe_easi_target = easi_target[severe_mask]

            ensemble_easi_severe = torch.sqrt(
                torch.mean((severe_easi_pred - severe_easi_target) ** 2)
            )

            pmf_easi_severe = torch.sqrt(
                torch.mean(
                    (easi_pmf_pred[severe_mask] - severe_easi_target) ** 2
                )
            )
        else:
            ensemble_easi_severe = torch.tensor(float("nan"), device=device)
            pmf_easi_severe = torch.tensor(float("nan"), device=device)

        easi_rmse = []

        for model_i in range(len(self.models)):
            differences = easi_pred[model_i] - easi_target
            rmse = torch.sqrt(torch.mean(differences ** 2))
            easi_rmse.append(rmse.item())
            print(f"EASI RMSE for model {model_i + 1}: {easi_rmse[-1]}")

        print(f"Mean EASI RMSE: {torch.mean(torch.tensor(easi_rmse))}")
        print(f"SE EASI RMSE: {calculate_sem(torch.tensor(easi_rmse))}")
        print(f"Ensemble EASI RMSE: {ensemble_easi}")
        print(f"Ensemble PMF EASI RMSE: {pmf_easi}")

        if severe_mask.sum() > 0:
            print(
                "Ensemble EASI RMSE (ground-truth EASI 9-12): "
                f"{ensemble_easi_severe} (n={severe_mask.sum()})"
            )
            print(
                "Ensemble PMF EASI RMSE (ground-truth EASI 9-12): "
                f"{pmf_easi_severe} (n={severe_mask.sum()})"
            )
        else:
            print("No samples with ground-truth EASI >= 9 found in test set")

        easi_metrics = {
            "individual_easi_rmse": easi_rmse,
            "mean_easi_rmse": torch.mean(torch.tensor(easi_rmse)).item(),
            "se_easi_rmse": calculate_sem(torch.tensor(easi_rmse)).item(),
            "ensemble_easi_rmse": ensemble_easi.item(),
            "ensemble_pmf_easi_rmse": pmf_easi.item(),
            "ensemble_easi_severe_rmse": ensemble_easi_severe.item(),
            "ensemble_pmf_easi_severe_rmse": pmf_easi_severe.item(),
        }

        filenames = test_data.df["filename"].values

        return {
            "filename": filenames,

            "lic_target": targets[:, 0],
            "ery_target": targets[:, 1],
            "exc_target": targets[:, 2],
            "oed_target": targets[:, 3],

            "lic_pred": ensemble_preds[:, 0],
            "ery_pred": ensemble_preds[:, 1],
            "exc_pred": ensemble_preds[:, 2],
            "oed_pred": ensemble_preds[:, 3],

            "easi_pred": easi_mean_pred,
            "easi_target": easi_target,
            "easi_ae": easi_ae,
            "easi_se": easi_se,

            "lic_probs": store[:, 0, :],
            "ery_probs": store[:, 1, :],
            "exc_probs": store[:, 2, :],
            "oed_probs": store[:, 3, :],

            "easi_pmf": easi_pmf,

            "model1_logits": outputs[0],
            "model2_logits": outputs[1],
            "model3_logits": outputs[2],
            "model4_logits": outputs[3],
            "model5_logits": outputs[4],
        }, easi_metrics



class _ECELoss(nn.Module):
    def __init__(self, n_bins=15):
        super(_ECELoss, self).__init__()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]

    def forward(self, logits, labels):
        softmaxes = F.softmax(logits, dim=1)
        confidences, predictions = torch.max(softmaxes, 1)
        accuracies = predictions.eq(labels)

        ece = torch.zeros(1, device=logits.device)
        for bin_lower, bin_upper in zip(self.bin_lowers, self.bin_uppers):
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece
    

class Lion(Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super(Lion, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    # momentum buffer initialization
                    state['exp_avg'] = torch.zeros_like(p)

                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']

                # weight decay
                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                # momentum update
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)

                # parameter update
                p.add_(torch.sign(exp_avg), alpha=-group['lr'])

        return loss


class ClassDistanceWeightedCELoss(nn.Module):
    def __init__(self, alpha: float = 5.0, reduction: str = "mean"):
        """
        Class Distance Weighted Cross Entropy Loss.
        
        Args:
            alpha (float): power term controlling the strength of distance weighting.
            reduction (str): "none", "mean", or "sum".
        """
        super().__init__()
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits (torch.Tensor): shape (batch_size, num_classes)
            targets (torch.Tensor): shape (batch_size,) with class indices
        """
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=-1)  # shape: (B, N)
        batch_size, num_classes = probs.shape

        # Prepare indices for classes
        class_indices = torch.arange(num_classes, device=logits.device).unsqueeze(0)  # (1, N)
        target_indices = targets.unsqueeze(1)  # (B, 1)

        # Compute distance weights |i - c|^alpha
        distances = torch.abs(class_indices - target_indices).float() ** self.alpha  # (B, N)

        # Compute loss = - sum log(1 - y_hat_i) * |i-c|^alpha
        loss = -torch.sum(torch.log(1.0 - probs + 1e-12) * distances, dim=1)  # (B,)

        # Reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
        

def add_patient_key_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a dataset-specific patient identifier if not already present.

    refno alone is not globally unique in the merged DATA1 + DATA3 dataset.
    Therefore patient-level grouping should use folder||refno when possible.
    """
    df = df.copy()

    if "patient_key" not in df.columns:
        if "folder" in df.columns and "refno" in df.columns:
            df["patient_key"] = (
                df["folder"].astype(str).str.strip()
                + "||"
                + df["refno"].astype(str).str.strip()
            )
        elif "refno" in df.columns:
            # Fallback for old single-dataset metadata
            df["patient_key"] = df["refno"].astype(str).str.strip()
        else:
            raise ValueError("Missing required patient identifier column: refno")

    return df


def stratified_calibration_split_dynamic(test_df, test_split_ratio=0.25, random_seed=42, grouping_col="patient_key"):
    """
    Split test set into calibration and final test sets while maintaining
    similar EASI_truth distributions between both sets.

    Important:
    Patient-level grouping uses patient_key when available. For merged datasets,
    patient_key should be folder||refno because refno alone is not globally unique
    across DATA1 and DATA3.

    Args:
        test_df (pd.DataFrame): Test dataframe to split.
        test_split_ratio (float): Proportion for calibration set.
        random_seed (int): Seed for reproducibility.

    Returns:
        tuple: (final_test_df, calibrate_df)
    """
    np.random.seed(random_seed)
    random.seed(random_seed)

    # Always create the correct real-patient identifier for counting/auditing
    test_df = add_patient_key_if_missing(test_df)

    # Choose which identifier is used to ASSIGN the split
    # - refno: reproduces the historical ENET split
    # - patient_key: creates a new split using folder||refno
    if grouping_col not in {"refno", "patient_key"}:
        raise ValueError(
            f"Unknown grouping_col={grouping_col!r}; "
            "expected 'refno' or 'patient_key'"
        )

    patient_col = grouping_col

    if "EASI_truth" not in test_df.columns:
        print("Warning: EASI_truth column not found. Falling back to random split.")

        test_patients = [x for _, x in test_df.groupby(patient_col)]
        random.shuffle(test_patients)

        n_test_patients = len(test_patients)
        n_calibrate = int(test_split_ratio * n_test_patients)

        calibrate_patients = test_patients[:n_calibrate]
        final_test_patients = test_patients[n_calibrate:]

        final_test_df = (
            pd.concat(final_test_patients)
            if final_test_patients
            else pd.DataFrame()
        )
        calibrate_df = (
            pd.concat(calibrate_patients)
            if calibrate_patients
            else pd.DataFrame()
        )

        return final_test_df, calibrate_df

    # Group by patient_key to keep all images from same dataset-specific patient together.
    patient_groups = (
        test_df.groupby(patient_col)
        .agg({"EASI_truth": "first"})
        .reset_index()
    )

    # Create EASI_truth bins for stratification.
    easi_values = patient_groups["EASI_truth"].values

    # Bins: [0,3), [3,6), [6,9), [9, inf)
    bins = [0, 3, 6, 9, float("inf")]
    bin_labels = ["0-2", "3-5", "6-8", "9-12"]

    patient_groups["easi_bin"] = pd.cut(
        easi_values,
        bins=bins,
        labels=bin_labels,
        right=False,
    )

    print("  EASI distribution in test set:")
    easi_dist = patient_groups["easi_bin"].value_counts().sort_index()

    for bin_name, count in easi_dist.items():
        print(
            f"    {bin_name}: {count} patients "
            f"({count / len(patient_groups) * 100:.1f}%)"
        )

    # Stratified sampling within each bin.
    calibrate_patient_keys = []
    test_patient_keys = []

    for bin_name in bin_labels:
        bin_patient_keys = patient_groups[
            patient_groups["easi_bin"] == bin_name
        ][patient_col].tolist()

        if len(bin_patient_keys) == 0:
            continue

        # Same logic as your original code:
        # at least one calibration patient per non-empty EASI bin.
        n_calibrate = max(1, int(len(bin_patient_keys) * test_split_ratio))

        calibrate_bin_keys = random.sample(
            bin_patient_keys,
            min(n_calibrate, len(bin_patient_keys)),
        )
        test_bin_keys = [
            r for r in bin_patient_keys
            if r not in calibrate_bin_keys
        ]

        calibrate_patient_keys.extend(calibrate_bin_keys)
        test_patient_keys.extend(test_bin_keys)

        print(
            f"    {bin_name}: "
            f"{len(calibrate_bin_keys)} → calibration, "
            f"{len(test_bin_keys)} → test"
        )

    calibrate_df = test_df[test_df[patient_col].isin(calibrate_patient_keys)].copy()
    final_test_df = test_df[test_df[patient_col].isin(test_patient_keys)].copy()

    # Verify distributions.
    if len(calibrate_df) > 0 and len(final_test_df) > 0:
        cal_patients = calibrate_df.groupby(patient_col)["EASI_truth"].first()
        test_patients_final = final_test_df.groupby(patient_col)["EASI_truth"].first()

        cal_bins = pd.cut(
            cal_patients.values,
            bins=bins,
            labels=bin_labels,
            right=False,
        )
        test_bins = pd.cut(
            test_patients_final.values,
            bins=bins,
            labels=bin_labels,
            right=False,
        )

        cal_counts = cal_bins.value_counts().sort_index()
        test_counts = test_bins.value_counts().sort_index()

        cal_total = len(cal_patients)
        test_total = len(test_patients_final)

        print("  Final EASI distributions:")
        print(f"    Calibration set ({len(calibrate_df)} images, {cal_total} patients):")
        for bin_name in bin_labels:
            count = cal_counts.get(bin_name, 0)
            pct = (count / cal_total * 100) if cal_total > 0 else 0
            print(f"      {bin_name}: {pct:.1f}%")

        print(f"    Test set ({len(final_test_df)} images, {test_total} patients):")
        for bin_name in bin_labels:
            count = test_counts.get(bin_name, 0)
            pct = (count / test_total * 100) if test_total > 0 else 0
            print(f"      {bin_name}: {pct:.1f}%")

    return final_test_df, calibrate_df
