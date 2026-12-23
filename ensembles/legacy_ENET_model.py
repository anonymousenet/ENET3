import torch
from torch import nn


class DepthwiseSeparable(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(
            nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin, eps=1e-3, momentum=0.001),
            nn.ReLU6(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout, eps=1e-3, momentum=0.001),
            nn.ReLU6(inplace=True),
        )


class MobileNetV1FromScratch(nn.Module):
    """MobileNetV1 alpha=1, 224 input, 1024 pooled features. Random weights."""
    def __init__(self):
        super().__init__()
        layers = [
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, eps=1e-3, momentum=0.001),
            nn.ReLU6(inplace=True),
        ]
        specs = [
            (64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
            (512, 2), *[(512, 1)] * 5, (1024, 2), (1024, 1),
        ]
        cin = 32
        for cout, stride in specs:
            layers.append(DepthwiseSeparable(cin, cout, stride))
            cin = cout
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class OriginalENETBranch(nn.Sequential):
    """Keras legacy head: 1024 -> 512 ReLU -> drop -> 512 ReLU -> drop -> 3 logits."""
    def __init__(self, in_features=1024):
        super().__init__(
            nn.Linear(in_features, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, 3),
        )


class LegacyENET(nn.Module):
    def __init__(self, num_signs=7, pretrained="imagenet"):
        super().__init__()
        if num_signs not in (4, 7):
            raise ValueError("num_signs must be 4 or 7")
        if pretrained == "imagenet":
            try:
                import timm
            except ImportError as e:
                raise RuntimeError(
                    "ImageNet-pretrained MobileNetV1 needs 'timm' inside your SIF. "
                    "Install timm in an accessible container environment, or use "
                    "--weights random for a NON-pretrained smoke test."
                ) from e
            try:
                self.backbone = timm.create_model(
                    "mobilenetv1_100", pretrained=True, num_classes=0,
                    global_pool="avg"
                )
            except Exception as e:
                raise RuntimeError(
                    "Failed to load timm MobileNetV1 ImageNet weights. "
                    "Check the timm version, pretrained weight availability and network/cache. "
                    "Do not silently substitute random weights."
                ) from e
        elif pretrained == "random":
            self.backbone = MobileNetV1FromScratch()
        else:
            raise ValueError("pretrained must be imagenet or random")
        self.branches = nn.ModuleList([OriginalENETBranch() for _ in range(num_signs)])
        self.num_signs = num_signs
        self.pretrained = pretrained

    def forward(self, x):
        z = self.backbone(x)
        return torch.stack([branch(z) for branch in self.branches], dim=1)

    @torch.no_grad()
    def apply_keras_maxnorm(self, maxnorm=3.0):
        """Keras max_norm(3) constraints on dense kernel columns and entire bias vector.

        Torch Linear stores kernel as (out_features, in_features): one row per
        Keras output column.
        """
        for branch in self.branches:
            for layer in branch.modules():
                if isinstance(layer, nn.Linear):
                    w = layer.weight
                    norms = w.norm(p=2, dim=1, keepdim=True)
                    w.mul_((maxnorm / norms.clamp(min=1e-12)).clamp(max=1))
                    if layer.bias is not None:
                        bnorm = layer.bias.norm(p=2)
                        layer.bias.mul_((maxnorm / bnorm.clamp(min=1e-12)).clamp(max=1))


def ordinal_targets(signs):
    """For sign severity 0..3, three thresholds [y>0,y>1,y>2]."""
    return (signs.long().unsqueeze(-1) > torch.arange(3, device=signs.device)).float()


def ordinal_categorical(logits):
    """Exact probability-chain interpretation used in the original ENET helper.

    The three sigmoid outputs are CONDITIONAL continuation probabilities; they
    are not independent marginal P(y>threshold). Result has four probabilities.
    """
    p1, p2, p3 = torch.sigmoid(logits).unbind(dim=-1)
    return torch.stack([1-p1, p1*(1-p2), p1*p2*(1-p3), p1*p2*p3], dim=-1)
