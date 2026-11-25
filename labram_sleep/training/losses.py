"""Loss functions compared in Phase 4."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.loss import LabelSmoothingCrossEntropy

# Penalty for confusing stage i with stage j (rows = true, cols = predicted), order W, N1, N2, N3, REM.
STAGE_DISTANCE = torch.tensor([
    [0.0, 1.5, 2.5, 4.0, 2.0],
    [1.5, 0.0, 1.0, 2.5, 2.0],
    [2.5, 1.0, 0.0, 1.5, 2.0],
    [4.0, 2.5, 1.5, 0.0, 3.0],
    [2.0, 2.0, 2.0, 3.0, 0.0],
])


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): down-weights well-classified epochs by (1 - p_t)^gamma."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()


class FocalHierarchicalLoss(FocalLoss):
    """Focal loss scaled by (1 + distance(true, predicted)) – clinically distant mistakes cost more."""

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        focal = (1 - torch.exp(-ce)) ** self.gamma * ce
        penalty = STAGE_DISTANCE.to(logits.device)[targets, logits.argmax(dim=1)]
        return (focal * (1.0 + penalty)).mean()


def sqrt_inverse_frequency_weights(class_counts):
    w = 1.0 / np.sqrt(np.maximum(np.asarray(class_counts, dtype=np.float64), 1))
    return torch.tensor(w / w.sum() * len(w), dtype=torch.float32)


def inverse_frequency_weights(class_counts):
    """Class weights proportional to 1 / count, scaled to mean 1."""
    w = 1.0 / np.maximum(np.asarray(class_counts, dtype=np.float64), 1)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def build_criterion(name, smoothing=0.1, class_counts=None):
    """name: 'ce' (label-smoothed CE, thesis default) | 'weighted_ce' | 'focal' | 'focal_hier'."""
    if name == "ce":
        return LabelSmoothingCrossEntropy(smoothing=smoothing) if smoothing > 0 else nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=sqrt_inverse_frequency_weights(class_counts))
    if name == "focal":
        return FocalLoss(gamma=2.0)
    if name == "focal_hier":
        return FocalHierarchicalLoss(gamma=2.0)
    raise ValueError(f"unknown loss '{name}'")
