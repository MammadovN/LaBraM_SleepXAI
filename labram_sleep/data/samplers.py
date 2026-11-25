"""Training-set samplers for the class-imbalance experiments (Phase 4 and the final model)."""
import numpy as np
import torch
from torch.utils.data import RandomSampler, WeightedRandomSampler

# Final configuration (Kod/LaBraM, used for the main seed-7 / seed-42 models): repeat factor per class.
OVERSAMPLE_WEIGHTS = {0: 1.0, 1: 18.0, 2: 1.0, 3: 4.0, 4: 2.0}


def build_sampler(kind, labels):
    """kind: 'random' | 'inverse_frequency' (every class equally likely per draw) |
    'oversample' (fixed per-class factors of the first protocol) | 'balanced' (inverse frequency, N1 x3)."""
    labels = np.asarray(labels)
    if kind == "random":
        return RandomSampler(range(len(labels)))
    if kind == "inverse_frequency":
        w = (1.0 / np.maximum(np.bincount(labels, minlength=5), 1))[labels]
    elif kind == "oversample":
        w = np.array([OVERSAMPLE_WEIGHTS[int(y)] for y in labels], dtype=np.float64)
    elif kind == "balanced":
        class_w = 1.0 / np.maximum(np.bincount(labels, minlength=5), 1)
        class_w[1] *= 3.0
        w = class_w[labels]
    else:
        raise ValueError(f"unknown sampler '{kind}'")
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True)
