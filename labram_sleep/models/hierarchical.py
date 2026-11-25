"""Four-level hierarchical decision head (Phase 5b).

Wake vs Sleep -> NREM vs REM -> Light vs Deep (N3) -> N1 vs N2.
The transformer backbone is unchanged, so attention extraction works exactly as for the flat model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.registry import register_model

from .labram import NeuralTransformer, _labram_base

IGNORE = -100
LEVEL_WEIGHTS = (1.0, 0.3, 0.2, 0.1)  # level 1 (Wake gate) dominates; deeper levels contribute less


class HierarchicalHead(nn.Module):
    def __init__(self, embed_dim=200):
        super().__init__()
        self.level1 = nn.Linear(embed_dim, 2)  # Wake(0) / Sleep(1)
        self.level2 = nn.Linear(embed_dim, 2)  # NREM(0) / REM(1)
        self.level3 = nn.Linear(embed_dim, 2)  # Light(0) / Deep N3(1)
        self.level4 = nn.Linear(embed_dim, 2)  # N1(0) / N2(1)

    def forward(self, feats):
        return {f"level{i}": getattr(self, f"level{i}")(feats) for i in range(1, 5)}


def hierarchical_targets(targets):
    """Map 5-class labels to the 4 binary decisions; samples that never reach a level get IGNORE."""
    ignore = torch.full_like(targets, IGNORE)
    y1 = (targets != 0).long()
    y2 = torch.where(targets == 0, ignore, (targets == 4).long())
    y3 = torch.where((targets == 0) | (targets == 4), ignore, (targets == 3).long())
    y4 = torch.where((targets == 0) | (targets == 3) | (targets == 4), ignore, (targets == 2).long())
    return y1, y2, y3, y4


def hierarchical_loss(outputs, targets):
    total = 0.0
    for level, (y, w) in enumerate(zip(hierarchical_targets(targets), LEVEL_WEIGHTS), start=1):
        if (y != IGNORE).any():  # avoid NaN when a level has no valid sample in the batch
            total = total + w * F.cross_entropy(outputs[f"level{level}"], y, ignore_index=IGNORE)
    return total


@torch.no_grad()
def hierarchical_predict(outputs):
    """Hard top-down decoding: a sample misrouted at one level never reaches the levels below (error cascading)."""
    p1, p2, p3, p4 = (outputs[f"level{i}"].argmax(dim=1) for i in range(1, 5))
    pred = torch.where(p4 == 0, torch.ones_like(p1), torch.full_like(p1, 2))  # N1 / N2
    pred = torch.where(p3 == 1, torch.full_like(p1, 3), pred)                # N3
    pred = torch.where(p2 == 1, torch.full_like(p1, 4), pred)                # REM
    pred = torch.where(p1 == 0, torch.zeros_like(p1), pred)                  # Wake
    return pred


class NeuralTransformerHierarchical(NeuralTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hier_head = HierarchicalHead(embed_dim=self.embed_dim)

    def forward(self, x, input_chans=None, **kwargs):
        return self.hier_head(self.forward_features(x, input_chans))


@register_model
def labram_base_patch200_200_hierarchical(pretrained=False, **kwargs):
    kwargs.pop("pretrained_cfg", None)
    kwargs.pop("pretrained_cfg_overlay", None)
    return NeuralTransformerHierarchical(**_labram_base(**kwargs))
