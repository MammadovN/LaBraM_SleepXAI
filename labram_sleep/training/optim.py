"""AdamW with layer-wise learning-rate decay and a warm-up + cosine schedule (BEiT/LaBraM recipe)."""
import math

import numpy as np
import torch


def layer_id_for_param(name, num_layers):
    """0 = embeddings, 1..L = transformer blocks, L+1 = head/norms. Works for LoRA-wrapped names too."""
    if name in ("cls_token", "mask_token", "pos_embed") or name.startswith("patch_embed"):
        return 0
    if "blocks." in name:
        return int(name.split("blocks.", 1)[1].split(".")[0]) + 1
    return num_layers + 1


def param_groups(model, weight_decay, layer_decay):
    """Split trainable parameters into (layer, decay/no_decay) groups, each with its own lr_scale.

    lr_scale(layer) = layer_decay ** (num_layers + 1 - layer): the head keeps the full LR,
    lower blocks get geometrically smaller LRs. layer_decay >= 1.0 disables the decay.
    """
    num_layers = model.get_num_layers()
    skip = model.no_weight_decay()
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim <= 1 or name.endswith(".bias") or name in skip
        lid = layer_id_for_param(name, num_layers) if layer_decay < 1.0 else 0
        scale = layer_decay ** (num_layers + 1 - lid) if layer_decay < 1.0 else 1.0
        key = f"layer_{lid}_{'no_decay' if no_decay else 'decay'}"
        g = groups.setdefault(key, {"params": [], "weight_decay": 0.0 if no_decay else weight_decay,
                                    "lr_scale": scale})
        g["params"].append(p)
    return list(groups.values())


def create_optimizer(model, lr, weight_decay=0.05, layer_decay=0.9, eps=1e-8):
    return torch.optim.AdamW(param_groups(model, weight_decay, layer_decay), lr=lr, eps=eps, weight_decay=0.0)


def cosine_schedule(base_value, final_value, epochs, steps_per_epoch, warmup_epochs=0, warmup_start=0.0):
    """Per-step values: linear warm-up then half-cosine down to final_value."""
    warmup_iters = warmup_epochs * steps_per_epoch
    warmup = np.linspace(warmup_start, base_value, warmup_iters) if warmup_iters > 0 else np.array([])
    iters = np.arange(epochs * steps_per_epoch - warmup_iters)
    cosine = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(math.pi * iters / len(iters)))
    return np.concatenate((warmup, cosine))
