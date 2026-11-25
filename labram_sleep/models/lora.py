"""Low-rank adaptation of the attention qkv projections (Phase 5a).

Self-contained (no `peft` dependency). Two details matter here:
  * `Attention.forward` does not call `self.qkv(x)`; it calls `F.linear(x, self.qkv.weight, bias)`.
    A `peft` LoRA wrapper is therefore bypassed entirely. `LoRALinear.weight` returns the merged
    weight W + (alpha/r)·B·A, so the adapter is active on that code path.
  * Parameter names stay `blocks.N.attn.qkv...`, so layer-wise LR decay places LoRA weights
    at the correct depth.
"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features, self.out_features = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))  # zero init: starts as the base model
        self.scale = alpha / r

    @property
    def weight(self):
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.base.bias)


def inject_lora(model, r=8, alpha=16, trainable=("head", "fc_norm")):
    """Freeze the backbone, wrap every block's qkv with LoRA and keep the classifier trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for block in model.blocks:
        block.attn.qkv = LoRALinear(block.attn.qkv, r=r, alpha=alpha)
    for name, p in model.named_parameters():
        if "lora_" in name or name.split(".")[0] in trainable:
            p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"--> LoRA injected (r={r}, alpha={alpha}): trainable {n_train:,} / {n_total:,} "
          f"({100 * n_train / n_total:.2f}%)")
    return model
