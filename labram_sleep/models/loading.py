"""Model construction and checkpoint loading.

Two loading paths exist and they must not be confused:

1. `load_pretrained_labram()` – initialise a fresh model from the released foundation weights
   (`labram-base.pth`). That file stores the student encoder under the prefix `student.` and a
   16-position temporal embedding. The original thesis scripts passed the raw state dict to a
   non-strict loader, so no key matched and *nothing* was loaded.
   This function strips the prefix, resizes `time_embed` and reports exactly what was loaded.

2. `load_finetuned_model()` – rebuild a model trained by `scripts/02_finetune.py` (or by the original
   thesis code) using the architecture flags stored inside the checkpoint, then load strictly.
"""
import torch
import torch.nn.functional as F
from timm.models import create_model

from . import labram, hierarchical  # noqa: F401  (registers the timm model names)
from ..constants import NUM_CLASSES


def build_model(model_name="labram_base_patch200_200", num_classes=NUM_CLASSES, qkv_bias=True,
                abs_pos_emb=False, layer_scale_init_value=0.1, drop=0.0, attn_drop=0.0, drop_path=0.0):
    return create_model(model_name, pretrained=False, num_classes=num_classes, qkv_bias=qkv_bias,
                        use_abs_pos_emb=abs_pos_emb, init_values=layer_scale_init_value,
                        drop_rate=drop, attn_drop_rate=attn_drop, drop_path_rate=drop_path,
                        use_mean_pooling=True)


def _torch_load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _resize_time_embed(src, n_target):
    """[1, n_src, D] -> [1, n_target, D] by linear interpolation along the patch axis."""
    if src.shape[1] == n_target:
        return src
    return F.interpolate(src.permute(0, 2, 1), size=n_target, mode="linear", align_corners=True).permute(0, 2, 1)


def load_pretrained_labram(model, path, verbose=True, time_patches=None, time_embed=None):
    """Load LaBraM foundation weights into `model`. Returns (loaded_keys, missing_keys).

    The pretrained temporal embedding has 16 positions (16 s at 200 Hz); our model has 64 slots of which
    the first `n_patches` (30 for a 30 s epoch at 200 Hz) are used.
      time_patches=None : stretch the 16 positions over all 64 slots;
                          the 30 used slots then cover the first ~7.5 pretrained positions.
      time_patches=N    : stretch the 16 positions over the N used slots; unused slots keep their init.
    time_embed (final protocol, overrides the above; needs time_patches = patches per epoch):
      "copy"        : the 16 pretrained positions go to slots 0-15 unchanged (1 s each, as pretrained);
                      slots 16..N-1 keep their random init and are learned during fine-tuning;
      "interpolate" : the 16 positions are linearly stretched over the N used slots.
    """
    ckpt = _torch_load(path)
    state = ckpt.get("model", ckpt)
    if any(k.startswith("student.") for k in state):
        state = {k[len("student."):]: v for k, v in state.items() if k.startswith("student.")}

    own = model.state_dict()
    if time_embed is not None:
        if time_embed not in ("copy", "interpolate") or not time_patches:
            raise ValueError("time_embed must be 'copy' or 'interpolate' and needs time_patches")
        src, te = state["time_embed"], own["time_embed"].clone()
        if time_embed == "copy":
            n = min(src.shape[1], time_patches)
            te[:, :n] = src[:, :n]
        else:
            te[:, :time_patches] = _resize_time_embed(src, time_patches)
        state["time_embed"] = te
    elif "time_embed" in state and "time_embed" in own:
        if time_patches:
            te = own["time_embed"].clone()
            te[:, :time_patches] = _resize_time_embed(state["time_embed"], time_patches)
            state["time_embed"] = te
        else:
            state["time_embed"] = _resize_time_embed(state["time_embed"], own["time_embed"].shape[1])

    loadable = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    skipped = sorted(k for k in state if k not in loadable)
    missing = sorted(k for k in own if k not in loadable)
    model.load_state_dict(loadable, strict=False)

    if not loadable:
        raise RuntimeError(f"No parameter of {path} matches the model - refusing to continue silently.")
    if verbose:
        print(f"--> Pretrained LaBraM weights: {len(loadable)}/{len(own)} tensors loaded from {path}")
        print(f"    not in checkpoint (trained from scratch): {missing}")
        print(f"    in checkpoint but unused: {skipped}")
    return sorted(loadable), missing


def checkpoint_args(ckpt):
    """Architecture flags saved by the training script (argparse Namespace or dict)."""
    args = ckpt.get("args")
    if args is None:
        return {}
    return vars(args) if not isinstance(args, dict) else args


def load_finetuned_model(path, device="cpu", model_name=None):
    """Rebuild a fine-tuned model with the exact architecture it was trained with and load it strictly."""
    ckpt = _torch_load(path)
    a = checkpoint_args(ckpt)
    state = ckpt["model"]
    if model_name is None:
        model_name = a.get("model") or ("labram_base_patch200_200_hierarchical"
                                        if any(k.startswith("hier_head.") for k in state)
                                        else "labram_base_patch200_200")
    model = build_model(
        model_name=model_name,
        num_classes=a.get("nb_classes", NUM_CLASSES),
        qkv_bias=any(k.endswith("attn.q_bias") for k in state),
        abs_pos_emb="pos_embed" in state,
        layer_scale_init_value=0.1 if any(k.endswith("gamma_1") for k in state) else 0.0,
    )
    if any(".qkv.lora_A" in k for k in state):
        from .lora import inject_lora
        inject_lora(model, r=state[next(k for k in state if k.endswith("lora_A"))].shape[0],
                    alpha=a.get("lora_alpha", 16))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), a
