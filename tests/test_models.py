import functools
import importlib.util
import sys

import pytest
import torch

from conftest import ORIGINAL_CODE, PRETRAINED, need
from labram_sleep.models import build_model, load_pretrained_labram
from labram_sleep.models.hierarchical import (IGNORE, hierarchical_loss, hierarchical_predict,
                                              hierarchical_targets)
from labram_sleep.models.lora import inject_lora


def x_random(b=3, c=2, a=30):          # 2 channels x 30 one-second patches = 61 tokens
    return torch.randn(b, c, a, 200)


# ---------------------------------------------------------------- pretrained loading (audit item 1)
@need(PRETRAINED)
def test_pretrained_weights_are_really_loaded():
    model = build_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loaded, missing = load_pretrained_labram(model, str(PRETRAINED), verbose=False)
    base = torch.load(PRETRAINED, map_location="cpu", weights_only=False)["model"]
    sd = model.state_dict()
    assert len(loaded) == 218
    assert set(missing) == {f"blocks.{i}.attn.{b}_bias" for i in range(12) for b in "qv"} | {
        "fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"}
    for k in ("blocks.0.attn.qkv.weight", "blocks.11.mlp.fc2.weight", "patch_embed.conv1.weight", "cls_token"):
        assert torch.equal(sd[k], base["student." + k]), k
        assert not torch.equal(sd[k], before[k]), k


@need(PRETRAINED)
def test_time_embed_is_interpolated_not_truncated():
    model = build_model()
    load_pretrained_labram(model, str(PRETRAINED), verbose=False)
    src = torch.load(PRETRAINED, map_location="cpu", weights_only=False)["model"]["student.time_embed"]
    te = model.time_embed.detach()
    assert te.shape == (1, 64, 200)
    assert torch.allclose(te[0, 0], src[0, 0]) and torch.allclose(te[0, -1], src[0, -1])


def test_loader_refuses_unrelated_weights(tmp_path):
    p = tmp_path / "junk.pth"
    torch.save({"model": {"student.something": torch.zeros(3)}}, p)
    with pytest.raises(RuntimeError):
        load_pretrained_labram(build_model(), str(p), verbose=False)


# ---------------------------------------------------------------- equivalence with the original code
@need(ORIGINAL_CODE / "modeling_finetune.py")
def test_same_outputs_as_original_labram_code():
    """Same weights -> identical logits and attention maps as the original LaBraM fine-tuning model."""
    spec = importlib.util.spec_from_file_location("orig_mf", ORIGINAL_CODE / "modeling_finetune.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orig_mf"] = mod
    src = (ORIGINAL_CODE / "modeling_finetune.py").read_text(encoding="utf-8").replace("@register_model", "")
    exec(compile(src, "orig_mf", "exec"), mod.__dict__)
    LN = functools.partial(torch.nn.LayerNorm, eps=1e-6)
    old = mod.NeuralTransformer(patch_size=200, embed_dim=200, depth=12, num_heads=10, mlp_ratio=4, num_classes=5,
                                qkv_bias=True, use_abs_pos_emb=False, init_values=0.1, qk_norm=LN, norm_layer=LN)
    ours = build_model().eval()
    old.load_state_dict(ours.state_dict(), strict=True)
    old.eval()
    x = x_random()
    with torch.no_grad():
        assert torch.equal(ours(x), old(x))
        for a, b in zip(ours.get_attention_maps(x), old.get_attention_maps(x)):
            assert torch.equal(a, b)


# ---------------------------------------------------------------- attention / architecture properties
def test_attention_maps_are_row_stochastic():
    model = build_model().eval()
    maps = model.get_attention_maps(x_random())
    assert len(maps) == 12 and maps[0].shape == (3, 10, 61, 61)
    for A in maps:
        assert torch.allclose(A.sum(-1), torch.ones(3, 10, 61), atol=1e-5)


def test_attention_extraction_does_not_change_forward():
    model = build_model().eval()
    x = x_random()
    with torch.no_grad():
        y1 = model(x)
        model.get_attention_maps(x)
        assert torch.equal(y1, model(x))


def test_channel_swap_equivariance_without_electrode_embedding():
    """Audit item 8: with abs_pos_emb=False the model cannot tell the channels apart."""
    model = build_model().eval()
    x = x_random()
    perm = torch.cat([torch.tensor([0]), torch.arange(31, 61), torch.arange(1, 31)])
    with torch.no_grad():
        assert torch.allclose(model(x), model(x[:, [1, 0]]), atol=1e-5)
        A, As = model.get_attention_maps(x)[11], model.get_attention_maps(x[:, [1, 0]])[11]
        assert torch.allclose(A, As[:, :, perm][:, :, :, perm], atol=1e-5)


def test_electrode_embedding_breaks_the_symmetry():
    model = build_model(abs_pos_emb=True).eval()
    x = x_random()
    with torch.no_grad():
        assert not torch.allclose(model(x, input_chans=[0, 1, 2]), model(x[:, [1, 0]], input_chans=[0, 1, 2]),
                                  atol=1e-5)


def test_single_channel_inputs():
    model = build_model().eval()
    with torch.no_grad():
        assert model(x_random(c=1)).shape == (3, 5)
        assert model.get_attention_maps(x_random(c=1))[0].shape == (3, 10, 31, 31)


# ---------------------------------------------------------------- LoRA (audit item 3)
def test_lora_starts_as_base_model_and_then_changes_the_forward():
    model = build_model().eval()
    x = x_random()
    with torch.no_grad():
        y0 = model(x)
        A0 = model.get_attention_maps(x)[5]
    inject_lora(model, r=4, alpha=8)
    with torch.no_grad():
        assert torch.allclose(model(x), y0, atol=1e-6)        # B = 0 at init
        # random B (a constant B would only shift q and k uniformly, which the q/k LayerNorm removes)
        model.blocks[5].attn.qkv.lora_B.copy_(torch.randn_like(model.blocks[5].attn.qkv.lora_B) * 0.05)
        # adapter is on the real code path: the attention of the adapted block and the logits change
        assert (model.get_attention_maps(x)[5] - A0).abs().max() > 1e-3
        assert not torch.equal(model(x), y0)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n or n.startswith(("head.", "fc_norm.")) for n in trainable)


# ---------------------------------------------------------------- hierarchical head
def test_hierarchical_targets_and_decoding():
    y = torch.tensor([0, 1, 2, 3, 4])
    y1, y2, y3, y4 = hierarchical_targets(y)
    assert y1.tolist() == [0, 1, 1, 1, 1]
    assert y2.tolist() == [IGNORE, 0, 0, 0, 1]
    assert y3.tolist() == [IGNORE, 0, 0, 1, IGNORE]
    assert y4.tolist() == [IGNORE, 0, 1, IGNORE, IGNORE]
    # perfect logits for every level must decode back to the labels
    def onehot(t):
        t = t.clamp(min=0)
        return torch.nn.functional.one_hot(t, 2).float() * 10
    out = {f"level{i}": onehot(t) for i, t in enumerate((y1, y2, y3, y4), start=1)}
    assert hierarchical_predict(out).tolist() == y.tolist()


def test_hierarchical_loss_is_finite_when_levels_are_empty():
    out = {f"level{i}": torch.randn(4, 2, requires_grad=True) for i in range(1, 5)}
    loss = hierarchical_loss(out, torch.zeros(4, dtype=torch.long))  # only Wake: levels 2-4 empty
    assert torch.isfinite(loss)
    loss.backward()


@need(PRETRAINED)
def test_time_embed_fit_to_used_patches():
    model = build_model()
    init_tail = model.time_embed.detach()[0, 30:].clone()
    load_pretrained_labram(model, str(PRETRAINED), verbose=False, time_patches=30)
    src = torch.load(PRETRAINED, map_location="cpu", weights_only=False)["model"]["student.time_embed"]
    te = model.time_embed.detach()
    assert torch.allclose(te[0, 0], src[0, 0]) and torch.allclose(te[0, 29], src[0, -1])  # 16 -> 30 used slots
    assert torch.equal(te[0, 30:], init_tail)                                               # unused slots untouched


# ---------------------------------------------------------------- final configuration (stage 1 of the plan)
def test_electrode_slots_follow_the_official_labram_list():
    from labram_sleep.models.electrodes import STANDARD_1020, input_chans
    assert len(STANDARD_1020) == 136 and input_chans(["FPZ", "PZ"]) == [0, 2, 64]
    with pytest.raises(ValueError):
        input_chans(["FPZ-CZ"])


def test_spatial_embedding_requires_input_chans():
    model = build_model(qkv_bias=False, abs_pos_emb=True).eval()
    with torch.no_grad():
        assert model(x_random(), input_chans=[0, 2, 64]).shape == (3, 5)
        with pytest.raises(ValueError):
            model(x_random())                       # no silent fallback to the first electrode slots
        with pytest.raises(ValueError):
            model(x_random(), input_chans=[0, 2])   # one slot per channel


def test_swapping_data_and_electrodes_together_is_exactly_equivariant():
    model = build_model(qkv_bias=False, abs_pos_emb=True).eval()
    x = x_random()
    with torch.no_grad():
        y = model(x, input_chans=[0, 2, 64])
        assert torch.allclose(y, model(x[:, [1, 0]], input_chans=[0, 64, 2]), atol=1e-5)      # identity
        assert not torch.allclose(y, model(x[:, [1, 0]], input_chans=[0, 2, 64]), atol=1e-5)  # data only


@need(PRETRAINED)
@pytest.mark.parametrize("mode", ["copy", "interpolate"])
def test_final_loading_219_of_223_and_time_embed_modes(mode):
    model = build_model(qkv_bias=False, abs_pos_emb=True)
    init = model.time_embed.detach().clone()
    loaded, missing = load_pretrained_labram(model, str(PRETRAINED), verbose=False, time_patches=30, time_embed=mode)
    assert len(loaded) == 219 and len(model.state_dict()) == 223
    assert set(missing) == {"fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"}
    src = torch.load(PRETRAINED, map_location="cpu", weights_only=False)["model"]["student.time_embed"][0]
    te = model.time_embed.detach()[0]
    if mode == "copy":
        assert torch.equal(te[:16], src) and torch.equal(te[16:], init[0, 16:])
    else:
        assert torch.allclose(te[0], src[0]) and torch.allclose(te[29], src[-1]) and torch.equal(te[30:], init[0, 30:])
