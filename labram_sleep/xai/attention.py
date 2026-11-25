"""From transformer attention to functional-connectivity graphs (the XAI part of the thesis).

Each 30 s epoch gives, per block, a post-softmax attention tensor [heads, T, T] over the tokens
[CLS | Fpz-Cz patches | Pz-Oz patches] (T = 61 with 30 patches per channel). Heads are averaged into A [T, T]
and A is turned into a
weighted graph W by one of the construction rules below (Phase 7 compared them):

  symmetrized  W = (A + Aᵀ) / 2           thesis method (default)
  directed     W = A                       no symmetrisation
  gram         W = minmax(A·Aᵀ)            similarity of attention profiles
  hidden_gram  W = minmax(H·Hᵀ)            legacy pre-Phase-0 behaviour: H = output of the attention
                                           module ([T, 200] hidden state), NOT attention weights
"""
import numpy as np
import torch

from ..constants import channel_token_slices

GRAPH_MODES = ("symmetrized", "directed", "gram", "hidden_gram")


def _minmax(W):
    lo, hi = W.min(), W.max()
    return (W - lo) / (hi - lo) if hi > lo else W


def build_graph(A, mode="symmetrized", H=None):
    if mode == "symmetrized":
        return 0.5 * (A + A.T)
    if mode == "directed":
        return A.copy()
    if mode == "gram":
        return _minmax(A @ A.T)
    if mode == "hidden_gram":
        if H is None:
            raise ValueError("hidden_gram needs the hidden state H")
        return _minmax(H @ H.T)
    raise ValueError(f"unknown graph mode '{mode}'")


class AttentionExtractor:
    """Runs the model once per batch and returns head-averaged attention for the requested layers."""

    def __init__(self, model, layers=(11,), heads=None, need_hidden=False, input_chans=None):
        self.model, self.layers, self.input_chans = model, tuple(layers), input_chans
        self.heads = slice(*heads) if heads else slice(None)
        self._hidden = {}
        self._hooks = []
        if need_hidden:
            for L in self.layers:
                self._hooks.append(model.blocks[L].attn.register_forward_hook(self._hook(L)))

    def _hook(self, layer):
        def fn(_module, _inp, out):
            self._hidden[layer] = out.detach().float().cpu().numpy()
        return fn

    @torch.no_grad()
    def __call__(self, x):
        """x: [B, channels, patches, 200] -> {layer: A [B, T, T]}, {layer: H [B, T, D]} (if hooked)."""
        self._hidden.clear()
        # get_attention_maps calls each attention module twice (weights, then the normal forward);
        # the hook keeps the last call, i.e. the hidden state.
        maps = self.model.get_attention_maps(x, input_chans=self.input_chans)
        A ={L: maps[L][:, self.heads].float().mean(1).cpu().numpy() for L in self.layers}
        return A, dict(self._hidden)

    def close(self):
        for h in self._hooks:
            h.remove()


def regional_attention(A, n_channels, n_patches):
    """Mean attention within/between the two channel blocks of a [T, T] matrix (Phase 3).

    Rows attend to columns, so A[F, O] is how much frontal tokens attend to occipital tokens.
    """
    if n_channels != 2:
        return {}
    F, O = channel_token_slices(n_channels, n_patches)
    f2o, o2f = A[F, O].mean(), A[O, F].mean()
    return {
        "frontal_self": A[F, F].mean(),
        "occipital_self": A[O, O].mean(),
        "frontal_to_occipital": f2o,
        "occipital_to_frontal": o2f,
        "asymmetry_index": (f2o - o2f) / (f2o + o2f + 1e-10),
    }
