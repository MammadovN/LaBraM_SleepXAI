"""LaBraM NeuralTransformer adapted for 30 s Sleep-EDF epochs.

Derived from the official LaBraM implementation (Jiang et al., ICLR 2024,
https://github.com/935963004/LaBraM). Changes relative to the original fine-tuning model:
  * the temporal embedding table holds 64 positions (the pretrained one holds 16),
    so a full 30 s epoch (30 patches of 200 samples at 200 Hz) fits;
  * `get_attention_maps()` returns the post-softmax attention of every block,
    which is the input of the attention-graph (XAI) analysis.
Parameter names are unchanged so all thesis checkpoints load with strict=True.
"""
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import drop_path, trunc_normal_
from timm.models.registry import register_model


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self):
        return f"p={self.drop_prob}"


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=None, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        all_head_dim = head_dim * num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.q_norm = qk_norm(head_dim) if qk_norm is not None else None
        self.k_norm = qk_norm(head_dim) if qk_norm is not None else None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, return_attention=False):
        B, N, _ = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)

        if self.q_norm is not None:
            q = self.q_norm(q).type_as(v)
        if self.k_norm is not None:
            k = self.k_norm(k).type_as(v)

        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        if return_attention:
            return attn  # [B, heads, N, N], post-softmax, before dropout

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_norm=None, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., init_values=None, act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

        if init_values is not None and init_values > 0:
            self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
            self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(self, x, return_attention=False):
        if return_attention:
            return self.attn(self.norm1(x), return_attention=True)
        if self.gamma_1 is None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class TemporalConv(nn.Module):
    """Patch encoder: [B, channels, patches, 200] -> [B, channels*patches, 200] (channel-major order)."""

    def __init__(self, in_chans=1, out_chans=8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chans, out_chans, kernel_size=(1, 15), stride=(1, 8), padding=(0, 7))
        self.gelu1 = nn.GELU()
        self.norm1 = nn.GroupNorm(4, out_chans)
        self.conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.gelu2 = nn.GELU()
        self.norm2 = nn.GroupNorm(4, out_chans)
        self.conv3 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out_chans)
        self.gelu3 = nn.GELU()

    def forward(self, x):
        x = rearrange(x, "B N A T -> B (N A) T").unsqueeze(1)
        x = self.gelu1(self.norm1(self.conv1(x)))
        x = self.gelu2(self.norm2(self.conv2(x)))
        x = self.gelu3(self.norm3(self.conv3(x)))
        return rearrange(x, "B C NA T -> B NA (T C)")


class NeuralTransformer(nn.Module):
    def __init__(self, patch_size=200, out_chans=8, num_classes=5, embed_dim=200, depth=12, num_heads=10,
                 mlp_ratio=4., qkv_bias=False, qk_norm=None, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, init_values=None, use_abs_pos_emb=False,
                 use_mean_pooling=True, max_time_patches=64, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.patch_embed = TemporalConv(out_chans=out_chans)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Spatial (electrode) embedding of the pretrained model: 128 electrode slots + CLS
        # (slot indices: labram_sleep.models.electrodes.input_chans).
        self.pos_embed = nn.Parameter(torch.zeros(1, 128 + 1, embed_dim)) if use_abs_pos_emb else None
        self.time_embed = nn.Parameter(torch.zeros(1, max_time_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = drop_path_rate
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_norm=qk_norm,
                  qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr,
                  norm_layer=norm_layer, init_values=init_values)
            for _ in range(depth)])

        self.norm = nn.Identity() if use_mean_pooling else norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.time_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        if isinstance(self.head, nn.Linear):
            trunc_normal_(self.head.weight, std=.02)
        self.apply(self._init_weights)
        self._rescale_init()

    def _rescale_init(self):
        for layer_id, layer in enumerate(self.blocks, start=1):
            layer.attn.proj.weight.data.div_(math.sqrt(2.0 * layer_id))
            layer.mlp.fc2.weight.data.div_(math.sqrt(2.0 * layer_id))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "time_embed"}

    def _embed(self, x, input_chans=None):
        """Patch-encode the signal and add CLS / spatial / temporal embeddings. x: [B, channels, patches, 200]."""
        batch_size, n_chans, n_patches, _ = x.shape
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(batch_size, -1, -1), x), dim=1)

        if self.pos_embed is not None:
            if input_chans is None or len(input_chans) != n_chans + 1:
                raise ValueError(f"the spatial embedding needs input_chans = [CLS] + one slot per channel "
                                 f"({n_chans} channels), got {input_chans}")
            pos = self.pos_embed[:, input_chans]
            chan_pos = pos[:, 1:, :].unsqueeze(2).expand(batch_size, -1, n_patches, -1).flatten(1, 2)
            x = x + torch.cat((pos[:, :1, :].expand(batch_size, -1, -1), chan_pos), dim=1)

        time_embed = self.time_embed[:, :n_patches, :].unsqueeze(1).expand(batch_size, n_chans, -1, -1).flatten(1, 2)
        x[:, 1:, :] += time_embed
        return self.pos_drop(x)

    def forward_features(self, x, input_chans=None):
        x = self._embed(x, input_chans)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if self.fc_norm is not None:
            return self.fc_norm(x[:, 1:, :].mean(1))  # mean pooling over patch tokens
        return x[:, 0]

    def forward(self, x, input_chans=None, **kwargs):
        return self.head(self.forward_features(x, input_chans))

    @torch.no_grad()
    def get_attention_maps(self, x, input_chans=None):
        """Post-softmax attention of every block: list (len=depth) of [B, heads, tokens, tokens]."""
        x = self._embed(x, input_chans)
        maps = []
        for blk in self.blocks:
            maps.append(blk(x, return_attention=True))
            x = blk(x)
        return maps


def _labram_base(**kwargs):
    return dict(patch_size=200, embed_dim=200, depth=12, num_heads=10, mlp_ratio=4,
                qk_norm=partial(nn.LayerNorm, eps=1e-6), norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


@register_model
def labram_base_patch200_200(pretrained=False, **kwargs):
    kwargs.pop("pretrained_cfg", None)
    kwargs.pop("pretrained_cfg_overlay", None)
    return NeuralTransformer(**_labram_base(**kwargs))
