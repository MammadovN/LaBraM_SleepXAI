"""Project-wide constants: sleep stages and the transformer token layout.

Dataset parameters (channels, sampling rate, labels, ...) live in configs/sleepedf.yaml."""

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
NUM_CLASSES = len(STAGE_NAMES)

PATCH_SIZE = 200             # LaBraM patch length in samples (1 s at the 200 Hz pretraining rate)

# Token layout of a C-channel model: [CLS | n_patches tokens of channel 0 | ... | channel C-1].
# TemporalConv flattens (channel, patch) channel-major, so every channel occupies a contiguous block
# (final protocol: 2 channels x 30 patches + CLS = 61 tokens).


def channel_token_slices(n_channels, n_patches):
    """Return one slice per channel pointing at that channel's patch tokens (CLS excluded)."""
    return [slice(1 + c * n_patches, 1 + (c + 1) * n_patches) for c in range(n_channels)]
