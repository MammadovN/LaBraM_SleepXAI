"""Signal-level references for the attention graph (Phase 8, corrected).

The original Phase-8 script computed PLV between *different time patches* (e.g. Fpz-Cz at 3 s vs
Pz-Oz at 17 s). Phase locking is only defined for simultaneous signals, so that number had no
physiological meaning (and it was compared after `scipy.ndimage.zoom`-resizing the attention matrix by one node,
which shifts every node by a fraction of a patch). Two well-defined references are used instead:

  * cross-channel PLV per time patch – phase synchrony between Fpz-Cz and Pz-Oz within the same
    200-sample patch, compared with the attention the two co-temporal tokens pay each other;
  * spectral-similarity graph – Pearson correlation between the relative band-power profiles
    (delta, theta, alpha, sigma, beta) of every pair of patches, compared with W[1:, 1:].
"""
import time

import numpy as np
import torch
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import spearmanr

from ..constants import PATCH_SIZE

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30)}


def cross_channel_plv(epoch, sfreq, patch=PATCH_SIZE, band=(0.5, 30.0)):
    """epoch [2, n_patches*patch] -> PLV between the two channels inside every patch, shape [n_patches]."""
    sos = butter(4, band, btype="band", fs=sfreq, output="sos")
    phase = np.angle(hilbert(sosfiltfilt(sos, epoch, axis=-1), axis=-1))
    dphi = (phase[0] - phase[1]).reshape(-1, patch)
    return np.abs(np.exp(1j * dphi).mean(axis=1))


def band_power_profiles(epoch, sfreq, patch=PATCH_SIZE):
    """epoch [C, n_patches*patch] -> relative band power per token, shape [C*n_patches, len(BANDS)]
    in the model's token order (channel-major)."""
    C, n = epoch.shape
    segs = epoch.reshape(C, n // patch, patch).reshape(-1, patch)
    f, pxx = welch(segs, fs=sfreq, nperseg=patch, axis=-1)
    bp = np.stack([pxx[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in BANDS.values()], axis=1)
    return bp / (bp.sum(1, keepdims=True) + 1e-12)


def spectral_similarity_graph(epoch, sfreq, patch=PATCH_SIZE):
    return np.corrcoef(band_power_profiles(epoch, sfreq, patch))


def upper_spearman(W1, W2):
    iu = np.triu_indices_from(W1, k=1)
    rho, p = spearmanr(W1[iu], W2[iu])
    return float(rho), float(p)


@torch.no_grad()
def benchmark_latency(model, sample, device, n_warmup=10, n_runs=100):
    model.eval()
    sample = sample.to(device)
    for _ in range(n_warmup):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    out = {"device": str(device), "mean_ms": times.mean(), "std_ms": times.std(),
           "p95_ms": np.percentile(times, 95), "n_parameters": sum(p.numel() for p in model.parameters())}
    if device.type == "cuda":
        out["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return out
