"""Step 6 – figures and regional table from the stage-averaged connectivity matrices of step 4.

  sparsity_sweep.png       global efficiency / clustering vs. fraction of weakest edges removed
  hub_profile.png          node strength of the patch tokens per stage
  temporal_trajectory.png  node strength along the patches, frontal vs occipital channel
  regional_table.csv/.txt  frontal vs occipital sub-network strength and efficiency per stage

Spatial analyses (hub, temporal, regional) drop the CLS token: it is a learned summary token, not a
recording site, and in the stage-averaged graphs it attracts most of the strongest edges. Strength is
not normalised per stage, so the stages can be compared on one axis.

Example
  python scripts/06_network_figures.py --matrices runs/edf78_seed7/xai/stage_matrices --output_dir runs/edf78_seed7/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _common  # noqa: E402
from labram_sleep.constants import STAGE_NAMES, channel_token_slices  # noqa: E402
from labram_sleep.xai.graph_metrics import (clustering_coefficient, global_efficiency,  # noqa: E402
                                            threshold_drop_weakest, threshold_keep_top)

COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]


def load_stage_matrices(folder, layer, mode):
    mats = {}
    for s in range(5):
        f = Path(folder) / f"L{layer}_{mode}_stage{s}.npy"
        if f.exists():
            mats[s] = np.load(f)
    if not mats:
        raise FileNotFoundError(f"no L{layer}_{mode}_stage*.npy in {folder}")
    return mats


def sparsity_sweep(mats, out):
    drops = np.arange(0.1, 0.6, 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for s, W in mats.items():
        eff = [global_efficiency(threshold_drop_weakest(W, d)) for d in drops]
        clu = [clustering_coefficient(threshold_drop_weakest(W, d)) for d in drops]
        axes[0].plot(drops * 100, eff, "o-", color=COLORS[s], label=STAGE_NAMES[s])
        axes[1].plot(drops * 100, clu, "s-", color=COLORS[s], label=STAGE_NAMES[s])
    for ax, name in zip(axes, ["Global efficiency", "Weighted clustering coefficient"]):
        ax.set_xlabel("Weakest edges removed (%)")
        ax.set_ylabel(name)
        ax.grid(alpha=.4, ls=":")
        ax.legend()
    fig.suptitle("Robustness of stage-averaged attention graphs to thresholding")
    fig.tight_layout()
    fig.savefig(out / "sparsity_sweep.png", dpi=300)
    plt.close(fig)


def patch_strength(W):
    """Strength of every patch token in the graph without CLS (self-loops removed). Index 0 = token 1."""
    Wp = W[1:, 1:].copy()
    np.fill_diagonal(Wp, 0)
    return Wp.sum(axis=1)


def hub_profile(mats, n_patches, out):
    fig, ax = plt.subplots(figsize=(14, 6))
    lines = []
    for s, W in mats.items():
        d = np.concatenate([[np.nan], patch_strength(W)])  # keep token numbering (index = token id)
        ax.plot(range(len(d)), d, color=COLORS[s], lw=2, alpha=.85, label=STAGE_NAMES[s])
        top = np.argsort(d[1:])[::-1][:3] + 1
        lines.append(f"{STAGE_NAMES[s]:>5}: top hubs " + ", ".join(
            f"node {n} ({'Fpz-Cz' if n <= n_patches else 'Pz-Oz'} patch {(n - 1) % n_patches + 1})" for n in top))
    ax.axvline(n_patches + 0.5, color="k", ls="--", alpha=.5, label="channel boundary")
    ax.set_xlabel(f"Token (0 = CLS, 1-{n_patches} = Fpz-Cz patches, {n_patches + 1}-{2 * n_patches} = Pz-Oz patches)")
    ax.set_ylabel("Node strength (sum of attention weights, CLS excluded)")
    ax.set_title("Nodal strength of the attention graph per sleep stage")
    ax.grid(alpha=.4, ls=":")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "hub_profile.png", dpi=300)
    plt.close(fig)
    return lines


def temporal_trajectory(mats, n_patches, out):
    F, O = channel_token_slices(2, n_patches)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    t = np.arange(1, n_patches + 1)
    for s, W in mats.items():
        d = np.concatenate([[np.nan], patch_strength(W)])
        for ax, sl in zip(axes, (F, O)):
            ax.plot(t, d[sl], color=COLORS[s], lw=2, label=f"{STAGE_NAMES[s]} (var {np.var(d[sl]):.4f})")
    for ax, ch in zip(axes, ("Fpz-Cz (frontal)", "Pz-Oz (occipital)")):
        ax.set_title(ch)
        ax.set_xlabel("Patch index within the 30 s epoch")
        ax.grid(alpha=.4, ls=":")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Node strength (CLS excluded)")
    fig.tight_layout()
    fig.savefig(out / "temporal_trajectory.png", dpi=300)
    plt.close(fig)


def regional_table(mats, n_patches, density):
    F, O = channel_token_slices(2, n_patches)
    rows = []
    for s, W in mats.items():
        Wt = np.zeros_like(W)
        Wt[1:, 1:] = threshold_keep_top(W[1:, 1:], density)  # threshold among patch tokens only
        rows.append({"stage": STAGE_NAMES[s],
                     "frontal_strength": Wt[F, F].sum(1).mean(), "occipital_strength": Wt[O, O].sum(1).mean(),
                     "frontal_efficiency": global_efficiency(Wt[F, F]),
                     "occipital_efficiency": global_efficiency(Wt[O, O])})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrices", required=True, help="stage_matrices folder written by step 4")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--mode", default="symmetrized")
    p.add_argument("--density", type=float, default=0.15)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    mats = load_stage_matrices(a.matrices, a.layer, a.mode)
    a.n_patches = (next(iter(mats.values())).shape[0] - 1) // 2          # [CLS | 2 channels x n_patches]
    sparsity_sweep(mats, out)
    hubs = hub_profile(mats, a.n_patches, out)
    temporal_trajectory(mats, a.n_patches, out)
    reg = regional_table(mats, a.n_patches, a.density)
    reg.to_csv(out / "regional_table.csv", index=False)
    _common.write_text(f"Layer {a.layer}, graph {a.mode}, density {a.density}\n\n"
                       + reg.to_string(index=False, float_format="%.4f") + "\n\n" + "\n".join(hubs),
                       out / "regional_and_hubs.txt")


if __name__ == "__main__":
    main()
