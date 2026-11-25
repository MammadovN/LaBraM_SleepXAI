"""Step 8 – Phase 8 (corrected): how does the attention graph relate to signal-level connectivity?

Per test epoch (random subset per stage):
  1. cross-channel PLV of every time patch  vs  attention between the two co-temporal tokens
     (mean of A[F_t, O_t] and A[O_t, F_t]), Spearman over the patches;
  2. spectral-similarity graph (band-power profile correlation, 76x76)  vs  attention graph W[1:, 1:],
     Spearman over the upper triangle.
Reports the distribution of per-epoch rho, a Wilcoxon signed-rank test against 0, and per-stage means.

Example
  python scripts/08_biological_validation.py --checkpoint runs/edf78_seed7/checkpoint-best.pth \
      --data_path data/sleepedf --output_dir runs/edf78_seed7/biological
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon

import _common
from labram_sleep.constants import STAGE_NAMES, channel_token_slices
from labram_sleep.data import SleepEDFDataset, to_patches
from labram_sleep.models import load_finetuned_model
from labram_sleep.xai import AttentionExtractor, build_graph
from labram_sleep.xai.biological import cross_channel_plv, spectral_similarity_graph, upper_spearman


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split_key", default=None,
                   help="experiment in <data_path>/splits.json; default: the one the checkpoint was trained on")
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--per_stage", type=int, default=200, help="epochs sampled per stage")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = _common.get_device(a.device)

    model, train_args = load_finetuned_model(a.checkpoint, device)
    ds = SleepEDFDataset(a.data_path, a.split_key or train_args["split_key"], "test",
                         normalization=train_args["normalization"], channels=train_args.get("channels"))
    rng = np.random.default_rng(a.seed)
    labels = ds.labels
    chosen = np.concatenate([rng.choice(np.where(labels == s)[0], min(a.per_stage, (labels == s).sum()), replace=False)
                             for s in range(5)])
    extractor = AttentionExtractor(model, layers=[a.layer], input_chans=train_args.get("input_chans"))
    F, O = channel_token_slices(2, ds.n_patches)

    rows = []
    for i in chosen:
        x, y = ds[int(i)]
        A = extractor(to_patches(x.unsqueeze(0).to(device)))[0][a.layer][0]
        sig = x.numpy()
        plv = cross_channel_plv(sig, ds.sfreq)
        cross_attn = 0.5 * (np.diag(A[F, O]) + np.diag(A[O, F]))
        rho_plv = spearmanr(plv, cross_attn)[0]
        rho_spec, _ = upper_spearman(build_graph(A)[1:, 1:], spectral_similarity_graph(sig, ds.sfreq))
        rows.append({"index": int(i), "sleep_stage": y, "rho_plv_vs_cross_attention": rho_plv,
                     "rho_spectral_vs_attention": rho_spec})

    df = pd.DataFrame(rows)
    df.to_csv(out / "biological_per_epoch.csv", index=False)
    lines = [f"{len(df)} test epochs ({a.per_stage} per stage), layer {a.layer}", ""]
    for col in ("rho_plv_vs_cross_attention", "rho_spectral_vs_attention"):
        v = df[col].dropna()
        stat, pv = wilcoxon(v)
        lines.append(f"{col}: median {v.median():.4f}, mean {v.mean():.4f} ± {v.std():.4f}, "
                     f"Wilcoxon vs 0 p = {pv:.3g}")
        lines.append("   per stage: " + ", ".join(
            f"{STAGE_NAMES[s]} {df.loc[df.sleep_stage == s, col].mean():.3f}" for s in range(5)))
    _common.write_text("\n".join(lines), out / "biological_report.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
