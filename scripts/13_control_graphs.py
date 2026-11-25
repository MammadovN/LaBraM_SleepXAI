"""Control experiment: are the stage-dependent graph patterns learned, or already present in the signal?

Graph sources, all built the same way on the patch tokens (CLS dropped, strongest 15 % of edges kept):
  random:<seed>   untrained network (random initialisation)  -> architecture + signal, nothing learned
  pretrained      LaBraM foundation weights, no fine-tuning   -> what pretraining alone provides
  ckpt:<path>     a fine-tuned checkpoint                     -> the thesis models
  signal          correlation of relative band-power profiles between patches (negative values set to 0)
                                                              -> no model at all, pure signal similarity
Output: per-epoch CSV (one row per epoch x source) and a report saying, for every (metric, stage pair),
which sources reproduce the direction found in the fine-tuned models.

Example
  python scripts/13_control_graphs.py --data_path data/sleepedf --split_key edf78 --normalization night \
      --output_dir results/control_graphs --layer 11 \
      --source random:7 random:42 random:13 pretrained signal \
      --source ckpt:runs/edf78_seed7/checkpoint-best.pth ckpt:runs/edf78_seed42/checkpoint-best.pth \
               ckpt:runs/edf78_seed13/checkpoint-best.pth
(--normalization must be the one the checkpoints were trained with; it is checked for every ckpt source.)
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import _common
from labram_sleep.analysis import METRIC_LABELS
from labram_sleep.constants import STAGE_NAMES
from labram_sleep.data import SleepEDFDataset, to_patches
from labram_sleep.models import build_model, load_finetuned_model, load_pretrained_labram
from labram_sleep.models.electrodes import input_chans
from labram_sleep.xai import AttentionExtractor, build_graph
from labram_sleep.xai.biological import spectral_similarity_graph
from labram_sleep.xai.graph_metrics import graph_metrics, threshold_keep_top

PRETRAINED = "checkpoints/labram-base.pth"


def make_model(spec, device, normalization, chans, n_patches):
    """Controls use the architecture of the fine-tuned models (no qkv bias, electrode embedding)."""
    if spec.startswith("random:"):
        torch.manual_seed(int(spec.split(":")[1]))
        model = build_model(qkv_bias=False, abs_pos_emb=True)
        return model.to(device).eval(), f"random_init_seed{spec.split(':')[1]}", "random_init"
    if spec == "pretrained":
        model = build_model(qkv_bias=False, abs_pos_emb=True)
        load_pretrained_labram(model, PRETRAINED, verbose=False, time_patches=n_patches, time_embed="interpolate")
        return model.to(device).eval(), "pretrained_no_finetune", "pretrained_no_finetune"
    if spec.startswith("ckpt:"):
        path = spec[5:]
        model, train_args = load_finetuned_model(path, device)
        if train_args.get("input_chans") != chans:
            raise ValueError(f"{path} uses electrode slots {train_args.get('input_chans')}, not {chans}")
        if train_args["normalization"] != normalization:
            raise ValueError(f"{path} was trained with normalization {train_args['normalization']!r}, not {normalization!r}")
        return model, Path(path).parent.name, "finetuned"
    raise ValueError(spec)


def patch_metrics(W, density):
    return graph_metrics(threshold_keep_top(W, density), with_small_world=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", required=True)
    p.add_argument("--source", nargs="+", action="extend", required=True)
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--density", type=float, nargs="+", default=[0.15],
                   help="fraction of strongest edges kept; several values -> one sub-folder d<percent> per value")
    p.add_argument("--normalization", required=True, choices=list(SleepEDFDataset.NORMALIZATIONS))
    p.add_argument("--split_key", required=True, help="experiment in <data_path>/splits.json, e.g. edf78")
    p.add_argument("--electrodes", nargs="+", default=["FPZ", "PZ"], help="must match the checkpoints")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = _common.get_device(a.device)

    ds = SleepEDFDataset(a.data_path, a.split_key, "test", normalization=a.normalization)
    a.sfreq = ds.sfreq
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=4)
    chans = input_chans(a.electrodes)
    models = [make_model(s, device, a.normalization, chans, ds.n_patches) for s in a.source if s != "signal"]
    extractors = [(AttentionExtractor(m, layers=[a.layer], input_chans=chans), name, kind) for m, name, kind in models]
    use_signal = "signal" in a.source

    rows, idx = [], 0
    for x, y in loader:
        xp = to_patches(x.to(device))
        attn = [(ex(xp)[0][a.layer], name, kind) for ex, name, kind in extractors]
        sig = x.numpy()
        for b, stage in enumerate(y.tolist()):
            for A, name, kind in attn:
                W = build_graph(A[b])[1:, 1:]
                for d in a.density:
                    rows.append({"epoch_id": idx, "sleep_stage": stage, "source": name, "kind": kind, "density": d,
                                 **patch_metrics(W, d)})
            if use_signal:
                S = np.clip(spectral_similarity_graph(sig[b], a.sfreq), 0, None)
                np.fill_diagonal(S, 0)
                for d in a.density:
                    rows.append({"epoch_id": idx, "sleep_stage": stage, "source": "signal_spectral",
                                 "kind": "signal", "density": d, **patch_metrics(S, d)})
            idx += 1
        if idx % 1000 < a.batch_size:
            print(f"   {idx}/{len(ds)} epochs")

    df = pd.DataFrame(rows)
    for d, g in df.groupby("density"):
        o = out if len(a.density) == 1 else out / f"d{round(100 * d)}"
        o.mkdir(parents=True, exist_ok=True)
        g = g.drop(columns="density")
        g.to_csv(o / f"control_graphs_layer{a.layer}.csv", index=False)
        analyse(g, o, a.layer, d)


def analyse(df, out, layer, density=0.15):
    metrics = [m for m in METRIC_LABELS if m in df]
    means = df.groupby(["kind", "source", "sleep_stage"])[metrics].mean().reset_index()
    means.to_csv(out / "stage_means_per_source.csv", index=False)

    def direction(g, m, s1, s2):
        v = g.set_index("sleep_stage")[m]
        return ">" if v[s1] > v[s2] else "<"

    # reference: comparisons on which all fine-tuned models agree
    ft = means[means.kind == "finetuned"]
    ref = {}
    for m in metrics:
        for s1, s2 in combinations(range(5), 2):
            dirs = {direction(g, m, s1, s2) for _, g in ft.groupby("source")}
            if len(dirs) == 1:
                ref[(m, s1, s2)] = dirs.pop()

    eta = []
    from scipy import stats
    for (kind, src), g in df.groupby(["kind", "source"]):
        for m in metrics:
            F, _ = stats.f_oneway(*[g.loc[g.sleep_stage == s, m] for s in range(5)])
            eta.append({"kind": kind, "source": src, "metric": m, "eta2": 4 * F / (4 * F + len(g) - 5)})
    eta = pd.DataFrame(eta)
    eta.to_csv(out / "eta2_per_source.csv", index=False)

    rows = []
    for (m, s1, s2), d in ref.items():
        row = {"metric": m, "pattern": f"{STAGE_NAMES[s1]} {d} {STAGE_NAMES[s2]}"}
        for kind, kg in means[means.kind != "finetuned"].groupby("kind"):
            agree = [direction(g, m, s1, s2) == d for _, g in kg.groupby("source")]
            row[kind] = f"{sum(agree)}/{len(agree)}"
        rows.append(row)
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "pattern_reproduction.csv", index=False)

    lines = [f"Control graphs, layer {layer}, patch tokens only (CLS dropped), density {100 * density:.0f} %", "",
             f"{len(ref)} (metric, stage-pair) directions on which all fine-tuned models agree;",
             "columns = how many control graphs show the same direction:", "",
             rep.to_string(index=False), "",
             "eta² (stage effect size) per graph source:",
             eta.pivot_table(index=["kind", "source"], columns="metric", values="eta2").round(3).to_string()]
    _common.write_text("\n".join(lines), out / "control_report.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
