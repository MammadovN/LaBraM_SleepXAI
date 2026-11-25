"""Across-seed robustness of the attention-graph findings (Phase 2 layer-wise + direction consistency).

For each group of runs it reads <run>/<subdir>/connectomics.csv and reports
  * eta² (ANOVA effect size of sleep stage) per layer and metric: mean ± SD over runs  -> layerwise figure
  * for every pair of stages and every metric: in how many runs stage A > stage B (direction consistency),
    at one chosen layer. A finding is called *robust* if all runs agree.

Example
  python scripts/11_seed_consistency.py --subdir layerwise --layer 11 --output_dir results/seed_consistency \
      --group pretrained runs/edf78_pretrained_seed7 runs/edf78_pretrained_seed42 runs/edf78_pretrained_seed13 \
      --group scratch    runs/edf78_scratch_seed7    runs/edf78_scratch_seed42    runs/edf78_scratch_seed13
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import _common  # noqa: E402
from labram_sleep.analysis import METRIC_LABELS  # noqa: E402
from labram_sleep.constants import STAGE_NAMES  # noqa: E402


def eta2(df, metric):
    groups = [df.loc[df.sleep_stage == s, metric].values for s in range(5)]
    F, _ = stats.f_oneway(*groups)
    N, k = len(df), 5
    return (k - 1) * F / ((k - 1) * F + N - k)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "RUN"))
    p.add_argument("--subdir", default="layerwise", help="folder inside each run holding connectomics.csv")
    p.add_argument("--layer", type=int, default=11, help="layer used for the direction-consistency table")
    p.add_argument("--mode", default="symmetrized")
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    eta_rows, means = [], []
    for name, *runs in a.group:
        for run in runs:
            df = pd.read_csv(Path(run) / a.subdir / "connectomics.csv")
            df = df[df.graph_mode == a.mode]
            metrics = [m for m in METRIC_LABELS if m in df and df[m].nunique() > 1]
            for L, d in df.groupby("layer"):
                for m in metrics:
                    eta_rows.append({"group": name, "run": Path(run).name, "layer": L, "metric": m, "eta2": eta2(d, m)})
            stage_means = df[df.layer == a.layer].groupby("sleep_stage")[metrics].mean()
            means.append(stage_means.assign(group=name, run=Path(run).name).reset_index())

    eta = pd.DataFrame(eta_rows)
    eta.to_csv(out / "eta2_per_run_layer.csv", index=False)
    summ = eta.groupby(["group", "metric", "layer"])["eta2"].agg(["mean", "std", "min", "max"]).reset_index()
    summ.to_csv(out / "eta2_summary.csv", index=False)

    metrics = list(dict.fromkeys(eta.metric))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8), sharey=True)
    for ax, m in zip(axes, metrics):
        for name, g in summ[summ.metric == m].groupby("group", sort=False):
            ax.plot(g.layer, g["mean"], "o-", label=name)
            ax.fill_between(g.layer, g["min"], g["max"], alpha=.2)
        ax.set_title(METRIC_LABELS[m])
        ax.set_xlabel("Transformer block")
        ax.grid(alpha=.4, ls=":")
    axes[0].set_ylabel("eta² of sleep stage (mean, band = min-max over seeds)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "eta2_by_layer.png", dpi=300)
    plt.close(fig)

    M = pd.concat(means)
    M.to_csv(out / f"stage_means_layer{a.layer}.csv", index=False)
    rows = []
    for name, g in M.groupby("group", sort=False):
        n = g.run.nunique()
        for m in metrics:
            piv = g.pivot(index="run", columns="sleep_stage", values=m)
            for s1, s2 in combinations(range(5), 2):
                k = int((piv[s1] > piv[s2]).sum())
                rows.append({"group": name, "metric": m, "pair": f"{STAGE_NAMES[s1]} vs {STAGE_NAMES[s2]}",
                             "runs_A_gt_B": k, "n_runs": n, "robust": k in (0, n),
                             "direction": f"{STAGE_NAMES[s1]} > {STAGE_NAMES[s2]}" if k == n else
                             f"{STAGE_NAMES[s1]} < {STAGE_NAMES[s2]}" if k == 0 else "inconsistent"})
    cons = pd.DataFrame(rows)
    cons.to_csv(out / f"direction_consistency_layer{a.layer}.csv", index=False)
    agg = cons.groupby(["metric", "pair"]).agg(all_robust=("robust", "all"), n_dir=("direction", "nunique"))
    allruns = agg.all_robust & (agg.n_dir == 1)

    lines = [f"Seed consistency ({a.subdir}, graph {a.mode})", "",
             "eta² by layer (mean ± SD over runs):"]
    for (name, m), g in summ.groupby(["group", "metric"], sort=False):
        lines.append(f"  [{name}] {m:<23} " + " ".join(f"L{r.layer}:{r['mean']:.2f}±{r['std']:.2f}"
                                                         for _, r in g.iterrows()))
    lines += ["", f"Direction consistency at layer {a.layer} (robust = all runs agree):"]
    for name, g in cons.groupby("group", sort=False):
        rob = g[g.robust]
        lines.append(f"  [{name}] {len(rob)}/{len(g)} (metric, stage-pair) comparisons robust:")
        lines += [f"     {r.metric:<23} {r.direction}" for _, r in rob.iterrows()]
    both = allruns[allruns].index.tolist()
    lines += ["", f"Robust in every run of every group ({len(both)}):"]
    for m, pair in both:
        d = cons[(cons.metric == m) & (cons.pair == pair)].direction.iloc[0]
        lines.append(f"     {m:<23} {d}")
    _common.write_text("\n".join(lines), out / "seed_consistency_report.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
