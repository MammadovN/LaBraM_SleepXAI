"""Aggregate several seeds per condition: classification (mean ± SD) and XAI effect sizes (eta² per layer).

Each --group takes a name followed by run folders: 02_finetune.py (config.json), 03_evaluate_test.py (test/)
and, optionally, 05_graph_statistics.py written to <run>/stats.
Also reports per-seed differences when two groups share seeds in the same order (paired comparison).

Example
  python scripts/10_aggregate_seeds.py --output_dir results/main_pretrained_vs_scratch \
      --group pretrained runs/edf78_pretrained_seed7 runs/edf78_pretrained_seed42 runs/edf78_pretrained_seed13 \
      --group scratch    runs/edf78_scratch_seed7    runs/edf78_scratch_seed42    runs/edf78_scratch_seed13
"""
import argparse
from pathlib import Path

import pandas as pd

import _common

LOWER_IS_BETTER = {"ece"}
CLS_COLS = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "f1_Wake", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]


def load_run(run):
    run = Path(run)
    t = _common.read_test_result(run)
    row = {"run": run.name, "seed": _common.read_run_config(run)["seed"],
           **{k: t["metrics"][k] for k in CLS_COLS}, "ece": t.get("ece")}
    xai = run / "stats" / "layerwise_effect_sizes.csv"
    eta = pd.read_csv(xai) if xai.exists() else None
    return row, eta


def mean_sd(df, cols):
    return pd.DataFrame({"mean": df[cols].mean(), "sd": df[cols].std(ddof=1), "n": df[cols].count()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "RUN"))
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cls_rows, eta_rows = [], []
    for name, *runs in a.group:
        for r in runs:
            row, eta = load_run(r)
            cls_rows.append({"group": name, **row})
            if eta is not None:
                eta_rows.append(eta.assign(group=name, run=Path(r).name))
    cls = pd.DataFrame(cls_rows)
    cls.to_csv(out / "classification_per_run.csv", index=False)
    cols = CLS_COLS + (["ece"] if cls.get("ece") is not None and cls["ece"].notna().all() else [])

    lines = ["CLASSIFICATION (test set) — mean ± SD over seeds", ""]
    summary = []
    for name, g in cls.groupby("group", sort=False):
        s = mean_sd(g, cols)
        summary.append(s.assign(group=name).reset_index(names="metric"))
        lines.append(f"[{name}]  n = {len(g)}  seeds = {g.seed.tolist()}")
        lines += [f"  {m:<18} {r['mean']:.4f} ± {r['sd']:.4f}" for m, r in s.iterrows()]
        lines.append("")
    pd.concat(summary).to_csv(out / "classification_summary.csv", index=False)

    groups = [n for n, *_ in a.group]
    if len(groups) == 2:
        g1, g2 = (cls[cls.group == n].set_index("seed") for n in groups)
        common = [s for s in g1.index if s in g2.index]
        if common:
            d = (g1.loc[common, cols] - g2.loc[common, cols])
            d.to_csv(out / f"paired_difference_{groups[0]}_minus_{groups[1]}.csv")
            lines.append(f"PAIRED DIFFERENCE {groups[0]} − {groups[1]} (same seed), seeds {common}")
            for m in cols:
                wins = int((d[m] < 0).sum() if m in LOWER_IS_BETTER else (d[m] > 0).sum())
                lines.append(f"  {m:<18} mean {d[m].mean():+.4f}  per seed {', '.join(f'{v:+.4f}' for v in d[m])}"
                             f"  ({wins}/{len(common)} seeds favour {groups[0]}"
                             f"{', lower is better' if m in LOWER_IS_BETTER else ''})")
            lines.append(f"  (with {len(common)} seeds this shows consistency, not statistical significance; "
                         "use the subject-level paired test for that)")
            lines.append("")

    if eta_rows:
        eta = pd.concat(eta_rows)
        eta.to_csv(out / "xai_eta2_per_run.csv", index=False)
        agg = eta.groupby(["group", "layer", "metric"], sort=False)["eta2"].agg(["mean", "std"]).reset_index()
        agg.to_csv(out / "xai_eta2_summary.csv", index=False)
        lines.append("XAI — ANOVA eta² of graph metrics across sleep stages, mean ± SD over seeds")
        for (name, layer), g in agg.groupby(["group", "layer"], sort=False):
            lines.append(f"  [{name}] layer {layer}: " + ", ".join(
                f"{r.metric} {r['mean']:.3f}±{r['std']:.3f}" for _, r in g.iterrows()))
    _common.write_text("\n".join(lines), out / "summary.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
