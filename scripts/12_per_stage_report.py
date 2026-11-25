"""Per-sleep-stage report over seeds: classification scores and attention-graph metrics.

Reads <run>/test/predictions.npz (from 03_evaluate_test.py) and <run>/xai/connectomics.csv (from 04).
For every stage: precision, recall (sensitivity), specificity, F1, one-vs-rest Cohen kappa, support,
and the mean of each graph metric — each as mean ± SD over the runs of a group.

Example
  python scripts/12_per_stage_report.py --output_dir results/per_stage --layer 11 \
      --group pretrained runs/edf78_pretrained_seed7 runs/edf78_pretrained_seed42 runs/edf78_pretrained_seed13 \
      --group scratch    runs/edf78_scratch_seed7    runs/edf78_scratch_seed42    runs/edf78_scratch_seed13
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import _common
from labram_sleep.analysis import METRIC_LABELS
from labram_sleep.constants import STAGE_NAMES


def classification_per_stage(y, p):
    cm = confusion_matrix(y, p, labels=range(5))
    rows = []
    for s, name in enumerate(STAGE_NAMES):
        tp = cm[s, s]
        fn = cm[s].sum() - tp
        fp = cm[:, s].sum() - tp
        tn = cm.sum() - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"stage": name, "precision": prec, "recall": rec, "specificity": tn / (tn + fp),
                     "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                     "kappa_ovr": cohen_kappa_score(y == s, p == s), "support": int(cm[s].sum())})
    return pd.DataFrame(rows)


def fmt(m, s, digits=3):
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "RUN"))
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--mode", default="symmetrized")
    p.add_argument("--subdir", default="xai", help="folder inside each run holding connectomics.csv (e.g. xai76)")
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cls_all, graph_all = [], []
    for name, *runs in a.group:
        for run in runs:
            pr = np.load(Path(run) / "test" / "predictions.npz")
            cls_all.append(classification_per_stage(pr["y"], pr["pred"]).assign(group=name, run=Path(run).name))
            df = pd.read_csv(Path(run) / a.subdir / "connectomics.csv")
            df = df[(df.layer == a.layer) & (df.graph_mode == a.mode)]
            metrics = [m for m in METRIC_LABELS if m in df and df[m].nunique() > 1]
            g = df.groupby("sleep_stage")[metrics].mean().reset_index()
            g["stage"] = g.sleep_stage.map(dict(enumerate(STAGE_NAMES)))
            graph_all.append(g.drop(columns="sleep_stage").assign(group=name, run=Path(run).name))

    cls = pd.concat(cls_all)
    graph = pd.concat(graph_all)
    cls.to_csv(out / "classification_per_stage_per_run.csv", index=False)
    graph.to_csv(out / f"graph_metrics_per_stage_layer{a.layer}_per_run.csv", index=False)

    cls_cols = ["precision", "recall", "specificity", "f1", "kappa_ovr"]
    lines = ["# Per-stage report (mean ± SD over seeds)", ""]
    for name in dict.fromkeys(cls.group):
        c = cls[cls.group == name].groupby("stage", sort=False)
        cm, cs = c[cls_cols].mean(), c[cls_cols].std(ddof=1)
        n = cls[cls.group == name].run.nunique()
        lines += [f"## {name} — classification (test set, {n} seeds)", "",
                  "| Stage | Precision | Recall | Specificity | F1 | κ (one-vs-rest) | Support |",
                  "|---|---|---|---|---|---|---|"]
        for st in STAGE_NAMES:
            lines.append(f"| {st} | " + " | ".join(fmt(cm.loc[st, k], cs.loc[st, k]) for k in cls_cols)
                         + f" | {int(c.support.first().loc[st])} |")
        lines.append("")
        gm = graph[graph.group == name].groupby("stage", sort=False)
        metrics = [m for m in METRIC_LABELS if m in graph]
        gmean, gsd = gm[metrics].mean(), gm[metrics].std(ddof=1)
        lines += [f"## {name} — attention-graph metrics (layer {a.layer}, graph {a.mode}; per-run stage means, "
                  f"then mean ± SD over seeds)", "",
                  "| Stage | " + " | ".join(METRIC_LABELS[m] for m in metrics) + " |",
                  "|---|" + "---|" * len(metrics)]
        for st in STAGE_NAMES:
            lines.append(f"| {st} | " + " | ".join(fmt(gmean.loc[st, m], gsd.loc[st, m], 4) for m in metrics) + " |")
        lines.append("")
    _common.write_text("\n".join(lines), out / "per_stage_report.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
