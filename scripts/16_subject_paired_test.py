"""Step 16 – subject-level paired comparison of two conditions (thesis plan, stage 6).

The unit of analysis is the test subject, not the seed: with 5 seeds the smallest possible two-sided Wilcoxon
p-value is 0.0625, so seeds can show consistency but never significance. For every condition the
per-subject scores of <run>/test/per_subject.csv (03_evaluate_test.py) are averaged over its runs (seeds);
runs of different Sleep-EDF-20 folds simply contribute different subjects. The two conditions are then paired
on the subjects they share and compared with a two-sided Wilcoxon signed-rank test per metric,
Benjamini-Hochberg corrected over the metrics, with a bootstrap 95 % CI of the mean difference (subjects
resampled).

Example
  python scripts/16_subject_paired_test.py --output_dir results/stage6/pretrained_vs_scratch \
      --a pretrained runs/A_seed0 runs/A_seed1 runs/A_seed2 runs/A_seed3 runs/A_seed4 \
      --b scratch    runs/B_seed0 runs/B_seed1 runs/B_seed2 runs/B_seed3 runs/B_seed4
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import _common
from labram_sleep.analysis import benjamini_hochberg

METRICS = ["macro_f1", "kappa", "accuracy", "f1_Wake", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]


def subject_scores(runs):
    """Per-subject scores averaged over the runs (seeds) of one condition."""
    frames = []
    for run in runs:
        f = Path(run) / "test" / "per_subject.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found - run scripts/03_evaluate_test.py on {run} first")
        frames.append(pd.read_csv(f).assign(run=Path(run).name))
    df = pd.concat(frames)
    return df.groupby("subject")[METRICS].mean(), df.groupby("subject").run.nunique()


def bootstrap_ci(d, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def paired_table(a, b):
    rows = []
    for m in METRICS:
        pair = pd.concat([a[m], b[m]], axis=1, keys=["a", "b"]).dropna()  # a stage may be absent in a subject
        d = (pair.a - pair.b).to_numpy()
        p = stats.wilcoxon(d).pvalue if len(d) >= 2 and np.any(d != 0) else 1.0
        lo, hi = bootstrap_ci(d) if len(d) >= 2 else (np.nan, np.nan)
        rows.append({"metric": m, "n_subjects": len(d), "mean_a": pair.a.mean(), "mean_b": pair.b.mean(),
                     "mean_diff": d.mean(), "median_diff": np.median(d), "ci95_low": lo, "ci95_high": hi,
                     "subjects_a_better": int((d > 0).sum()), "wilcoxon_p": p})
    t = pd.DataFrame(rows)
    t["p_fdr"] = benjamini_hochberg(t.wilcoxon_p)
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", nargs="+", required=True, metavar=("NAME", "RUN"))
    p.add_argument("--b", nargs="+", required=True, metavar=("NAME", "RUN"))
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    (name_a, *runs_a), (name_b, *runs_b) = a.a, a.b
    sa, na = subject_scores(runs_a)
    sb, nb = subject_scores(runs_b)
    shared = sa.index.intersection(sb.index)
    if len(shared) < len(sa.index.union(sb.index)):
        print(f"[note] {len(sa.index.union(sb.index)) - len(shared)} subjects are tested in only one condition "
              "and are left out of the pairing")
    table = paired_table(sa.loc[shared], sb.loc[shared])

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "subject_paired_test.csv", index=False)
    pd.concat([sa.add_suffix(f"_{name_a}"), sb.add_suffix(f"_{name_b}")], axis=1).to_csv(out / "per_subject_scores.csv")

    lines = [f"SUBJECT-LEVEL PAIRED COMPARISON  {name_a} − {name_b}  (test set)",
             f"{len(shared)} subjects; per-subject scores averaged over {na.min()}–{na.max()} runs of {name_a} "
             f"and {nb.min()}–{nb.max()} runs of {name_b}; two-sided Wilcoxon signed-rank, BH-FDR over metrics", "",
             f"{'metric':<10} {'n':>3} {name_a[:10]:>10} {name_b[:10]:>10} {'diff':>8} {'95% CI':>18} "
             f"{'a better':>9} {'p':>9} {'p_FDR':>9}"]
    for r in table.itertuples():
        lines.append(f"{r.metric:<10} {r.n_subjects:>3} {r.mean_a:>10.4f} {r.mean_b:>10.4f} {r.mean_diff:>+8.4f} "
                     f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] {r.subjects_a_better:>4}/{r.n_subjects:<4} "
                     f"{r.wilcoxon_p:>9.2g} {r.p_fdr:>9.2g}")
    _common.write_text("\n".join(lines), out / "subject_paired_test.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
