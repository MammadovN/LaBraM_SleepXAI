"""Step 17 – subject-level statistics of the attention-graph metrics across sleep stages (thesis plan, stage 7).

05_graph_statistics.py treats every epoch as independent; epochs of one subject are not, so its p-values are
far too small (pseudo-replication). Here the unit is the subject:
  1. per run, average each metric over a subject's epochs of each stage;
  2. average these subject x stage means over the runs (seeds) given;
  3. Friedman test across the 5 stages (repeated measures; subjects with every stage), effect size Kendall's W;
  4. post hoc two-sided Wilcoxon signed-rank tests for all 10 stage pairs, with the number of subjects
     following the direction; Benjamini-Hochberg FDR over all post hoc tests of one layer and graph mode.

Example
  python scripts/17_subject_level_xai_stats.py --output_dir results/stage7/xai_subject_level \
      --csv runs/main/edf78_A_seed0/xai/connectomics.csv runs/main/edf78_A_seed1/xai/connectomics.csv
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import _common
from labram_sleep.analysis import benjamini_hochberg
from labram_sleep.constants import STAGE_NAMES

ID_COLUMNS = {"epoch_id", "subject_id", "sleep_stage", "layer", "graph_mode"}


def subject_stage_means(csvs):
    """Subject x stage means per (layer, graph mode, metric), averaged over the runs."""
    per_run = []
    for i, f in enumerate(csvs):
        df = pd.read_csv(f)
        metrics = [c for c in df.columns if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]
        per_run.append(df.groupby(["layer", "graph_mode", "subject_id", "sleep_stage"])[metrics].mean()
                       .assign(run=i))
    allr = pd.concat(per_run).reset_index()
    metrics = [c for c in allr.columns if c not in ID_COLUMNS | {"run"} and allr[c].nunique() > 1]
    return allr.groupby(["layer", "graph_mode", "subject_id", "sleep_stage"])[metrics].mean().reset_index(), metrics


def friedman_posthoc(means, metric):
    """means: subject x stage table of one metric. Returns (omnibus row, post hoc rows)."""
    wide = means.pivot(index="subject_id", columns="sleep_stage", values=metric).dropna()
    n, k = wide.shape
    chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns]) if n >= 2 and k >= 3 else (np.nan, np.nan)
    omni = {"metric": metric, "n_subjects": n, "friedman_chi2": chi2, "friedman_p": p,
            "kendall_w": chi2 / (n * (k - 1)) if n and k > 1 else np.nan}
    rows = []
    for a, b in combinations(wide.columns, 2):
        d = (wide[a] - wide[b]).to_numpy()
        pw = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append({"metric": metric, "pair": f"{STAGE_NAMES[a]} vs {STAGE_NAMES[b]}", "n_subjects": n,
                     "median_diff": np.median(d), "subjects_first_higher": int((d > 0).sum()), "wilcoxon_p": pw})
    return omni, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", nargs="+", required=True, help="connectomics.csv of each run (04_extract_connectomics)")
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    means, metrics = subject_stage_means(a.csv)
    means.to_csv(out / "subject_stage_means.csv", index=False)
    omni_all, post_all = [], []
    lines = [f"SUBJECT-LEVEL XAI STATISTICS ({len(a.csv)} runs averaged per subject)",
             "Friedman across stages (subjects with every stage) + Wilcoxon post hoc, BH-FDR per layer/graph mode"]
    for (layer, mode), sub in means.groupby(["layer", "graph_mode"]):
        omni, post = [], []
        for m in metrics:
            o, rows = friedman_posthoc(sub, m)
            omni.append(o)
            post += rows
        omni, post = pd.DataFrame(omni), pd.DataFrame(post)
        omni["friedman_p_fdr"] = benjamini_hochberg(omni.friedman_p.fillna(1))
        post["p_fdr"] = benjamini_hochberg(post.wilcoxon_p)
        omni_all.append(omni.assign(layer=layer, graph_mode=mode))
        post_all.append(post.assign(layer=layer, graph_mode=mode))
        lines += ["", f"### layer {layer} | graph {mode}", omni.to_string(index=False, float_format="%.4g"),
                  "", "post hoc (p_fdr < 0.05):",
                  post[post.p_fdr < 0.05].to_string(index=False, float_format="%.4g") if (post.p_fdr < 0.05).any()
                  else "  none"]
    pd.concat(omni_all).to_csv(out / "friedman.csv", index=False)
    pd.concat(post_all).to_csv(out / "posthoc_wilcoxon.csv", index=False)
    _common.write_text("\n".join(lines), out / "subject_level_xai_report.txt")


if __name__ == "__main__":
    main()
