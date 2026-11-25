"""Step 22 – is the stage effect of the attention graphs larger in trained than in untrained networks?

13_control_graphs.py writes, per graph source, the stage effect size eta² of every metric (one-way ANOVA over the
test epochs; descriptive). Here the unit is the network: the eta² of the fine-tuned models (one per seed) are
compared with those of the untrained (random-init) networks by a two-sided Mann-Whitney U test per layer and metric,
Benjamini-Hochberg corrected over all tests. With 5 vs 10 networks the smallest possible p is 2/C(15,5) = 6.7e-4.

Example
  python scripts/22_eta2_trained_vs_untrained.py --controls results/xai/controls_L8/d15 results/xai/controls_L11/d15 \
      --output results/xai/eta2_trained_vs_untrained.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from scipy import stats

import _common
from labram_sleep.analysis import benjamini_hochberg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--controls", nargs="+", required=True, help="controls_L<layer>/d<density> folders")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = []
    for folder in a.controls:
        layer = int(re.search(r"controls_L(\d+)", str(folder)).group(1))
        e = pd.read_csv(Path(folder) / "eta2_per_source.csv")
        for m, g in e.groupby("metric", sort=False):
            ft, rnd = g[g.kind == "finetuned"].eta2, g[g.kind == "random_init"].eta2
            u = stats.mannwhitneyu(ft, rnd, alternative="two-sided")
            rows.append({"layer": layer, "metric": m, "n_finetuned": len(ft), "n_untrained": len(rnd),
                         "eta2_finetuned_median": ft.median(), "eta2_untrained_median": rnd.median(),
                         "finetuned_above_all_untrained": int((ft > rnd.max()).sum()),
                         "U": u.statistic, "p": u.pvalue})
    t = pd.DataFrame(rows)
    t["p_fdr"] = benjamini_hochberg(t.p)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.output, index=False)
    _common.write_text(t.to_string(index=False, float_format=lambda x: f"{x:.4g}"), Path(a.output).with_suffix(".txt"))
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
