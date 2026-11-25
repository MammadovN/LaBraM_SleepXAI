"""Final XAI table: which stage-pair directions are both seed-consistent and learned?

Combines
  * results/seed_consistency/<sub>/direction_consistency_layer11.csv  (trained models, patch-token graphs)
  * results/control_graphs/pattern_reproduction.csv                    (untrained nets, pretrained-no-FT, signal)
A direction is called
  learned      if all trained models agree on it and no untrained network reproduces it (0/n),
  architectural if all trained models agree but every untrained network reproduces it (n/n),
  mixed        otherwise (some untrained networks reproduce it).

Example
  python scripts/14_learned_patterns.py --consistency results/seed_consistency/layer11_patch \
      --controls results/control_graphs --output results/xai_learned_patterns.csv
"""
import argparse
from pathlib import Path

import pandas as pd

import _common


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--consistency", required=True)
    p.add_argument("--controls", required=True)
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    cons = pd.read_csv(Path(a.consistency) / f"direction_consistency_layer{a.layer}.csv")
    agree = cons.groupby(["metric", "pair"]).agg(robust=("robust", "all"), n_dir=("direction", "nunique"),
                                                 direction=("direction", "first"), n_runs=("n_runs", "sum"))
    robust = agree[agree.robust & (agree.n_dir == 1)].reset_index()

    ctrl = pd.read_csv(Path(a.controls) / "pattern_reproduction.csv")
    rows = []
    for _, r in robust.iterrows():
        m = ctrl[(ctrl.metric == r.metric) & (ctrl.pattern == r.direction)]
        rand = m.random_init.iloc[0] if len(m) else "n/a"
        k, n = (map(int, rand.split("/")) if rand != "n/a" else (None, None))
        verdict = "n/a" if k is None else "learned" if k == 0 else "architectural" if k == n else "mixed"
        rows.append({"metric": r.metric, "pattern": r.direction, "trained_models": f"{r.n_runs}/{r.n_runs}", "untrained_nets": rand,
                     "pretrained_no_ft": m.pretrained_no_finetune.iloc[0] if len(m) else "n/a",
                     "signal_graph": m.signal.iloc[0] if len(m) else "n/a", "verdict": verdict})
    df = pd.DataFrame(rows).sort_values(["verdict", "metric"])
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False)
    text = df.to_string(index=False)
    n_na = int((df.verdict == "n/a").sum())
    if n_na:
        # the fine-tuned graphs in 13 agree on every direction 11 calls robust if both use the same graphs
        text += (f"\n\nWARNING: {n_na}/{len(df)} robust directions are missing from the control table - "
                 "the consistency graphs and the control graphs are probably built differently "
                 "(e.g. with vs without the CLS token, see 04_extract_connectomics.py --drop_cls).")
    _common.write_text(text, str(Path(a.output).with_suffix(".txt")))
    print(text)


if __name__ == "__main__":
    main()
