"""Step 15 – hyper-parameter table of validation-only runs (thesis plan, stage 3).

Collects config.json + val_summary.json of every run matching --runs into one table (CSV + text), sorted by
validation macro-F1. With --pick it prints only the winning values of the given arguments (used by
experiments/hparam_search.sh to carry the best setting into the next search step). --pick compares only the
runs of one search step, so later steps' runs never win an earlier step when the search is restarted:
  * glob runs/hp_lr*      (no run is named hp_lr)     -> only the step-1 runs, not their "<run>_<variant>" children
  * glob runs/hp_<best>*  (hp_<best> is a run)        -> hp_<best> and its direct children, not grandchildren

Example
  python scripts/15_hparam_table.py --runs "runs/hp_*" --output results/hparam_search/hparam_table.csv
  python scripts/15_hparam_table.py --runs "runs/hp_lr*" --pick lr layer_decay
"""
import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd

import _common

COLUMNS = ["lr", "layer_decay", "balance", "time_embed", "normalization", "seed"]


def one_search_step(runs, pattern):
    """Runs of a single search step (see the module docstring)."""
    names = {Path(r).name: r for r in runs}

    def parent(name):  # longest other run name that this one extends with "_<variant>"
        cands = [n for n in names if n != name and name.startswith(n + "_")]
        return max(cands, key=len) if cands else None

    literal = Path(re.split(r"[*?\[]", pattern, maxsplit=1)[0]).name
    if literal in names:
        keep = [n for n in names if n == literal or parent(n) == literal]
    else:
        keep = [n for n in names if parent(n) is None]
    return [names[n] for n in sorted(keep)]


def collect(pattern, one_step=False):
    rows = []
    runs = [r for r in sorted(glob.glob(pattern)) if (Path(r) / "config.json").exists()]
    for run in (one_search_step(runs, pattern) if one_step else runs):
        cfg_path, summary_path = Path(run) / "config.json", Path(run) / "val_summary.json"
        if not cfg_path.exists():
            continue
        if not summary_path.exists():
            raise SystemExit(f"{run} has no val_summary.json - the run did not finish")
        cfg, s = json.load(open(cfg_path, encoding="utf-8")), json.load(open(summary_path, encoding="utf-8"))
        rows.append({"run": Path(run).name, **{c: cfg["args"][c] for c in COLUMNS},
                     "git_commit": cfg["git_commit"][:7], "best_epoch": s["best_epoch"],
                     "val_macro_f1": round(s["val_macro_f1"], 4), "val_kappa": round(s["val_kappa"], 4),
                     "val_accuracy": round(s["val_accuracy"], 4), "val_f1_N1": round(s["val_f1_N1"], 4),
                     "minutes": s["minutes"]})
    if not rows:
        raise SystemExit(f"no finished runs match {pattern}")
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="glob of run folders")
    p.add_argument("--output", default=None, help="CSV path (a .txt with the same name is written too)")
    p.add_argument("--pick", nargs="+", default=None, help="print the best run's values of these arguments")
    a = p.parse_args()
    table = collect(a.runs, one_step=bool(a.pick))
    if a.pick:
        print(" ".join(str(table.loc[0, c]) for c in a.pick))
        return
    text = table.to_string(index=False)
    print(text)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.output, index=False)
        _common.write_text("Validation-only hyper-parameter search (sorted by validation macro-F1)\n\n" + text + "\n",
                           Path(a.output).with_suffix(".txt"))


if __name__ == "__main__":
    main()
