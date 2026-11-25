"""Collect test metrics of several runs into one table (ablation tables of Phases 4, 5, 6).

Reads <run>/test/test_metrics.json (from 03_evaluate_test.py); a run without it is an error, not skipped.

Example
  python scripts/09_compare_runs.py --runs runs/edf78_seed7 runs/edf78_focal_seed7 runs/edf78_lora_seed7 --output results/ablation.csv
"""
import argparse
from pathlib import Path

import pandas as pd

import _common

COLUMNS = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "f1_Wake", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = []
    for run in a.runs:
        m = _common.read_test_result(run)["metrics"]
        rows.append({"run": run, **{k: m.get(k) for k in COLUMNS}})
    df = pd.DataFrame(rows)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False)
    print(df.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
