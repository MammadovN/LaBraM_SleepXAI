"""Step 20 – cross-validation metrics over the pooled test predictions of all folds (literature convention).

Sleep-staging papers report Sleep-EDF-20 accuracy, macro-F1 and kappa computed once over the concatenated test
predictions of all CV folds, not as a mean over folds. Reads <run>/test/predictions.npz of every fold
(03_evaluate_test.py) per group and writes one row per group.

Example
  python scripts/20_pooled_cv_metrics.py --group A runs/loso/edf20_loso*_A_seed0 --group B runs/loso/edf20_loso*_B_seed0 \
      --output results/main/edf20_loso_pooled.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

import _common
from labram_sleep.constants import STAGE_NAMES


def pooled(runs):
    ys, ps = [], []
    for r in runs:
        z = np.load(Path(r) / "test" / "predictions.npz")
        ys.append(z["y"]); ps.append(z["pred"])
    y, p = np.concatenate(ys), np.concatenate(ps)
    f1 = f1_score(y, p, labels=range(5), average=None, zero_division=0)
    return {"folds": len(runs), "epochs": len(y), "accuracy": accuracy_score(y, p),
            "macro_f1": f1.mean(), "kappa": cohen_kappa_score(y, p),
            **{f"f1_{s}": v for s, v in zip(STAGE_NAMES, f1)}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "RUN"))
    p.add_argument("--output", required=True)
    a = p.parse_args()
    df = pd.DataFrame([{"group": g[0], **pooled(g[1:])} for g in a.group])
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False)
    _common.write_text("Pooled test predictions over all CV folds\n\n" + df.round(4).to_string(index=False),
                       str(Path(a.output).with_suffix(".txt")))
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
