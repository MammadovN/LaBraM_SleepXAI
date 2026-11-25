"""Step 25 – age and error analysis of A vs B on the Sleep-EDF-78 test set (thesis review, Discussion).

1. Age: per-subject macro-F1 / kappa averaged over the 5 seeds of each condition, against the subject's age
   (Spearman rho); the same for the per-subject gain A - B. 15 test subjects, so this is descriptive.
2. Errors: confusion matrices summed over the 5 seeds; per-stage recall of A and B, and the confusions whose
   counts changed most between A and B (where the pre-training gain comes from).
Reads runs/main/edf78_{A,B}_seed*/test (03_evaluate_test.py) and data/sleepedf/metadata.csv.

Example
  python scripts/25_age_and_errors.py --output_dir results/revision/age_errors
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import _common
from labram_sleep.constants import STAGE_NAMES


def subject_means(runs):
    df = pd.concat(pd.read_csv(Path(r) / "test" / "per_subject.csv") for r in runs)
    return df.groupby("subject")[["macro_f1", "kappa", "accuracy", "f1_N1", "f1_REM"]].mean()


def summed_confusion(runs):
    return sum(np.array(json.load(open(Path(r) / "test" / "test_metrics.json", encoding="utf-8"))["confusion_matrix"])
               for r in runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/sleepedf")
    p.add_argument("--runs", default="runs/main")
    p.add_argument("--output_dir", default="results/revision/age_errors")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = {c: [f"{a.runs}/edf78_{c}_seed{s}" for s in range(5)] for c in ("A", "B")}

    age = pd.read_csv(Path(a.data_path) / "metadata.csv", usecols=["subject", "age"]).drop_duplicates("subject") \
        .set_index("subject").age
    sa, sb = subject_means(runs["A"]), subject_means(runs["B"])
    t = sa.add_suffix("_A").join(sb.add_suffix("_B"))
    t["age"] = age.loc[t.index]
    t["gain_macro_f1"] = t.macro_f1_A - t.macro_f1_B
    t = t.sort_values("age")
    t.to_csv(out / "per_subject_age.csv")
    lines = [f"AGE (Sleep-EDF-78 test, n = {len(t)} subjects, scores averaged over 5 seeds; Spearman rho, p)"]
    for col in ("macro_f1_A", "macro_f1_B", "kappa_A", "gain_macro_f1", "f1_N1_A"):
        rho, pv = stats.spearmanr(t.age, t[col])
        lines.append(f"  age vs {col:<14} rho {rho:+.3f}  p {pv:.3f}")
    young, old = t[t.age < 60], t[t.age >= 60]
    lines.append(f"  < 60 y (n = {len(young)}): A macro-F1 {young.macro_f1_A.mean():.3f}, B {young.macro_f1_B.mean():.3f}, "
                 f"gain {young.gain_macro_f1.mean():+.3f}")
    lines.append(f"  >= 60 y (n = {len(old)}): A macro-F1 {old.macro_f1_A.mean():.3f}, B {old.macro_f1_B.mean():.3f}, "
                 f"gain {old.gain_macro_f1.mean():+.3f}")
    lines.append("  per subject (age, A, B, gain): " + "; ".join(
        f"{int(r.age)} {r.macro_f1_A:.3f} {r.macro_f1_B:.3f} {r.gain_macro_f1:+.3f}" for r in t.itertuples()))

    ca, cb = summed_confusion(runs["A"]), summed_confusion(runs["B"])
    rec_a, rec_b = ca.diagonal() / ca.sum(1), cb.diagonal() / cb.sum(1)
    lines += ["", "ERRORS (confusion matrices summed over 5 seeds; rows = true stage)"]
    lines += [f"  recall {s:<5} A {ra:.3f}  B {rb:.3f}  diff {ra - rb:+.3f}" for s, ra, rb in zip(STAGE_NAMES, rec_a, rec_b)]
    diff = (cb - ca).astype(int)
    pairs = sorted(((diff[i, j], STAGE_NAMES[i], STAGE_NAMES[j]) for i in range(5) for j in range(5) if i != j),
                   reverse=True)
    lines.append("  confusions fewer in A than in B (B count - A count, over 5 seeds, true -> predicted):")
    lines += [f"    {ti:>5} -> {pj:<5} {d:+d}  (B {cb[STAGE_NAMES.index(ti), STAGE_NAMES.index(pj)]}, "
              f"A {ca[STAGE_NAMES.index(ti), STAGE_NAMES.index(pj)]})" for d, ti, pj in pairs[:6]]
    lines.append(f"  total errors: A {int(ca.sum() - ca.trace())}, B {int(cb.sum() - cb.trace())}")
    pd.DataFrame(ca, index=STAGE_NAMES, columns=STAGE_NAMES).to_csv(out / "confusion_A_sum.csv")
    pd.DataFrame(cb, index=STAGE_NAMES, columns=STAGE_NAMES).to_csv(out / "confusion_B_sum.csv")
    _common.write_text("\n".join(lines) + "\n", out / "age_errors.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
