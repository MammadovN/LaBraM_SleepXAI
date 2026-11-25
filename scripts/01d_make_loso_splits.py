"""Step 1d – Sleep-EDF-20 leave-one-subject-out folds (20-fold CV, as in the sleep-staging literature).

Writes <data_path>/splits_extra.json once, with experiments edf20_loso0 .. edf20_loso19: the test set of fold i is
the i-th Sleep-EDF-20 subject; 2 validation subjects (one per age half of the others, seeded); 17 train subjects.
splits.json is not touched, so the checksum recorded by every earlier run stays valid.

Example
  python scripts/01d_make_loso_splits.py --data_path data/sleepedf
"""
import argparse
import os

import _common
from labram_sleep.data.sleepedf import (check_split, edf20_subjects, load_config, load_demographics, load_split,
                                        loso_folds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/sleepedf")
    a = p.parse_args()
    out = os.path.join(a.data_path, "splits_extra.json")
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists already; splits are written once")
    cfg = load_config(os.path.join(a.data_path, "config.yaml"))
    ages = load_demographics(cfg).groupby("subject")["age"].first().to_dict()
    subjects = edf20_subjects(cfg)
    folds = loso_folds({s: ages[s] for s in subjects}, cfg["split"]["edf20_val_subjects"], cfg["seed"])
    splits = {f"edf20_loso{i}": f for i, f in enumerate(folds)}
    for k, s in splits.items():
        check_split(s, k)
    if sorted(x for f in folds for x in f["test"]) != subjects:
        raise AssertionError("LOSO folds do not test every Sleep-EDF-20 subject exactly once")
    _common.save_json({"seed": cfg["seed"], "method": "Sleep-EDF-20 leave-one-subject-out; 2 validation subjects "
                       "per fold, one from each age half of the other subjects", "provenance": _common.git_info(),
                       "splits": splits}, out)
    load_split(a.data_path, "edf20_loso0")   # the loader sees the new experiments and no clash with splits.json
    for k, s in splits.items():
        print(f"--> {k}: test {s['test']}, val {s['val']}, {len(s['train'])} train")


if __name__ == "__main__":
    main()
