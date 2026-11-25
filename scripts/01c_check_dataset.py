"""Step 1c – checks before any model is trained (thesis plan, stage 0).

  * shape: one model input is [2 channels, 30 patches, 200 samples] (200 Hz x 30 s);
  * unit: µV / 100 (0.1 mV, as in LaBraM pretraining); value range printed over a random sample of
    training epochs (most values should lie within about ±2);
  * splits: for every experiment in splits.json, train / val / test share no subject (assert);
  * class counts per part of every experiment -> results/dataset/class_counts.csv (thesis table);
  * Sleep-EDF-20 folds: test / val subjects of each fold -> results/dataset/edf20_folds.csv.
Only the training split is opened to look at signal values.

Example
  python scripts/01c_check_dataset.py --data_path data/sleepedf
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from labram_sleep.constants import NUM_CLASSES, PATCH_SIZE, STAGE_NAMES
from labram_sleep.data import SleepEDFDataset, to_patches
from labram_sleep.data.integrity import assert_disjoint


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/sleepedf")
    p.add_argument("--output_dir", default="results/dataset")
    p.add_argument("--n_sample", type=int, default=2000, help="training epochs sampled for the value range")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    # shape and unit (training split only)
    ds = SleepEDFDataset(a.data_path, "edf78", "train", normalization="uv100")
    x, y = ds[0]
    patches = to_patches(x.unsqueeze(0))[0]
    assert tuple(patches.shape) == (2, ds.n_patches, PATCH_SIZE) == (2, 30, 200), patches.shape
    lines.append(f"Shape of one input: {tuple(patches.shape)} = (channels, patches, samples per patch); "
                 f"epoch 0 label {STAGE_NAMES[y]}, min {x.min():.3f}, max {x.max():.3f} (µV/100)")
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(ds), min(a.n_sample, len(ds)), replace=False)
    X = np.stack([ds[int(i)][0].numpy() for i in idx])
    lab = ds.labels[idx]
    q = np.percentile(X, [0.5, 2.5, 50, 97.5, 99.5])
    peak = np.abs(X).max(axis=(1, 2))
    lines += [f"Value range over {len(idx)} random training epochs (µV/100): 0.5/2.5/50/97.5/99.5 percentiles "
              + " / ".join(f"{v:.3f}" for v in q),
              f"  samples within ±2: {100 * (np.abs(X) <= 2).mean():.2f} %; epochs whose peak exceeds ±2: "
              f"{100 * (peak > 2).mean():.1f} % (" + ", ".join(
                  f"{s} {100 * (peak[lab == i] > 2).mean():.1f} %" for i, s in enumerate(STAGE_NAMES)) + ")", ""]

    # splits: disjoint subjects, class counts, Sleep-EDF-20 folds
    with open(Path(a.data_path) / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    meta = pd.read_csv(Path(a.data_path) / "metadata.csv", usecols=["subject", "label"])
    rows, folds = [], []
    for key, split in splits.items():
        assert_disjoint({part: set(split[part]) for part in ("train", "val", "test")})
        for part in ("train", "val", "test"):
            counts = np.bincount(meta.label[meta.subject.isin(split[part])], minlength=NUM_CLASSES)
            rows.append({"split": key, "part": part, "subjects": len(split[part]), "epochs": int(counts.sum()),
                         **{s: int(c) for s, c in zip(STAGE_NAMES, counts)}})
        if key.startswith("edf20_fold"):
            folds.append({"fold": int(key[len("edf20_fold"):]), "test_subjects": " ".join(map(str, split["test"])),
                          "val_subjects": " ".join(map(str, split["val"])), "n_train": len(split["train"])})
    tests = sorted(int(s) for f in folds for s in f["test_subjects"].split())
    assert tests == list(range(20)), "every Sleep-EDF-20 subject must be tested exactly once"
    table = pd.DataFrame(rows)
    table.to_csv(out / "class_counts.csv", index=False)
    pd.DataFrame(folds).sort_values("fold").to_csv(out / "edf20_folds.csv", index=False)
    lines += [f"All {len(splits)} experiments: train / val / test share no subject (asserted).",
              "Every Sleep-EDF-20 subject is in exactly one test fold (asserted).", "",
              "Class counts per part:", table.to_string(index=False), "",
              "Sleep-EDF-20 folds:", pd.DataFrame(folds).sort_values("fold").to_string(index=False)]
    _common.write_text("\n".join(lines) + "\n", out / "dataset_checks.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
