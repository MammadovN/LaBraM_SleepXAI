"""Step 2b – sanity checks before the large trainings (thesis plan, stage 2).

  1. loading log: the pretrained weights fill 219/223 tensors; only the new head and its fc_norm are missing;
  2. majority baseline: always predict the most frequent training class (from the training labels only);
     accuracy / macro-F1 / kappa on the validation and test sets of every experiment - every model must beat it;
  3. overfit test: 64 training epochs, 100 optimisation steps; the training loss must fall close to zero,
     otherwise the training code is broken.

Example
  python scripts/02b_sanity_checks.py --data_path data/sleepedf
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Subset

import _common
from labram_sleep.constants import NUM_CLASSES, STAGE_NAMES
from labram_sleep.data import SleepEDFDataset, to_patches
from labram_sleep.models import build_model, load_pretrained_labram
from labram_sleep.models.electrodes import input_chans
from labram_sleep.training import seed_everything

EXPECTED_MISSING = {"fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"}


def check_loading(pretrained):
    model = build_model(qkv_bias=False, abs_pos_emb=True)
    loaded, missing = load_pretrained_labram(model, pretrained, verbose=True, time_patches=30,
                                             time_embed="interpolate")
    n_own = len(model.state_dict())
    ok = len(loaded) == 219 and n_own == 223 and set(missing) == EXPECTED_MISSING
    line = f"[{'PASS' if ok else 'FAIL'}] pretrained loading: {len(loaded)}/{n_own} tensors, missing {sorted(missing)}"
    return ok, line


def majority_baseline(data_path):
    with open(Path(data_path) / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    meta = pd.read_csv(Path(data_path) / "metadata.csv", usecols=["subject", "label"])
    rows = []
    for key, split in splits.items():
        train = meta.label[meta.subject.isin(split["train"])].to_numpy()
        majority = int(np.bincount(train, minlength=NUM_CLASSES).argmax())
        for part in ("val", "test"):
            y = meta.label[meta.subject.isin(split[part])].to_numpy()
            pred = np.full_like(y, majority)
            rows.append({"split": key, "part": part, "majority_class": STAGE_NAMES[majority],
                         "accuracy": round(float((y == pred).mean()), 4),
                         "macro_f1": round(float(f1_score(y, pred, labels=list(range(NUM_CLASSES)),
                                                          average="macro", zero_division=0)), 4),
                         "kappa": round(float(cohen_kappa_score(y, pred)), 4)})
    return pd.DataFrame(rows)


def overfit_test(data_path, pretrained, device, n=64, steps=100, lr=1e-4, seed=0):
    """Full fine-tuning on n training epochs, no regularisation; returns the loss curve and final accuracy."""
    seed_everything(seed)
    ds = SleepEDFDataset(data_path, "edf78", "train", normalization="uv100")
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(ds.labels == c)[0], n // NUM_CLASSES + (c < n % NUM_CLASSES),
                                     replace=False) for c in range(NUM_CLASSES)])
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=32, shuffle=True, num_workers=0)
    model = build_model(qkv_bias=False, abs_pos_emb=True)
    load_pretrained_labram(model, pretrained, verbose=False, time_patches=ds.n_patches, time_embed="interpolate")
    model.to(device).train()
    chans = input_chans(["FPZ", "PZ"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses, step = [], 0
    while step < steps:
        for x, y in loader:
            x, y = to_patches(x.to(device)), y.to(device)
            loss = torch.nn.functional.cross_entropy(model(x, input_chans=chans), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
            if step >= steps:
                break
    model.eval()
    with torch.no_grad():
        correct = sum((model(to_patches(x.to(device)), input_chans=chans).argmax(-1).cpu() == y).sum().item()
                      for x, y in DataLoader(Subset(ds, idx.tolist()), batch_size=64))
    return losses, correct / len(idx)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/sleepedf")
    p.add_argument("--pretrained", default="checkpoints/labram-base.pth")
    p.add_argument("--output_dir", default="results/sanity")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = _common.get_device(a.device)

    ok_load, line_load = check_loading(a.pretrained)
    base = majority_baseline(a.data_path)
    base.to_csv(out / "majority_baseline.csv", index=False)
    losses, acc = overfit_test(a.data_path, a.pretrained, device)
    ok_fit = losses[-1] < 0.05 and acc == 1.0
    _common.save_json({"loss_per_step": losses, "final_train_accuracy": acc}, out / "overfit_test.json")

    lines = [_common.git_info().__repr__(), line_load, "",
             "Majority-class baseline (class chosen from the training labels):", base.to_string(index=False), "",
             f"[{'PASS' if ok_fit else 'FAIL'}] overfit test (64 epochs, 100 steps, lr 1e-4, no regularisation): "
             f"loss {losses[0]:.3f} -> {losses[-1]:.4f} (min {min(losses):.4f}), accuracy on the 64 epochs {acc:.3f}"]
    _common.write_text("\n".join(lines) + "\n", out / "sanity_checks.txt")
    print("\n".join(lines))
    if not (ok_load and ok_fit):
        raise SystemExit("sanity checks FAILED")


if __name__ == "__main__":
    main()
