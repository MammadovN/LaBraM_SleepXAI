"""Step 3 – evaluate a finished run on its test set, once.

Reads everything from the checkpoint (architecture, normalization, channels, electrode slots, split) and
refuses to run if the run was already evaluated (the test set is used once, after all decisions were made on
the validation set) or if a test subject was used for training.

Writes to <run>/test/:
  test_metrics.json   accuracy, macro-F1, Cohen's kappa, per-class precision/recall/F1, confusion matrix, ECE
  test_report.txt     the same as text
  per_subject.csv     metrics per test subject (the unit of the statistical comparisons; epochs are not
                      independent samples)
  predictions.npz     epoch ids, labels, predictions, class probabilities

Example
  python scripts/03_evaluate_test.py --checkpoint runs/A_edf78_seed0/checkpoint-best.pth --data_path data/sleepedf
"""
import argparse
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

import _common
from labram_sleep.constants import NUM_CLASSES, STAGE_NAMES
from labram_sleep.data import SleepEDFDataset
from labram_sleep.data.integrity import check_checkpoint_leakage, subjects_of_files
from labram_sleep.models import load_finetuned_model
from labram_sleep.training import expected_calibration_error, format_report, predict


def per_subject_metrics(files, y, pred):
    """Accuracy, kappa and macro-F1 over the stages present in that subject's labels."""
    subj = np.array([next(iter(subjects_of_files([f]))) for f in files])
    rows = []
    for s in np.unique(subj):
        m = subj == s
        present = sorted(set(y[m].tolist()))
        rows.append({"subject": int(s), "epochs": int(m.sum()), "accuracy": float((y[m] == pred[m]).mean()),
                     "macro_f1": float(f1_score(y[m], pred[m], labels=present, average="macro", zero_division=0)),
                     "kappa": float(cohen_kappa_score(y[m], pred[m])),
                     **{f"f1_{STAGE_NAMES[c]}": float(f1_score(y[m], pred[m], labels=[c], average="macro",
                                                               zero_division=0)) if c in present else np.nan
                        for c in range(NUM_CLASSES)}})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", default=None, help="default: <run folder>/test")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    out = Path(a.output_dir) if a.output_dir else Path(a.checkpoint).parent / "test"
    if (out / "test_metrics.json").exists():
        raise SystemExit(f"{out} already holds a test evaluation - the test set is evaluated once per run")
    out.mkdir(parents=True, exist_ok=True)
    device = _common.get_device(a.device)

    model, args = load_finetuned_model(a.checkpoint, device)
    ds = SleepEDFDataset(a.data_path, args["split_key"], "test", normalization=args["normalization"],
                         channels=args.get("channels"))
    leakage = check_checkpoint_leakage(args, ds.files)
    probs, pred, y = predict(model, DataLoader(ds, batch_size=a.batch_size, num_workers=4), device,
                             input_chans=args.get("input_chans"))

    text, metrics, cm = format_report(y, pred, title=f"test | {a.checkpoint}")
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=list(range(NUM_CLASSES)),
                                                             zero_division=0)
    ece, bins = expected_calibration_error(probs, y)
    per_subject = per_subject_metrics(ds.files, y, pred)
    per_subject.to_csv(out / "per_subject.csv", index=False)
    result = {"checkpoint": a.checkpoint, "split_key": args["split_key"], "evaluated": datetime.datetime.now()
              .isoformat(timespec="seconds"), **_common.git_info(), "leakage_check": leakage,
              "test_subjects": sorted(subjects_of_files(ds.files)), "metrics": metrics,
              "per_class": {s: {"precision": float(pr), "recall": float(r), "f1": float(f), "support": int(n)}
                            for s, pr, r, f, n in zip(STAGE_NAMES, prec, rec, f1, support)},
              "confusion_matrix": cm, "confusion_matrix_row_normalised": (cm / cm.sum(1, keepdims=True)).round(4),
              "ece": ece, "calibration_bins": bins,
              "subject_level": {k: {"mean": float(per_subject[k].mean()), "sd": float(per_subject[k].std())}
                                for k in ("accuracy", "macro_f1", "kappa")}}
    text += (f"\n\nExpected calibration error (10 bins): {ece:.4f}\n"
             f"Subject level (n = {len(per_subject)}): macro-F1 {per_subject.macro_f1.mean():.4f} "
             f"± {per_subject.macro_f1.std():.4f}, kappa {per_subject.kappa.mean():.4f} ± {per_subject.kappa.std():.4f}")
    np.savez(out / "predictions.npz", files=np.array(ds.files), y=y, pred=pred, probs=probs)
    _common.write_text(text, out / "test_report.txt")
    _common.save_json(result, out / "test_metrics.json")
    print(text)


if __name__ == "__main__":
    main()
