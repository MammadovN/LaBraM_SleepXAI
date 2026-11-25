"""Data-integrity checks: train/val/test never share a subject, and a checkpoint is never evaluated on its own
training subjects."""
import os
import re

_SUB = re.compile(r"^sub_(\d+)_")


def subjects_of_files(files):
    """Subject ids of epoch ids / file names of the form sub_<id>_..."""
    out = set()
    for f in files:
        m = _SUB.match(os.path.basename(str(f)))
        if m is None:
            raise ValueError(f"cannot read the subject of '{f}'")
        out.add(int(m.group(1)))
    return out


def assert_disjoint(subjects_by_part):
    """subjects_by_part: {part: set of subject ids}; raises if any two parts share a subject."""
    parts = list(subjects_by_part)
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            both = subjects_by_part[a] & subjects_by_part[b]
            if both:
                raise AssertionError(f"subjects {sorted(both)} appear in both '{a}' and '{b}'")


def check_checkpoint_leakage(train_args, eval_files, allow=False):
    """Compare the subjects of `eval_files` with the training subjects stored in the checkpoint by
    scripts/02_finetune.py. Returns "passed"; raises on leakage (or prints a warning if allow=True)."""
    train = set(train_args.get("train_subjects") or [])
    if not train:
        raise ValueError("the checkpoint stores no training subjects - it was not produced by scripts/02_finetune.py")
    leaked = sorted(train & subjects_of_files(eval_files))
    if leaked:
        msg = f"LEAKAGE: evaluated subjects {leaked} were used for training"
        if not allow:
            raise AssertionError(msg + " - pass --allow_leakage to evaluate anyway")
        print(f"[warning] {msg}")
        return msg
    print(f"--> leakage check passed: evaluated subjects {sorted(subjects_of_files(eval_files))} "
          f"not in the training set")
    return "passed"
