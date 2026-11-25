"""Step 1 (final protocol) – build the Sleep-EDF dataset, its subject splits and the quality checks.

Every parameter is read from the config (default configs/sleepedf.yaml):
  1. all nights of the 78 Sleep Cassette subjects -> <out_dir>/nights, metadata.csv, build_report.txt
     (per night: channels, labels, Wake +-30 min, 0.5-45 Hz at 100 Hz, 200 Hz, flat/extreme epochs counted);
  2. splits.json, written once and read by every experiment:
       edf78           Sleep-EDF-78 hold-out, subject-wise 70/10/20, age-stratified
       edf20_fold0..4  Sleep-EDF-20 (subjects 0-19) subject-wise 5-fold CV, 4 test + 2 validation subjects per fold
  3. qa/: class distribution per set, epochs per subject, hypnograms, spectra per stage, example epochs and
     the physiological checks (exit code 1 if one fails).
The raw PhysioNet files are only read. The config and the git commit of this code are stored with the data.

Example
  python scripts/01_build_dataset.py                            # build + splits + QA
  python scripts/01_build_dataset.py --qa_only                  # rerun the quality checks only
"""
import argparse
import json
import os
import sys

import _common
from labram_sleep.data.qa import run_qa
from labram_sleep.data.sleepedf import build_dataset, load_config, load_demographics, make_splits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/sleepedf.yaml")
    p.add_argument("--qa_only", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    out = cfg["paths"]["out_dir"]
    split_file = os.path.join(out, "splits.json")

    if not a.qa_only:
        provenance = {**_common.git_info(), "config": a.config, "command": " ".join(sys.argv)}
        if provenance["git_dirty"]:
            print("[warning] uncommitted code changes: the build report records the last commit only")
        report = build_dataset(cfg, provenance)
        print(open(os.path.join(out, "build_report.txt"), encoding="utf-8").read())
        if os.path.exists(split_file):
            raise FileExistsError(f"{split_file} exists already; splits are written once")
        splits = make_splits(cfg, load_demographics(cfg))
        _common.save_json({**splits, "provenance": report["provenance"]}, split_file)
        for key, summary in splits["summary"].items():
            print(f"--> {key}: " + "; ".join(f"{p} {v['n']} subjects, age {v['age_min']}-{v['age_max']} "
                                            f"(mean {v['age_mean']}), {v['female']} F" for p, v in summary.items()))

    with open(split_file, encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    checks = run_qa(out, cfg, splits)
    failed = [c["check"] for c in checks if not c["passed"]]
    if failed:
        raise SystemExit(f"physiological checks FAILED: {failed} - inspect {out}/qa before using the data")


if __name__ == "__main__":
    main()
