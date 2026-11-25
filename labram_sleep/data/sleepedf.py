"""Sleep-EDF Sleep Cassette -> one file per night (final thesis protocol). All parameters: configs/sleepedf.yaml.

Per night (subject s, night n):
  1. read the PSG with MNE, keep the configured EEG channels in the configured order (sampling rate checked);
  2. attach the hypnogram with raw.set_annotations (aligns label times with the signal); W/1/2/3/4/R -> 0/1/2/3/3/4,
     movement time and "?" are dropped;
  3. band-pass at the native 100 Hz (no notch: 50 Hz is the Nyquist frequency), then resample to 200 Hz;
  4. cut every scored annotation into non-overlapping 30 s epochs on the hypnogram's 30 s grid;
     epoch_index = onset / 30 s, i.e. the epoch's position in the night (gaps stay visible);
  5. keep Wake only from 30 min before the first to 30 min after the last sleep epoch;
  6. flag flat (std ~ 0) and extreme (> ±500 µV) epochs - counted, removed only if configured;
  7. per-channel mean/std of the night (unflagged kept epochs) for night-wise normalization.

Output (<out_dir>):
  nights/sub_<ss>_n<n>_X.npy   [epochs, channels, 6000] float32 µV (memory-mappable)
  nights/sub_<ss>_n<n>.npz     y, epoch_index, start_s, flat, extreme, ch_mean, ch_std
  metadata.csv                 one row per kept epoch (subject, night, age, sex, label, file, row, ...)
  splits.json                  subject lists of every experiment (written once, read by all experiments)
  config.yaml, build_report.json/.txt
"""
import glob
import json
import math
import os
from fractions import Fraction

import mne
import numpy as np
import pandas as pd
import yaml

STAGES = ["Wake", "N1", "N2", "N3", "REM"]


# ---------------------------------------------------------------------------------------------- config
def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("seed", "paths", "subjects", "signal", "labels", "wake_trim_minutes", "artifacts", "split", "qa"):
        if key not in cfg:
            raise KeyError(f"{path}: missing '{key}'")
    sig = cfg["signal"]
    if sig["notch"] is not None:
        raise ValueError("notch filtering is not part of this protocol (100 Hz data, 45 Hz low-pass)")
    if sig["h_freq"] >= sig["expected_sfreq"] / 2:
        raise ValueError("h_freq must be below the Nyquist frequency of the recordings")
    if abs(sum(cfg["split"]["fractions"]) - 1) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    return cfg


def epoch_samples(cfg):
    n = cfg["signal"]["target_sfreq"] * cfg["signal"]["epoch_seconds"]
    if n != int(n):
        raise ValueError("target_sfreq * epoch_seconds must be an integer number of samples")
    return int(n)


def sc_subjects(cfg):
    s = cfg["subjects"]
    return [i for i in range(s["first"], s["last"] + 1) if i not in s["nonexistent"]]


def edf20_subjects(cfg):
    return [i for i in sc_subjects(cfg) if i <= cfg["subjects"]["edf20_last"]]


def night_name(subject, night):
    return f"sub_{subject:02d}_n{night}"


# ---------------------------------------------------------------------------------------------- inputs
def find_recording(cfg, subject, night):
    """(psg_path, hypnogram_path), or None if PhysioNet has no such night."""
    d = os.path.join(cfg["paths"]["raw_dir"], cfg["paths"]["edf_subdir"])
    # SC4<ss><n><v>0-PSG.edf: the letter <v> (E, F or G) is the PhysioNet file version; the hypnogram of the same
    # night carries the same letter plus the scorer code (SC4<ss><n><v><scorer>-Hypnogram.edf)
    psg = glob.glob(os.path.join(d, f"SC4{subject:02d}{night}[A-Z]0-PSG.edf"))
    if not psg:
        if glob.glob(os.path.join(d, f"SC4{subject:02d}{night}*-Hypnogram.edf")):
            raise FileNotFoundError(f"subject {subject} night {night}: hypnogram without PSG")
        return None
    version = os.path.basename(psg[0])[6]
    hyp = glob.glob(os.path.join(d, f"SC4{subject:02d}{night}{version}?-Hypnogram.edf"))
    if len(psg) != 1 or len(hyp) != 1:
        raise FileNotFoundError(f"subject {subject} night {night}: expected one PSG and one hypnogram, "
                                f"found {psg} / {hyp}")
    return psg[0], hyp[0]


def load_demographics(cfg):
    """One row per (subject, night): age, sex ('F'/'M'), from PhysioNet's SC-subjects.xls."""
    d = pd.read_excel(cfg["paths"]["demographics"])
    d = d.rename(columns={"sex (F=1)": "sex_code"})
    if set(d["sex_code"]) - {1, 2}:
        raise ValueError("unexpected sex codes in SC-subjects.xls")
    d["sex"] = d["sex_code"].map({1: "F", 2: "M"})
    if d.groupby("subject")[["age", "sex"]].nunique().max().max() > 1:
        raise ValueError("age/sex differ between the two nights of a subject")
    return d[["subject", "night", "age", "sex"]]


# ---------------------------------------------------------------------------------------------- one night
def read_night(psg, hyp, cfg):
    """Filtered, resampled signal in µV [channels, samples] and the scored 30 s epochs.

    Returns data, starts (sample index of each epoch), labels, epoch_index, dropped (counts of 30 s epochs
    removed before trimming, by reason)."""
    sig = cfg["signal"]
    raw = mne.io.read_raw_edf(psg, include=sig["channels"], preload=True, verbose=False)
    raw.reorder_channels(sig["channels"])
    if raw.ch_names != sig["channels"]:
        raise ValueError(f"{psg}: channels {raw.ch_names} != {sig['channels']}")
    if raw.info["sfreq"] != sig["expected_sfreq"]:
        raise ValueError(f"{psg}: sampling rate {raw.info['sfreq']} != {sig['expected_sfreq']}")
    raw.set_annotations(mne.read_annotations(hyp), emit_warning=False)

    raw.filter(l_freq=sig["l_freq"], h_freq=sig["h_freq"], verbose=False)     # native rate, before resampling
    raw.resample(sig["target_sfreq"], verbose=False)
    data = raw.get_data(units="uV")
    sfreq, epoch_s = raw.info["sfreq"], sig["epoch_seconds"]
    n = epoch_samples(cfg)

    dropped = {}
    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        if desc not in cfg["labels"]:
            dropped[desc] = dropped.get(desc, 0) + int(dur // epoch_s)
    event_id = {d: i + 1 for i, d in enumerate(cfg["labels"]) if d in set(raw.annotations.description)}
    events, _ = mne.events_from_annotations(raw, event_id=event_id, chunk_duration=epoch_s, verbose=False)
    code_to_label = {code: cfg["labels"][d] for d, code in event_id.items()}

    starts = events[:, 0] - raw.first_samp
    inside = starts + n <= data.shape[1]
    if (~inside).any():
        dropped["beyond end of signal"] = int((~inside).sum())
    starts, codes = starts[inside], events[inside, 2]
    grid = starts / (sfreq * epoch_s)
    if not np.allclose(grid, np.round(grid)):
        raise ValueError(f"{hyp}: epochs are not on the {epoch_s} s grid")
    epoch_index = np.round(grid).astype(int)
    if len(np.unique(epoch_index)) != len(epoch_index):
        raise ValueError(f"{hyp}: overlapping epochs")
    labels = np.array([code_to_label[c] for c in codes], dtype=np.int64)
    order = np.argsort(epoch_index)
    return data, starts[order], labels[order], epoch_index[order], dropped


def wake_trim_mask(labels, epoch_index, minutes, epoch_seconds):
    """Keep epochs from `minutes` before the first to `minutes` after the last non-Wake epoch."""
    sleep = epoch_index[labels != 0]
    if len(sleep) == 0:
        return np.zeros(len(labels), bool)
    margin = int(round(minutes * 60 / epoch_seconds))          # 30 min = 60 epochs
    return (epoch_index >= sleep.min() - margin) & (epoch_index <= sleep.max() + margin)


def artifact_flags(X, cfg):
    """flat: any channel std < flat_std_uv; extreme: any channel |x| > max_abs_uv. Also per-channel std/peak."""
    a = cfg["artifacts"]
    std = X.std(axis=-1)
    peak = np.abs(X).max(axis=-1)
    return (std < a["flat_std_uv"]).any(axis=1), (peak > a["max_abs_uv"]).any(axis=1), std, peak


def process_night(psg, hyp, cfg):
    """One night -> dict of arrays (kept epochs) + counts for the build report."""
    data, starts, labels, epoch_index, dropped = read_night(psg, hyp, cfg)
    n = epoch_samples(cfg)
    before_trim = np.bincount(labels, minlength=5)
    keep = wake_trim_mask(labels, epoch_index, cfg["wake_trim_minutes"], cfg["signal"]["epoch_seconds"])
    starts, labels, epoch_index = starts[keep], labels[keep], epoch_index[keep]
    X = np.stack([data[:, s:s + n] for s in starts]).astype(np.float32)
    after_trim = np.bincount(labels, minlength=5)

    flat, extreme, std, peak = artifact_flags(X, cfg)
    bad = flat | extreme
    counts = {"before_trim": before_trim.tolist(), "after_trim": after_trim.tolist(),
              "dropped_before_trim": dropped,
              "flat": np.bincount(labels[flat], minlength=5).tolist(),
              "extreme": np.bincount(labels[extreme], minlength=5).tolist(),
              "flagged": np.bincount(labels[bad], minlength=5).tolist()}
    if cfg["artifacts"]["drop"]:
        X, labels, epoch_index, starts = X[~bad], labels[~bad], epoch_index[~bad], starts[~bad]
        flat, extreme, std, peak = flat[~bad], extreme[~bad], std[~bad], peak[~bad]
    counts["final"] = np.bincount(labels, minlength=5).tolist()

    clean = ~(flat | extreme)          # night statistics never use flagged epochs
    if not clean.any():
        raise ValueError(f"{psg}: no unflagged epochs to compute the night statistics")
    ch_mean = X[clean].mean(axis=(0, 2), dtype=np.float64)
    ch_std = X[clean].std(axis=(0, 2), dtype=np.float64)
    return {"X": X, "y": labels, "epoch_index": epoch_index, "start_s": starts / cfg["signal"]["target_sfreq"],
            "flat": flat, "extreme": extreme, "std": std, "peak": peak, "ch_mean": ch_mean, "ch_std": ch_std,
            "counts": counts}


# ---------------------------------------------------------------------------------------------- build
def build_dataset(cfg, provenance=None):
    """Process every night of every configured subject into cfg.paths.out_dir. Returns the build report."""
    out = cfg["paths"]["out_dir"]
    nights_dir = os.path.join(out, "nights")
    if os.path.isdir(nights_dir) and os.listdir(nights_dir):
        raise FileExistsError(f"{nights_dir} is not empty - remove {out} first so no stale data is mixed in")
    os.makedirs(nights_dir, exist_ok=True)
    demo = load_demographics(cfg).set_index(["subject", "night"])
    channels = cfg["signal"]["channels"]

    rows, per_night, missing = [], [], []
    for s in sc_subjects(cfg):
        for night in cfg["subjects"]["nights"]:
            rec = find_recording(cfg, s, night)
            if rec is None:
                missing.append([s, night])
                print(f"    subject {s:2d} night {night}: not available on PhysioNet - skipped", flush=True)
                continue
            if (s, night) not in demo.index:
                raise KeyError(f"subject {s} night {night} has a recording but no row in SC-subjects.xls")
            r = process_night(*rec, cfg)
            name = night_name(s, night)
            np.save(os.path.join(nights_dir, f"{name}_X.npy"), r["X"])
            np.savez(os.path.join(nights_dir, f"{name}.npz"), y=r["y"], epoch_index=r["epoch_index"],
                     start_s=r["start_s"], flat=r["flat"], extreme=r["extreme"], ch_mean=r["ch_mean"],
                     ch_std=r["ch_std"])
            age, sex = demo.loc[(s, night), ["age", "sex"]]
            meta = pd.DataFrame({"subject": s, "night": night, "age": int(age), "sex": sex, "label": r["y"],
                                 "stage": [STAGES[i] for i in r["y"]], "file": f"{name}_X.npy",
                                 "row": np.arange(len(r["y"])), "epoch_index": r["epoch_index"],
                                 "start_s": r["start_s"], "flat": r["flat"], "extreme": r["extreme"]})
            for c, ch in enumerate(channels):
                meta[f"std_uv_{ch}"] = r["std"][:, c]
                meta[f"peak_uv_{ch}"] = r["peak"][:, c]
            rows.append(meta)
            per_night.append({"subject": s, "night": night, "psg": os.path.basename(rec[0]),
                              "hypnogram": os.path.basename(rec[1]), **r["counts"],
                              "ch_mean_uv": r["ch_mean"].tolist(), "ch_std_uv": r["ch_std"].tolist()})
            c = r["counts"]
            print(f"    subject {s:2d} night {night}: {sum(c['before_trim']):5d} -> {sum(c['final']):5d} epochs "
                  f"{c['final']}  flagged {sum(c['flagged'])}", flush=True)

    metadata = pd.concat(rows, ignore_index=True)
    metadata.to_csv(os.path.join(out, "metadata.csv"), index=False)
    report = summarize_build(cfg, per_night, missing, metadata, provenance)
    with open(os.path.join(out, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    with open(os.path.join(out, "build_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out, "build_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text(report))
    exp = cfg["subjects"]
    if report["n_subjects"] != exp["expected_subjects"] or report["n_nights"] != exp["expected_nights"]:
        raise RuntimeError(f"expected {exp['expected_subjects']} subjects / {exp['expected_nights']} nights, "
                           f"got {report['n_subjects']} / {report['n_nights']} (see build_report.txt)")
    return report


def summarize_build(cfg, per_night, missing, metadata, provenance):
    def total(key):
        return np.sum([r[key] for r in per_night], axis=0).astype(int).tolist()

    dropped = {}
    for r in per_night:
        for k, v in r["dropped_before_trim"].items():
            dropped[k] = dropped.get(k, 0) + v
    before, after, final = total("before_trim"), total("after_trim"), total("final")
    peaks = metadata[[c for c in metadata.columns if c.startswith("peak_uv_")]].max(axis=1)
    thresholds = {str(t): {s: float((peaks[metadata.label == i] > t).mean() * 100) for i, s in enumerate(STAGES)}
                  for t in cfg["artifacts"]["report_thresholds_uv"]}
    return {"provenance": provenance or {}, "n_subjects": len({r["subject"] for r in per_night}),
            "n_nights": len(per_night), "missing_nights": missing,
            "epochs_dropped_before_trim_by_annotation": dropped,
            "epochs_before_trim": before, "epochs_after_trim": after, "epochs_final": final,
            "wake_share_before_trim": before[0] / sum(before), "wake_share_after_trim": after[0] / sum(after),
            "artifacts_flat": total("flat"), "artifacts_extreme": total("extreme"),
            "artifacts_flagged": total("flagged"), "artifacts_dropped": bool(cfg["artifacts"]["drop"]),
            "pct_epochs_above_threshold_uv": thresholds, "nights": per_night}


def report_text(r):
    def stages(v):
        return ", ".join(f"{s} {x}" for s, x in zip(STAGES, v)) + f"  (total {sum(v)})"

    prov = r["provenance"]
    lines = [f"Sleep-EDF build report  |  code {prov.get('git_commit', '?')}"
             f"{' (uncommitted changes)' if prov.get('git_dirty') else ''}",
             f"subjects {r['n_subjects']}, nights {r['n_nights']}, missing nights {r['missing_nights']}",
             f"30 s epochs dropped before trimming (unscored / outside the signal): "
             f"{r['epochs_dropped_before_trim_by_annotation']}",
             f"epochs before Wake trimming: {stages(r['epochs_before_trim'])}",
             f"epochs after Wake trimming : {stages(r['epochs_after_trim'])}",
             f"Wake share: {100 * r['wake_share_before_trim']:.1f}% -> {100 * r['wake_share_after_trim']:.1f}%",
             f"flat epochs                : {stages(r['artifacts_flat'])}",
             f"extreme-amplitude epochs   : {stages(r['artifacts_extreme'])}",
             f"flagged epochs {'REMOVED' if r['artifacts_dropped'] else 'kept (count only)'}: "
             f"{stages(r['artifacts_flagged'])}",
             f"final epochs               : {stages(r['epochs_final'])}", "",
             "share of epochs with peak |amplitude| above threshold (max over channels), % per stage:"]
    for t, v in r["pct_epochs_above_threshold_uv"].items():
        lines.append(f"  > {float(t):5.0f} uV: " + ", ".join(f"{s} {x:.2f}" for s, x in v.items()))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- splits
def _block_size(fractions):
    return math.lcm(*(Fraction(f).limit_denominator(1000).denominator for f in fractions))


def stratified_holdout(ages, fractions, seed):
    """Subject-wise split stratified by age: subjects sorted by age are cut into blocks of B (smallest size with
    an integer number per part, 10 for 70/10/20); each block is distributed at random in the given proportions.
    The last, incomplete block makes the totals equal round(fraction * N)."""
    parts = ("train", "val", "test")
    rng = np.random.default_rng(seed)
    subs = sorted(ages, key=lambda s: (ages[s], s))
    n, B = len(subs), _block_size(fractions)
    per_block = [int(round(f * B)) for f in fractions]
    targets = [int(round(f * n)) for f in fractions[:-1]]
    targets.append(n - sum(targets))
    out = {p: [] for p in parts}
    for i in range(0, n, B):
        block = [int(s) for s in rng.permutation(subs[i:i + B])]
        counts = per_block if len(block) == B else [t - len(out[p]) for t, p in zip(targets, parts)]
        if min(counts) < 0 or sum(counts) != len(block):
            raise ValueError("cannot reach the target split sizes")
        for p, c in zip(parts, counts):
            out[p] += block[:c]
            block = block[c:]
    return {p: sorted(v) for p, v in out.items()}


def stratified_cv(ages, k, n_val, seed):
    """k-fold subject-wise CV stratified by age (each block of k age-sorted subjects is spread over the k folds);
    validation subjects of a fold: one at random from each of n_val age groups of the non-test subjects."""
    rng = np.random.default_rng(seed)
    subs = sorted(ages, key=lambda s: (ages[s], s))
    tests = [[] for _ in range(k)]
    for i in range(0, len(subs), k):
        block = subs[i:i + k]
        for s, f in zip(rng.permutation(block), rng.permutation(k)[:len(block)]):
            tests[f].append(int(s))
    folds = []
    for test in tests:
        rest = [s for s in subs if s not in test]
        val = [int(rng.choice(g)) for g in np.array_split(rest, n_val)]
        folds.append({"train": sorted(int(s) for s in rest if s not in val), "val": sorted(val),
                      "test": sorted(test)})
    return folds


def check_split(split, name=""):
    a, b, c = (set(split[p]) for p in ("train", "val", "test"))
    if not (a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c)):
        raise AssertionError(f"split {name}: a subject appears in two of train/val/test")


def make_splits(cfg, demographics):
    ages = demographics.groupby("subject")["age"].first().to_dict()
    sexes = demographics.groupby("subject")["sex"].first().to_dict()
    sp = cfg["split"]
    splits = {"edf78": stratified_holdout({s: ages[s] for s in sc_subjects(cfg)}, sp["fractions"], cfg["seed"])}
    folds = stratified_cv({s: ages[s] for s in edf20_subjects(cfg)}, sp["edf20_folds"], sp["edf20_val_subjects"],
                          cfg["seed"])
    for i, f in enumerate(folds):
        splits[f"edf20_fold{i}"] = f
    if sorted(x for f in folds for x in f["test"]) != edf20_subjects(cfg):
        raise AssertionError("Sleep-EDF-20 folds do not test every subject exactly once")
    summary = {}
    for key, split in splits.items():
        check_split(split, key)
        summary[key] = {p: {"n": len(v), "age_mean": round(float(np.mean([ages[s] for s in v])), 1) if v else None,
                            "age_min": int(min(ages[s] for s in v)) if v else None,
                            "age_max": int(max(ages[s] for s in v)) if v else None,
                            "female": int(sum(sexes[s] == "F" for s in v))} for p, v in split.items()}
    return {"seed": cfg["seed"], "method": "age-stratified, subject-wise (both nights of a subject together)",
            "splits": splits, "summary": summary}


def loso_folds(ages, n_val, seed):
    """Leave-one-subject-out: one fold per subject (its test set); validation subjects of a fold: one at random
    from each of n_val age groups of the other subjects; the rest train."""
    rng = np.random.default_rng(seed)
    subs = sorted(ages, key=lambda s: (ages[s], s))
    folds = []
    for test in sorted(ages):
        rest = [s for s in subs if s != test]
        val = [int(rng.choice(g)) for g in np.array_split(rest, n_val)]
        folds.append({"train": sorted(int(s) for s in rest if s not in val), "val": sorted(val), "test": [int(test)]})
    return folds


def load_split(root, key):
    """Subject lists {train, val, test} of one experiment from <root>/splits.json (checked for overlap).

    Experiments added after the build (the Sleep-EDF-20 leave-one-subject-out folds) live in
    <root>/splits_extra.json, so splits.json - and the checksum stored with every earlier run - never changes."""
    with open(os.path.join(root, "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    extra_file = os.path.join(root, "splits_extra.json")
    if os.path.exists(extra_file):
        with open(extra_file, encoding="utf-8") as f:
            extra = json.load(f)["splits"]
        if set(extra) & set(splits):
            raise ValueError(f"{extra_file} redefines {sorted(set(extra) & set(splits))}")
        splits = {**splits, **extra}
    if key not in splits:
        raise KeyError(f"split '{key}' not in {root}/splits.json or splits_extra.json (available: {sorted(splits)})")
    check_split(splits[key], key)
    return splits[key]


