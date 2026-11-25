"""Step 24 – descriptive dataset and pipeline facts quoted in thesis sections 2.1-2.2 that no other step writes.

Reads only (raw EDF headers, hypnograms, metadata.csv, the filter and patch-encoder definitions) and writes one
report:
  1. age groups of the 78 subjects (10-year bins)                                     -> tab:yasqrup
  2. epochs per night after the wake trim (min / median / max)                        -> section 2.1.1
  3. signals of an SC recording from the EDF header (label, rate, transducer, filter) -> tab:kanallar
  4. recording length per night (hours)                                               -> 2.1.4, tab:datasaxlama
  5. where the unscored '?' epochs lie (runs lasting to the end of the recording)    -> section 2.1.3
  6. size of the raw and processed data folders                                       -> tab:datasaxlama
  7. band-pass filter: length, -6 dB points, attenuation at 50 Hz, pass-band ripple   -> tab:filtr
  8. patch encoder: output positions and parameter count                              -> tab:patchmovqe, tab:patchparam

Example
  python scripts/24_dataset_facts.py --data_path data/sleepedf --output results/dataset/dataset_facts.txt
"""
import argparse
import glob
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch

import _common  # noqa: F401  (puts the repository root on sys.path)
from labram_sleep.data.sleepedf import find_recording, load_config, sc_subjects
from labram_sleep.models.labram import TemporalConv
from labram_sleep.models.loading import build_model


def edf_header(path):
    """Per-signal fields of the EDF header (fixed-width ASCII, EDF specification) and the recording length in s."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns = int(head[252:256])
        n_records, rec_dur = int(head[236:244]), float(head[244:252])
        body = f.read(ns * 256).decode("latin-1")

    def field(offset, width):
        return [body[offset + i * width: offset + (i + 1) * width].strip() for i in range(ns)]

    o = 0
    out = {}
    for name, width in [("label", 16), ("transducer", 80), ("unit", 8), ("phys_min", 8), ("phys_max", 8),
                        ("dig_min", 8), ("dig_max", 8), ("prefilter", 80), ("samples_per_record", 8)]:
        out[name] = field(o, width)
        o += ns * width
    t = pd.DataFrame(out)
    t["rate_hz"] = t.samples_per_record.astype(int) / rec_dur
    return t, n_records * rec_dur


def folder_gb(path):
    return sum(os.path.getsize(p) for p in glob.glob(os.path.join(path, "**", "*"), recursive=True)
               if os.path.isfile(p)) / 1e9


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/sleepedf")
    p.add_argument("--output", default="results/dataset/dataset_facts.txt")
    a = p.parse_args()
    cfg = load_config(Path(a.data_path) / "config.yaml")
    meta = pd.read_csv(Path(a.data_path) / "metadata.csv", usecols=["subject", "night", "age"])
    lines = []

    # 1. age groups
    ages = meta.groupby("subject").age.first()
    bins = ((ages - 25) // 10 * 10 + 25).clip(upper=95)               # 25-34, 35-44, ... ; 95-101 in the last bin
    lines += ["1. age groups (subjects)"] + [f"   {b}-{b + 9 if b < 95 else 101}: {n}"
                                             for b, n in bins.value_counts().sort_index().items()]
    lines += [f"   total {len(ages)}", ""]

    # 2. epochs per night after the wake trim
    per_night = meta.groupby(["subject", "night"]).size()
    nights_per_subject = per_night.groupby(level="subject").size().value_counts().sort_index()
    lines += ["2. nights per subject: " + ", ".join(f"{k} night(s): {n} subjects" for k, n in nights_per_subject.items()),
              "   epochs per night after the wake trim",
              f"   nights {len(per_night)}, min {per_night.min()}, median {per_night.median():.0f} "
              f"({per_night.median() * 30 / 3600:.1f} h), max {per_night.max()}", ""]

    # 3.-5. raw headers and hypnograms of every night
    hours, q_pos, header, q_end, q_end_nights = [], [], None, 0, set()
    for s in sc_subjects(cfg):
        for night in (1, 2):
            rec = find_recording(cfg, s, night)
            if rec is None:
                continue
            h, length = edf_header(rec[0])
            header = h if header is None else header
            hours.append(length / 3600)
            ann = mne.read_annotations(rec[1])
            for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
                if desc == "Sleep stage ?":                     # only the part inside the signal, as in the build
                    dur = min(dur, length - onset)                # (set_annotations clips at the end of the data)
                    k = max(int(dur // 30), 0)
                    q_pos += list((onset + 30 * np.arange(k) + 15) / length)
                    if k and onset + dur >= length - 30:          # unscored run that lasts to the end of the signal
                        q_end += k
                        q_end_nights.add((s, night))
    lines += ["3. signals of an SC recording (EDF header of the first night)",
              header[["label", "rate_hz", "transducer", "prefilter"]].to_string(index=False), ""]
    hours = np.array(hours)
    lines += ["4. recording length",
              f"   nights {len(hours)}, min {hours.min():.1f} h, median {np.median(hours):.1f} h, "
              f"max {hours.max():.1f} h", ""]
    q_pos = np.array(q_pos)
    lines += ["5. unscored '?' epochs",
              f"   {len(q_pos)} epochs inside the signal; in runs that last to the end of the recording: "
              f"{q_end} ({q_end / len(q_pos):.1%}, {len(q_end_nights)} nights); "
              f"in the last 10 % of the recording: {np.mean(q_pos >= 0.9):.1%}", ""]

    # 6. folder sizes
    lines += ["6. folder sizes",
              f"   raw {cfg['paths']['raw_dir']}: {folder_gb(cfg['paths']['raw_dir']):.1f} GB (10^9 bytes)",
              f"   processed {a.data_path}: {folder_gb(a.data_path):.1f} GB (10^9 bytes)", ""]

    # 7. band-pass filter exactly as raw.filter() builds it in read_night (MNE defaults, native rate)
    sig = cfg["signal"]
    fs = sig["expected_sfreq"]
    h = mne.filter.create_filter(None, fs, sig["l_freq"], sig["h_freq"], verbose=False)
    freqs = np.linspace(0, fs / 2, 20001)
    resp = np.abs(np.fft.rfft(h, 2 * (len(freqs) - 1)))
    db = 20 * np.log10(np.maximum(resp, 1e-12))

    def at(f):
        return db[np.argmin(np.abs(freqs - f))]

    low, high = freqs < 10, freqs >= 10                               # -6 dB (amplitude 1/2) on each edge
    half = (freqs[low][np.argmin(np.abs(db[low] + 6.02))], freqs[high][np.argmin(np.abs(db[high] + 6.02))])
    band = (freqs >= sig["l_freq"]) & (freqs <= sig["h_freq"])
    lines += ["7. band-pass filter (MNE " + mne.__version__ + f", {fs:.0f} Hz)",
              f"   length {len(h)} taps = {len(h) / fs:.2f} s",
              f"   -6 dB at {half[0]:.2f} Hz and {half[1]:.2f} Hz",
              f"   at 50 Hz: {at(50):.1f} dB",
              f"   pass-band {sig['l_freq']}-{sig['h_freq']} Hz: max deviation {np.abs(db[band]).max():.3f} dB", ""]

    # 8. patch encoder
    enc = TemporalConv()
    with torch.no_grad():
        out = enc.conv1(torch.zeros(1, 1, 1, 200))
    per_layer = {n: sum(w.numel() for w in m.parameters()) for n, m in enc.named_children()
                 if list(m.parameters())}
    lines += ["8. patch encoder (TemporalConv)",
              f"   first convolution: 200 samples -> {out.shape[-1]} positions x {out.shape[1]} filters "
              f"= {out.shape[-1] * out.shape[1]} values per token",
              "   parameters: " + ", ".join(f"{n} {k}" for n, k in per_layer.items()),
              f"   total {sum(per_layer.values())}"]
    model = build_model(qkv_bias=False, abs_pos_emb=True)              # as trained by 02_finetune.py (5 classes)
    lines += [f"   whole classifier (LaBraM-Base + head): {sum(w.numel() for w in model.parameters()):,} parameters"]

    text = "\n".join(lines)
    print(text)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(text + "\n", encoding="utf-8")
    print(f"--> saved {a.output}")


if __name__ == "__main__":
    main()
