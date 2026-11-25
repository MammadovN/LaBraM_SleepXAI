"""Quality checks of the final-protocol dataset, written to <root>/qa/ after every build.

Descriptive tables use all subjects (class distribution per set, epochs per subject); everything that computes
signal statistics (spectra, example epochs, hypnograms) uses Sleep-EDF-78 training subjects only, so the test
set is never looked at. Two physiological checks must pass, otherwise the processing is wrong:
  * N3 has the highest delta (0.5-4 Hz) power of all stages, on every channel;
  * Wake shows an alpha (8-12 Hz) peak on the occipital channel: a local maximum of the spectrum inside the
    band and the highest alpha power of all stages (relative alpha is not used: REM has little delta, so its
    alpha share can exceed that of Wake).
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import welch

from .sleepedf import STAGES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def class_distribution(meta, splits):
    rows = []
    for key, split in splits.items():
        for part in ("train", "val", "test"):
            m = meta[meta.subject.isin(split[part])]
            counts = np.bincount(m.label, minlength=5)
            rows.append({"split": key, "part": part, "subjects": len(split[part]),
                         "nights": m.groupby(["subject", "night"]).ngroups, "epochs": int(counts.sum()),
                         **{s: int(c) for s, c in zip(STAGES, counts)},
                         **{f"{s}_%": round(100 * c / counts.sum(), 2) for s, c in zip(STAGES, counts)}})
    return pd.DataFrame(rows)


def epochs_per_subject(meta):
    g = meta.groupby("subject")
    out = pd.DataFrame({"age": g.age.first(), "sex": g.sex.first(), "nights": g.night.nunique(),
                        "epochs": g.size()})
    for i, s in enumerate(STAGES):
        out[s] = meta[meta.label == i].groupby("subject").size().reindex(out.index, fill_value=0)
    return out.reset_index()


def demographics_table(meta, splits):
    """Thesis table: subjects, nights, age and sex for the whole dataset, Sleep-EDF-20 and each Sleep-EDF-78 set."""
    subj = meta.groupby("subject").agg(age=("age", "first"), sex=("sex", "first"), nights=("night", "nunique"))
    edf20 = sorted(set().union(*(set(v["test"]) for k, v in splits.items() if k.startswith("edf20_fold"))))
    groups = {"Sleep-EDF-78 (all)": list(subj.index), "Sleep-EDF-20": edf20,
              **{f"Sleep-EDF-78 {p}": splits["edf78"][p] for p in ("train", "val", "test")}}
    rows = []
    for name, subjects in groups.items():
        s = subj.loc[subjects]
        rows.append({"set": name, "subjects": len(s), "nights": int(s.nights.sum()),
                     "epochs": int(meta.subject.isin(subjects).sum()),
                     "age_mean": round(s.age.mean(), 1), "age_sd": round(s.age.std(), 1),
                     "age_min": int(s.age.min()), "age_max": int(s.age.max()),
                     "female": int((s.sex == "F").sum()), "male": int((s.sex == "M").sum())})
    return pd.DataFrame(rows)


def _load_rows(root, file, rows):
    return np.asarray(np.load(os.path.join(root, "nights", file), mmap_mode="r")[np.sort(rows)], dtype=np.float32)


def stage_spectra(root, meta, cfg, subjects, seed=0):
    """Mean Welch PSD per stage and channel over up to N sampled epochs per stage and night."""
    q, sfreq = cfg["qa"], cfg["signal"]["target_sfreq"]
    rng = np.random.default_rng(seed)
    nperseg = int(q["psd_window_seconds"] * sfreq)
    sums, counts, freqs = {}, np.zeros(5, int), None
    for (_, _), night in meta[meta.subject.isin(subjects)].groupby(["subject", "night"]):
        for label, g in night.groupby("label"):
            take = g.sample(min(len(g), q["psd_epochs_per_stage_per_night"]), random_state=rng.integers(1 << 31))
            x = _load_rows(root, take.file.iloc[0], take.row.to_numpy())
            freqs, p = welch(x, fs=sfreq, nperseg=nperseg, axis=-1)
            sums[label] = sums.get(label, 0) + p.sum(axis=0)
            counts[label] += len(take)
    psd = np.stack([sums[i] / counts[i] for i in range(5)])          # [stage, channel, freq]
    return freqs, psd, counts


def band_power(freqs, psd, band):
    m = (freqs >= band[0]) & (freqs <= band[1])
    return psd[..., m].mean(axis=-1)


def alpha_share(freqs, psd, band, cfg):
    """Fraction of the 0.5-45 Hz power that lies in `band` (descriptive only)."""
    total = (freqs >= cfg["signal"]["l_freq"]) & (freqs <= cfg["signal"]["h_freq"])
    inband = (freqs >= band[0]) & (freqs <= band[1])
    return psd[..., inband].sum(axis=-1) / psd[..., total].sum(axis=-1)


def physiological_checks(freqs, psd, cfg):
    q, channels = cfg["qa"], cfg["signal"]["channels"]
    checks = []
    delta = band_power(freqs, psd, q["delta_band"])                  # [stage, channel]
    for c, ch in enumerate(channels):
        top = int(np.argmax(delta[:, c]))
        checks.append({"check": f"N3 has the highest delta power ({ch})", "passed": STAGES[top] == "N3",
                       "detail": ", ".join(f"{s} {v:.1f}" for s, v in zip(STAGES, delta[:, c])) + " µV²/Hz"})
    oc = channels.index(q["occipital_channel"])
    alpha = band_power(freqs, psd, q["alpha_band"])[:, oc]
    checks.append({"check": f"Wake has the highest alpha power ({q['occipital_channel']})",
                   "passed": STAGES[int(np.argmax(alpha))] == "Wake",
                   "detail": ", ".join(f"{s} {v:.2f}" for s, v in zip(STAGES, alpha)) + " µV²/Hz; alpha share of "
                             "0.5-45 Hz power: " + ", ".join(f"{s} {v:.3f}" for s, v in zip(
                                 STAGES, alpha_share(freqs, psd[:, oc], q["alpha_band"], cfg)))})
    w = psd[0, oc]
    inside = np.where((freqs > q["alpha_band"][0]) & (freqs < q["alpha_band"][1]))[0]
    local_max = [i for i in inside if w[i] > w[i - 1] and w[i] > w[i + 1]]
    checks.append({"check": f"Wake spectrum has a local maximum in the alpha band ({q['occipital_channel']})",
                   "passed": bool(local_max), "detail": f"peak at {[float(freqs[i]) for i in local_max]} Hz"})
    return checks


def plot_spectra(freqs, psd, cfg, path):
    channels = cfg["signal"]["channels"]
    fig, axes = plt.subplots(1, len(channels), figsize=(5.5 * len(channels), 4), sharey=True)
    for c, ax in enumerate(np.atleast_1d(axes)):
        for i, s in enumerate(STAGES):
            ax.semilogy(freqs, psd[i, c], label=s)
        for band in (cfg["qa"]["delta_band"], cfg["qa"]["alpha_band"]):
            ax.axvspan(*band, color="grey", alpha=0.12)
        shown = (freqs >= cfg["signal"]["l_freq"]) & (freqs <= cfg["signal"]["h_freq"])
        ax.set(title=channels[c], xlabel="Frequency (Hz)", xlim=(0, cfg["signal"]["h_freq"]),
               ylim=(psd[:, :, shown].min() / 2, psd[:, :, shown].max() * 2))
    np.atleast_1d(axes)[0].set_ylabel("PSD (µV²/Hz)")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hypnograms(meta, subjects, cfg, path):
    fig, axes = plt.subplots(len(subjects), 1, figsize=(11, 2.2 * len(subjects)), squeeze=False)
    order = [0, 4, 1, 2, 3]                                          # W, REM, N1, N2, N3 from top to bottom
    for ax, s in zip(axes[:, 0], subjects):
        night = meta[meta.subject == s].night.min()
        m = meta[(meta.subject == s) & (meta.night == night)].sort_values("epoch_index")
        hours = m.start_s.to_numpy() / 3600
        level = np.array([order.index(y) for y in m.label])
        ax.step(hours, level, where="post", lw=0.8)
        ax.set_yticks(range(5), [STAGES[i] for i in order])
        ax.invert_yaxis()
        ax.set_title(f"subject {s}, night {night} (age {m.age.iloc[0]}, {m.sex.iloc[0]})", fontsize=9)
    axes[-1, 0].set_xlabel("Hours from recording start")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(root, meta, cfg, subjects, path, seed=0):
    sfreq, channels = cfg["signal"]["target_sfreq"], cfg["signal"]["channels"]
    m = meta[meta.subject.isin(subjects) & ~meta.flat & ~meta.extreme]
    fig, axes = plt.subplots(5, 1, figsize=(11, 9), sharex=True)
    for i, ax in enumerate(axes):
        row = m[m.label == i].sample(1, random_state=seed).iloc[0]
        x = _load_rows(root, row.file, np.array([row.row]))[0]
        t = np.arange(x.shape[-1]) / sfreq
        for c, ch in enumerate(channels):
            ax.plot(t, x[c] - 150 * c, lw=0.5, label=ch)
        ax.set_title(f"{STAGES[i]} - subject {row.subject}, night {row.night}, epoch {row.epoch_index}", fontsize=9)
        ax.set_yticks([0, -150], channels, fontsize=7)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.supylabel("µV (channels offset by 150 µV)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_qa(root, cfg, splits):
    """Write tables, figures and qa_report.txt to <root>/qa. Returns the list of physiological checks."""
    out = os.path.join(root, "qa")
    os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(os.path.join(root, "metadata.csv"))
    dist = class_distribution(meta, splits)
    dist.to_csv(os.path.join(out, "class_distribution.csv"), index=False)
    per_subject = epochs_per_subject(meta)
    per_subject.to_csv(os.path.join(out, "epochs_per_subject.csv"), index=False)
    demo = demographics_table(meta, splits)
    demo.to_csv(os.path.join(out, "demographics.csv"), index=False)

    train = splits["edf78"]["train"]
    freqs, psd, n_psd = stage_spectra(root, meta, cfg, train, seed=cfg["seed"])
    pd.DataFrame({"freq_hz": np.repeat(freqs[None], 5 * len(cfg["signal"]["channels"]), 0).ravel(),
                  "stage": np.repeat(STAGES, len(cfg["signal"]["channels"]) * len(freqs)),
                  "channel": np.tile(np.repeat(cfg["signal"]["channels"], len(freqs)), 5),
                  "psd_uv2_per_hz": psd.ravel()}).to_csv(os.path.join(out, "psd_per_stage.csv"), index=False)
    checks = physiological_checks(freqs, psd, cfg)
    plot_spectra(freqs, psd, cfg, os.path.join(out, "psd_per_stage.png"))

    ages = per_subject.set_index("subject").age.loc[train].sort_values(kind="stable")
    k = cfg["qa"]["hypnogram_subjects"]
    picks = [int(ages.index[i]) for i in np.linspace(0, len(ages) - 1, k).round().astype(int)]
    plot_hypnograms(meta, picks, cfg, os.path.join(out, "hypnograms.png"))
    plot_examples(root, meta, cfg, train, os.path.join(out, "example_epochs.png"), seed=cfg["seed"])

    cols = ["split", "part", "subjects", "nights", "epochs"] + STAGES + [f"{s}_%" for s in STAGES]
    lines = ["Demographics (SC-subjects.xls):", demo.to_string(index=False), "",
             "Class distribution per set:", dist[cols].to_string(index=False), "",
             f"Epochs per subject: min {per_subject.epochs.min()}, median {per_subject.epochs.median():.0f}, "
             f"max {per_subject.epochs.max()} (epochs_per_subject.csv)", "",
             f"Spectra: Sleep-EDF-78 training subjects only, epochs per stage {dict(zip(STAGES, n_psd.tolist()))}",
             "Physiological checks:"]
    lines += [f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}" for c in checks]
    lines += ["", f"Figures: psd_per_stage.png, hypnograms.png (subjects {picks}), example_epochs.png"]
    with open(os.path.join(out, "qa_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return checks
