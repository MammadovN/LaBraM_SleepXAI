"""Step 18 – thesis figures and tables (thesis plan, stage 8).

Reads only finished result files (results/, runs/*/history.json, runs/*/test/test_metrics.json) and writes
PNG (300 dpi) + PDF figures and CSV/LaTeX tables to results/figures/. Nothing is trained or evaluated here.

Example
  python scripts/18_thesis_figures.py
"""
import argparse
import warnings
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _common
from labram_sleep.constants import STAGE_NAMES

# categorical slots in fixed order (one colour per condition everywhere), sequential blues for magnitude
COND = {"A": ("A: pretrained, full FT", "#2a78d6"), "B": ("B: from scratch", "#eb6834"),
        "C": ("C: LoRA r=8", "#1baf7a"), "D": ("D: linear probe", "#eda100")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METRIC_LABEL = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "kappa": "Cohen's κ"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight"})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"--> saved {out / name}.png/.pdf")


def table(df, out, name, caption):
    df.to_csv(out / f"{name}.csv", index=False)
    tex = df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}", position="ht")
    _common.write_text(tex, out / f"{name}.tex")


def test_runs(runs, split, cond):
    files = sorted(glob.glob(f"{runs}/{split}_{cond}_seed*/test/test_metrics.json"))
    return [json.load(open(f, encoding="utf-8")) for f in files]


# ---------------------------------------------------------------- classification
def fig_conditions(runs, out):
    rows = []
    for c in COND:
        for r in test_runs(runs, "edf78", c):
            rows.append({"cond": c, **r["metrics"], "ece": r["ece"]})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, METRIC_LABEL):
        for i, c in enumerate(COND):
            v = df.loc[df.cond == c, m].to_numpy()
            ax.bar(i, v.mean(), width=0.62, color=COND[c][1], alpha=0.85, edgecolor="white", linewidth=1)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=INK, capsize=3, lw=1)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color=INK, zorder=3, linewidths=0)
            ax.text(i, v.mean() + v.std(ddof=1) + 0.012, f"{v.mean():.3f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(4), list(COND))
        ax.set_title(METRIC_LABEL[m])
        lo = df[m].min()
        ax.set_ylim(max(0, lo - 0.08), min(1, df[m].max() + 0.06))
        ax.grid(axis="x", visible=False)
    fig.suptitle("Sleep-EDF-78 test set, 5 seeds (bar = mean, whisker = SD, dots = seeds)", fontsize=9, color=MUTED, y=1.06)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COND[c][1]) for c in COND]
    fig.legend(handles, [COND[c][0] for c in COND], ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    save(fig, out, "fig01_conditions_edf78")

    keys = ["accuracy", "balanced_accuracy", "macro_f1", "kappa"] + [f"f1_{s}" for s in STAGE_NAMES] + ["ece"]
    t = df.groupby("cond")[keys].agg(["mean", "std"])
    tab = pd.DataFrame({"Condition": [COND[c][0] for c in t.index]})
    for k in keys:
        tab[k] = [f"{t.loc[c, (k, 'mean')]:.3f} ± {t.loc[c, (k, 'std')]:.3f}" for c in t.index]
    table(tab, out, "tab01_conditions_edf78", "Sleep-EDF-78 test set, mean ± SD over 5 seeds")
    return df


def fig_per_class(df, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.2
    for i, c in enumerate(COND):
        sub = df[df.cond == c]
        means = [sub[f"f1_{s}"].mean() for s in STAGE_NAMES]
        sds = [sub[f"f1_{s}"].std(ddof=1) for s in STAGE_NAMES]
        x = np.arange(5) + (i - 1.5) * w
        ax.bar(x, means, w * 0.92, yerr=sds, color=COND[c][1], label=COND[c][0], capsize=2,
               error_kw={"lw": 0.8, "color": INK})
    ax.set_xticks(range(5), STAGE_NAMES)
    ax.set_ylabel("F1 (test)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save(fig, out, "fig02_per_class_f1")


def fig_confusion(runs, out):
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7))
    for ax, c in zip(axes, COND):
        cms = [np.array(r["confusion_matrix_row_normalised"]) for r in test_runs(runs, "edf78", c)]
        cm = np.mean(cms, axis=0)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(5), STAGE_NAMES, fontsize=7)
        ax.set_yticks(range(5), STAGE_NAMES if c == "A" else [], fontsize=7)
        ax.set_title(COND[c][0], fontsize=8.5)
        ax.set_xlabel("predicted")
        ax.grid(False)
    axes[0].set_ylabel("true")
    fig.suptitle("Row-normalised confusion matrices, Sleep-EDF-78 test, mean of 5 seeds", fontsize=9, color=MUTED)
    save(fig, out, "fig03_confusion_matrices")


def fig_paired(results, out):
    panels = [("edf78_A_vs_B", "B", "EDF-78: A vs B (n = 15)"),
              ("edf78_A_vs_C", "C", "EDF-78: A vs C (n = 15)"),
              ("edf20_A_vs_B", "B", "EDF-20 5-fold ×3 seeds: A vs B"),
              ("edf20_loso_A_vs_B", "B", "EDF-20 LOSO: A vs B (n = 20)")]
    panels = [x for x in panels if (Path(results) / "main" / x[0] / "per_subject_scores.csv").exists()]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.8 * len(panels), 3.0), sharey=True)
    rows = []
    for ax, (d, other, title) in zip(axes, panels):
        s = pd.read_csv(Path(results) / "main" / d / "per_subject_scores.csv")
        for _, r in s.iterrows():
            better = r.macro_f1_A > r[f"macro_f1_{other}"]
            ax.plot([0, 1], [r[f"macro_f1_{other}"], r.macro_f1_A], color=COND["A"][1] if better else MUTED,
                    lw=1, alpha=0.75)
        ax.scatter(np.zeros(len(s)), s[f"macro_f1_{other}"], s=12, color=COND[other][1], zorder=3)
        ax.scatter(np.ones(len(s)), s.macro_f1_A, s=12, color=COND["A"][1], zorder=3)
        ax.set_xticks([0, 1], [other, "A"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="x", visible=False)
        t = pd.read_csv(Path(results) / "main" / d / "subject_paired_test.csv")
        r = t[t.metric == "macro_f1"].iloc[0]
        ax.text(0.5, 0.02, f"Δ = {r['mean_diff']:+.3f}, p_FDR = {r['p_fdr']:.1g}", transform=ax.transAxes,
                ha="center", fontsize=7.5, color=INK)
        for _, x in t.iterrows():
            rows.append({"comparison": d.replace("_", " "), **x.to_dict()})
    axes[0].set_ylabel("per-subject macro-F1 (test)")
    fig.suptitle("Subject-level paired comparison (blue line = A better for that subject)", fontsize=9, color=MUTED, y=1.03)
    save(fig, out, "fig04_subject_paired")
    tab = pd.DataFrame(rows)
    keep = [c for c in ["comparison", "metric", "n_subjects", "mean_a", "mean_b", "mean_diff", "ci95_low", "ci95_high", "subjects_a_better", "wilcoxon_p", "p_fdr"]
            if c in tab.columns]
    table(tab[keep].round(5), out, "tab02_subject_paired", "Subject-level paired Wilcoxon tests")


def fig_edf20(results, out):
    d = pd.read_csv(Path(results) / "main" / "edf20_cv_all_runs.csv")
    d["fold"] = d.run.str.extract(r"fold(\d)").astype(int)
    d["cond"] = d.run.str.extract(r"fold\d_([AB])_")
    n_seeds = d.groupby(["cond", "fold"]).size().max()
    fold = d.groupby(["cond", "fold"], as_index=False).mean(numeric_only=True)   # seeds averaged within a fold
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    for ax, m in zip(axes, ["macro_f1", "kappa"]):
        for k, c in enumerate("AB"):
            v = fold[fold.cond == c].sort_values("fold")
            x = v.fold + (k - 0.5) * 0.38
            ax.bar(x, v[m], 0.36, color=COND[c][1], label=COND[c][0])
            pts = d[d.cond == c]
            ax.scatter(pts.fold + (k - 0.5) * 0.38, pts[m], s=6, color=INK, zorder=3, lw=0)
        ax.set_xticks(range(5), [f"fold {i}" for i in range(5)])
        ax.set_title(METRIC_LABEL[m] + " (mean A %.3f, B %.3f)" % (fold[fold.cond == "A"][m].mean(), fold[fold.cond == "B"][m].mean()),
                     fontsize=8.5)
        ax.set_ylim(0.5, 0.9)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle(f"Sleep-EDF-20 5-fold CV: bar = mean of {n_seeds} seeds, dot = one seed", fontsize=9, color=MUTED, y=1.04)
    save(fig, out, "fig05_edf20_folds")
    g = fold.groupby("cond")[["accuracy", "macro_f1", "kappa"] + [f"f1_{s}" for s in STAGE_NAMES]].agg(["mean", "std"])
    tab = pd.DataFrame({"Condition": [COND[c][0] for c in g.index]})
    for k in g.columns.levels[0]:
        if (k, "mean") in g.columns:
            tab[k] = [f"{g.loc[c, (k, 'mean')]:.3f} ± {g.loc[c, (k, 'std')]:.3f}" for c in g.index]
    table(tab, out, "tab03_edf20_cv", "Sleep-EDF-20, 5-fold subject-wise CV, seeds averaged per fold, mean ± SD over folds")


def fig_hparam(results, out):
    t = pd.read_csv(Path(results) / "hparam_search" / "hparam_table.csv")

    def step(r):
        if r.normalization != "uv100":
            return 4
        if r.time_embed != "interpolate":
            return 3
        if r.balance != "none":
            return 2
        return 1
    t["step"] = t.apply(step, axis=1)
    t["label"] = t.apply(lambda r: {1: f"lr {r.lr:g}, γ {r.layer_decay}", 2: f"balance {r.balance}",
                                    3: f"time_embed {r.time_embed}", 4: f"norm {r.normalization}"}[r.step], axis=1)
    t = t.sort_values(["step", "val_macro_f1"], ascending=[True, False]).reset_index(drop=True)
    best = t.val_macro_f1.max()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = ["#2a78d6" if v == best else "#9dbbe3" for v in t.val_macro_f1]
    y = np.arange(len(t))[::-1]
    ax.barh(y, t.val_macro_f1, color=colors, height=0.7)
    for yi, v in zip(y, t.val_macro_f1):
        ax.text(v + 0.001, yi, f"{v:.4f}", va="center", fontsize=7)
    ax.set_yticks(y, [f"step {s}: {l}" for s, l in zip(t.step, t.label)], fontsize=7.5)
    ax.set_xlim(0.68, 0.74)
    ax.axvline(best, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("validation macro-F1 (seed 0)")
    ax.set_title("Stage 3 greedy hyper-parameter search (validation only)", fontsize=9)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig06_hparam_search")
    cols = ["step", "lr", "layer_decay", "balance", "time_embed", "normalization", "best_epoch", "val_macro_f1",
            "val_kappa", "val_accuracy", "val_f1_N1"]
    table(t[cols], out, "tab04_hparam_search", "Validation-only hyper-parameter search (seed 0)")


def fig_robustness(results, out):
    """LoRA 30 vs 50 epochs (test, 5 seeds) and the seed sensitivity of the three best stage-3 settings."""
    r = Path(results) / "robustness"
    if not (r / "lora50" / "seeds" / "classification_per_run.csv").exists():
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.8), gridspec_kw={"width_ratios": [1, 1.2]})
    pr = pd.read_csv(r / "lora50" / "seeds" / "classification_per_run.csv")
    groups = [("C30", "C: LoRA, 30 ep", COND["C"][1]), ("C50", "C: LoRA, 50 ep", "#0d6e4c"), ("A", "A: full FT", COND["A"][1])]
    for i, (g, lab, col) in enumerate(groups):
        v = pr[pr.group == g].macro_f1
        a1.bar(i, v.mean(), 0.6, color=col)
        a1.scatter(np.full(len(v), i), v, s=10, color=INK, zorder=3, lw=0)
        a1.text(i, v.max() + 0.002, f"{v.mean():.3f}", ha="center", fontsize=7.5)
    a1.set_xticks(range(3), [x[1] for x in groups], fontsize=7.5)
    a1.set_ylim(0.70, 0.76)
    a1.set_ylabel("macro-F1 (EDF-78 test)")
    a1.set_title("LoRA training length", fontsize=8.5)
    a1.grid(axis="x", visible=False)
    rows = []
    for d in ("A_vs_C50", "C50_vs_C30"):
        t = pd.read_csv(r / "lora50" / d / "subject_paired_test.csv")
        for _, x in t.iterrows():
            rows.append({"comparison": d.replace("_", " "), **x.to_dict()})
    hp = r / "hparam_seeds_runs.csv"
    if hp.exists():
        s = pd.read_csv(hp)
        s0 = pd.read_csv(Path(results) / "hparam_search" / "hparam_table.csv")
        s0 = s0[(s0.balance == "none") & (s0.time_embed == "interpolate") & (s0.normalization == "uv100")]
        allr = pd.concat([s0[["lr", "layer_decay", "seed", "val_macro_f1"]], s[["lr", "layer_decay", "seed", "val_macro_f1"]]])
        keys = s[["lr", "layer_decay"]].drop_duplicates()
        allr = allr.merge(keys, on=["lr", "layer_decay"])
        for i, (k, v) in enumerate(allr.groupby(["lr", "layer_decay"])):
            a2.scatter(np.full(len(v), i), v.val_macro_f1, s=14, color=COND["A"][1], zorder=3, lw=0)
            a2.hlines(v.val_macro_f1.mean(), i - 0.25, i + 0.25, color=INK, lw=1.2)
            a2.text(i + 0.3, v.val_macro_f1.mean(), f"{v.val_macro_f1.mean():.4f}", va="center", fontsize=7)
        labels = [f"lr {k[0]:g}\nγ {k[1]}" for k, _ in allr.groupby(["lr", "layer_decay"])]
        a2.set_xticks(range(len(labels)), labels, fontsize=7.5)
        a2.set_xlim(-0.5, len(labels) - 0.2)
        a2.set_ylabel("validation macro-F1")
        a2.set_title("Stage-3 top settings, seeds 0–2 (line = mean)", fontsize=8.5)
        a2.grid(axis="x", visible=False)
        table(allr.sort_values(["lr", "layer_decay", "seed"]).round(4), out, "tab06_hparam_seeds",
              "Seed sensitivity of the three best stage-3 settings (validation only)")
    save(fig, out, "fig12_robustness")
    loso = Path(results) / "main" / "edf20_loso_A_vs_B" / "subject_paired_test.csv"
    if loso.exists():
        for _, x in pd.read_csv(loso).iterrows():
            rows.append({"comparison": "edf20 LOSO A vs B", **x.to_dict()})
    tab = pd.DataFrame(rows)
    keep = [c for c in ["comparison", "metric", "n_subjects", "mean_a", "mean_b", "mean_diff", "ci95_low", "ci95_high",
                        "subjects_a_better", "wilcoxon_p", "p_fdr"] if c in tab.columns]
    table(tab[keep].round(5), out, "tab05_robustness_paired", "Robustness checks: subject-level paired Wilcoxon tests")
    pooled = Path(results) / "main" / "edf20_loso_pooled.csv"
    if pooled.exists():
        table(pd.read_csv(pooled).round(4), out, "tab07_edf20_loso_pooled",
              "Sleep-EDF-20 leave-one-subject-out, metrics on all pooled test epochs")


def fig_curves(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for c in COND:
        hs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"{runs}/edf78_{c}_seed*/history.json"))]
        if not hs:
            continue
        n = min(len(h) for h in hs)
        val = np.array([[e["val_macro_f1"] for e in h[:n]] for h in hs])
        tr = np.array([[e["train_acc"] for e in h[:n]] for h in hs])
        x = np.arange(n)
        axes[0].plot(x, val.mean(0), color=COND[c][1], lw=2, label=COND[c][0])
        axes[0].fill_between(x, val.min(0), val.max(0), color=COND[c][1], alpha=0.15, lw=0)
        axes[1].plot(x, tr.mean(0), color=COND[c][1], lw=2)
    axes[0].set_title("validation macro-F1 (band = seed range)")
    axes[1].set_title("training accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(fontsize=7, loc="lower right")
    save(fig, out, "fig07_learning_curves")


def fig_dataset(results, out):
    d = pd.read_csv(Path(results) / "dataset" / "class_counts.csv")
    d = d[d.split == "edf78"]
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    left = np.zeros(len(d))
    blues = ["#cfe0f5", "#9dbbe3", "#5f95d8", "#2a78d6", "#1a4f91"]
    for s, col in zip(STAGE_NAMES, blues):
        frac = d[s].to_numpy() / d.epochs.to_numpy()
        ax.barh(range(len(d)), frac, left=left, color=col, edgecolor="white", linewidth=1.5, label=s)
        for i, (f, l) in enumerate(zip(frac, left)):
            if f > 0.06:
                ax.text(l + f / 2, i, f"{f:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if col in blues[3:] else INK)
        left += frac
    ax.set_yticks(range(len(d)), [f"{p} ({n} subj, {e} epochs)" for p, n, e in zip(d.part, d.subjects, d.epochs)])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig00_class_distribution")


# ---------------------------------------------------------------- XAI
XAI_METRICS = [("mean_strength", "mean strength"), ("global_efficiency", "global efficiency"),
               ("clustering_coefficient", "clustering coefficient"), ("asymmetry_index", "F/O asymmetry index")]


def fig_xai_stages(results, out, layer):
    a = pd.read_csv(Path(results) / "xai" / "subject_level_A" / "subject_stage_means.csv")
    b = pd.read_csv(Path(results) / "xai" / "subject_level_B" / "subject_stage_means.csv")
    # A and B live on very different scales (B's attention is close to uniform), so each gets its own row
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.0))
    for row, (df, c) in enumerate(((a, "A"), (b, "B"))):
        fr = pd.read_csv(Path(results) / "xai" / f"subject_level_{c}" / "friedman.csv")
        for ax, (m, label) in zip(axes[row], XAI_METRICS):
            d = df[df.layer == layer].pivot(index="subject_id", columns="sleep_stage", values=m)
            for _, r in d.iterrows():
                ax.plot(range(5), r.to_numpy(), color=COND[c][1], alpha=0.2, lw=0.8)
            ax.plot(range(5), d.median().to_numpy(), color=COND[c][1], lw=2.2, marker="o", ms=4)
            f = fr[(fr.layer == layer) & (fr.metric == m)]
            stat = f"W = {f.kendall_w.iloc[0]:.2f}, p_FDR = {f.friedman_p_fdr.iloc[0]:.0e}" if len(f) else ""
            ax.set_title(f"{c}: {label}\nFriedman {stat}", fontsize=7.5)
            ax.set_xticks(range(5), STAGE_NAMES, fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"Attention graphs per sleep stage, layer {layer} (thin = subjects, 5 seeds averaged; thick = median)",
                 fontsize=9, color=MUTED, y=1.01)
    fig.tight_layout()
    save(fig, out, f"fig08_xai_stages_L{layer}")


def fig_swap(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, layer in zip(axes, (8, 11)):
        p = Path(results) / "xai" / f"swap_L{layer}" / "asymmetry_per_seed.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        x = np.arange(5)
        g = d.groupby("stage")[["normal_AI", "swapped_AI"]].mean().reindex(STAGE_NAMES)
        ax.bar(x - 0.2, g.normal_AI, 0.38, color=COND["A"][1], label="A (Fpz-Cz, Pz-Oz)")
        ax.bar(x + 0.2, g.swapped_AI, 0.38, color="#6250d6", label="A, channels swapped")
        for _, r in d.iterrows():
            i = STAGE_NAMES.index(r.stage)
            ax.scatter([i - 0.2, i + 0.2], [r.normal_AI, r.swapped_AI], s=8, color=INK, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, STAGE_NAMES)
        ax.set_title(f"layer {layer}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("asymmetry index (first block → second)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Channel-swap control: a sign flip means the asymmetry follows the electrode (3 seeds, dots)",
                 fontsize=9, color=MUTED, y=1.03)
    save(fig, out, "fig09_channel_swap")


def fig_controls(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=True)
    kinds = [("finetuned", "fine-tuned A", COND["A"][1]), ("pretrained_no_finetune", "pretrained, no FT", "#6250d6"),
             ("random_init", "random init", MUTED), ("signal", "signal graph", COND["D"][1])]
    for ax, layer in zip(axes, (8, 11)):
        p = Path(results) / "xai" / f"controls_L{layer}" / "d15" / "eta2_per_source.csv"   # main density
        if not p.exists():
            continue
        d = pd.read_csv(p)
        metrics = list(dict.fromkeys(d.metric))
        w = 0.2
        for k, (kind, label, col) in enumerate(kinds):
            s = d[d.kind == kind]
            x = np.arange(len(metrics)) + (k - 1.5) * w
            means = [s[s.metric == m].eta2.mean() for m in metrics]
            ax.bar(x, means, w * 0.92, color=col, label=label)
            for xi, m in zip(x, metrics):
                v = s[s.metric == m].eta2
                if len(v) > 1:
                    ax.scatter(np.full(len(v), xi), v, s=6, color=INK, zorder=3)
        ax.set_xticks(range(len(metrics)), [m.replace("_", "\n") for m in metrics], fontsize=7)
        ax.set_title(f"layer {layer}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("η² of sleep stage")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("How strongly each graph source separates sleep stages (controls)", fontsize=9, color=MUTED, y=1.03)
    save(fig, out, "fig10_controls_eta2")


def fig_biological(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, layer in zip(axes, (8, 11)):
        files = sorted(glob.glob(str(Path(results) / "xai" / f"biological_L{layer}" / "*" / "biological_per_epoch.csv")))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files])
        x = np.arange(5)
        for k, (col, label, colr) in enumerate([("rho_plv_vs_cross_attention", "PLV vs cross-attention", "#2a78d6"),
                                                ("rho_spectral_vs_attention", "spectral vs attention", "#eb6834")]):
            med = d.groupby("sleep_stage")[col].median().reindex(range(5))
            q1 = d.groupby("sleep_stage")[col].quantile(0.25).reindex(range(5))
            q3 = d.groupby("sleep_stage")[col].quantile(0.75).reindex(range(5))
            xx = x + (k - 0.5) * 0.3
            ax.errorbar(xx, med, yerr=[med - q1, q3 - med], fmt="o", color=colr, ms=5, capsize=3, label=label)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, STAGE_NAMES)
        ax.set_title(f"layer {layer} ({len(files)} seeds pooled)")
    axes[0].set_ylabel("Spearman ρ per epoch (median, IQR)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Agreement of attention with signal-level coupling", fontsize=9, color=MUTED, y=1.03)
    save(fig, out, "fig11_biological")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs/main")
    p.add_argument("--results", default="results")
    p.add_argument("--output_dir", default="results/figures")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_dataset(a.results, out)
    df = fig_conditions(a.runs, out)
    fig_per_class(df, out)
    fig_confusion(a.runs, out)
    fig_paired(a.results, out)
    fig_edf20(a.results, out)
    fig_hparam(a.results, out)
    fig_robustness(a.results, out)
    fig_curves(a.runs, out)
    for layer in (8, 11):
        fig_xai_stages(a.results, out, layer)
    fig_swap(a.results, out)
    fig_controls(a.results, out)
    fig_biological(a.results, out)


if __name__ == "__main__":
    main()
