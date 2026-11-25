"""Statistical tests on per-epoch graph metrics (Chapter 5 tables, Phase 1 robustness checks)."""
import numpy as np
import pandas as pd
from scipy import stats

from ..constants import STAGE_NAMES

METRIC_LABELS = {
    "mean_strength": "Mean strength",
    "global_efficiency": "Global efficiency",
    "clustering_coefficient": "Clustering coefficient",
    "modularity_Q": "Modularity Q",
    "small_world_sigma": "Small-world sigma",
    "network_entropy": "Network entropy",
}
# Hypothesis-driven pairs reported in the thesis
CRITICAL_PAIRS = [(0, 3), (2, 3), (3, 4)]


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * n / rank)
        adj[i] = running
    return np.clip(adj, 0, 1)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / pooled if pooled > 0 else 0.0


def informative_metrics(df, metrics):
    """Drop metrics that are constant (e.g. small-world sigma stuck at its 0.5 clip on real attention)."""
    keep = [m for m in metrics if df[m].nunique() > 1]
    for m in set(metrics) - set(keep):
        print(f"[note] '{m}' is constant ({df[m].iloc[0]}) in this subset - skipped in the tests")
    return keep


def _groups(df, metric, stage_col="sleep_stage"):
    return [df.loc[df[stage_col] == s, metric].values for s in range(len(STAGE_NAMES))]


def descriptive_table(df, metrics):
    rows = []
    for m in metrics:
        for s, g in enumerate(_groups(df, m)):
            rows.append({"metric": m, "stage": STAGE_NAMES[s], "n": len(g), "mean": g.mean(), "std": g.std(ddof=1)})
    return pd.DataFrame(rows)


def omnibus_table(df, metrics):
    """One-way ANOVA (+eta²), Kruskal-Wallis (+epsilon²) and Levene (median-centred) per metric."""
    rows = []
    N, k = len(df), len(STAGE_NAMES)
    for m in informative_metrics(df, metrics):
        g = [x for x in _groups(df, m) if len(x) > 1]
        F, pF = stats.f_oneway(*g)
        H, pH = stats.kruskal(*g)
        W, pW = stats.levene(*g, center="median")
        rows.append({"metric": m, "F": F, "p_anova": pF, "eta2": (k - 1) * F / ((k - 1) * F + N - k),
                     "H": H, "p_kruskal": pH, "epsilon2": H / (N - 1), "levene_W": W, "p_levene": pW})
    return pd.DataFrame(rows)


def pairwise_table(df, metrics, pairs=CRITICAL_PAIRS):
    """Welch t-tests for the hypothesis pairs, BH-FDR corrected over all (pair, metric) tests."""
    rows = []
    metrics = informative_metrics(df, metrics)
    for a, b in pairs:
        for m in metrics:
            ga = df.loc[df.sleep_stage == a, m].values
            gb = df.loc[df.sleep_stage == b, m].values
            t, p = stats.ttest_ind(ga, gb, equal_var=False)
            rows.append({"pair": f"{STAGE_NAMES[a]} vs {STAGE_NAMES[b]}", "metric": m, "t": t, "p": p,
                         "cohens_d": cohens_d(ga, gb)})
    out = pd.DataFrame(rows)
    out["p_fdr"] = benjamini_hochberg(out.p.values)
    out["sig"] = out.p_fdr.map(stars)
    return out
