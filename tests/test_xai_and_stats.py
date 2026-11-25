import numpy as np
import pandas as pd
import pytest
from scipy import stats

from conftest import ORIGINAL_CODE, need
from labram_sleep.analysis.stats import benjamini_hochberg, omnibus_table, pairwise_table
from labram_sleep.xai.attention import build_graph, regional_attention
from labram_sleep.xai.graph_metrics import (global_efficiency, graph_metrics, network_entropy,
                                            small_world_sigma, threshold_drop_weakest, threshold_keep_top)


def random_attention(n=61, seed=0):
    A = np.random.default_rng(seed).random((n, n))
    return A / A.sum(1, keepdims=True)


@need(ORIGINAL_CODE / "extract_attention_maps.py")
def test_graph_metrics_identical_to_thesis_implementation():
    src = (ORIGINAL_CODE / "extract_attention_maps.py").read_text(encoding="utf-8")
    ns = {"np": np}
    exec(src[src.index("def apply_epoch_threshold"):src.index("def main()")], ns)
    for seed in range(5):
        W = build_graph(random_attention(seed=seed))
        old = ns["calculate_graph_metrics_v4"](ns["apply_epoch_threshold"](W, 0.15))
        new = graph_metrics(threshold_keep_top(W, 0.15))
        # strength, efficiency, clustering and Q are unchanged; the original sigma (5th value) mixed a weighted
        # path length with a binary reference and is clipped to 0.5 for every graph -> replaced, see graph_metrics
        assert np.allclose(old[:4], list(new.values())[:4], rtol=0, atol=0)
        assert old[4] == 0.5 and new["small_world_sigma"] != 0.5


def test_network_entropy():
    N = 10
    assert network_entropy(np.ones((N, N)) - np.eye(N)) == pytest.approx(1.0)   # all strengths equal
    star = np.zeros((N, N))
    star[0, 1:] = star[1:, 0] = 1.0                                              # one hub
    p = np.array([N - 1] + [1] * (N - 1)) / (2 * (N - 1))
    assert network_entropy(star) == pytest.approx(-(p * np.log(p)).sum() / np.log(N))
    assert network_entropy(star) < 1.0
    assert network_entropy(np.zeros((N, N))) == 0.0
    assert "network_entropy" in graph_metrics(threshold_keep_top(build_graph(random_attention()), 0.15),
                                              with_modularity=False, with_small_world=False)


def test_small_world_sigma():
    """Ring lattice with a few shortcuts (Watts-Strogatz) is small-world (sigma clearly > 1); a random graph of the
    same density is not (sigma ~ 1); the value does not depend on the edge weights (binary definition)."""
    rng = np.random.default_rng(0)
    N, k = 60, 4
    ring = np.zeros((N, N))
    for i in range(N):
        for d in range(1, k + 1):
            ring[i, (i + d) % N] = ring[(i + d) % N, i] = 1.0
    ws = ring.copy()
    for i, j in rng.integers(0, N, size=(6, 2)):
        if i != j:
            ws[i, j] = ws[j, i] = 1.0
    rand = np.triu((rng.random((N, N)) < ws.sum() / (N * (N - 1))).astype(float), 1)
    rand = rand + rand.T
    assert small_world_sigma(ws) > 2
    assert 0.6 < small_world_sigma(rand) < 1.6
    assert small_world_sigma(ws * rng.uniform(0.01, 0.1, ws.shape) * (ws > 0)) == pytest.approx(small_world_sigma(ws))
    assert np.isnan(small_world_sigma(np.zeros((N, N))))


def test_threshold_keeps_requested_fraction():
    W = build_graph(random_attention())
    Wt = threshold_keep_top(W, 0.15)
    iu = np.triu_indices_from(W, 1)
    assert abs((Wt[iu] > 0).mean() - 0.15) < 0.01
    assert np.all(np.diag(Wt) == 0) and np.allclose(Wt, Wt.T)
    assert abs((threshold_drop_weakest(W, 0.3)[iu] > 0).mean() - 0.7) < 0.01


def test_efficiency_of_complete_unit_graph_is_one():
    W = np.ones((10, 10)) - np.eye(10)
    assert global_efficiency(W) == pytest.approx(1.0)


def test_graph_modes():
    A = random_attention(5)
    assert np.allclose(build_graph(A, "symmetrized"), (A + A.T) / 2)
    assert np.allclose(build_graph(A, "directed"), A)
    G = build_graph(A, "gram")
    assert G.min() == 0 and G.max() == 1 and np.allclose(G, G.T)
    with pytest.raises(ValueError):
        build_graph(A, "hidden_gram")


def test_regional_attention_blocks():
    A = np.zeros((61, 61))
    A[1:31, 31:61] = 2.0   # frontal rows attend to occipital columns
    A[31:61, 1:31] = 1.0
    r = regional_attention(A, n_channels=2, n_patches=30)
    assert r["frontal_to_occipital"] == 2.0 and r["occipital_to_frontal"] == 1.0
    assert r["asymmetry_index"] == pytest.approx(1 / 3)


def test_benjamini_hochberg_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.5])
    expected = stats.false_discovery_control(p, method="bh")
    assert np.allclose(benjamini_hochberg(p), expected)


def test_stats_tables_on_synthetic_effect():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"sleep_stage": np.repeat(range(5), 200)})
    df["mean_strength"] = rng.normal(df.sleep_stage == 3, 1.0)   # only N3 differs
    df["small_world_sigma"] = 0.5                                  # constant -> must be skipped
    omni = omnibus_table(df, ["mean_strength", "small_world_sigma"])
    assert list(omni.metric) == ["mean_strength"] and omni.p_anova[0] < 1e-10
    F, p = stats.f_oneway(*[df.mean_strength[df.sleep_stage == s] for s in range(5)])
    assert omni.F[0] == pytest.approx(F)
    pair = pairwise_table(df, ["mean_strength", "small_world_sigma"])
    assert len(pair) == 3 and (pair.p_fdr >= pair.p).all()
