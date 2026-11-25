"""Weighted-graph metrics computed on attention-derived connectivity matrices.

These are numerically identical to the functions used for the thesis tables (they were copied
into ~10 scripts in the original code; this is now the single implementation). Note the
definitions are the thesis' own fast approximations, not the Brain Connectivity Toolbox ones:
  * clustering: Onnela-style numerator divided by k(k-1) (no factor 2 for undirected graphs),
  * modularity: two greedy single-node passes (a Louvain-like proxy, not full Louvain),
  * small-world sigma: binary graph against analytic random-graph references (the original version mixed a
    weighted path length with a binary reference and was clipped to [0.5, 8.5]; it was 0.5 for every graph).
Added later (thesis proposal, "network entropy"; not in the original code):
  * network entropy: Shannon entropy of the node-strength distribution, normalised by log N
    (1 = every node equally strong, lower = strength concentrated on a few hub tokens).
"""
import numpy as np


def threshold_keep_top(W, density=0.15):
    """Proportional threshold: keep the strongest `density` fraction of positive off-diagonal edges.

    (`--sparsity 0.15` in the original scripts meant *keep* 15 % of the edges.)
    """
    W = W.copy()
    np.fill_diagonal(W, 0)
    edges = W[np.triu_indices_from(W, k=1)]
    edges = edges[edges > 0]
    if len(edges) == 0:
        return W
    W[W < np.percentile(edges, (1.0 - density) * 100)] = 0.0
    return W


def threshold_drop_weakest(W, drop_fraction):
    """Drop the weakest `drop_fraction` of positive edges (used by the sparsity-sweep figure)."""
    W = W.copy()
    np.fill_diagonal(W, 0)
    edges = W[np.triu_indices_from(W, k=1)]
    edges = edges[edges > 1e-8]
    if len(edges) == 0:
        return W
    W[W < np.percentile(edges, drop_fraction * 100)] = 0.0
    return W


def shortest_path_lengths(W):
    """All-pairs weighted shortest paths with edge length 1/w (Floyd-Warshall). 0 = unreachable/self."""
    N = W.shape[0]
    with np.errstate(divide="ignore"):
        D = 1.0 / W
    D[~np.isfinite(D)] = 0
    for k in range(N):
        D_k = D[:, k:k + 1] + D[k:k + 1, :]
        update = (D[:, k:k + 1] > 0) & (D[k:k + 1, :] > 0) & ((D == 0) | (D_k < D))
        np.fill_diagonal(update, False)
        D[update] = D_k[update]
    return D


def global_efficiency(W, D=None):
    N = W.shape[0]
    D = shortest_path_lengths(W) if D is None else D
    with np.errstate(divide="ignore"):
        inv = 1.0 / D
    inv[~np.isfinite(inv)] = 0
    np.fill_diagonal(inv, 0)
    return inv.sum() / (N * (N - 1)) if N > 1 else 0.0


def clustering_coefficient(W):
    N = W.shape[0]
    w_max = W.max()
    Wn = W / w_max if w_max > 0 else W
    cube = Wn ** (1.0 / 3.0)
    triangles = np.diag(cube @ cube @ cube)
    degree = (Wn > 0).sum(axis=1)
    denom = degree * (degree - 1)
    c = np.zeros(N)
    valid = denom > 1
    c[valid] = triangles[valid] / denom[valid]
    return c.mean()


def modularity_greedy(W, passes=2):
    N = W.shape[0]
    m = W.sum() / 2.0
    if m == 0:
        return 0.0
    comm = np.arange(N)
    k = W.sum(axis=1)
    for _ in range(passes):
        for i in range(N):
            best_dq, best_c, cur = 0.0, comm[i], comm[i]
            for j in np.where(W[i] > 0)[0]:
                c = comm[j]
                if c == cur:
                    continue
                dq = W[i, comm == c].sum() / m - k[i] * k[comm == c].sum() / (2.0 * m * m)
                if dq > best_dq:
                    best_dq, best_c = dq, c
            comm[i] = best_c
    Q = 0.0
    for c in np.unique(comm):
        nodes = comm == c
        Q += W[np.ix_(nodes, nodes)].sum() / 2.0 / m - (k[nodes].sum() / (2.0 * m)) ** 2
    return max(0.0, Q)


def small_world_sigma(W):
    """Small-world index sigma = (C / C_rand) / (L / L_rand) of the binary graph (edges W > 0).

    C and L are the binary clustering coefficient and characteristic path length (hops, mean over connected
    pairs); the references are the analytic values of an Erdos-Renyi graph of the same size and density rho:
    C_rand = rho, L_rand = ln N / ln(rho N) (Watts & Strogatz 1998; Humphries et al. 2008).
    The original code divided a weighted path length (edge length 1/w, ~10-100 for attention weights) by this
    hop-count reference and clipped the result to [0.5, 8.5], so every graph got 0.5; both are binary now."""
    from scipy.sparse.csgraph import shortest_path
    A = (W > 0).astype(float)
    np.fill_diagonal(A, 0)
    N = A.shape[0]
    k = A.sum(axis=1)
    rho = k.sum() / (N * (N - 1))
    if rho <= 0 or rho * N <= 1:
        return float("nan")
    tri = np.diagonal(A @ A @ A)
    ok = k > 1
    C = (tri[ok] / (k[ok] * (k[ok] - 1))).mean() if ok.any() else 0.0
    hops = shortest_path(A, unweighted=True, directed=False)
    finite = np.isfinite(hops) & ~np.eye(N, dtype=bool)
    if not finite.any():
        return float("nan")
    L = hops[finite].mean()
    L_rand = np.log(N) / np.log(rho * N)
    return float((C / rho) / (L / L_rand))


def network_entropy(W):
    """Normalised Shannon entropy of the node strengths: -sum(p log p) / log N with p_i = s_i / sum(s)."""
    s = W.sum(axis=1)
    if s.sum() <= 0 or len(s) < 2:
        return 0.0
    p = s[s > 0] / s.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(s)))


def graph_metrics(W, with_modularity=True, with_small_world=True):
    """All per-epoch metrics of the thesis (columns of connectomics_epoch_database_v4.csv) + network entropy.
    Network entropy is cheap and always computed (also with --fast)."""
    D = shortest_path_lengths(W)
    clustering = clustering_coefficient(W)
    out = {
        "mean_strength": W.sum(axis=1).mean(),
        "global_efficiency": global_efficiency(W, D),
        "clustering_coefficient": clustering,
    }
    if with_modularity:
        out["modularity_Q"] = modularity_greedy(W)
    if with_small_world:
        out["small_world_sigma"] = small_world_sigma(W)
    out["network_entropy"] = network_entropy(W)
    return out


def degree_centrality(W):
    """Node strength normalised to max = 1. Self-loops (a token attending to itself) are removed:
    they are not connections between nodes. (The original hub script kept them, the temporal one did not.)"""
    W = W.copy()
    np.fill_diagonal(W, 0)
    s = W.sum(axis=1)
    return s / s.max() if s.max() > 0 else s
