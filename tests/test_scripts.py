"""Tests for the analysis helpers inside the numbered scripts."""
import importlib.util
import sys

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_per_stage_scores_match_sklearn():
    m = load_script("12_per_stage_report.py")
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 2000)
    p = np.where(rng.random(2000) < 0.6, y, rng.integers(0, 5, 2000))
    df = m.classification_per_stage(y, p).set_index("stage")
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=range(5), zero_division=0)
    assert np.allclose(df.precision, prec) and np.allclose(df.recall, rec) and np.allclose(df.f1, f1)
    assert (df.support.values == sup).all()
    assert df.loc["N1", "kappa_ovr"] == pytest.approx(cohen_kappa_score(y == 1, p == 1))
    assert ((df.specificity > 0) & (df.specificity <= 1)).all()


def test_hparam_pick_compares_one_search_step():
    """A restarted search must not let a later step's run win an earlier step (weighted_loss has a '_' too)."""
    m = load_script("15_hparam_table.py")
    b1 = "runs/hp_lr5e-4_ld0.65"
    runs = [f"runs/hp_lr{lr}_ld{ld}" for lr in ("5e-4", "2e-4") for ld in ("0.65", "0.9")]
    runs += [f"{b1}_baloversample", f"{b1}_balweighted_loss", f"{b1}_balweighted_loss_tecopy",
             f"{b1}_balweighted_loss_tecopy_normnight"]

    def step(pattern):
        prefix = pattern.rstrip("*")
        return {r.split("/")[1] for r in m.one_search_step([r for r in runs if r.startswith(prefix)], pattern)}

    assert step("runs/hp_lr*") == {f"hp_lr{lr}_ld{ld}" for lr in ("5e-4", "2e-4") for ld in ("0.65", "0.9")}
    assert step(f"{b1}*") == {"hp_lr5e-4_ld0.65", "hp_lr5e-4_ld0.65_baloversample",
                              "hp_lr5e-4_ld0.65_balweighted_loss"}
    assert step(f"{b1}_balweighted_loss*") == {"hp_lr5e-4_ld0.65_balweighted_loss",
                                               "hp_lr5e-4_ld0.65_balweighted_loss_tecopy"}


def test_subject_paired_test_finds_shift_and_averages_seeds(tmp_path):
    import pandas as pd
    m = load_script("16_subject_paired_test.py")
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"subject": range(15), "epochs": 1000,
                         **{k: rng.uniform(0.5, 0.8, 15) for k in m.METRICS}})
    runs = {}
    for cond, shift in (("a", 0.05), ("b", 0.0)):
        for seed in range(3):
            run = tmp_path / f"{cond}{seed}"
            (run / "test").mkdir(parents=True)
            df = base.copy()
            df[m.METRICS] += shift + rng.normal(0, 0.005, (15, len(m.METRICS)))
            df.to_csv(run / "test" / "per_subject.csv", index=False)
            runs.setdefault(cond, []).append(run)
    sa, na = m.subject_scores(runs["a"])
    sb, _ = m.subject_scores(runs["b"])
    assert len(sa) == 15 and (na == 3).all()
    t = m.paired_table(sa, sb).set_index("metric")
    assert (t.n_subjects == 15).all() and (t.subjects_a_better == 15).all()
    assert t.loc["macro_f1", "mean_diff"] == pytest.approx(0.05, abs=0.01)
    assert (t.p_fdr < 0.001).all() and (t.ci95_low > 0).all()


def test_subject_level_xai_uses_subjects_not_epochs(tmp_path):
    """Many epochs of few subjects must not make a stage effect significant; a consistent effect must be found."""
    import pandas as pd
    m = load_script("17_subject_level_xai_stats.py")
    rng = np.random.default_rng(0)
    rows = []
    for s in range(12):
        offset = rng.normal(0, 1)
        for stage in range(5):
            for e in range(200):
                rows.append({"epoch_id": e, "subject_id": f"sub_{s}", "sleep_stage": stage, "layer": 8,
                             "graph_mode": "symmetrized", "shifted": offset + 0.5 * (stage == 3) + rng.normal(0, 1),
                             "noise": offset + rng.normal(0, 1)})
    f = tmp_path / "c.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    means, metrics = m.subject_stage_means([f, f])
    assert set(metrics) == {"shifted", "noise"} and len(means) == 12 * 5
    o_shift, post = m.friedman_posthoc(means, "shifted")
    o_noise, _ = m.friedman_posthoc(means, "noise")
    assert o_shift["n_subjects"] == 12 and o_shift["friedman_p"] < 0.001
    assert o_noise["friedman_p"] > 0.01
    n3_rem = next(r for r in post if r["pair"] == "N3 vs REM")
    assert n3_rem["subjects_first_higher"] == 12


def test_control_analysis_detects_shared_direction(tmp_path):
    m = load_script("13_control_graphs.py")
    import pandas as pd
    rows = []
    for kind, src, sign in (("finetuned", "ft1", 1), ("finetuned", "ft2", 1), ("random_init", "r1", -1),
                            ("signal", "sig", 1)):
        for s in range(5):
            for e in range(20):
                rows.append({"epoch_id": e, "sleep_stage": s, "source": src, "kind": kind,
                             "mean_strength": sign * s + 0.01 * e, "global_efficiency": 1.0 + 0.001 * e * s,
                             "clustering_coefficient": 0.5, "modularity_Q": 0.1 + 0.0001 * e})
    m.analyse(pd.DataFrame(rows), tmp_path, 11)
    rep = pd.read_csv(tmp_path / "pattern_reproduction.csv")
    r = rep[(rep.metric == "mean_strength") & (rep.pattern == "Wake < N3")].iloc[0]
    assert r.random_init == "0/1" and r.signal == "1/1"
