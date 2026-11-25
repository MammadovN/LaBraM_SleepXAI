import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from labram_sleep.data import build_sampler
from labram_sleep.data.integrity import assert_disjoint, check_checkpoint_leakage, subjects_of_files
from labram_sleep.models import build_model
from labram_sleep.training.metrics import classification_metrics, expected_calibration_error
from labram_sleep.training.optim import cosine_schedule, param_groups


# ---------------------------------------------------------------- leakage guards
def test_subjects_of_files():
    assert subjects_of_files(["sub_6_n1_ep_120", "sub_6_n2_ep_7", "x/sub_71_n1_ep_0"]) == {6, 71}
    with pytest.raises(ValueError):
        subjects_of_files(["epoch_12"])


def test_assert_disjoint():
    assert_disjoint({"train": {1, 2}, "val": {3}, "test": {4}})
    with pytest.raises(AssertionError):
        assert_disjoint({"train": {1, 2}, "val": {3}, "test": {2}})


def test_checkpoint_leakage_check():
    files = ["sub_6_n1_ep_0", "sub_7_n2_ep_5"]
    assert check_checkpoint_leakage({"train_subjects": [1, 2, 3]}, files) == "passed"
    with pytest.raises(AssertionError):
        check_checkpoint_leakage({"train_subjects": [6, 9]}, files)
    assert check_checkpoint_leakage({"train_subjects": [6]}, files, allow=True).startswith("LEAKAGE")
    with pytest.raises(ValueError):                       # a checkpoint without training subjects is refused
        check_checkpoint_leakage({}, files)


# ---------------------------------------------------------------- sampler
def test_samplers():
    labels = np.array([0] * 70 + [1] * 2 + [2] * 16 + [3] * 6 + [4] * 6)
    w = build_sampler("oversample", labels).weights.numpy()
    assert w[labels == 1][0] == 18 and w[labels == 0][0] == 1 and w[labels == 3][0] == 4
    assert len(list(build_sampler("random", labels))) == len(labels)
    w = build_sampler("inverse_frequency", labels).weights.numpy()
    per_class = [w[labels == c].sum() for c in range(5)]
    assert np.allclose(per_class, per_class[0])          # every class equally likely per draw


def test_inverse_frequency_class_weights():
    from labram_sleep.training.losses import inverse_frequency_weights
    w = inverse_frequency_weights([100, 10, 100, 50, 25]).numpy()
    assert w.mean() == pytest.approx(1.0) and w[1] / w[0] == pytest.approx(10.0)


# ---------------------------------------------------------------- optimisation
def test_layer_decay_scales():
    model = build_model()
    groups = param_groups(model, 0.05, 0.9)
    scale = {id(p): g["lr_scale"] for g in groups for p in g["params"]}
    named = dict(model.named_parameters())
    assert scale[id(named["head.weight"])] == pytest.approx(1.0)
    assert scale[id(named["blocks.11.attn.qkv.weight"])] == pytest.approx(0.9)
    assert scale[id(named["blocks.0.attn.qkv.weight"])] == pytest.approx(0.9 ** 12)
    assert scale[id(named["patch_embed.conv1.weight"])] == pytest.approx(0.9 ** 13)
    wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert wd[id(named["blocks.0.attn.qkv.weight"])] == 0.05
    assert wd[id(named["blocks.0.attn.q_bias"])] == 0.0 and wd[id(named["time_embed"])] == 0.0


def test_cosine_schedule():
    s = cosine_schedule(5e-4, 1e-6, epochs=30, steps_per_epoch=10, warmup_epochs=5)
    assert len(s) == 300 and s[0] == 0 and s[49] == pytest.approx(5e-4)
    assert s[50] == pytest.approx(5e-4) and s[-1] == pytest.approx(1e-6, rel=0.05)
    assert np.all(np.diff(s[50:]) <= 1e-12)


# ---------------------------------------------------------------- metrics
def test_metrics_against_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.integers(0, 5, 500))
    m = classification_metrics(y, p)
    assert m["accuracy"] == pytest.approx((y == p).mean())
    assert m["kappa"] == pytest.approx(cohen_kappa_score(y, p))


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 2, 3])
    assert expected_calibration_error(np.eye(5)[y], y)[0] == pytest.approx(0.0)
    wrong = np.eye(5)[(y + 1) % 5]
    assert expected_calibration_error(wrong, y)[0] == pytest.approx(1.0)
