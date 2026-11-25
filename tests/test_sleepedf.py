"""Tests for the final dataset protocol (configs/sleepedf.yaml, labram_sleep.data.sleepedf)."""
import copy
import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from conftest import ROOT, need
from labram_sleep.data import SleepEDFDataset
from labram_sleep.data.sleepedf import (artifact_flags, check_split, edf20_subjects, epoch_samples, find_recording,
                                           load_config, load_demographics, load_split, loso_folds, make_splits, process_night,
                                           sc_subjects, stratified_cv, stratified_holdout, wake_trim_mask)

CONFIG = ROOT / "configs" / "sleepedf.yaml"


@pytest.fixture(scope="module")
def cfg():
    c = load_config(CONFIG)
    c["paths"] = {k: str(ROOT / v) if k != "edf_subdir" else v for k, v in c["paths"].items()}
    return c


def test_config_defines_the_protocol(cfg, tmp_path):
    assert len(sc_subjects(cfg)) == 78 and not {39, 68, 69, 78, 79} & set(sc_subjects(cfg))
    assert edf20_subjects(cfg) == list(range(20))
    assert epoch_samples(cfg) == 6000 and epoch_samples(cfg) // 200 == 30          # 30 patches, 61 tokens
    bad = copy.deepcopy(cfg)
    bad["signal"]["notch"] = 50
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError):
        load_config(path)


def test_stratified_holdout_sizes_and_age_balance():
    rng = np.random.default_rng(1)
    ages = {s: int(a) for s, a in enumerate(rng.integers(25, 102, 78))}
    sp = stratified_holdout(ages, [0.7, 0.1, 0.2], seed=0)
    assert [len(sp[p]) for p in ("train", "val", "test")] == [55, 8, 15]
    assert sorted(sp["train"] + sp["val"] + sp["test"]) == sorted(ages)
    check_split(sp)
    assert stratified_holdout(ages, [0.7, 0.1, 0.2], seed=0) == sp                     # deterministic
    order = sorted(ages, key=lambda s: (ages[s], s))
    for block in range(7):                                                              # 7/1/2 in every age decile
        members = set(order[10 * block:10 * block + 10])
        assert [len(members & set(sp[p])) for p in ("train", "val", "test")] == [7, 1, 2]


def test_stratified_cv_tests_every_subject_once():
    ages = {s: 25 + s % 10 for s in range(20)}
    folds = stratified_cv(ages, k=5, n_val=2, seed=0)
    assert sorted(x for f in folds for x in f["test"]) == list(range(20))
    for f in folds:
        assert [len(f[p]) for p in ("train", "val", "test")] == [14, 2, 4]
        check_split(f)


def test_loso_folds_and_extra_split_file(tmp_path):
    ages = {s: 25 + s % 10 for s in range(20)}
    folds = loso_folds(ages, n_val=2, seed=0)
    assert [f["test"] for f in folds] == [[s] for s in range(20)]
    for f in folds:
        assert [len(f[p]) for p in ("train", "val", "test")] == [17, 2, 1]
        check_split(f)
    (tmp_path / "splits.json").write_text(json.dumps({"splits": {"edf78": {"train": [1], "val": [2], "test": [3]}}}))
    (tmp_path / "splits_extra.json").write_text(json.dumps({"splits": {"edf20_loso0": folds[0]}}))
    assert load_split(tmp_path, "edf20_loso0") == folds[0] and load_split(tmp_path, "edf78")["test"] == [3]
    (tmp_path / "splits_extra.json").write_text(json.dumps({"splits": {"edf78": folds[0]}}))
    with pytest.raises(ValueError):                                     # splits.json experiments are never redefined
        load_split(tmp_path, "edf78")


def test_check_split_rejects_overlap():
    with pytest.raises(AssertionError):
        check_split({"train": [1, 2], "val": [3], "test": [2]})


def test_wake_trim_keeps_30_min_around_sleep():
    # epoch_index on the 30 s grid with a gap (removed movement epochs) inside the night
    idx = np.r_[0:100, 105:300]
    y = np.zeros(len(idx), int)
    y[(idx >= 80) & (idx <= 150)] = 2
    keep = wake_trim_mask(y, idx, minutes=30, epoch_seconds=30)
    assert idx[keep].min() == 80 - 60 and idx[keep].max() == 150 + 60
    assert wake_trim_mask(np.zeros(5, int), np.arange(5), 30, 30).sum() == 0          # night without sleep


def test_artifact_flags(cfg):
    X = np.random.default_rng(0).standard_normal((3, 2, 6000)).astype(np.float32) * 20
    X[1, 0] = 0.0                     # flat channel
    X[2, 1, 10] = 800.0               # extreme sample
    flat, extreme, std, peak = artifact_flags(X, cfg)
    assert flat.tolist() == [False, True, False] and extreme.tolist() == [False, False, True]
    assert std.shape == peak.shape == (3, 2)


def _fake_root(tmp_path, cfg):
    """Minimal built dataset: 3 subjects x 1 night, 4 epochs each."""
    root = tmp_path / "data"
    (root / "nights").mkdir(parents=True)
    rows, rng = [], np.random.default_rng(0)
    for s in (1, 2, 3):
        X = (rng.standard_normal((4, 2, 6000)) * 30 + 5).astype(np.float32)
        y = np.array([0, 2, 3, 4])
        np.save(root / "nights" / f"sub_{s:02d}_n1_X.npy", X)
        np.savez(root / "nights" / f"sub_{s:02d}_n1.npz", y=y, epoch_index=np.arange(4), start_s=np.arange(4) * 30.,
                 flat=np.zeros(4, bool), extreme=np.zeros(4, bool), ch_mean=X.mean(axis=(0, 2)),
                 ch_std=X.std(axis=(0, 2)))
        rows.append(pd.DataFrame({"subject": s, "night": 1, "age": 30, "sex": "F", "label": y,
                                  "file": f"sub_{s:02d}_n1_X.npy", "row": np.arange(4), "epoch_index": np.arange(4),
                                  "start_s": np.arange(4) * 30.}))
    pd.concat(rows).to_csv(root / "metadata.csv", index=False)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    (root / "splits.json").write_text(json.dumps({"splits": {"edf78": {"train": [1], "val": [2], "test": [3]}}}))
    return root


def test_dataset_and_normalizations(tmp_path, cfg):
    root = _fake_root(tmp_path, cfg)
    ds = SleepEDFDataset(str(root), "edf78", "test", normalization="night")
    assert len(ds) == 4 and ds.n_patches == 30 and ds.sfreq == 200 and ds.files[0] == "sub_3_n1_ep_0"
    assert ds.labels.tolist() == [0, 2, 3, 4] and ds.subjects == [3]
    X = np.load(root / "nights" / "sub_03_n1_X.npy")
    z = np.load(root / "nights" / "sub_03_n1.npz")
    x, y = ds[2]
    assert y == 3 and x.shape == (2, 6000)
    assert torch.allclose(x, torch.from_numpy((X[2] - z["ch_mean"][:, None]) / z["ch_std"][:, None]), atol=1e-5)
    uv = SleepEDFDataset(str(root), "edf78", "test", normalization="uv100")[2][0]
    assert torch.allclose(uv, torch.from_numpy(X[2]) / 100)
    ze = SleepEDFDataset(str(root), "edf78", "test", normalization="zscore")[2][0]
    assert torch.allclose(ze.mean(-1), torch.zeros(2), atol=1e-5)
    restored = pickle.loads(pickle.dumps(ds))                     # what a DataLoader worker receives
    assert restored._mm == {} and torch.equal(restored[2][0], x)
    assert SleepEDFDataset(str(root), "edf78", "test", normalization="night", channels=[1])[0][0].shape == (1, 6000)


def test_dataset_rejects_unknown_split_and_normalization(tmp_path, cfg):
    root = _fake_root(tmp_path, cfg)
    with pytest.raises(KeyError):
        SleepEDFDataset(str(root), "edf20_fold9", "train", normalization="night")
    with pytest.raises(ValueError):
        SleepEDFDataset(str(root), "edf78", "train", normalization="minmax")
    assert len(SleepEDFDataset(str(root), "edf78", "train", normalization="night")) == 4
    assert load_split(str(root), "edf78")["val"] == [2]


@need(ROOT / "data" / "SleepEDF_Raw" / "SC-subjects.xls")
def test_demographics_and_real_splits(cfg):
    d = load_demographics(cfg)
    assert len(d) == 153 and set(d.sex) == {"F", "M"} and d.age.between(25, 101).all()
    sp = make_splits(cfg, d)
    edf78 = sp["splits"]["edf78"]
    assert [len(edf78[p]) for p in ("train", "val", "test")] == [55, 8, 15]
    assert sorted(edf78["train"] + edf78["val"] + edf78["test"]) == sc_subjects(cfg)
    for p in ("train", "val", "test"):
        assert sp["summary"]["edf78"][p]["age_min"] <= 30 and sp["summary"]["edf78"][p]["age_max"] >= 85


@need(ROOT / "data" / "SleepEDF_Raw" / "physionet-sleep-data" / "SC4001E0-PSG.edf")
def test_real_night_matches_the_hypnogram(cfg):
    assert find_recording(cfg, 13, 2) is None                                          # lost night: no crash
    found = [(s, n) for s in sc_subjects(cfg) for n in (1, 2) if find_recording(cfg, s, n)]
    assert len(found) == 153                                                           # E0, F0 and G0 file versions
    assert [os.path.basename(f) for f in find_recording(cfg, 82, 2)] == ["SC4822G0-PSG.edf", "SC4822GC-Hypnogram.edf"]
    r = process_night(*find_recording(cfg, 0, 1), cfg)
    assert r["X"].shape == (841, 2, 6000) and r["X"].dtype == np.float32
    assert r["counts"]["before_trim"] == [1997, 58, 250, 220, 125]
    assert r["counts"]["after_trim"] == [188, 58, 250, 220, 125]                      # only Wake is trimmed
    assert np.all(np.diff(r["epoch_index"]) >= 1) and np.allclose(r["start_s"], r["epoch_index"] * 30)
    sleep = r["epoch_index"][r["y"] != 0]
    assert r["epoch_index"].min() == sleep.min() - 60 and r["epoch_index"].max() == sleep.max() + 60
    assert np.all(np.abs(r["ch_mean"]) < 1) and np.all(r["ch_std"] > 5)
