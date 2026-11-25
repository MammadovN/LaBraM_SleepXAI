"""PyTorch dataset over the per-night files written by `labram_sleep.data.sleepedf` (scripts/01_build_dataset.py)."""
import os

import numpy as np
import pandas as pd
import torch
from einops import rearrange
from torch.utils.data import Dataset

from ..constants import NUM_CLASSES, PATCH_SIZE


class SleepEDFDataset(Dataset):
    """One item = one 30 s epoch (signal [channels, samples] float32, label int) of the subjects that
    <root>/splits.json assigns to `part` ("train", "val" or "test") of experiment `split_key`
    (e.g. "edf78", "edf20_fold0").

    normalization: "zscore" = per channel and epoch; "night" = per channel with the mean/std of the whole night
    (stored at build time from that night only, so amplitude differences between stages are preserved and no
    other subject is involved); "uv100" = µV / 100 (LaBraM pretraining unit).
    channels: optional list of channel indices to keep (e.g. [0] = Fpz-Cz only, [1] = Pz-Oz only).
    `files` holds one id per epoch (sub_<s>_n<night>_ep_<epoch_index>) for leakage checks and prediction files.
    Signals are memory-mapped and opened lazily in every worker process.
    """

    NORMALIZATIONS = ("zscore", "night", "uv100")

    def __init__(self, root, split_key, part, normalization, channels=None):
        from .sleepedf import epoch_samples, load_config, load_split
        if normalization not in self.NORMALIZATIONS:
            raise ValueError(f"unknown normalization '{normalization}' (choose from {self.NORMALIZATIONS})")
        self.root, self.split_key, self.part = root, split_key, part
        self.channels = list(channels) if channels is not None else None
        self.normalization = normalization
        cfg = load_config(os.path.join(root, "config.yaml"))
        self.subjects = sorted(load_split(root, split_key)[part])
        meta = pd.read_csv(os.path.join(root, "metadata.csv"))
        meta = meta[meta.subject.isin(self.subjects)].sort_values(["subject", "night", "epoch_index"])
        if meta.empty:
            raise FileNotFoundError(f"no epochs for {split_key}/{part} in {root}")
        self.meta = meta.reset_index(drop=True)
        self.files = [f"sub_{s}_n{n}_ep_{e}" for s, n, e in zip(meta.subject, meta.night, meta.epoch_index)]
        self._labels = self.meta.label.to_numpy(dtype=np.int64)
        self._file = self.meta.file.to_numpy()
        self._row = self.meta.row.to_numpy()
        self._stats = {}
        for f in np.unique(self._file):
            z = np.load(os.path.join(root, "nights", f.replace("_X.npy", ".npz")))
            self._stats[f] = (z["ch_mean"].astype(np.float32)[:, None], z["ch_std"].astype(np.float32)[:, None])
        self._mm = {}
        self.raw_length = epoch_samples(cfg)
        self.sfreq = cfg["signal"]["target_sfreq"]
        if self.raw_length % PATCH_SIZE:
            raise ValueError(f"epoch length {self.raw_length} is not a multiple of the patch size {PATCH_SIZE}")
        self.n_patches = self.raw_length // PATCH_SIZE
        print(f"--> {split_key}/{part}: {len(self)} epochs, {len(self.subjects)} subjects from {root}")

    def __getstate__(self):          # memory maps are re-opened in each DataLoader worker
        state = self.__dict__.copy()
        state["_mm"] = {}
        return state

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, idx):
        f = self._file[idx]
        if f not in self._mm:
            self._mm[f] = np.load(os.path.join(self.root, "nights", f), mmap_mode="r")
        x = np.array(self._mm[f][self._row[idx]], dtype=np.float32)
        if self.normalization == "night":
            mean, std = self._stats[f]
            x = (x - mean) / std
        elif self.normalization == "zscore":
            x = (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, ddof=1, keepdims=True) + 1e-8)
        else:
            x = x / 100.0
        x = torch.from_numpy(x)
        if self.channels is not None:
            x = x[self.channels]
        return x, int(self._labels[idx])

    @property
    def labels(self):
        return self._labels

    def subject_ids(self):
        return [f"sub_{s}" for s in self.meta.subject]

    def class_counts(self):
        return np.bincount(self._labels, minlength=NUM_CLASSES)


def to_patches(x, patch_size=PATCH_SIZE):
    """[B, channels, samples] -> [B, channels, n_patches, patch_size] (model input layout)."""
    return rearrange(x, "B N (A T) -> B N A T", T=patch_size)
