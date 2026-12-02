"""Build train / validation / test feature sets from data/raw/<condition>/*.csv.

Splitting is done by recording file, never by window, so overlapping windows
from one recording cannot leak between train and test.
Anomalous recordings only ever go to the test set: the autoencoder learns
"normal" and flags anything it reconstructs badly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C
from .features import extract, frame
from .recording import find_recordings, read_recording


@dataclass
class Split:
    x: np.ndarray          # (n, N_FEATURES) float32
    y: np.ndarray          # (n,) 0 = normal, 1 = anomaly
    cond: np.ndarray       # (n,) condition name per window
    raw: np.ndarray        # (n, WINDOW, 3) int16, kept for test vectors


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split
    files: dict[str, list[str]]


def windows_from_files(paths, hop):
    xs, conds, raws = [], [], []
    for p in paths:
        rec = read_recording(p)
        for seg in rec.segments:
            w = frame(seg, C.WINDOW, hop)
            if len(w):
                raws.append(w)
                conds += [rec.label] * len(w)
    if not raws:
        return Split(np.empty((0, C.N_FEATURES), np.float32), np.empty(0, int), np.empty(0, object),
                     np.empty((0, C.WINDOW, 3), np.int16))
    raw = np.concatenate(raws)
    cond = np.array(conds, dtype=object)
    return Split(extract(raw), (cond != C.CONDITION_NORMAL).astype(int), cond, raw)


def build(root: str, val_frac: float = 0.2, test_frac: float = 0.2, seed: int = 0, hop: int = C.HOP) -> Dataset:
    paths = find_recordings(root)
    if not paths:
        raise FileNotFoundError(f"no recordings found under {root}/<condition>/*.csv")
    normal = [p for p in paths if p.parent.name == C.CONDITION_NORMAL]
    anomal = [p for p in paths if p.parent.name != C.CONDITION_NORMAL]
    if len(normal) < 3:
        raise ValueError("need at least 3 normal recordings (train / val / test)")
    rng = np.random.default_rng(seed)
    normal = [normal[i] for i in rng.permutation(len(normal))]
    n_val = max(1, round(len(normal) * val_frac))
    n_test = max(1, round(len(normal) * test_frac))
    val_p, test_p, train_p = normal[:n_val], normal[n_val:n_val + n_test], normal[n_val + n_test:]
    test_all = test_p + anomal
    return Dataset(
        train=windows_from_files(train_p, hop),
        val=windows_from_files(val_p, hop),
        test=windows_from_files(test_all, hop),
        files={"train": [str(p) for p in train_p], "val": [str(p) for p in val_p],
               "test": [str(p) for p in test_all]},
    )
