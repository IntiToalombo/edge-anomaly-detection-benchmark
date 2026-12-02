"""Dense autoencoder over the 96 log band-energy features (~11k parameters)."""
from __future__ import annotations

import numpy as np

from . import config as C


def build_autoencoder(input_dim: int = C.N_FEATURES, hidden: int = 48, bottleneck: int = 16):
    import tensorflow as tf
    from tensorflow import keras

    inp = keras.Input(shape=(input_dim,), name="features")
    x = keras.layers.Dense(hidden, activation="relu", name="enc1")(inp)
    z = keras.layers.Dense(bottleneck, activation="relu", name="bottleneck")(x)
    x = keras.layers.Dense(hidden, activation="relu", name="dec1")(z)
    out = keras.layers.Dense(input_dim, activation=None, name="reconstruction")(x)
    model = keras.Model(inp, out, name="vib_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def reconstruction_error(x_norm: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """Anomaly score: mean squared error per window, on normalized features."""
    return np.mean((x_norm - recon) ** 2, axis=1)


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    @classmethod
    def fit(cls, x: np.ndarray, min_std: float = 1e-3) -> "Normalizer":
        return cls(x.mean(axis=0), np.maximum(x.std(axis=0), min_std))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def save(self, path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path) -> "Normalizer":
        d = np.load(path)
        return cls(d["mean"], d["std"])
