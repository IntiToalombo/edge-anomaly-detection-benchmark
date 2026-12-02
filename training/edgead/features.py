"""Raw accelerometer windows -> log band-energy spectrum features.

Contract (mirror this exactly in firmware, see docs/preprocessing.md):
  1. x_g = raw_int16 / LSB_PER_G                          per axis, WINDOW samples
  2. x_g -= mean(x_g)                                      removes gravity / DC
  3. x_g *= hann(WINDOW)  (periodic Hann, w[n] = 0.5 - 0.5 cos(2 pi n / N))
  4. mag[k] = |rfft(x_g)[k]| * 2 / sum(w),  k = 1..WINDOW/2
  5. band[b] = mean(mag[1 + b*4 : 1 + (b+1)*4]),  b = 0..31
  6. feat = log10(band + LOG_EPS)
  Feature vector order: [x bands 0..31, y bands 0..31, z bands 0..31].
"""
from __future__ import annotations

import numpy as np

from . import config as C

_HANN = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(C.WINDOW) / C.WINDOW)).astype(np.float32)
_MAG_SCALE = np.float32(2.0 / _HANN.sum())


def hann_window() -> np.ndarray:
    return _HANN.copy()


def frame(segment: np.ndarray, window: int = C.WINDOW, hop: int = C.HOP) -> np.ndarray:
    """(n_samples, 3) -> (n_windows, window, 3). Drops the incomplete tail."""
    n = segment.shape[0]
    if n < window:
        return np.empty((0, window, segment.shape[1]), dtype=segment.dtype)
    starts = np.arange(0, n - window + 1, hop)
    idx = starts[:, None] + np.arange(window)[None, :]
    return segment[idx]


def extract(windows: np.ndarray) -> np.ndarray:
    """(n, WINDOW, 3) raw int16 counts -> (n, N_FEATURES) float32."""
    if windows.ndim == 2:
        windows = windows[None]
    x = windows.astype(np.float32) / np.float32(C.LSB_PER_G)
    x = x - x.mean(axis=1, keepdims=True)
    x = x * _HANN[None, :, None]
    mag = np.abs(np.fft.rfft(x, axis=1)).astype(np.float32) * _MAG_SCALE  # (n, 129, 3)
    mag = mag[:, 1 : 1 + C.N_FFT_BINS, :]                                   # drop DC
    bands = mag.reshape(mag.shape[0], C.N_BANDS, C.BINS_PER_BAND, C.N_AXES).mean(axis=2)
    feats = np.log10(bands + np.float32(C.LOG_EPS))                          # (n, 32, 3)
    return feats.transpose(0, 2, 1).reshape(feats.shape[0], C.N_FEATURES).astype(np.float32)


def band_edges_hz() -> np.ndarray:
    """(N_BANDS, 2) lower/upper frequency of each band, for plots and docs."""
    df = C.FS_HZ / C.WINDOW
    lo = (1 + np.arange(C.N_BANDS) * C.BINS_PER_BAND) * df
    return np.stack([lo, lo + C.BINS_PER_BAND * df], axis=1)
