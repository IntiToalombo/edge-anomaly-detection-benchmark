import numpy as np

from edgead import config as C
from edgead.features import band_edges_hz, extract, frame


def _tone(freq_hz, amp_g, axis=0, n=C.WINDOW):
    t = np.arange(n) / C.FS_HZ
    x = np.zeros((n, 3))
    x[:, axis] = amp_g * np.sin(2 * np.pi * freq_hz * t)
    x[:, 2] += 1.0  # gravity must not leak into the spectrum
    return np.round(x * C.LSB_PER_G).astype(np.int16)


def test_shapes():
    seg = np.zeros((1000, 3), np.int16)
    w = frame(seg)
    assert w.shape == ((1000 - C.WINDOW) // C.HOP + 1, C.WINDOW, 3)
    assert extract(w).shape == (len(w), C.N_FEATURES)


def test_tone_lands_in_expected_band():
    f = 101.0
    feats = extract(_tone(f, 0.1, axis=1))[0].reshape(3, C.N_BANDS)
    edges = band_edges_hz()
    expected = int(np.flatnonzero((edges[:, 0] <= f) & (f < edges[:, 1]))[0])
    assert feats[1].argmax() == expected
    assert feats[1].max() > feats[0].max() + 2  # >100x above the silent x axis


def test_amplitude_scaling():
    # bin-centred tone: peak magnitude ~= amplitude; band mean over 4 bins with Hann leakage
    f = 25 * C.FS_HZ / C.WINDOW
    feats = extract(_tone(f, 0.05))[0]
    band = 10 ** feats[: C.N_BANDS].max() - C.LOG_EPS
    assert 0.05 / 4 * 0.9 < band < 0.05 * 1.1


def test_gravity_removed():
    feats = extract(_tone(50.0, 0.0))[0].reshape(3, C.N_BANDS)
    assert np.allclose(feats[2], np.log10(C.LOG_EPS), atol=0.05)
