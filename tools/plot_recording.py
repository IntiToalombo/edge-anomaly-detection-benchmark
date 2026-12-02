"""Quick look at a recording: time trace and averaged spectrum per axis.

    python tools/plot_recording.py data/raw/normal/normal_20261202_101500.csv [more.csv ...]

Use it after every recording session. A healthy recording shows ~1 g on the
axis that points up, a clear peak at the fan's rotation frequency, and no flat
stretches (which mean dropped samples or a loose cable).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from edgead import config as C  # noqa: E402
from edgead.features import frame, hann_window  # noqa: E402
from edgead.recording import read_recording  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--save", help="write a PNG instead of opening a window")
    a = ap.parse_args()

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_t, ax_f) = plt.subplots(2, 1, figsize=(10, 7))
    w = hann_window()
    freqs = np.fft.rfftfreq(C.WINDOW, 1 / C.FS_HZ)
    for fpath in a.files:
        rec = read_recording(fpath)
        seg = max(rec.segments, key=len) / C.LSB_PER_G
        print(f"{fpath}: label={rec.label} samples={rec.n_samples} segments={len(rec.segments)} "
              f"mean_g={np.round(seg.mean(axis=0), 3)} rms_ac_g={np.round(seg.std(axis=0), 4)}")
        t = np.arange(min(len(seg), 2000)) / C.FS_HZ
        for k, name in enumerate("xyz"):
            ax_t.plot(t, seg[: len(t), k] - seg[:, k].mean(), lw=0.7, label=f"{Path(fpath).stem} {name}")
        win = frame(seg, C.WINDOW, C.HOP)
        win = (win - win.mean(axis=1, keepdims=True)) * w[None, :, None]
        spec = np.abs(np.fft.rfft(win, axis=1)).mean(axis=0) * 2 / w.sum()
        for k, name in enumerate("xyz"):
            ax_f.semilogy(freqs[1:], spec[1:, k], lw=0.9, label=f"{Path(fpath).stem} {name}")
    ax_t.set_xlabel("time (s)"); ax_t.set_ylabel("accel - mean (g)"); ax_t.set_title("first 2 s")
    ax_f.set_xlabel("frequency (Hz)"); ax_f.set_ylabel("amplitude (g)"); ax_f.set_title("mean spectrum")
    ax_f.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=120)
    else:
        plt.show()


if __name__ == "__main__":
    main()
