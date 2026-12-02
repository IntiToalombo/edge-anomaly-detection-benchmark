"""Synthetic fan-vibration recordings for testing the pipeline before real data exists.

The numbers are plausible for a small PC fan, not measured. Use this only to
check that the code runs end to end. Never report synthetic results as a benchmark.

    python -m edgead.synth --out data/synthetic --seconds 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import config as C
from .recording import write_recording

CONDITIONS = ("normal", "imbalance", "bearing", "looseness")


def _signal(condition: str, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(seconds * C.FS_HZ)
    t = np.arange(n) / C.FS_HZ
    f_rot = rng.uniform(24.0, 30.0)                  # ~1450-1800 rpm
    blades = 7
    out = np.zeros((n, 3))
    phase = rng.uniform(0, 2 * np.pi, size=(8, 3))
    axis_gain = np.array([1.0, 0.8, 0.5])

    def tone(mult, amp_g):
        return amp_g * axis_gain * np.sin(2 * np.pi * mult * f_rot * t[:, None] + phase[mult % 8])

    out += tone(1, 0.020) + tone(2, 0.004) + tone(blades, 0.010)
    if condition == "imbalance":
        out += tone(1, rng.uniform(0.04, 0.07))
    elif condition == "looseness":
        for h in range(2, 7):
            out += tone(h, rng.uniform(0.006, 0.015))
    elif condition == "bearing":
        f_fault = 3.1 * f_rot
        f_res = rng.uniform(130.0, 170.0)
        tau = 0.004
        impulse_t = np.arange(0, seconds, 1.0 / f_fault)
        ring = np.zeros(n)
        for t0 in impulse_t:
            i0 = int(t0 * C.FS_HZ)
            seg = t[i0 : i0 + 40] - t[i0]
            ring[i0 : i0 + 40] += np.exp(-seg / tau) * np.sin(2 * np.pi * f_res * seg)
        out += rng.uniform(0.03, 0.05) * ring[:, None] * axis_gain
    elif condition != "normal":
        raise ValueError(condition)
    out += rng.normal(0.0, 0.004, size=out.shape)    # sensor + mount noise
    out[:, 2] += 1.0                                  # gravity on z
    counts = np.clip(np.round(out * C.LSB_PER_G), -32768, 32767)
    return counts.astype(np.int16)


def generate(out_dir: str | Path, seconds: float = 20.0, n_normal: int = 12, n_anomaly: int = 3,
             seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for cond in CONDITIONS:
        count = n_normal if cond == "normal" else n_anomaly
        for i in range(count):
            sig = _signal(cond, seconds, rng)
            write_recording(out_dir / cond / f"synthetic_{cond}_{i:02d}.csv", cond, [sig],
                            meta={"fs_hz": C.FS_HZ, "lsb_per_g": int(C.LSB_PER_G), "source": "synthetic"})
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--normal", type=int, default=12)
    ap.add_argument("--anomaly", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    path = generate(a.out, a.seconds, a.normal, a.anomaly, a.seed)
    print(f"wrote synthetic recordings to {path}")


if __name__ == "__main__":
    main()
