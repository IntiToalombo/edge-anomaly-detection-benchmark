"""Train the vibration autoencoder on normal recordings and evaluate it.

    python -m edgead.train --data data/raw --out artifacts/run1

Outputs in --out: model.keras, normalizer.npz, metrics.json, splits.json,
score_histogram.png (if matplotlib is installed).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import config as C
from .dataset import build
from .metrics import per_condition_detection, roc_auc, threshold_report
from .model import Normalizer, build_autoencoder, reconstruction_error


def train(data: str, out: str, epochs: int = 150, batch: int = 64, seed: int = 0,
          threshold_pct: float = 99.0, verbose: int = 2) -> dict:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)

    ds = build(data, seed=seed)
    print(f"windows  train={len(ds.train.x)}  val={len(ds.val.x)}  test={len(ds.test.x)} "
          f"(anomalous in test: {int(ds.test.y.sum())})")

    norm = Normalizer.fit(ds.train.x)
    xtr, xva, xte = norm(ds.train.x), norm(ds.val.x), norm(ds.test.x)

    model = build_autoencoder()
    model.fit(xtr, xtr, validation_data=(xva, xva), epochs=epochs, batch_size=batch, shuffle=True,
              verbose=verbose,
              callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    val_err = reconstruction_error(xva, model.predict(xva, verbose=0))
    thr = float(np.percentile(val_err, threshold_pct))
    test_err = reconstruction_error(xte, model.predict(xte, verbose=0))

    metrics = {
        "model": "fp32 keras",
        "params": int(model.count_params()),
        "threshold": thr,
        "threshold_rule": f"p{threshold_pct:g} of validation (normal) reconstruction error",
        "roc_auc": roc_auc(ds.test.y, test_err),
        "at_threshold": threshold_report(ds.test.y, test_err, thr),
        "detection_rate_per_condition": per_condition_detection(ds.test.cond, test_err, thr),
        "windows": {"train": len(xtr), "val": len(xva), "test": len(xte)},
        "config": {k: getattr(C, k) for k in dir(C) if k.isupper()},
    }

    model.save(out_p / "model.keras")
    norm.save(out_p / "normalizer.npz")
    (out_p / "splits.json").write_text(json.dumps(ds.files, indent=2))
    (out_p / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _plot(out_p / "score_histogram.png", val_err, test_err, ds.test.cond, thr)
    print(json.dumps({k: metrics[k] for k in ("roc_auc", "threshold", "at_threshold",
                                               "detection_rate_per_condition")}, indent=2))
    return metrics


def _plot(path, val_err, test_err, cond, thr):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.logspace(np.log10(max(1e-4, min(val_err.min(), test_err.min()))),
                       np.log10(max(val_err.max(), test_err.max())), 60)
    ax.hist(val_err, bins=bins, alpha=0.5, label="val (normal)")
    for c in sorted(set(cond.tolist())):
        ax.hist(test_err[cond == c], bins=bins, histtype="step", linewidth=1.5, label=f"test: {c}")
    ax.axvline(thr, color="k", linestyle="--", label="threshold")
    ax.set_xscale("log")
    ax.set_xlabel("reconstruction error (MSE)")
    ax.set_ylabel("windows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out", default="artifacts/run1")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold-pct", type=float, default=99.0)
    ap.add_argument("--verbose", type=int, default=2, help="Keras fit verbosity (0, 1, 2)")
    a = ap.parse_args()
    train(a.data, a.out, a.epochs, a.batch, a.seed, a.threshold_pct, a.verbose)


if __name__ == "__main__":
    main()
