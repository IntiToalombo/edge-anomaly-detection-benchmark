"""End-to-end smoke test on synthetic data: generate -> train -> int8 export.

Synthetic anomalies are deliberately easy; this checks the plumbing, not the model.
"""
import json

import pytest

tf = pytest.importorskip("tensorflow")

from edgead.export import export  # noqa: E402
from edgead.synth import generate  # noqa: E402
from edgead.train import train  # noqa: E402


def test_train_and_export(tmp_path):
    data = generate(tmp_path / "data", seconds=6, n_normal=6, n_anomaly=1, seed=3)
    m = train(str(data), str(tmp_path / "run"), epochs=40, verbose=0)
    assert m["roc_auc"] > 0.9
    rep = export(str(tmp_path / "run"))
    assert rep["int8_tflite"]["roc_auc"] > 0.9
    exp = tmp_path / "run" / "export"
    for f in ("model_int8.tflite", "model_int8_data.h", "preprocess_params.h", "test_vectors.h"):
        assert (exp / f).stat().st_size > 0
    assert json.loads((exp / "export_report.json").read_text())["int8_tflite"]["size_bytes"] < 64_000
