"""The shared C feature code must match the Python reference."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from edgead import config as C
from edgead.features import extract
from edgead.synth import _signal

ROOT = Path(__file__).resolve().parents[1]
CC = shutil.which("gcc") or shutil.which("cc")


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_c_matches_python(tmp_path):
    exe = tmp_path / "features_cli"
    src = ROOT / "firmware" / "common"
    subprocess.run([CC, "-O2", "-std=c99", "-Wall", "-Werror", "-o", str(exe),
                    str(src / "vib_features.c"), str(src / "test" / "features_cli.c"), "-lm"], check=True)
    rng = np.random.default_rng(1)
    windows = np.stack([_signal(c, C.WINDOW / C.FS_HZ, rng)
                        for c in ("normal", "imbalance", "bearing", "looseness") for _ in range(5)])
    out = subprocess.run([str(exe)], input=windows.astype("<i2").tobytes(), capture_output=True, check=True)
    c_feat = np.frombuffer(out.stdout, dtype="<f4").reshape(len(windows), C.N_FEATURES)
    np.testing.assert_allclose(c_feat, extract(windows), atol=1e-4)
