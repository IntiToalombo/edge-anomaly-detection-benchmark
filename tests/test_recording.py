import importlib.util
from pathlib import Path

import numpy as np

from edgead.recording import read_recording, write_recording

ROOT = Path(__file__).resolve().parents[1]


def test_roundtrip_splits_segments(tmp_path):
    a = np.arange(30, dtype=np.int16).reshape(10, 3)
    b = -np.arange(15, dtype=np.int16).reshape(5, 3)
    p = tmp_path / "normal" / "r.csv"
    write_recording(p, "normal", [a, b], {"fs_hz": 1000})
    rec = read_recording(p)
    assert rec.label == "normal" and rec.meta["fs_hz"] == "1000"
    assert len(rec.segments) == 2
    np.testing.assert_array_equal(rec.segments[0], a)
    np.testing.assert_array_equal(rec.segments[1], b)


def test_sequence_gap_starts_new_segment(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("# label=normal\nsegment,seq,ax,ay,az\n0,0,1,2,3\n0,1,1,2,3\n0,5,1,2,3\n")
    assert [len(s) for s in read_recording(p).segments] == [2, 1]


def test_logger_line_parser():
    spec = importlib.util.spec_from_file_location("serial_logger", ROOT / "tools" / "serial_logger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_line("12,-5,7,8191\n") == ("sample", (12, -5, 7, 8191))
    assert mod.parse_line("#FIFO_OVERFLOW seq=3\n") == ("event", "FIFO_OVERFLOW seq=3")
    assert mod.parse_line("I (312) datalog: hello\n") == (None, None)
    assert mod.parse_line("12,-5,7\n") == (None, None)
