"""Read and write recordings in the format produced by tools/serial_logger.py.

File layout (CSV, '#' lines are metadata):
    # key=value            (one per line: label, fs_hz, lsb_per_g, started, ...)
    segment,seq,ax,ay,az
    0,0,12,-40,8190
    ...
A new segment starts after any gap in the sensor's sequence counter or FIFO
overflow, so a window never spans missing samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    path: Path
    label: str
    meta: dict = field(default_factory=dict)
    segments: list[np.ndarray] = field(default_factory=list)  # each (n, 3) int16

    @property
    def n_samples(self) -> int:
        return sum(len(s) for s in self.segments)


def read_recording(path: str | Path) -> Recording:
    path = Path(path)
    meta: dict[str, str] = {}
    rows: list[str] = []
    with path.open() as f:
        for line in f:
            if line.startswith("#"):
                body = line[1:].strip()
                if "=" in body:
                    k, v = body.split("=", 1)
                    meta[k.strip()] = v.strip()
            elif line[:1].isdigit():
                rows.append(line)
    rec = Recording(path=path, label=meta.get("label", path.parent.name), meta=meta)
    if not rows:
        return rec
    data = np.loadtxt(rows, delimiter=",", dtype=np.int64, ndmin=2)
    seg_ids, seq = data[:, 0], data[:, 1]
    # split on segment id changes and on sequence gaps
    breaks = np.flatnonzero((np.diff(seg_ids) != 0) | (np.diff(seq) != 1)) + 1
    for chunk in np.split(data, breaks):
        rec.segments.append(chunk[:, 2:5].astype(np.int16))
    return rec


def write_recording(path: str | Path, label: str, segments: list[np.ndarray], meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"label": label, **(meta or {})}
    with path.open("w", newline="") as f:
        for k, v in meta.items():
            f.write(f"# {k}={v}\n")
        f.write("segment,seq,ax,ay,az\n")
        seq = 0
        for sid, seg in enumerate(segments):
            for ax, ay, az in seg.astype(np.int64):
                f.write(f"{sid},{seq},{ax},{ay},{az}\n")
                seq += 1
            seq += 1  # gap between segments, mirrors a real dropout


def find_recordings(root: str | Path) -> list[Path]:
    """data/raw/<condition>/*.csv"""
    return sorted(Path(root).glob("*/*.csv"))
