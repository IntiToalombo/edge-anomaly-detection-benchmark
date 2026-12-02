"""Record vibration from the Phase 1 data-logger firmware into data/raw/<label>/.

    python tools/serial_logger.py --port COM5 --label normal --seconds 60 --note "fan 12V, rubber feet"

Reads lines "<seq>,<ax>,<ay>,<az>" from the board, checks the sequence counter,
starts a new segment after any gap or '#FIFO_OVERFLOW', and writes a CSV that
training/edgead/recording.py can read. Prints a live sample-rate check.
Ctrl+C stops early and keeps what was recorded.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path


def parse_line(line: str):
    """Return ('sample', (seq, ax, ay, az)) | ('event', text) | (None, None)."""
    line = line.strip()
    if not line:
        return None, None
    if line.startswith("#"):
        return "event", line[1:].strip()
    parts = line.split(",")
    if len(parts) != 4:
        return None, None  # ESP-IDF log lines, partial lines
    try:
        return "sample", tuple(int(p) for p in parts)
    except ValueError:
        return None, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="e.g. COM5 on Windows, /dev/ttyACM0 on Linux")
    ap.add_argument("--baud", type=int, default=921600, help="ignored by native USB, used by UART bridges")
    ap.add_argument("--label", required=True, help="condition: normal, imbalance, bearing, looseness, ...")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--note", default="", help="free text stored in the file header (speed, mount, ...)")
    a = ap.parse_args()

    import serial  # pyserial

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(a.out) / a.label / f"{a.label}_{stamp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    ser = serial.Serial(a.port, a.baud, timeout=1)
    ser.reset_input_buffer()

    cfg = ""
    segment, last_seq, n, gaps, overflows = 0, None, 0, 0, 0
    t0 = None
    with path.open("w", newline="") as f:
        f.write(f"# label={a.label}\n# started={dt.datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"# note={a.note}\n# port={a.port}\n")
        body_started = False
        try:
            while True:
                raw = ser.readline().decode("ascii", errors="ignore")
                kind, val = parse_line(raw)
                if kind == "event":
                    if val.startswith("CFG") and not cfg:
                        cfg = val
                        print(val)
                    elif val.startswith("FIFO_OVERFLOW") or val.startswith("I2C_ERROR"):
                        overflows += 1
                        last_seq = None
                        segment += 1
                        print(f"\n! {val}")
                    continue
                if kind != "sample":
                    continue
                if not body_started:
                    # metadata from the firmware banner, if we caught it
                    for kv in cfg.split()[1:]:
                        f.write(f"# {kv}\n")
                    if not cfg:
                        f.write("# fs_hz=1000\n# lsb_per_g=8192\n")
                    f.write("segment,seq,ax,ay,az\n")
                    body_started = True
                    t0 = time.monotonic()
                seq, ax, ay, az = val
                if last_seq is not None and seq != last_seq + 1:
                    gaps += 1
                    segment += 1
                last_seq = seq
                f.write(f"{segment},{seq},{ax},{ay},{az}\n")
                n += 1
                elapsed = time.monotonic() - t0
                if n % 1000 == 0:
                    sys.stdout.write(f"\r{elapsed:6.1f}s  {n} samples  {n / max(elapsed, 1e-9):7.1f} Hz  "
                                     f"gaps={gaps} overflows={overflows}   ")
                    sys.stdout.flush()
                if elapsed >= a.seconds:
                    break
        except KeyboardInterrupt:
            pass
    ser.close()
    print(f"\nsaved {n} samples ({n / 1000:.1f} s at 1 kHz) in {segment + 1} segment(s) -> {path}")
    if gaps or overflows:
        print("note: gaps or overflows split the recording into segments; windows never cross a gap.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
