# Data

Recordings go in `data/raw/<condition>/*.csv`, one folder per condition.
`tools/serial_logger.py` creates this layout for you. `data/raw/` is git-ignored;
publish a zipped sample as a GitHub release when you have a dataset worth sharing.

| Folder | What it is | Used for |
|---|---|---|
| `normal/` | Fan running as intended | train, validation, test |
| `imbalance/` | Small mass (paper clip, blob of putty) on one blade | test only |
| `obstruction/` | Something lightly rubbing a blade or the hub | test only |
| `looseness/` | Mount screws loosened, or fan on a wobbly stand | test only |

Any folder other than `normal/` is treated as an anomaly. Add your own fault types the same way.

File format: see `training/edgead/recording.py`.
`python -m edgead.synth --out data/synthetic` creates fake recordings in the same
format, for testing the code only.
