# Milestones

Each phase ends with something you can show: a plot, a number, or a short video.
Status labels: **Ready** means the code is in this repo. **Planned** means it gets written when you reach that phase.

| Phase | Goal | Code status | You need |
|---|---|---|---|
| 0 | PC environment works | Ready | PC, conda |
| 1 | Clean vibration dataset | Ready (firmware compiled in CI, not yet run on hardware) | XIAO ESP32S3 Sense, MPU-6050, fan, HMP4040 |
| 2 | Trained and quantized model | Ready (tested on synthetic data only) | PC |
| 3 | Inference on ESP32-S3 | Planned | XIAO ESP32S3 Sense |
| 4 | Inference on STM32U585 | Planned | B-U585I-IOT02A, STM32CubeIDE, X-CUBE-AI |
| 5 | Inference on STM32N6 NPU and CPU | Planned | STM32N6570-DK, ST Edge AI |
| 6 | Energy per inference | Protocol ready | PAC1934, HMP4040, DMM6500 |
| 7 | Write-up and demo | Planned | |

---

## Phase 0: PC setup (30 min)

```bash
git clone https://github.com/IntiToalombo/edge-anomaly-detection-benchmark
cd edge-anomaly-detection-benchmark
conda env create -f environment.yml
conda activate edgead
pytest -q                                   # should print "9 passed"
python -m edgead.synth --out data/synthetic # fake data, only to try the pipeline
python -m edgead.train --data data/synthetic --out artifacts/synthetic
python -m edgead.export --run artifacts/synthetic
```

Done when: tests pass and `artifacts/synthetic/export/` contains `model_int8.tflite`.
TensorFlow on native Windows runs on the CPU. That is fine here: the model has ~11k parameters and trains in under a minute.

## Phase 1: Data logging (1 to 2 evenings)

1. Build the rig as described in [hardware-setup.md](hardware-setup.md).
2. Flash the logger. In VS Code open an **ESP-IDF terminal** (ESP-IDF v5.3 or newer):
   ```bash
   cd firmware/esp32s3_datalogger
   idf.py set-target esp32s3
   idf.py -p COM5 build flash monitor      # your COM port; Ctrl+] exits the monitor
   ```
   If flashing fails on a fresh XIAO, hold **BOOT**, plug in USB, release, and flash again.
3. In the monitor you should see a `#CFG ... fs_hz=1000` line, then lines like `1234,-52,118,8203`.
   With the sensor flat, `az` is about 8192 (1 g). Every 5 s a `#STAT` line reports overflows. They should stay at 0.
4. **Close the monitor** (the port can only be open once), then record:
   ```bash
   python tools/serial_logger.py --port COM5 --label normal --seconds 60 --note "12V"
   ```
   The live readout must show about **1000 Hz** with `gaps=0`.
5. Check every recording right away:
   ```bash
   python tools/plot_recording.py data/raw/normal/<file>.csv
   ```
   Look for a clear peak at the fan rotation frequency (rpm / 60) and its blade-pass harmonic.
6. Collect this dataset (about 30 minutes of recording):

   | Condition | Recordings | Length | Vary |
   |---|---|---|---|
   | normal | 15+ | 60 s | 3 fan voltages, 2 sessions on different days, re-seat the fan between some |
   | imbalance | 3+ | 60 s | 2 clip sizes |
   | obstruction | 3+ | 60 s | |
   | looseness | 3+ | 60 s | |

   Variety in "normal" is what keeps false alarms low later. Record faults at the same voltages as normal.

Done when: a plot of normal and imbalance at the same voltage shows a visibly higher 1x peak for imbalance.
Commit one or two plots to `docs/img/`. They are your first README figure.

**If something is off:** `#ERROR mpu6050_init` means wiring or address (try `0x69` in menuconfig).
Rate well below 1000 Hz or many gaps means the USB link is dropping data. Tell me in this thread and
I will switch the firmware to a compact binary stream.

## Phase 2: Train and export (1 evening)

```bash
python -m edgead.train  --data data/raw --out artifacts/run1
python -m edgead.export --run artifacts/run1
```

1. Open `artifacts/run1/score_histogram.png`. Normal validation windows should sit left of the
   threshold line, faults to the right.
2. Read `artifacts/run1/export/export_report.json`. Int8 ROC-AUC should be within about 0.01 of fp32.
3. Copy `metrics.json`, `export_report.json` and the histogram into `results/run1/` and commit them.

Done when: int8 ROC-AUC ≥ 0.95 on real data. If it is lower, look at which condition is missed
(`detection_rate_per_condition`) and record more varied data for it before touching the model.

## Phase 3: ESP32-S3 inference (planned)

The firmware will use `espressif/esp-tflite-micro` (with esp-nn kernels), the shared
`firmware/common/vib_features.c`, and the generated `model_int8_data.h`, `preprocess_params.h`
and `test_vectors.h`. It has three modes:

1. **Parity check:** runs the test vectors and prints feature and score error against the PC. Must pass first.
2. **Benchmark:** runs 1000 inferences on stored windows and prints feature and inference time, arena size and flash use. It toggles a GPIO for the scope.
3. **Live:** reads the MPU-6050, scores every 256 ms, and prints or lights an LED on anomaly. Film this for the demo.

## Phase 4: B-U585I-IOT02A (planned)

1. Install X-CUBE-AI (ST Edge AI) in STM32CubeMX and import `model_int8.tflite`. **Analyze** gives flash and RAM. Screenshot it.
2. Generate the project, add `vib_features.c`, run the parity check, then the benchmark loop timed with `DWT->CYCCNT`.
3. Optional live mode with the MPU-6050 on the Arduino I2C header, or the board's own ISM330DHCX
   accelerometer, which needs a new dataset, so treat it as a stretch goal.

## Phase 5: STM32N6570-DK (planned)

1. Same model through ST Edge AI with the NPU target, plus a CPU-only build for comparison.
2. Expect a small gain or none for a dense model this small: NPUs shine on convolutions. That is a
   real finding worth reporting. A follow-up can add a 1D-CNN variant to show where the NPU pays off.

## Phase 6: Energy (1 evening per board)

Follow [measurement-protocol.md](measurement-protocol.md) and fill in `results/benchmark.csv`.

## Phase 7: Write-up

- Fill the README results table from `results/benchmark.csv`, with one bar chart for latency and one for energy.
- Add a 30 to 60 s video of live detection (clip on the blade → alarm).
- A short LinkedIn or blog post: problem, rig photo, the table, one lesson learned.
