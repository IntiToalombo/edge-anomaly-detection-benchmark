# Edge Anomaly Detection Benchmark

**Predictive maintenance on microcontrollers: one vibration anomaly detector, three MCUs, measured side by side.**

A small fan is instrumented with an MPU-6050 accelerometer. An autoencoder learns what *normal*
vibration looks like and flags anything else: imbalance, rubbing, loose mounting. The same int8
model then runs on three very different chips, and each is measured for accuracy, latency, memory and
energy per inference:

| Board | Core | AI acceleration |
|---|---|---|
| XIAO ESP32S3 Sense | Xtensa LX7, 240 MHz | SIMD kernels (esp-nn) |
| B-U585I-IOT02A | Cortex-M33, 160 MHz | CMSIS-NN via ST Edge AI |
| STM32N6570-DK | Cortex-M55, 800 MHz | Neural-ART NPU |

> **Status:** work in progress. Phase 1 (data logging) and Phase 2 (training and export) code is in
> place and tested on synthetic data. No real measurements yet. See [docs/milestones.md](docs/milestones.md).

## Architecture

```mermaid
flowchart LR
    subgraph Rig
        FAN[DC fan] -->|vibration| IMU[MPU-6050<br/>1 kHz, ±4 g]
    end
    IMU -->|I2C| LOG[ESP32-S3<br/>data logger]
    LOG -->|USB serial| PC

    subgraph PC[PC: training]
        REC[recordings<br/>data/raw] --> FEAT[FFT band features<br/>96 values / 256 ms]
        FEAT --> AE[Autoencoder<br/>96-48-16-48-96]
        AE --> Q[int8 TFLite<br/>+ C headers]
    end

    Q --> E[ESP32-S3<br/>TFLite Micro]
    Q --> U[STM32U5<br/>ST Edge AI]
    Q --> N[STM32N6<br/>NPU]
```

**Pipeline per 256 ms window:** remove gravity → Hann window → 256-point FFT per axis → 32 log
band energies per axis → normalize → autoencoder → reconstruction error → compare with threshold.
The exact contract is in [docs/preprocessing.md](docs/preprocessing.md). The same feature code in C
(`firmware/common/vib_features.c`) is tested against the Python reference in CI.

## Results

*To be filled from [results/benchmark.csv](results/benchmark.csv) after Phases 3 to 6.*

| Board | Runtime | Features (ms) | Inference (ms) | Flash (kB) | RAM (kB) | Energy / inference (µJ) | ROC-AUC (on device) |
|---|---|---|---|---|---|---|---|
| ESP32-S3 | TFLite Micro + esp-nn | – | – | – | – | – | – |
| STM32U585 | ST Edge AI | – | – | – | – | – | – |
| STM32N657 | ST Edge AI, NPU | – | – | – | – | – | – |
| STM32N657 | ST Edge AI, CPU only | – | – | – | – | – | – |

Measurement method: [docs/measurement-protocol.md](docs/measurement-protocol.md).

## Repository layout

```
firmware/
  esp32s3_datalogger/   Phase 1: MPU-6050 → USB stream at 1 kHz (ESP-IDF)
  common/               Portable C feature extraction shared by all targets
  esp32s3_inference/    Phase 3 (planned)
  stm32u5_inference/    Phase 4 (planned)
  stm32n6_inference/    Phase 5 (planned)
training/edgead/        Python package: recording I/O, features, model, train, export, synthetic data
tools/                  serial_logger.py, plot_recording.py
tests/                  Feature, I/O, C-vs-Python parity and end-to-end tests
docs/                   Hardware setup, preprocessing contract, measurement protocol, milestones
results/                Benchmark numbers and run reports
data/                   Recordings (git-ignored), see data/README.md
```

## Quick start

```bash
conda env create -f environment.yml && conda activate edgead
pytest -q

# try the full pipeline on synthetic data
python -m edgead.synth  --out data/synthetic
python -m edgead.train  --data data/synthetic --out artifacts/synthetic
python -m edgead.export --run artifacts/synthetic

# with the rig connected (Phase 1)
python tools/serial_logger.py --port COM5 --label normal --seconds 60
```

Synthetic data only checks the plumbing. Its anomalies are easy by construction, so its scores mean nothing.

## Hardware and tools

XIAO ESP32S3 Sense, Adafruit MPU-6050 (3886), B-U585I-IOT02A, STM32N6570-DK, STLINK-V3SET,
PAC1934 USB power meter, R&S HMP4040 supply, Keithley DMM6500, Hameg HM407 scope.
ESP-IDF v5.3+, STM32CubeIDE, X-CUBE-AI / ST Edge AI, TensorFlow 2.16+.
