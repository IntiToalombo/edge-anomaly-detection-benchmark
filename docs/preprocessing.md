# Preprocessing contract

The PC pipeline and every MCU must compute **identical** features, or the
model's threshold is meaningless on the board. The reference is
`training/edgead/features.py`. The portable C version is `firmware/common/vib_features.c`, and
`tests/test_c_features.py` checks that the two agree to within 1e-4.

| Step | Value |
|---|---|
| Sample rate | 1000 Hz (MPU-6050 DLPF 184 Hz) |
| Scale | raw int16 / 8192 → g (±4 g) |
| Window | 256 samples (256 ms) per axis. Training uses a hop of 128 |
| Detrend | subtract the window mean per axis (removes gravity) |
| Taper | periodic Hann, `w[n] = 0.5 - 0.5 cos(2πn/256)` |
| Spectrum | `|FFT|` × 2 / Σw, bins 1..128 (DC dropped), 3.906 Hz per bin |
| Bands | mean of 4 consecutive bins → 32 bands of 15.6 Hz per axis |
| Compression | `log10(band + 1e-4)` |
| Vector | 96 floats: x bands, then y bands, then z bands |
| Normalize | `(f - mean) / std`, with mean and std from the training set (`preprocess_params.h`) |
| Model | dense autoencoder 96 → 48 → 16 → 48 → 96, int8 |
| Score | mean squared error between normalized input and reconstruction |
| Decision | score > `VIB_THRESHOLD_INT8` (99th percentile of normal validation windows) |

If you change anything here, change `training/edgead/config.py`, retrain, re-export, and re-run
the parity test vectors on every board.
