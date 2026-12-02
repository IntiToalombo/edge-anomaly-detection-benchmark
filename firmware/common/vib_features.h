/*
 * Portable C implementation of the feature contract in docs/preprocessing.md.
 * Shared by the ESP32-S3, STM32U5 and STM32N6 inference firmware.
 *
 * STATUS: verified bit-for-bit-close against the Python pipeline on the PC
 * (tests/test_c_features.py, max abs error < 1e-4). Not yet run on hardware.
 * A platform may replace vib_fft256() with ESP-DSP or CMSIS-DSP for speed;
 * re-run the parity test vectors on target if you do.
 */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VIBF_WINDOW        256
#define VIBF_N_AXES        3
#define VIBF_N_BANDS       32
#define VIBF_BINS_PER_BAND 4
#define VIBF_N_FEATURES    (VIBF_N_AXES * VIBF_N_BANDS)

/* Call once at startup (builds Hann window and twiddle tables). */
void vib_features_init(void);

/*
 * raw: VIBF_WINDOW interleaved samples (ax, ay, az, ax, ...) in sensor counts.
 * lsb_per_g: 8192 for +-4 g.  log_eps: 1e-4.
 * out: VIBF_N_FEATURES floats, order [x bands, y bands, z bands].
 */
void vib_features_extract(const int16_t *raw, float lsb_per_g, float log_eps, float *out);

/* Normalize in place: x = (x - mean) / std. */
void vib_features_normalize(float *x, const float *mean, const float *std, int n);

/* Anomaly score: mean squared error between normalized input and reconstruction. */
float vib_score(const float *x_norm, const float *recon, int n);

#ifdef __cplusplus
}
#endif
