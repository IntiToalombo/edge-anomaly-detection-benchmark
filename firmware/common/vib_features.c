#include "vib_features.h"
#include <math.h>

#define N VIBF_WINDOW
#define LOG2N 8
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static float s_hann[N];
static float s_cos[N / 2], s_sin[N / 2];
static uint8_t s_bitrev[N];
static float s_mag_scale;
static int s_ready;

void vib_features_init(void)
{
    double wsum = 0.0;
    for (int n = 0; n < N; n++) {
        s_hann[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * n / N));   /* periodic Hann */
        wsum += s_hann[n];
    }
    s_mag_scale = (float)(2.0 / wsum);
    for (int k = 0; k < N / 2; k++) {
        s_cos[k] = (float)cos(2.0 * M_PI * k / N);
        s_sin[k] = (float)sin(2.0 * M_PI * k / N);
    }
    for (int i = 0; i < N; i++) {
        int r = 0;
        for (int b = 0; b < LOG2N; b++) r |= ((i >> b) & 1) << (LOG2N - 1 - b);
        s_bitrev[i] = (uint8_t)r;
    }
    s_ready = 1;
}

/* In-place iterative radix-2 complex FFT, N = 256. */
static void vib_fft256(float *re, float *im)
{
    for (int i = 0; i < N; i++) {
        int j = s_bitrev[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1, step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                float wr = s_cos[k * step], wi = -s_sin[k * step];
                int a = i + k, b = a + half;
                float tr = re[b] * wr - im[b] * wi;
                float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr;        im[a] += ti;
            }
        }
    }
}

void vib_features_extract(const int16_t *raw, float lsb_per_g, float log_eps, float *out)
{
    static float re[N], im[N];
    if (!s_ready) vib_features_init();
    const float inv = 1.0f / lsb_per_g;

    for (int axis = 0; axis < VIBF_N_AXES; axis++) {
        float mean = 0.0f;
        for (int n = 0; n < N; n++) mean += raw[n * VIBF_N_AXES + axis] * inv;
        mean /= N;
        for (int n = 0; n < N; n++) {
            re[n] = (raw[n * VIBF_N_AXES + axis] * inv - mean) * s_hann[n];
            im[n] = 0.0f;
        }
        vib_fft256(re, im);
        for (int b = 0; b < VIBF_N_BANDS; b++) {
            float acc = 0.0f;
            for (int j = 0; j < VIBF_BINS_PER_BAND; j++) {
                int k = 1 + b * VIBF_BINS_PER_BAND + j;               /* DC (k=0) dropped */
                acc += sqrtf(re[k] * re[k] + im[k] * im[k]) * s_mag_scale;
            }
            out[axis * VIBF_N_BANDS + b] = log10f(acc / VIBF_BINS_PER_BAND + log_eps);
        }
    }
}

void vib_features_normalize(float *x, const float *mean, const float *std, int n)
{
    for (int i = 0; i < n; i++) x[i] = (x[i] - mean[i]) / std[i];
}

float vib_score(const float *x_norm, const float *recon, int n)
{
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x_norm[i] - recon[i];
        acc += d * d;
    }
    return acc / n;
}
