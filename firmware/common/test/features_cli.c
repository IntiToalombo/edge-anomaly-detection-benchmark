/* Host test driver: reads int16 windows (256 x 3, little-endian) from stdin,
 * writes 96 float32 features per window to stdout. Used by tests/test_c_features.py. */
#include <stdio.h>
#include "../vib_features.h"

int main(void)
{
    int16_t raw[VIBF_WINDOW * VIBF_N_AXES];
    float feat[VIBF_N_FEATURES];
    vib_features_init();
    while (fread(raw, sizeof(raw), 1, stdin) == 1) {
        vib_features_extract(raw, 8192.0f, 1e-4f, feat);
        fwrite(feat, sizeof(feat), 1, stdout);
    }
    return 0;
}
