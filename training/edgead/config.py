"""Single source of truth for the signal-processing contract.

Every constant here must match the firmware. export.py writes them into
preprocess_params.h so the C code never hard-codes its own copy.
"""
FS_HZ = 1000             # MPU-6050 output data rate (SMPLRT_DIV=0, DLPF_CFG=1)
LSB_PER_G = 8192.0       # +-4 g full scale
N_AXES = 3

WINDOW = 256             # samples per inference window (256 ms)
HOP = 128                # 50 % overlap during training
N_FFT_BINS = WINDOW // 2 # bins 1..128 (DC dropped), 3.906 Hz each
BINS_PER_BAND = 4
N_BANDS = N_FFT_BINS // BINS_PER_BAND   # 32 bands of 15.6 Hz
N_FEATURES = N_AXES * N_BANDS           # 96
LOG_EPS = 1e-4           # g, floor before log10

CONDITION_NORMAL = "normal"
