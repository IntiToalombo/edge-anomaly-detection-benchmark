# Benchmark measurement protocol

The goal is numbers that someone else could reproduce. Write down the method next to every number.

## What is measured

| Metric | How |
|---|---|
| Accuracy | ROC-AUC and F1 on the held-out test windows, run **on the board** over the exported test set, not on the PC |
| Feature time | Time for `vib_features_extract()` on one window |
| Inference time | Time for one model invoke |
| Flash | Model plus runtime, from the linker map or ST Edge AI report |
| RAM | Tensor arena or activations buffer plus feature buffers |
| Energy per inference | See below |

## Timing

- Use the cycle counter (`esp_cpu_get_cycle_count()` on ESP32-S3, `DWT->CYCCNT` on STM32), averaged over at least 1000 runs after 10 warm-up runs.
- Cross-check with a GPIO: set it high around the inference and measure the pulse width on the HM407. If the two disagree by more than 5 %, find out why before publishing.
- Record the CPU clock and the compiler optimisation level (`-O2` or `-Os`). Both change the result.

## Energy

Two methods, from simplest to most accurate:

1. **Whole-board power (PAC1934 USB meter).** Measure average power with the board idling in a loop (P_idle), then running inference back to back (P_active), each for 30 s. Energy per inference = (P_active - P_idle) × inference time. This includes the debugger, LEDs and regulators, so it overstates the absolute numbers. It is still fair between boards if you say so.
2. **MCU supply current (HMP4040 + DMM6500).** Where the board has a current-measurement (IDD) jumper, check its user manual, power that rail from the HMP4040 through the DMM6500 in digitize-current mode, and integrate current × voltage over the GPIO-marked inference pulse. This is the number to quote as "energy per inference".

Keep the same firmware and clock for timing and energy runs. Disable logging during measurement.

## Fairness rules

- Same exported `model_int8.tflite` and the same test windows on every board.
- Report vendor-optimised kernels (esp-nn, CMSIS-NN, NPU) as such, and include a CPU-only N6 row so the NPU gain is visible.
- Report the median and the spread, not the best run.
