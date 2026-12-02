#pragma once
#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"
#include "driver/i2c_master.h"

#define MPU6050_SAMPLE_RATE_HZ   1000
#define MPU6050_ACCEL_LSB_PER_G  8192   /* +-4 g full scale */

typedef struct {
    int16_t ax, ay, az;
} mpu6050_accel_t;

/* Configure the sensor: accel only into FIFO, +-4 g, DLPF 184 Hz, 1 kHz output rate. */
esp_err_t mpu6050_init(i2c_master_dev_handle_t dev, uint8_t *who_am_i);

/* Clear the FIFO and start filling it. */
esp_err_t mpu6050_fifo_reset(i2c_master_dev_handle_t dev);

/* Number of bytes currently in the FIFO (0..1024). */
esp_err_t mpu6050_fifo_count(i2c_master_dev_handle_t dev, uint16_t *count);

/* Read n complete samples (6 bytes each) from the FIFO. n <= 40 per call. */
esp_err_t mpu6050_fifo_read(i2c_master_dev_handle_t dev, mpu6050_accel_t *out, size_t n);
