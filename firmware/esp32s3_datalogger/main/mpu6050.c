#include "mpu6050.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define REG_SMPLRT_DIV    0x19
#define REG_CONFIG        0x1A
#define REG_GYRO_CONFIG   0x1B
#define REG_ACCEL_CONFIG  0x1C
#define REG_FIFO_EN       0x23
#define REG_INT_ENABLE    0x38
#define REG_FIFO_COUNTH   0x72
#define REG_FIFO_R_W      0x74
#define REG_USER_CTRL     0x6A
#define REG_PWR_MGMT_1    0x6B
#define REG_WHO_AM_I      0x75

#define I2C_TIMEOUT_MS    50

static esp_err_t wr(i2c_master_dev_handle_t dev, uint8_t reg, uint8_t val)
{
    uint8_t buf[2] = {reg, val};
    return i2c_master_transmit(dev, buf, sizeof(buf), I2C_TIMEOUT_MS);
}

static esp_err_t rd(i2c_master_dev_handle_t dev, uint8_t reg, uint8_t *data, size_t len)
{
    return i2c_master_transmit_receive(dev, &reg, 1, data, len, I2C_TIMEOUT_MS);
}

esp_err_t mpu6050_init(i2c_master_dev_handle_t dev, uint8_t *who_am_i)
{
    esp_err_t err;
    if ((err = wr(dev, REG_PWR_MGMT_1, 0x80)) != ESP_OK) return err;   /* device reset */
    vTaskDelay(pdMS_TO_TICKS(100));
    if ((err = wr(dev, REG_PWR_MGMT_1, 0x01)) != ESP_OK) return err;   /* wake, PLL on gyro X */
    vTaskDelay(pdMS_TO_TICKS(10));

    if ((err = rd(dev, REG_WHO_AM_I, who_am_i, 1)) != ESP_OK) return err;

    /* DLPF_CFG=1: accel bandwidth 184 Hz, internal rate 1 kHz. Fs = 1 kHz / (1 + SMPLRT_DIV). */
    if ((err = wr(dev, REG_CONFIG, 0x01)) != ESP_OK) return err;
    if ((err = wr(dev, REG_SMPLRT_DIV, 0x00)) != ESP_OK) return err;
    if ((err = wr(dev, REG_GYRO_CONFIG, 0x00)) != ESP_OK) return err;  /* +-250 dps (unused) */
    if ((err = wr(dev, REG_ACCEL_CONFIG, 0x08)) != ESP_OK) return err; /* AFS_SEL=1: +-4 g */
    if ((err = wr(dev, REG_INT_ENABLE, 0x00)) != ESP_OK) return err;

    return mpu6050_fifo_reset(dev);
}

esp_err_t mpu6050_fifo_reset(i2c_master_dev_handle_t dev)
{
    esp_err_t err;
    if ((err = wr(dev, REG_FIFO_EN, 0x00)) != ESP_OK) return err;
    if ((err = wr(dev, REG_USER_CTRL, 0x04)) != ESP_OK) return err;    /* FIFO_RESET */
    vTaskDelay(pdMS_TO_TICKS(2));
    if ((err = wr(dev, REG_USER_CTRL, 0x40)) != ESP_OK) return err;    /* FIFO_EN */
    return wr(dev, REG_FIFO_EN, 0x08);                                  /* ACCEL_FIFO_EN */
}

esp_err_t mpu6050_fifo_count(i2c_master_dev_handle_t dev, uint16_t *count)
{
    uint8_t b[2];
    esp_err_t err = rd(dev, REG_FIFO_COUNTH, b, 2);
    if (err == ESP_OK) *count = ((uint16_t)b[0] << 8) | b[1];
    return err;
}

esp_err_t mpu6050_fifo_read(i2c_master_dev_handle_t dev, mpu6050_accel_t *out, size_t n)
{
    uint8_t buf[40 * 6];
    if (n > 40) return ESP_ERR_INVALID_ARG;
    esp_err_t err = rd(dev, REG_FIFO_R_W, buf, n * 6);
    if (err != ESP_OK) return err;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *p = &buf[i * 6];
        out[i].ax = (int16_t)((p[0] << 8) | p[1]);   /* big-endian on the wire */
        out[i].ay = (int16_t)((p[2] << 8) | p[3]);
        out[i].az = (int16_t)((p[4] << 8) | p[5]);
    }
    return ESP_OK;
}
