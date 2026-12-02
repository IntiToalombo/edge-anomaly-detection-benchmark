/*
 * Phase 1: MPU-6050 vibration data logger.
 *
 * Streams raw accelerometer samples at 1 kHz as text lines over the console
 * (native USB on the XIAO ESP32S3 Sense):
 *
 *     <seq>,<ax>,<ay>,<az>\n        raw int16, 8192 LSB/g (+-4 g)
 *
 * Lines that start with '#' are metadata or events (config banner, stats,
 * FIFO overflow). tools/serial_logger.py on the PC parses this format.
 *
 * STATUS: written for ESP-IDF v5.3+, compiled in CI, NOT yet tested on hardware.
 */
#include <stdio.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "sdkconfig.h"
#include "mpu6050.h"

static const char *TAG = "datalog";

#define FIFO_SIZE_BYTES     1024
#define SAMPLE_BYTES        6
#define CHUNK_SAMPLES       40
#define STAT_PERIOD_US      (5 * 1000 * 1000)

static char s_out[CHUNK_SAMPLES * 32];

static void fatal(const char *what, esp_err_t err)
{
    for (;;) {
        printf("#ERROR %s: %s\n", what, esp_err_to_name(err));
        fflush(stdout);
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
}

void app_main(void)
{
    static char stdout_buf[4096];
    setvbuf(stdout, stdout_buf, _IOFBF, sizeof(stdout_buf));

    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = CONFIG_DATALOG_I2C_SDA,
        .scl_io_num = CONFIG_DATALOG_I2C_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,   /* Adafruit 3886 also has 10k pull-ups */
    };
    i2c_master_bus_handle_t bus;
    esp_err_t err = i2c_new_master_bus(&bus_cfg, &bus);
    if (err != ESP_OK) fatal("i2c_new_master_bus", err);

    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = CONFIG_DATALOG_MPU_ADDR,
        .scl_speed_hz = CONFIG_DATALOG_I2C_FREQ_HZ,
    };
    i2c_master_dev_handle_t mpu;
    err = i2c_master_bus_add_device(bus, &dev_cfg, &mpu);
    if (err != ESP_OK) fatal("i2c_master_bus_add_device", err);

    uint8_t who = 0;
    err = mpu6050_init(mpu, &who);
    if (err != ESP_OK) fatal("mpu6050_init (check wiring / address)", err);
    if (who != 0x68) {
        /* Many clone modules report 0x70, 0x72 or 0x98 and still work. */
        ESP_LOGW(TAG, "WHO_AM_I = 0x%02x (expected 0x68), continuing", who);
    }

    printf("#CFG sensor=mpu6050 who_am_i=0x%02x fs_hz=%d lsb_per_g=%d range_g=4 dlpf_hz=184 fields=seq,ax,ay,az\n",
           who, MPU6050_SAMPLE_RATE_HZ, MPU6050_ACCEL_LSB_PER_G);
    fflush(stdout);

    mpu6050_fifo_reset(mpu);

    uint32_t seq = 0, overflows = 0, i2c_errors = 0;
    int64_t next_stat = esp_timer_get_time() + STAT_PERIOD_US;
    TickType_t last_wake = xTaskGetTickCount();
    mpu6050_accel_t samples[CHUNK_SAMPLES];

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(CONFIG_DATALOG_POLL_MS));

        uint16_t count = 0;
        if (mpu6050_fifo_count(mpu, &count) != ESP_OK) {
            i2c_errors++;
            printf("#I2C_ERROR\n");
            mpu6050_fifo_reset(mpu);
            continue;
        }
        if (count >= FIFO_SIZE_BYTES - SAMPLE_BYTES) {
            /* FIFO overflowed: samples were lost. The PC logger starts a new segment here. */
            overflows++;
            printf("#FIFO_OVERFLOW seq=%" PRIu32 "\n", seq);
            mpu6050_fifo_reset(mpu);
            continue;
        }

        size_t pending = count / SAMPLE_BYTES;
        while (pending > 0) {
            size_t n = pending > CHUNK_SAMPLES ? CHUNK_SAMPLES : pending;
            if (mpu6050_fifo_read(mpu, samples, n) != ESP_OK) {
                i2c_errors++;
                printf("#I2C_ERROR\n");
                mpu6050_fifo_reset(mpu);
                break;
            }
            int len = 0;
            for (size_t i = 0; i < n; i++) {
                len += snprintf(s_out + len, sizeof(s_out) - len, "%" PRIu32 ",%d,%d,%d\n",
                                seq++, samples[i].ax, samples[i].ay, samples[i].az);
            }
            fwrite(s_out, 1, len, stdout);
            pending -= n;
        }
        fflush(stdout);

        int64_t now = esp_timer_get_time();
        if (now >= next_stat) {
            printf("#STAT uptime_ms=%" PRId64 " samples=%" PRIu32 " overflows=%" PRIu32 " i2c_errors=%" PRIu32 "\n",
                   now / 1000, seq, overflows, i2c_errors);
            next_stat += STAT_PERIOD_US;
        }
    }
}
