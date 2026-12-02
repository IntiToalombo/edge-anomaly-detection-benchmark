# Hardware setup (Phase 1 rig)

## Parts

| Part | Role |
|---|---|
| XIAO ESP32S3 Sense (113991115) | Data logger, later the ESP32-S3 benchmark target |
| Adafruit MPU-6050 (3886, STEMMA QT) | 3-axis accelerometer, 1 kHz |
| Small DC fan (80 to 120 mm PC fan) | The "machine" being monitored |
| HMP4040 | Powers the fan, so you can set repeatable speeds (for example 7 V, 9 V, 12 V) |
| HM407 scope | Sanity-check I2C and, later, inference timing on a GPIO |

Any small motor works. A PC fan is cheap, repeatable and easy to fault on purpose.

## Wiring (XIAO ESP32S3 to MPU-6050)

| MPU-6050 (3886) | XIAO ESP32S3 pin |
|---|---|
| VIN | 3V3 |
| GND | GND |
| SDA | D4 (GPIO5) |
| SCL | D5 (GPIO6) |

The Adafruit board has its own pull-ups and regulator. A STEMMA QT to jumper cable makes this
four wires. Other pins: change them with `idf.py menuconfig` → *Vibration data logger*.

## Mounting: this decides your data quality

1. Fix the sensor rigidly to the fan frame with a screw or cyanoacrylate, never with tape or
   Blu-Tack, which act as a mechanical low-pass filter.
2. Mount it the same way, in the same spot, for every recording. Mark the position.
3. Keep the I2C cable short and strain-relieved so it does not rattle.
4. Put the fan on a stable surface. Rubber feet are fine as long as they never change between sessions.
5. Write down orientation: which sensor axis points along the fan axis.

## Creating faults safely

| Condition | How | Reversible |
|---|---|---|
| imbalance | Clip a small paper clip or stick 0.1 to 0.5 g of putty on one blade tip | Yes |
| obstruction | Let a strip of paper lightly touch the blades | Yes |
| looseness | Loosen two of the four mount screws, or stand the fan on a wobbly base | Yes |

Keep fingers out of the blades and wear eye protection when a blade has added mass. Start
at low voltage.
