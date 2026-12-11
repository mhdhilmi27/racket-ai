# Arduino Live Inference and Persistent Model Storage

## 1. Overview

The live inference module enables standalone badminton stroke recognition on the Arduino Nano 33 BLE Sense with the TinyML Shield.

After training or receiving a CNN model from the PC, the Arduino can save the model parameters into its internal flash memory and perform real-time stroke recognition without being connected to a computer.

The implementation supports four classification categories:

- Forehand
- Backhand
- Overhead
- Idle

The CNN contains 1,148 trainable parameters and accepts a 200-sample IMU window with six input channels.

## 2. File Structure

```text
Embed/
├── ArduinoCNN/
│   ├── ArduinoCNN.ino
│   ├── mode_manager.h
│   ├── mode_manager.cpp
│   ├── imu_buffer.h
│   ├── imu_buffer.cpp
│   ├── live_inference.h
│   ├── live_inference.cpp
│   ├── model_storage.h
│   └── model_storage.cpp
│
└── CppCNN/
    └── src/
        ├── CppCNN.h
        ├── model_config.h
        ├── models/
        ├── layers/
        ├── losses/
        ├── optimizers/
        └── training/
            ├── trainer.h
            └── trainer.cpp
```

### Module Responsibilities

| File | Responsibility |
|---|---|
| `ArduinoCNN.ino` | Main application, communication protocol, model initialization and mode transitions |
| `mode_manager.h/.cpp` | Button detection, operating mode switching and RGB LED control |
| `imu_buffer.h/.cpp` | IMU sampling, circular buffering, stroke detection and window extraction |
| `live_inference.h/.cpp` | Input normalization, CNN inference, classification and LED indication |
| `model_storage.h/.cpp` | Persistent model storage and restoration using internal flash memory |
| `trainer.h/.cpp` | CNN training, batch evaluation, single-sample prediction and parameter management |

## 3. Operating Modes

The Arduino supports three operating modes. The user can switch between modes by pressing the TinyML Shield button three times within the configured click timeout.

| Mode | LED | Function |
|---|---|---|
| Data collection | Off | Reserved for IMU data collection |
| On-device learning | Purple | Model initialization, training, evaluation and weight exchange |
| Live inference | White | Real-time badminton stroke recognition |

The default operating mode after startup is on-device learning.

The mode switching sequence is:

```text
Data Collection
       |
       v
On-device Learning
       |
       v
Live Inference
       |
       v
Data Collection
```

When switching from on-device learning to live inference, modified model parameters are automatically saved to flash memory.

The model is not written again if its parameters have not changed since the previous successful save.

## 4. Live Inference Architecture

The live inference pipeline consists of the following stages:

```text
IMU Sensor
    |
    v
Background Sampling Thread (100 Hz)
    |
    v
Circular IMU Buffer
    |
    v
Gyroscope Threshold Detection
    |
    v
Stroke Capture
    |
    v
Maximum Peak Detection
    |
    v
Peak-centered Window Extraction
    |
    v
Z-normalization
    |
    v
CNN Forward Propagation
    |
    v
Softmax Probabilities
    |
    v
Confidence Threshold and LED Indication
```

IMU sampling runs in a separate background thread to reduce interference from CNN computation and serial communication.

CNN inference is performed only when a complete stroke window becomes available, rather than continuously processing overlapping windows.

## 5. IMU Sampling and Stroke Detection

### 5.1 Sampling Configuration

| Parameter | Default value |
|---|---:|
| Sampling rate | 100 Hz |
| Sampling interval | 10 ms |
| Input channels | 6 |
| Circular buffer size | 500 samples |
| Pre-trigger history | 100 samples |
| Post-trigger capture | 300 samples, including trigger |
| CNN input window | 200 samples |
| CNN input duration | Approximately 2 seconds |

Each IMU sample contains six measurements:

```text
ax, ay, az, gx, gy, gz
```

The acceleration and gyroscope measurements are stored in chronological order in a circular buffer.

### 5.2 Gyroscope Threshold Detection

By default, the stroke detection metric is the maximum absolute value of the three gyroscope components:

```text
peak_metric = max(abs(gx), abs(gy), abs(gz))
```

A potential stroke is detected when this metric reaches the configured peak threshold.

The default thresholds are:

```cpp
PEAK_THRESHOLD = 80.0f;
REARM_THRESHOLD = 40.0f;
REARM_SAMPLES = 20;
```

The thresholds are expressed in the units of the raw gyroscope measurements.

These parameters can be adjusted in `imu_buffer.h`.

### 5.3 Stroke Capture

Once a potential stroke is detected:

1. Retain the previous 100 IMU samples.
2. Capture 300 samples starting from the trigger sample.
3. Search the captured post-trigger samples for the maximum gyroscope peak.
4. Extract a 200-sample window centered around the detected peak.

If the maximum peak occurs near the end of the capture period, additional samples are collected until a complete CNN input window is available.

### 5.4 Peak-centered Window Extraction

The CNN input window contains 100 samples before the peak and 100 samples starting at the peak.

```text
Threshold crossing
        |
        v
--------+------------------------------->
             Captured stroke
                     |
                     v
                 Maximum peak

             CNN input window
        |------------+------------|
         100 samples  100 samples
```

The resulting CNN input has dimensions:

```text
(200, 6)
```

The corresponding flattened input contains 1,200 floating-point values.

The peak-centered extraction method is intended to align the online inference input with the preprocessing used during offline model training.

### 5.5 Rearming

After completing a stroke capture, the detector enters a rearming state.

A new stroke is accepted only after the gyroscope metric remains below the rearming threshold for the configured number of consecutive samples.

This prevents repeated detection of the same stroke.

## 6. CNN Inference

### 6.1 Input Normalization

Before CNN inference, the extracted IMU window is normalized using the mean and variance associated with the trained model.

```text
X_norm[t, c] = (X[t, c] - mean[c]) * inv_std[c]

inv_std[c] = 1 / max(sqrt(variance[c]), epsilon)
```

The normalization statistics are calculated during training and transferred together with the model weights.

The same normalization parameters must be used during training, evaluation and live inference.

### 6.2 CNN Architecture

| Layer | Output dimensions |
|---|---|
| Input | (200, 6) |
| Conv1D: 16 filters, kernel 10, stride 4 | (48, 16) |
| ReLU | (48, 16) |
| Average pooling: size 2, stride 2 | (24, 16) |
| Global max pooling | (16,) |
| Dense + ReLU | (8,) |
| Output dense layer | (4,) |
| Softmax | (4,) |

Total trainable parameters: **1,148**

The live inference module uses the following interface provided by the CppCNN library:

```cpp
bool predict_sample(
    const float* input,
    float* probabilities
);
```

This function performs forward propagation and softmax without backward propagation or parameter updates.

The output contains four classification probabilities.

### 6.3 Classification and LED Indication

The predicted class is determined by the maximum output probability.

A stroke is accepted when its classification confidence reaches the configured confidence threshold and the predicted class is not idle.

The default confidence threshold is 0.85.

| Class ID | Classification | LED |
|---|---|---|
| 0 | Forehand | Red |
| 1 | Backhand | Green |
| 2 | Overhead | Blue |
| 3 | Idle | White / no stroke indication |

The classification LED is held for three seconds using a nonblocking timer.

The IMU sampling thread continues running during this period.

The confidence threshold and LED holding time can be modified in `live_inference.h`.

## 7. Persistent Model Storage

The trained CNN model is stored in the internal flash memory of the nRF52840.

The implementation uses Mbed OS `FlashIAPBlockDevice` and `TDBStore`.

The following information is stored:

| Component | Size |
|---|---:|
| CNN weights: 1,148 float32 values | 4,592 bytes |
| Normalization mean: 6 float32 values | 24 bytes |
| Normalization variance: 6 float32 values | 24 bytes |
| Model metadata and CRC32 | 16 bytes |
| Total stored model record | 4,656 bytes |

The metadata includes a model identifier, storage format version, parameter count and CRC32 checksum.

The checksum is used to verify model integrity during saving and restoration.

### 7.1 Model Saving

When a model has been initialized or updated through training, it is marked as dirty.

The model can be saved:

- Automatically when switching from on-device learning to live inference.
- Explicitly through the SAVE_MODEL communication command.

After writing the model to flash, the storage implementation reads the stored record back and verifies its contents.

### 7.2 Model Restoration

During Arduino startup:

```text
Initialize flash storage
          |
          v
Read saved model
          |
          v
Validate metadata and CRC32
          |
          v
Restore weights, mean and variance
          |
          v
Initialize CNN
```

If a valid model exists, the Arduino can perform live inference without receiving the model from the PC again.

Only model weights and normalization parameters are persisted. Adam optimizer states are not currently stored.

## 8. Required Linker Script Modification

**IMPORTANT: This step is required on every computer used to compile and upload the firmware with the current persistent model storage implementation.**

The default Arduino Mbed OS configuration provides a small internal key-value storage region. This region is insufficient for the current model record when using the default TDBStore configuration.

Therefore, an additional dedicated 32 KiB flash region must be reserved.

### 8.1 Locate the Linker Script

For Arduino Mbed OS Nano Boards version 4.6.0:

Windows:

```text
%LOCALAPPDATA%\Arduino15\packages\arduino\hardware\
mbed_nano\4.6.0\variants\ARDUINO_NANO33BLE\linker_script.ld
```

macOS:

```text
~/Library/Arduino15/packages/arduino/hardware/
mbed_nano/4.6.0/variants/ARDUINO_NANO33BLE/linker_script.ld
```

Linux:

```text
~/.arduino15/packages/arduino/hardware/
mbed_nano/4.6.0/variants/ARDUINO_NANO33BLE/linker_script.ld
```

The board package version may differ depending on the installed Arduino environment.

Make sure to modify the linker script for `ARDUINO_NANO33BLE`, not the RP2040 or another board variant.

Back up the original linker script before making any changes.

### 8.2 Modify the Application Flash Region

Find the following original flash configuration inside the `MEMORY` block:

```ld
FLASH (rx) : ORIGIN = 0x10000, LENGTH = 0xf0000
```

Replace it with:

```ld
FLASH (rx) : ORIGIN = 0x10000, LENGTH = 0xe6000
```

Leave the RAM configuration and the remaining linker script unchanged.

### 8.3 Add Model Storage Symbols

Immediately after the `MEMORY` block, add:

```ld
__racket_model_flash_start = ORIGIN(FLASH) + LENGTH(FLASH);

__racket_model_flash_end = __racket_model_flash_start + 0x8000;
```

The resulting configuration should contain:

```ld
MEMORY
{
    FLASH (rx) : ORIGIN = 0x10000, LENGTH = 0xe6000

    RAM_NVIC (rwx) :
        ORIGIN = 0x20000000,
        LENGTH = 0x100

    RAM_CRASH_DATA (rwx) :
        ORIGIN = (0x20000000 + 0x100),
        LENGTH = 0x100

    RAM (rwx) :
        ORIGIN = ((0x20000000 + 0x100) + 0x100),
        LENGTH = (0x40000 - (0x100 + 0x100))
}

__racket_model_flash_start = ORIGIN(FLASH) + LENGTH(FLASH);

__racket_model_flash_end = __racket_model_flash_start + 0x8000;
```

Do not replace the entire linker script with this snippet. Only modify the relevant memory configuration and add the two symbols.

### 8.4 Resulting Flash Memory Layout

| Region | Start address | End address (exclusive) | Size |
|---|---|---|---:|
| Bootloader reservation | `0x000000` | `0x010000` | 64 KiB |
| Application firmware | `0x010000` | `0x0F6000` | 920 KiB |
| Dedicated CNN model storage | `0x0F6000` | `0x0FE000` | 32 KiB |
| Default KVStore region | `0x0FE000` | `0x100000` | 8 KiB |

```text
0x100000 +------------------------+
         | Default KVStore        | 8 KiB
0x0FE000 +------------------------+
         | CNN Model Storage     | 32 KiB
0x0F6000 +------------------------+
         |                        |
         | Application Firmware   |
         | CNN / USB / BLE        | 920 KiB
         | Mbed OS                |
         |                        |
0x010000 +------------------------+
         | Bootloader Reservation | 64 KiB
0x000000 +------------------------+
```

The model storage implementation verifies that the dedicated flash region matches the linker symbols and does not overlap the default KVStore region.

### 8.5 Important Notes

- The linker script is located outside this Git repository.
- Cloning the repository does not automatically apply this modification.
- Each developer must modify their local Arduino board package.
- Updating or reinstalling the Arduino Mbed OS board package may overwrite the modification.
- Adding ArduinoBLE does not normally require another linker script modification.
- Re-uploading firmware may erase the stored model, depending on the upload procedure.
- The specified flash addresses must be revalidated if the board or board package configuration changes.

## 9. Standalone Operation

To deploy a trained model:

1. Apply the required linker script modification.
2. Compile and upload the Arduino firmware.
3. Initialize the CNN with trained weights and normalization statistics from the PC, or perform on-device training.
4. Switch from on-device learning mode to live inference mode.
5. Verify that the model has been successfully saved to flash.
6. Restart the Arduino and verify that the saved model is restored.
7. Enter live inference mode and perform badminton strokes.

For standalone operation without a computer, remove or disable the temporary serial debugging loop in `setup()`:

```cpp
while (!Serial)
{
    delay(10);
}
```

Otherwise, the Arduino may wait indefinitely for a USB serial connection before initializing the application.

## 10. Serial Debugging

The firmware provides diagnostic messages for model storage and live inference.

Example messages:

```text
FLASH_REGION_VALIDATED
MODEL_STORAGE_INIT_RESULT,0
MODEL_FLASH_ADDRESS,0xF6000
FLASH_SAVE_RESULT,0
FLASH_VERIFY_SUCCESS
FLASH_SAVE_SUCCESS
MODEL_RESTORED
ARDUINO_READY
STROKE_DETECTION_STARTED
LIVE_STARTED
```

During live inference, the firmware can also report:

- Stroke event ID.
- Trigger and peak sample positions.
- Maximum gyroscope peak.
- Predicted class.
- Classification confidence.
- Individual class probabilities.
- Normalization and inference execution time.
- Total and missed IMU samples.

These diagnostics can be used to adjust the detection thresholds and evaluate real-time performance.

## 11. Configuration Summary

| Configuration | Location |
|---|---|
| Sampling rate | `imu_buffer.h` |
| Gyroscope detection metric | `imu_buffer.h` |
| Peak detection threshold | `imu_buffer.h` |
| Capture window size | `imu_buffer.h` |
| Rearming threshold | `imu_buffer.h` |
| Classification confidence threshold | `live_inference.h` |
| LED holding time | `live_inference.h` |
| Button click timeout | `mode_manager.cpp` |
| CNN architecture | `CppCNN/src/model_config.h` |
| Dedicated flash address and size | `model_storage.cpp` |
| Application flash boundary | `linker_script.ld` |

## 12. Integration Considerations

When integrating the Bluetooth federated learning implementation, the following requirements should be maintained:

- USB and BLE communication must use consistent command definitions if they share a protocol.
- SAVE_MODEL must not conflict with END_EPOCH.
- Training and live inference must not access the shared CNN instance concurrently.
- Received model weights must be associated with the correct normalization parameters.
- The model should be marked as dirty whenever its parameters are updated.
- BLE memory consumption must be considered alongside the existing CNN and IMU buffers.

## 13. Verification Status

Flash model writing and immediate read-back verification have been demonstrated successfully.

The following integration tests should also be completed:

- Model restoration after disconnecting and reconnecting power.
- Standalone inference without USB communication.
- Live stroke classification accuracy.
- Missed IMU samples during inference.
- BLE communication with persistent model storage enabled.
- Full firmware compilation and RAM usage after BLE integration.