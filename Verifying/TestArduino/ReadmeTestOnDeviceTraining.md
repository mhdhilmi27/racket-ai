# Arduino USB-Based On-Device CNN Training and Verification

## 1. Introduction

This module implements and verifies on-device convolutional neural network (CNN) training on the Arduino Nano 33 BLE Sense using USB serial communication.

The implementation is part of the RacketAI project, which aims to perform badminton stroke recognition using six-channel inertial measurement unit (IMU) data and lightweight neural networks.

The CNN is implemented in C++ without external machine learning frameworks. The same CNN implementation is shared between PC-based verification and embedded Arduino training.

The overall development and verification procedure consists of:

1. Developing and training a reference CNN in Python.
2. Implementing the CNN training framework in C++.
3. Verifying C++ training convergence on a PC.
4. Deploying the C++ CNN framework to Arduino.
5. Verifying standalone on-device training.
6. Implementing bidirectional USB communication.
7. Performing on-device training using real IMU data.
8. Comparing full-dataset convergence across Python, PC C++ and Arduino.
9. Preparing for federated learning, continual learning and Bluetooth communication.

The PC serves as the experiment controller and is responsible for:

- Dataset preparation and loading.
- Dataset splitting.
- Normalization statistics calculation.
- Model parameter distribution.
- Mini-batch scheduling.
- Epoch management.
- Performance logging.
- Model checkpoint storage.
- Future federated model aggregation.

The Arduino serves as the neural network computation unit and performs:

- Input data reception.
- Data integrity verification.
- Input normalization.
- CNN forward propagation.
- Cross-entropy loss calculation.
- Backward propagation.
- Mini-batch gradient accumulation.
- L2 regularization.
- Adam optimization.
- Model evaluation.
- Model parameter retrieval and transmission.

All neural network training operations are executed directly on Arduino.

TensorFlow Lite, Eigen and other external machine learning libraries are not required for embedded CNN training.

---

## 2. Directory Structure

```text
racket-ai/
├── data/
│   └── raw/
│
├── data_collection/
│   └── process_data.py
│
├── Embed/
│   ├── CppCNN/
│   │   ├── README.md
│   │   ├── library.properties
│   │   └── src/
│   │       ├── CppCNN.h
│   │       ├── model_config.h
│   │       │
│   │       ├── models/
│   │       │   ├── cnn.h
│   │       │   └── cnn.cpp
│   │       │
│   │       ├── layers/
│   │       │   ├── convolution.h
│   │       │   ├── convolution.cpp
│   │       │   ├── dense.h
│   │       │   ├── dense.cpp
│   │       │   ├── activation.h
│   │       │   ├── activation.cpp
│   │       │   ├── pooling.h
│   │       │   └── pooling.cpp
│   │       │
│   │       ├── losses/
│   │       │   ├── cross_entropy.h
│   │       │   └── cross_entropy.cpp
│   │       │
│   │       ├── optimizers/
│   │       │   ├── adam.h
│   │       │   └── adam.cpp
│   │       │
│   │       └── training/
│   │           ├── trainer.h
│   │           └── trainer.cpp
│   │
│   ├── TestCNN/
│   │   └── TestCNN.ino
│   │
│   └── ArduinoCNN/
│       └── ArduinoCNN.ino
│
└── Verifying/
    ├── PythonCNN/
    │   └── model_builder.py
    │
    ├── TestC/
    │   ├── README.md
    │   ├── CMakeLists.txt
    │   ├── main.cpp
    │   ├── export_dataset.py
    │   ├── compare_results.py
    │   ├── build/
    │   └── test_data/
    │
    └── TestArduino/
        ├── README.md
        ├── arduino_client.py
        ├── test_communication.py
        ├── test_training.py
        ├── train_arduino.py
        ├── compare_results.py
        └── results/
```

### 2.1 Module Responsibilities

| Module | Responsibility |
|---|---|
| `data/raw/` | Collected raw badminton IMU measurements |
| `data_collection/` | IMU data loading and preprocessing |
| `PythonCNN/` | Python reference CNN implementation |
| `CppCNN/` | Reusable C++ CNN training framework |
| `TestCNN/` | Standalone Arduino CNN functionality verification |
| `ArduinoCNN/` | USB-based Arduino training firmware |
| `TestC/` | PC C++ training and numerical verification |
| `arduino_client.py` | Python USB communication interface |
| `test_communication.py` | Original USB communication verification |
| `test_training.py` | Single-batch on-device training verification |
| `train_arduino.py` | Complete multi-epoch on-device training |
| `compare_results.py` | Python, PC C++ and Arduino convergence comparison |
| `results/` | Experimental metrics and exported model parameters |

The original `test_communication.py` belongs to the communication-only development stage. Its response parser must be updated before using it with the current integrated training firmware.

---

## 3. System Architecture

### 3.1 Overall Architecture

```text
┌─────────────────────────────────────┐
│          PC Experiment Layer        │
│                                     │
│  Dataset loading                    │
│  Dataset splitting                  │
│  Normalization statistics           │
│  Batch scheduling                   │
│  Epoch management                   │
│  Performance logging                │
│  Model checkpoint storage           │
│  Future federated averaging         │
└──────────────────┬──────────────────┘
                   │
           arduino_client.py
                   │
              USB Serial
                   │
┌──────────────────▼──────────────────┐
│       Arduino Application Layer     │
│                                     │
│  Packet reception                   │
│  Chunk acknowledgement              │
│  CRC32 verification                 │
│  Input normalization                │
│  Training command handling          │
│  Evaluation command handling        │
│  Model parameter transmission       │
└──────────────────┬──────────────────┘
                   │
               CppCNN.h
                   │
┌──────────────────▼──────────────────┐
│            CppCNN Core              │
│                                     │
│  Convolution and dense layers       │
│  Activation functions               │
│  Pooling operations                  │
│  Forward propagation                │
│  Cross-entropy loss                 │
│  Backward propagation               │
│  Gradient accumulation              │
│  L2 regularization                  │
│  Adam optimization                  │
│  Model parameter management         │
└─────────────────────────────────────┘
```

### 3.2 Shared C++ Implementation

The PC and Arduino implementations use the same neural network source files.

```text
                   CppCNN/src/
                        │
         ┌──────────────┴──────────────┐
         │                             │
      PC C++                        Arduino
         │                             │
    CMakeLists.txt                 library.properties
         │                             │
      main.cpp                   ArduinoCNN.ino
         │                             │
    Native executable             Embedded firmware
         │                             │
    Local binary data             USB-transmitted data
         │                             │
    PC-based training             On-device training
```

This separation allows neural network computation to be verified independently of hardware communication.

Changes to the CNN implementation automatically apply to both PC and Arduino applications after recompilation.

The CNN core does not contain USB-specific or BLE-specific communication code.

---

## 4. Hardware and Software Requirements

### 4.1 Hardware

- Arduino Nano 33 BLE Sense.
- USB data cable.
- PC with an available USB port.
- Previously collected badminton IMU datasets.

### 4.2 PC Software

- Python 3.
- NumPy.
- Pandas.
- PySerial.
- Matplotlib.
- TensorFlow for the Python reference model.
- Scikit-learn for dataset preparation and evaluation.
- CMake.
- C++ compiler.
- MinGW-w64 for the Windows build procedure.

Install Python dependencies:

```bash
pip install numpy pandas pyserial matplotlib
```

For dataset preparation and Python reference training:

```bash
pip install tensorflow scikit-learn
```

Additional dependencies may be required by the existing dataset processing modules.

### 4.3 Arduino Software

- Arduino IDE.
- Arduino Mbed OS Nano Boards package.
- CppCNN library registered in the Arduino sketchbook.

The Arduino board package can be installed through Arduino IDE's Boards Manager.

Select the board corresponding to the actual Nano 33 BLE Sense hardware revision.

---

## 5. CNN Architecture

The model configuration is defined in:

```text
Embed/CppCNN/src/model_config.h
```

### 5.1 Input Data

The model processes six-channel IMU measurements:

```text
ax, ay, az, gx, gy, gz
```

The sampling frequency is 100 Hz.

Each input sample contains 200 temporal measurements, corresponding to a two-second observation window.

```text
Input sample shape: (200, 6)

Input batch shape:  (B, 200, 6)
```

The default batch size is eight.

### 5.2 Output Classes

| Label | Class |
|---|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

The idle class represents non-stroke activities.

### 5.3 Network Configuration

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | 200 measurements, 6 channels | (200, 6) |
| Conv1D | 16 filters, kernel size 10, stride 4, valid padding | (48, 16) |
| ReLU | Activation | (48, 16) |
| Average pooling | Pool size 2, stride 2 | (24, 16) |
| Global max pooling | Temporal dimension | (16,) |
| Dense | 8 neurons | (8,) |
| ReLU | Activation | (8,) |
| Dense | 4 neurons | (4,) |
| Softmax | Class probabilities | (4,) |

Softmax and cross-entropy are combined in the loss computation.

### 5.4 Trainable Parameters

| Layer | Kernel Parameters | Bias Parameters | Total |
|---|---:|---:|---:|
| Conv1D | 960 | 16 | 976 |
| Dense 1 | 128 | 8 | 136 |
| Dense 2 | 32 | 4 | 36 |
| Total | 1,120 | 28 | 1,148 |

All model parameters are stored using float32 representation.

The complete model therefore requires:

```text
1148 × 4 = 4592 bytes
```

### 5.5 Flattened Parameter Layout

| Parameter | Shape | Offset | Length |
|---|---|---:|---:|
| Conv1D kernel | (10, 6, 16) | 0 | 960 |
| Conv1D bias | (16,) | 960 | 16 |
| Dense 1 kernel | (16, 8) | 976 | 128 |
| Dense 1 bias | (8,) | 1104 | 8 |
| Dense 2 kernel | (8, 4) | 1112 | 32 |
| Dense 2 bias | (4,) | 1144 | 4 |

The flattened layout must remain consistent across Python, PC C++ and Arduino.

### 5.6 Training Configuration

| Parameter | Value |
|---|---|
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| L2 regularization | 0.001 |
| Adam beta1 | 0.9 |
| Adam beta2 | 0.999 |
| Adam epsilon | 1e-8 |
| Random seed | 42 |
| Floating-point representation | float32 |

The CNN processes samples sequentially within each mini-batch.

Gradients are accumulated across samples and averaged before performing one Adam update.

Intermediate activation and gradient buffers are reused between samples to reduce embedded memory consumption.

---

## 6. Prepare the Shared Dataset

All verification experiments should use the same exported datasets and initial model parameters.

The dataset export script is located at:

```text
Verifying/TestC/export_dataset.py
```

From the repository root:

```powershell
cd Verifying/TestC

python export_dataset.py
```

The export script prepares:

- Training dataset.
- Validation dataset.
- Test dataset.
- Raw IMU measurements.
- Normalized IMU measurements.
- Class labels.
- Initial model parameters.
- Normalization mean and variance.
- Python reference training results.

The verification experiment uses a shared pooled-player dataset split into training, validation and test subsets.

### 6.1 Dataset Directory

The required exported files are:

```text
Verifying/TestC/test_data/
├── X_train.bin
├── X_val.bin
├── X_test.bin
│
├── X_train_raw.bin
├── X_val_raw.bin
├── X_test_raw.bin
│
├── y_train.bin
├── y_val.bin
├── y_test.bin
│
├── initial_weights.bin
├── mean.bin
├── variance.bin
│
├── python_history.npz
├── cpp_history.csv
└── ...
```

The C++ training history is generated after running the PC C++ experiment.

Additional files may be generated by the dataset export and verification scripts.

### 6.2 Binary Data Format

Input measurements use little-endian float32 representation.

```python
X_train_raw.astype("<f4").tofile(
    EXPORT_DIR / "X_train_raw.bin"
)
```

The input tensor layout is:

```text
(N, 200, 6)
```

Labels use unsigned 8-bit integers:

```python
y_train.astype(np.uint8).tofile(
    EXPORT_DIR / "y_train.bin"
)
```

Model parameters and normalization statistics also use little-endian float32 representation.

### 6.3 Raw and Normalized Datasets

| Dataset | Used By |
|---|---|
| `X_train.bin` | PC C++ implementation |
| `X_val.bin` | PC C++ implementation |
| `X_test.bin` | PC C++ implementation |
| `X_train_raw.bin` | Arduino implementation |
| `X_val_raw.bin` | Arduino implementation |
| `X_test_raw.bin` | Arduino implementation |

The PC C++ implementation receives previously normalized data.

Arduino receives raw IMU measurements and performs normalization internally.

Do not transmit normalized datasets to Arduino, as this would result in double normalization.

### 6.4 Experimental Consistency

For meaningful convergence comparison, the three implementations should use identical:

- Dataset splits.
- Input windows.
- Channel ordering.
- Class labels.
- Initial model weights.
- Normalization statistics.
- Network configurations.
- Training hyperparameters.
- Number of training epochs.
- Batch sizes.

Identical random seeds do not necessarily produce identical mini-batch permutations across Python and C++.

For strict numerical verification, pre-generated batch indices should be shared across all implementations.

---

## 7. Build and Run the PC C++ Implementation

The PC C++ implementation verifies the shared CNN framework independently of Arduino hardware and communication.

Its source files are located in:

```text
Verifying/TestC/
```

### 7.1 Install Build Tools

The Windows build procedure uses:

- CMake.
- MinGW-w64.
- GNU C++ compiler.
- MinGW Makefiles.

Verify the installation:

```powershell
cmake --version

g++ --version

mingw32-make --version
```

If a command is not recognized, install the corresponding tool and add its executable directory to the system PATH.

### 7.2 Navigate to the C++ Verification Directory

From the repository root:

```powershell
cd Verifying/TestC
```

For example:

```powershell
cd E:\Github\racket-ai\Verifying\TestC
```

The directory should contain:

```text
CMakeLists.txt
main.cpp
export_dataset.py
compare_results.py
test_data/
```

### 7.3 Configure CMake

Execute:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
```

| Argument | Description |
|---|---|
| `-S .` | Current directory contains the CMake source configuration |
| `-B build` | Generate build files inside the build directory |
| `-G "MinGW Makefiles"` | Select the MinGW build system |
| `-DCMAKE_BUILD_TYPE=Release` | Enable release-mode optimization |

Release mode is recommended for computational performance measurements.

### 7.4 Shared CNN Source Configuration

The CMake configuration references the CNN implementation located in:

```text
Embed/CppCNN/src/
```

The CNN model source files are located in:

```text
Embed/CppCNN/src/models/
```

The build also includes the relevant layer, loss, optimizer and training source files.

The shared CNN source directory can be referenced using a relative CMake path:

```cmake
set(CPP_CNN_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../Embed/CppCNN"
)
```

The corresponding source and header directories are:

```text
${CPP_CNN_DIR}/src/
${CPP_CNN_DIR}/src/models/
${CPP_CNN_DIR}/src/layers/
${CPP_CNN_DIR}/src/losses/
${CPP_CNN_DIR}/src/optimizers/
${CPP_CNN_DIR}/src/training/
```

Use the existing `CMakeLists.txt` in the repository to build the complete implementation.

### 7.5 Compile

Execute:

```powershell
cmake --build build --config Release
```

The generated executable is:

```text
build/train_pc.exe
```

The resulting directory structure is approximately:

```text
Verifying/TestC/
├── CMakeLists.txt
├── main.cpp
├── export_dataset.py
├── compare_results.py
├── test_data/
└── build/
    ├── CMakeCache.txt
    ├── CMakeFiles/
    ├── Makefile
    └── train_pc.exe
```

### 7.6 Run PC C++ Training

While remaining in `Verifying/TestC/`, execute:

```powershell
.\build\train_pc.exe
```

The PC implementation performs:

1. Loading the exported datasets.
2. Loading initial model parameters.
3. CNN initialization.
4. Mini-batch forward propagation.
5. Cross-entropy loss calculation.
6. Backward propagation.
7. Gradient accumulation.
8. L2 regularization.
9. Adam parameter updates.
10. Validation.
11. Final test evaluation.
12. Experimental result export.

The training configuration should match the Python and Arduino experiments.

### 7.7 Compare Python and PC C++ Training

Execute:

```powershell
python compare_results.py
```

The comparison verifies whether the custom C++ implementation achieves comparable convergence to the Python reference model.

The comparison should be completed before deploying the C++ CNN to Arduino.

### 7.8 Rebuild After Source Modifications

If CNN source files are modified, rebuild using:

```powershell
cmake --build build --config Release
```

It is generally unnecessary to repeat the CMake configuration step unless the source file structure or build configuration changes.

For a clean rebuild:

```powershell
Remove-Item -Recurse -Force build

cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release
```

Only remove the generated build directory, not the shared dataset directory.

### 7.9 Linux and macOS

With an appropriate C++ compiler and CMake installed:

```bash
cd Verifying/TestC

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

cmake --build build --parallel

./build/train_pc
```

These are suggested portable build commands. The verified build procedure for the current experiment uses Windows and MinGW.

---

## 8. Register CppCNN as an Arduino Library

The C++ CNN framework is organized as an Arduino-compatible library.

```text
CppCNN/
├── README.md
├── library.properties
└── src/
    ├── CppCNN.h
    ├── model_config.h
    ├── models/
    ├── layers/
    ├── losses/
    ├── optimizers/
    └── training/
```

The public header is:

```cpp
#include <CppCNN.h>
```

Arduino IDE automatically compiles the library source files located inside its `src/` directory.

### 8.1 Preserve the Existing Arduino Sketchbook

It is not necessary to change the existing Arduino sketchbook location.

Open Arduino IDE:

```text
File → Preferences → Sketchbook location
```

Identify the existing sketchbook directory.

### 8.2 Windows Directory Junction

A directory junction can be used to register the library without duplicating its source files.

Open PowerShell:

```powershell
$Sketchbook = "$HOME\Documents\Arduino"

$CppCNN = "E:\Github\racket-ai\Embed\CppCNN"

New-Item -ItemType Directory `
    -Path "$Sketchbook\libraries" `
    -Force

New-Item -ItemType Junction `
    -Path "$Sketchbook\libraries\CppCNN" `
    -Target $CppCNN
```

Replace the example paths with the actual local paths.

If the `CppCNN` library already exists, inspect it before creating another directory junction.

The resulting structure is:

```text
Arduino sketchbook/
├── Existing sketches/
└── libraries/
    ├── Existing libraries/
    └── CppCNN/  → racket-ai/Embed/CppCNN/
```

This allows PC and Arduino builds to use the same source files.

Restart Arduino IDE after registering the library.

### 8.3 Linux and macOS Symbolic Link

An equivalent symbolic link can be created:

```bash
mkdir -p ~/Arduino/libraries

ln -s /absolute/path/to/racket-ai/Embed/CppCNN \
      ~/Arduino/libraries/CppCNN
```

Adjust the sketchbook location according to Arduino IDE preferences.

Alternatively, the complete `CppCNN` directory can be copied into the sketchbook's `libraries/` directory.

However, copying requires manually synchronizing changes between the repository and the Arduino library.

---

## 9. Standalone Arduino CNN Verification

Before introducing USB communication, verify that the CNN can execute independently on Arduino.

Open:

```text
Embed/TestCNN/TestCNN.ino
```

In Arduino IDE:

1. Select the corresponding Arduino Nano 33 BLE Sense board.
2. Select the USB serial port.
3. Compile the sketch.
4. Upload the firmware.
5. Open Serial Monitor.

The standalone experiment performs:

- Local model initialization.
- Synthetic input generation.
- Initial evaluation.
- Repeated mini-batch training.
- Final evaluation.
- Adam step counter verification.
- Training and evaluation latency measurement.

Example output format:

```text
Arduino CNN Training Test

Number of parameters: 1148
Batch size: 8

INITIAL EVALUATION

Step: 0 | CE: ... | Acc: ...

TRAINING

Step: 1   | CE: ... | Acc: ... | Time: ...
Step: 2   | CE: ... | Acc: ... | Time: ...
...
Step: 100 | CE: ... | Acc: ... | Time: ...

FINAL EVALUATION

TEST COMPLETED
```

This experiment does not require the Python communication client or external IMU datasets.

It isolates neural network computation from USB-related problems.

---

## 10. USB-Based Arduino Training Firmware

The integrated training firmware is located at:

```text
Embed/ArduinoCNN/ArduinoCNN.ino
```

The firmware includes the existing CNN library:

```cpp
#include <Arduino.h>
#include <CppCNN.h>

#include <stdint.h>
#include <math.h>
```

CNN dimensions are obtained from `model_config.h`, avoiding duplicated architecture definitions in the Arduino application.

### 10.1 Firmware Configuration

```cpp
constexpr int MAX_BATCH_SIZE = BATCH_SIZE;

constexpr float NORM_EPSILON = 1e-8f;

constexpr uint32_t MAGIC_NUMBER = 0x52414943;

constexpr uint32_t SERIAL_TIMEOUT_MS = 10000;

constexpr size_t CHUNK_SIZE = 512;

constexpr size_t TX_CHUNK_SIZE = 32;

constexpr uint8_t CHUNK_ACK = 0x06;

constexpr int HEADER_SIZE = 19;
```

The maximum input batch size is defined by the CNN configuration.

### 10.2 Firmware Structure

| Function | Responsibility |
|---|---|
| `read_uint16()` | Decode little-endian uint16 |
| `read_uint32()` | Decode little-endian uint32 |
| `read_exact()` | Receive an exact number of bytes |
| `write_exact()` | Transmit an exact number of bytes |
| `receive_payload()` | Receive acknowledged payload chunks |
| `receive_header()` | Decode packet headers |
| `crc32_update()` | Calculate data checksum |
| `initialize_normalization()` | Initialize normalization statistics |
| `normalize_batch()` | Perform in-place Z-normalization |
| `handle_initialization()` | Initialize model parameters |
| `handle_batch()` | Process training or evaluation batches |
| `handle_get_weights()` | Export trained model parameters |
| `setup()` | Initialize USB communication |
| `loop()` | Receive and dispatch commands |

### 10.3 Main Communication Loop

The firmware continuously waits for commands from the PC.

```cpp
void loop()
{
    if (Serial.available() == 0)
    {
        return;
    }

    PacketHeader header;

    if (!receive_header(header))
    {
        return;
    }

    switch (header.command)
    {
        case INIT_MODEL:
            handle_initialization(header);
            break;

        case TRAIN_BATCH:
        case EVAL_BATCH:
            handle_batch(header);
            break;

        case GET_WEIGHTS:
            handle_get_weights(header);
            break;

        default:
            Serial.println("ERROR_COMMAND");
            break;
    }
}
```

The Arduino does not independently control the number of training epochs.

The Python controller determines the dataset, sample ordering, batch size and number of epochs.

---

## 11. USB Communication Protocol

The communication protocol uses binary transmission for IMU measurements and model parameters.

Text responses are used for processing metrics, metadata and error messages.

Binary transmission avoids the additional data size and parsing overhead associated with CSV or JSON representations.

### 11.1 Commands

| Command | ID | Function |
|---|---|---|
| `INIT_MODEL` | 0x01 | Initialize model weights and normalization statistics |
| `TRAIN_BATCH` | 0x02 | Execute one training batch |
| `EVAL_BATCH` | 0x03 | Execute one evaluation batch |
| `GET_WEIGHTS` | 0x04 | Retrieve current model parameters |

### 11.2 Packet Header

Every PC-to-Arduino command begins with a 19-byte header.

| Field | Data Type | Size |
|---|---|---:|
| Magic number | uint32 | 4 bytes |
| Command | uint8 | 1 byte |
| Batch ID | uint32 | 4 bytes |
| Batch size | uint16 | 2 bytes |
| Payload length | uint32 | 4 bytes |
| Expected CRC32 | uint32 | 4 bytes |
| Total | | 19 bytes |

The Arduino header structure is:

```cpp
struct PacketHeader
{
    uint32_t magic;

    uint8_t command;

    uint32_t batch_id;

    uint16_t batch_size;

    uint32_t payload_length;

    uint32_t expected_crc;
};
```

The corresponding Python binary format is:

```python
HEADER_FORMAT = "<IBIHII"
```

The `<` character specifies little-endian encoding without native structure padding.

Arduino decodes each field individually rather than directly interpreting the received bytes as a C++ structure.

This avoids platform-dependent alignment and padding problems.

### 11.3 Model Initialization Payload

The initialization payload contains:

| Parameter | Shape | Size |
|---|---|---:|
| Initial model weights | (1148,) | 4,592 bytes |
| Normalization mean | (6,) | 24 bytes |
| Normalization variance | (6,) | 24 bytes |
| Total payload | | 4,640 bytes |

The complete request size, excluding acknowledgements, is:

```text
19 + 4640 = 4659 bytes
```

Payload layout:

```text
[Model weights][Mean][Variance]
```

After successful reception and CRC32 verification, Arduino initializes the CNN:

```cpp
initialize_training(
    true,
    model_weights,
    NUM_PARAMS
);
```

Model initialization resets the accumulated gradients, Adam moment estimates and optimizer step counter.

### 11.4 Training and Evaluation Payload

A complete mini-batch contains eight IMU samples.

```text
Input shape: (8, 200, 6)

Label shape: (8,)
```

| Parameter | Data Type | Size |
|---|---|---:|
| Raw IMU measurements | float32 | 38,400 bytes |
| Labels | uint8 | 8 bytes |
| Total payload | | 38,408 bytes |
| Packet header | | 19 bytes |
| Total request | | 38,427 bytes |

Payload layout:

```text
[Sample 0]
[Sample 1]
...
[Sample 7]
[Labels]
```

Each individual IMU sample requires:

```text
200 × 6 × 4 = 4800 bytes
```

The final mini-batch may contain fewer than eight samples.

The actual batch size is specified in the packet header.

---

## 12. Reliable Binary Transmission

### 12.1 Chunk-Level Acknowledgement

Initial USB experiments experienced intermittent incomplete payload reception.

Application-level flow control was introduced to prevent continuous transmission without confirming that Arduino had received the previous chunk.

The acknowledgement byte is:

```cpp
constexpr uint8_t CHUNK_ACK = 0x06;
```

Different chunk sizes are used for different transmission directions.

| Direction | Chunk Size |
|---|---:|
| PC to Arduino | 512 bytes |
| Arduino to PC | 32 bytes |

The PC-to-Arduino transmission procedure is:

```text
PC                            Arduino
 │                               │
 │────── Packet header ─────────►│
 │◄───── Header ACK ─────────────│
 │                               │
 │────── Data chunk 0 ──────────►│
 │◄───── ACK ───────────────────│
 │                               │
 │────── Data chunk 1 ──────────►│
 │◄───── ACK ───────────────────│
 │                               │
 │              ...              │
 │                               │
 │────── Final data chunk ──────►│
 │◄───── ACK ───────────────────│
 │                               │
 │                    CRC check  │
 │                    Normalize  │
 │                    Train/Eval │
 │                               │
 │◄───── Processing result ──────│
```

The sender waits for an acknowledgement before transmitting the next chunk.

Different payload sections are transmitted separately to match the corresponding Arduino reception buffers.

For example, model initialization transmits weights, mean and variance as three separate sections.

### 12.2 Exact Byte Reception

The Arduino implements:

```cpp
bool read_exact(
    uint8_t* destination,
    size_t num_bytes
);
```

This function continues receiving bytes until the complete requested size has been received or the communication timeout is reached.

The function writes directly into the destination memory buffer.

### 12.3 Exact Byte Transmission

The Arduino also implements:

```cpp
bool write_exact(
    const uint8_t* source,
    size_t num_bytes
);
```

Individual `Serial.write()` operations are limited to at most 64 bytes inside this helper.

The function tracks the number of successfully written bytes and continues transmitting the remaining data.

The model weight export protocol additionally limits application-level chunks to 32 bytes.

Do not call both `Serial.write()` and `write_exact()` on the same payload chunk, as this may duplicate transmitted data.

### 12.4 CRC32 Verification

Python calculates the expected payload checksum using:

```python
expected_crc = zlib.crc32(payload) & 0xFFFFFFFF
```

Arduino independently calculates the checksum of the received payload.

```cpp
if (crc != header.expected_crc)
{
    Serial.println("ERROR_CRC_MISMATCH");
    return false;
}
```

CRC verification is performed before:

- Model initialization.
- Input normalization.
- CNN training.
- Model parameter updates.

This prevents detected payload corruption from causing unintended parameter updates.

CRC32 is also used to verify model parameters transmitted from Arduino back to the PC.

### 12.5 Batch ID Verification

Each training or evaluation request contains a sequential batch identifier.

```cpp
if (header.batch_id != last_batch_id + 1)
{
    Serial.println("ERROR_BATCH_ID");
    return false;
}
```

This prevents duplicate or out-of-order requests from being processed as new training batches.

The current implementation does not automatically retry failed requests.

An interrupted or ambiguous training request should not be blindly retransmitted, because the PC may not know whether the corresponding optimizer update has already occurred.

---

## 13. On-Device Z-Normalization

The Arduino receives raw IMU measurements.

Normalization statistics are calculated on the PC using training data only.

For the six input channels:

```python
mean = np.mean(
    X_train,
    axis=(0, 1)
)

variance = np.var(
    X_train,
    axis=(0, 1)
)
```

The normalization statistics have the following shapes:

```text
Mean:     (6,)

Variance: (6,)
```

These parameters are transmitted together with the initial model weights.

### 13.1 Initialize Inverse Standard Deviation

Arduino calculates the inverse standard deviation:

```cpp
float std_value =
    sqrtf(norm_variance[c]);

if (std_value < NORM_EPSILON)
{
    std_value = NORM_EPSILON;
}

norm_inv_std[c] =
    1.0f / std_value;
```

The standard deviation is calculated only during model initialization.

### 13.2 Normalize Input Measurements

For every received batch:

```cpp
batch_data[index] =
    (
        batch_data[index]
        - norm_mean[c]
    )
    * norm_inv_std[c];
```

The operation is performed in place.

A separate normalized input buffer is therefore unnecessary.

The same normalization statistics are used for training, validation and testing.

The PC and Arduino implementations should use the same epsilon convention.

This design is also suitable for future real-time IMU inference and federated learning, where shared normalization parameters can be distributed with the global model.

---

## 14. Python Communication Interface

The Python communication interface is located at:

```text
Verifying/TestArduino/arduino_client.py
```

The `ArduinoClient` class provides the application-level interface.

### 14.1 Public Interfaces

| Function | Responsibility |
|---|---|
| `ArduinoClient()` | Detect and connect to Arduino |
| `initialize_model()` | Transmit initial weights and normalization statistics |
| `train_batch()` | Execute one training batch |
| `evaluate_batch()` | Execute one evaluation batch |
| `get_weights()` | Retrieve current model parameters |
| `close()` | Release the serial connection |

### 14.2 Example Usage

```python
from arduino_client import ArduinoClient

device = ArduinoClient()

try:

    device.initialize_model(
        initial_weights,
        mean,
        variance
    )

    train_result = device.train_batch(
        X_batch,
        y_batch
    )

    eval_result = device.evaluate_batch(
        X_batch,
        y_batch
    )

    trained_weights = device.get_weights()

finally:

    device.close()
```

The communication client does not perform CNN forward propagation or backward propagation.

### 14.3 Automatic Serial Port Detection

The client uses PySerial:

```python
from serial.tools import list_ports
```

Arduino devices are identified using USB vendor IDs and device descriptions.

Automatic detection:

```python
device = ArduinoClient(port=None)
```

Manual port selection:

```python
device = ArduinoClient(port="COM5")
```

Typical serial port names:

```text
Windows: COM5
Linux:   /dev/ttyACM0
macOS:   /dev/cu.usbmodem1101
```

If multiple Arduino devices are detected, manually specify the desired port.

### 14.4 Batch Response Format

Arduino returns the following response after successfully processing a batch:

```text
BATCH_OK,
batch_id,
batch_size,
crc,
receive_time,
normalization_time,
compute_time,
ce_loss,
reg_loss,
total_loss,
accuracy,
optimizer_step
```

The Python client converts the response into a dictionary:

```python
result = {
    "batch_id": ...,
    "batch_size": ...,
    "receive_time_ms": ...,
    "normalization_time_ms": ...,
    "compute_time_ms": ...,
    "ce_loss": ...,
    "reg_loss": ...,
    "total_loss": ...,
    "accuracy": ...,
    "optimizer_step": ...,
    "round_trip_time_ms": ...
}
```

Arduino reports its internal processing times in microseconds.

The Python client converts the measurements into milliseconds.

The complete request-response duration is measured independently on the PC.

---

## 15. Bidirectional Model Parameter Transmission

Bidirectional model parameter transmission is essential for future federated learning.

The system already supports:

```python
# PC to Arduino
device.initialize_model(
    weights,
    mean,
    variance
)

# Arduino to PC
weights = device.get_weights()
```

### 15.1 Retrieve Current Model Parameters

Arduino obtains the model parameters from the CNN core:

```cpp
get_model_weights(model_weights);
```

The parameters are copied into a temporary transmission buffer.

Arduino calculates their CRC32 checksum and returns:

```text
WEIGHTS_OK,1148,CRC32
```

The PC acknowledges this metadata before Arduino begins transmitting the binary parameters.

### 15.2 Weight Transmission Procedure

```text
PC                              Arduino
 │                                 │
 │──── GET_WEIGHTS ───────────────►│
 │◄─── Header ACK ─────────────────│
 │◄─── WEIGHTS_OK,1148,CRC ─────────│
 │──── Ready ACK ─────────────────►│
 │                                 │
 │◄─── Weight chunk 0 (32 B) ───────│
 │──── ACK ───────────────────────►│
 │                                 │
 │◄─── Weight chunk 1 (32 B) ───────│
 │──── ACK ───────────────────────►│
 │                                 │
 │               ...               │
 │                                 │
 │◄─── Final chunk (16 B) ──────────│
 │──── ACK ───────────────────────►│
 │                                 │
 │ Verify CRC32                    │
 │ Reconstruct float32 array       │
```

The model requires 4,592 bytes.

The complete transfer consists of:

```text
143 × 32 + 16 = 4592 bytes
```

A total of 144 payload chunks are transmitted.

The Python client reconstructs the model:

```python
weights = np.frombuffer(
    payload,
    dtype="<f4"
).copy()
```

CRC32 and finite-value checks are performed before returning the received model.

### 15.3 Weight Retrieval Does Not Modify Training State

The following operation:

```python
weights = device.get_weights()
```

does not:

- Modify CNN parameters.
- Reset Adam moment estimates.
- Reset the optimizer step.
- Reset normalization statistics.
- Reinitialize the network.

Training can continue immediately after weight retrieval.

### 15.4 Motivation for Weight Retrieval

The mechanism supports:

- Initial weight verification.
- Evaluation consistency verification.
- Intermediate checkpointing.
- Final trained model export.
- Future federated model aggregation.
- Future model deployment.

---

## 16. Compile and Upload USB Training Firmware

Open:

```text
Embed/ArduinoCNN/ArduinoCNN.ino
```

In Arduino IDE:

1. Select the appropriate Arduino Nano 33 BLE Sense board.
2. Select the USB serial port.
3. Verify that `CppCNN.h` is available.
4. Compile the sketch.
5. Inspect the reported memory usage.
6. Upload the firmware.
7. Close Serial Monitor.

USB communication is initialized using:

```cpp
Serial.begin(115200);
```

The configured baud rate does not directly determine the physical data rate of the native USB interface.

Actual throughput depends on the USB implementation, buffering and application-level communication protocol.

After initialization, Arduino prints:

```text
ARDUINO_READY
```

The firmware then waits for commands from the Python controller.

---

## 17. Verify USB-Based Single-Batch Training

Before performing full-dataset training, execute:

```text
Verifying/TestArduino/test_training.py
```

From the repository root:

```powershell
cd Verifying/TestArduino

python test_training.py
```

### 17.1 Experiment Procedure

The verification script performs:

1. Automatic Arduino detection.
2. Loading the initial model weights.
3. Loading normalization mean and variance.
4. Model initialization through USB.
5. Retrieval and verification of initial model weights.
6. Initial evaluation of eight real IMU samples.
7. Verification that evaluation does not change model weights.
8. Repeated training on the same mini-batch.
9. Adam optimizer step verification.
10. Final evaluation.
11. Retrieval of trained model parameters.
12. Calculation of the model weight update norm.

The experiment uses 20 training updates by default.

### 17.2 Example Output

```text
CNN initialization successful

Initial weight verification: PASSED

INITIAL EVALUATION

Evaluation weight verification: PASSED

TRAINING

Step:  1 | CE: 9.550318 | Acc: 0.0000
Step:  2 | CE: 8.781769 | Acc: 0.0000
Step:  3 | CE: 8.052978 | Acc: 0.0000
Step:  4 | CE: 7.352361 | Acc: 0.0000

...

SUMMARY

Initial CE: 9.55031776
Final CE: 1.60965884
Initial accuracy: 0.0
Final accuracy: 0.25
Weight update norm: 0.52091384

TRAINING TEST COMPLETED
```

Successful completion verifies the integration of USB communication, input normalization, CNN computation, optimizer updates and model parameter retrieval.

The repeated single-batch experiment is a functional training test, not a generalization experiment.

---

## 18. Full-Dataset On-Device Training

The complete training controller is located at:

```text
Verifying/TestArduino/train_arduino.py
```

### 18.1 Configuration

```python
PORT = None

BATCH_SIZE = 8

EPOCHS = 100

RANDOM_STATE = 42

WINDOW_SIZE = 200

INPUT_CHANNELS = 6

NUM_CLASSES = 4

NUM_PARAMS = 1148

SHUFFLE_DATA = True

INITIAL_VALIDATION = True

SAVE_CHECKPOINT = True

PRINT_BATCH_PROGRESS = True
```

| Parameter | Description |
|---|---|
| `PORT` | USB serial port; None enables automatic detection |
| `BATCH_SIZE` | Maximum samples per mini-batch |
| `EPOCHS` | Number of complete training passes |
| `RANDOM_STATE` | Random seed for dataset shuffling |
| `SHUFFLE_DATA` | Shuffle training samples before each epoch |
| `INITIAL_VALIDATION` | Evaluate the initial model |
| `SAVE_CHECKPOINT` | Retrieve model parameters after each epoch |
| `PRINT_BATCH_PROGRESS` | Display batch-level processing metrics |

For a new hardware setup or modified firmware, initially use:

```python
EPOCHS = 1
```

After verifying successful full-dataset processing, increase the number of epochs.

The completed convergence comparison uses 100 epochs.

### 18.2 Run Training

Close Arduino Serial Monitor.

Execute:

```powershell
cd Verifying/TestArduino

python train_arduino.py
```

The controller automatically loads the shared datasets from:

```text
Verifying/TestC/test_data/
```

### 18.3 Complete Training Workflow

```text
Load raw training, validation and test datasets
                       │
                       ▼
Load initial model parameters
Load normalization statistics
                       │
                       ▼
Connect to Arduino
                       │
                       ▼
Initialize CNN and Adam
                       │
                       ▼
Verify initial model parameters
                       │
                       ▼
Optional initial validation
                       │
                       ▼
┌─────────────────────────────────────┐
│            Training Epoch           │
│                                     │
│  Shuffle training samples on PC    │
│                  │                  │
│                  ▼                  │
│  Extract mini-batch of 8 samples    │
│                  │                  │
│                  ▼                  │
│  Transmit raw IMU measurements      │
│                  │                  │
│                  ▼                  │
│  Arduino Z-normalization            │
│                  │                  │
│                  ▼                  │
│  Forward propagation                │
│                  │                  │
│                  ▼                  │
│  Backward propagation               │
│                  │                  │
│                  ▼                  │
│  Adam parameter update              │
│                  │                  │
│                  ▼                  │
│  Return batch metrics               │
│                  │                  │
│  Repeat for all training batches    │
│                  │                  │
│                  ▼                  │
│  Validation dataset evaluation      │
│                  │                  │
│                  ▼                  │
│  Retrieve model checkpoint          │
│  Save epoch metrics                 │
└──────────────────┬──────────────────┘
                   │
          Repeat for all epochs
                   │
                   ▼
        Final test dataset evaluation
                   │
                   ▼
        Retrieve final model weights
                   │
                   ▼
        Save experimental results
```

### 18.4 Initial Validation

When enabled:

```python
INITIAL_VALIDATION = True
```

The validation dataset is evaluated before any optimizer updates.

The optimizer step remains zero.

Initial validation provides a baseline for comparing the Python, PC C++ and Arduino implementations before training.

It does not modify model parameters.

Initial validation can be disabled:

```python
INITIAL_VALIDATION = False
```

Validation after each training epoch remains enabled.

### 18.5 Training Batch

The Python controller sends:

```python
result = device.train_batch(
    X_batch,
    y_batch
)
```

Arduino performs:

```cpp
normalize_batch(B);

TrainingResult result = train_batch(
    batch_data,
    batch_labels,
    B
);
```

For each mini-batch, the CNN performs:

1. Forward propagation for each sample.
2. Cross-entropy loss calculation.
3. Backward propagation.
4. Gradient accumulation.
5. Gradient averaging.
6. L2 gradient contribution.
7. One Adam parameter update.

The model parameters remain fixed while the sample gradients are accumulated.

### 18.6 Validation and Testing

The Python controller sends:

```python
result = device.evaluate_batch(
    X_batch,
    y_batch
)
```

Arduino performs normalization and forward propagation without executing backward propagation or Adam updates.

The optimizer step counter must remain unchanged.

### 18.7 Optimizer Step Verification

The PC maintains an expected optimizer step counter.

After each training batch:

```python
expected_step += 1
```

The returned Arduino optimizer step is compared with the expected value:

```python
if result["optimizer_step"] != expected_step:

    raise RuntimeError(
        "Optimizer step mismatch"
    )
```

For N training samples and batch size B:

```python
updates_per_epoch = (
    N + B - 1
) // B
```

The total number of expected Adam updates is:

```python
total_updates = (
    EPOCHS * updates_per_epoch
)
```

Validation, testing and model parameter retrieval must not increase this counter.

### 18.8 Epoch-Level Metric Aggregation

Since the final batch may contain fewer than eight samples, loss and accuracy are aggregated using sample-weighted averaging.

```python
ce_sum += (
    result["ce_loss"]
    * current_batch_size
)

accuracy_sum += (
    result["accuracy"]
    * current_batch_size
)
```

The epoch-level metrics are calculated as:

```python
epoch_ce = (
    ce_sum / num_samples
)

epoch_accuracy = (
    accuracy_sum / num_samples
)
```

Training metrics represent performance observed throughout the epoch while the model parameters are being updated.

Validation metrics represent evaluation of a fixed model after completing the epoch.

---

## 19. Model Parameter Persistence and Checkpointing

### 19.1 Persistent Training State

The model is initialized once at the beginning of the experiment.

| Variable | Across Batches | Across Epochs |
|---|---|---|
| Model weights | Yes | Yes |
| Adam first moments | Yes | Yes |
| Adam second moments | Yes | Yes |
| Adam step counter | Yes | Yes |
| Normalization mean | Yes | Yes |
| Normalization variance | Yes | Yes |
| Inverse standard deviation | Yes | Yes |
| Accumulated gradients | Reset per training batch | Reset per training batch |
| Intermediate activations | Reused per sample | Reused per sample |

Model initialization is not repeated at the beginning of every epoch.

### 19.2 Retrieve Weights After Each Epoch

When enabled:

```python
SAVE_CHECKPOINT = True
```

The Python controller retrieves the updated model parameters after each training epoch:

```python
weights = device.get_weights()

weights.astype("<f4").tofile(
    RESULT_DIR
    / "arduino_checkpoint.bin"
)
```

The parameters are saved on the PC.

They are not transmitted back to Arduino during ordinary centralized training.

```text
PC                            Arduino
 │                               │
 │── Initial weights ───────────►│
 │── Mean and variance ─────────►│
 │                               │
 │── Epoch 1 training batches ──►│
 │── Validation batches ────────►│
 │◄─ Updated model weights ──────│
 │                               │
 │── Epoch 2 training batches ──►│
 │── Validation batches ────────►│
 │◄─ Updated model weights ──────│
 │                               │
 │              ...              │
```

Checkpoint retrieval also repeatedly verifies model parameter transmission, which is essential for future federated learning.

### 19.3 Optional Checkpoint Interval

To reduce transmission overhead, checkpoint retrieval can be performed every several epochs.

For example:

```python
CHECKPOINT_INTERVAL = 5
```

```python
if SAVE_CHECKPOINT and (
    epoch % CHECKPOINT_INTERVAL == 0
    or epoch == EPOCHS
):

    weights = device.get_weights()

    weights.astype("<f4").tofile(
        RESULT_DIR
        / "arduino_checkpoint.bin"
    )
```

This is an optional modification to the training controller.

### 19.4 Checkpoint Limitations

The current checkpoint contains model weights only.

Adam first moments, second moments and optimizer step state are not exported.

Consequently, the current checkpoint cannot reproduce an interrupted training trajectory exactly.

Exact training resumption requires exporting and restoring the complete optimizer state.

---

## 20. Experimental Results and Output Files

All Arduino experimental results are stored in:

```text
Verifying/TestArduino/results/
```

The expected result files are:

```text
results/
├── arduino_initial_results.csv
├── arduino_history.csv
├── arduino_batch_history.csv
├── arduino_test_results.csv
├── arduino_checkpoint.bin
├── arduino_trained_weights.bin
├── mean.bin
├── variance.bin
├── convergence_comparison.png
├── latency_comparison.png
└── convergence_summary.csv
```

| File | Description |
|---|---|
| `arduino_initial_results.csv` | Validation performance before training |
| `arduino_history.csv` | Epoch-level training and validation metrics |
| `arduino_batch_history.csv` | Individual batch metrics and latency |
| `arduino_test_results.csv` | Final test performance |
| `arduino_checkpoint.bin` | Latest saved model checkpoint |
| `arduino_trained_weights.bin` | Final trained model parameters |
| `mean.bin` | Normalization mean |
| `variance.bin` | Normalization variance |
| `convergence_comparison.png` | Three-platform convergence comparison |
| `latency_comparison.png` | Arduino computation and communication latency |
| `convergence_summary.csv` | Final convergence metric comparison |

The comparison files are generated by `compare_results.py`.

The initial validation and checkpoint files depend on the corresponding configuration flags.

Existing training result files may be overwritten when starting a new experiment. Preserve previous results in a separate directory if required.

### 20.1 Performance Metrics

The training controller records:

- Cross-entropy loss.
- L2 regularization loss.
- Total loss.
- Classification accuracy.
- Number of processed samples.
- Number of processed batches.
- Adam optimizer step.

### 20.2 Timing Measurements

| Metric | Description |
|---|---|
| `receive_time_ms` | Arduino payload reception time |
| `normalization_time_ms` | Arduino normalization time |
| `compute_time_ms` | CNN training or evaluation time |
| `round_trip_time_ms` | Complete request-response duration |
| `epoch_time_s` | Total PC-observed epoch duration |
| `overhead_time_ms` | Round-trip time excluding CNN computation |

The overhead metric includes communication, normalization, CRC32 verification and other protocol operations.

It should not be interpreted as pure USB transmission time.

The epoch history records both accumulated times and average processing times per batch.

### 20.3 Final Model Export

The final model parameters are retrieved and saved:

```python
final_weights = device.get_weights()

final_weights.astype("<f4").tofile(
    RESULT_DIR
    / "arduino_trained_weights.bin"
)
```

The normalization parameters are saved together with the trained model.

```python
mean.astype("<f4").tofile(
    RESULT_DIR / "mean.bin"
)

variance.astype("<f4").tofile(
    RESULT_DIR / "variance.bin"
)
```

These three files are sufficient to initialize the same trained CNN for subsequent inference.

---

## 21. Compare Python, PC C++ and Arduino

After completing the PC and Arduino training experiments, execute:

```text
Verifying/TestArduino/compare_results.py
```

From the repository root:

```powershell
cd Verifying/TestArduino

python compare_results.py
```

The comparison script loads:

```text
Verifying/TestC/test_data/python_history.npz

Verifying/TestC/test_data/cpp_history.csv

Verifying/TestArduino/results/arduino_history.csv
```

If the reference history filenames or metric keys have changed, update the corresponding paths or metric mappings in the comparison script.

### 21.1 Convergence Comparison

The script compares:

1. Training cross-entropy loss.
2. Training regularization loss.
3. Training total loss.
4. Training accuracy.
5. Validation cross-entropy loss.
6. Validation accuracy.

The resulting figure is saved as:

```text
results/convergence_comparison.png
```

The figure contains six subplots:

```text
┌─────────────────┬─────────────────┬─────────────────┐
│ Training CE     │ Regularization  │ Training Total  │
│ Loss            │ Loss            │ Loss            │
├─────────────────┼─────────────────┼─────────────────┤
│ Training        │ Validation CE   │ Validation      │
│ Accuracy        │ Loss            │ Accuracy        │
└─────────────────┴─────────────────┴─────────────────┘
```

### 21.2 Experimental Figure

![Python, PC C++ and Arduino convergence comparison](results/convergence_comparison.png)

### 21.3 Latency Comparison

The script also compares:

- Training computation latency.
- Evaluation computation latency.
- USB payload reception time.
- Complete batch round-trip time.

The resulting figure is saved as:

```text
results/latency_comparison.png
```

---

## 22. Experimental Verification Results

### 22.1 Standalone Arduino Training

The standalone synthetic-data experiment successfully completed 100 Adam updates.

| Metric | Result |
|---|---:|
| Batch size | 8 |
| Training iterations | 100 |
| Batch training latency | Approximately 314 ms |
| Batch evaluation latency | Approximately 109 ms |
| Final evaluation CE loss | 0.697796 |
| Final evaluation accuracy | 75% |

This experiment demonstrated that a lightweight CNN could perform forward propagation, backward propagation and optimizer updates directly on Arduino.

### 22.2 USB-Based Single-Batch Training

The integrated USB training experiment successfully performed 20 training updates using eight real IMU samples.

| Metric | Result |
|---|---:|
| Initial CE loss | 9.550318 |
| Final CE loss | 1.609659 |
| CE loss reduction | 83.15% |
| Initial accuracy | 0% |
| Final accuracy | 25% |
| Weight update norm | 0.520914 |
| Adam updates | 20 |

The following operations were successfully demonstrated:

- External model initialization.
- Raw IMU batch transmission.
- Bidirectional model parameter transmission.
- Chunk-level acknowledgement.
- CRC32 verification.
- On-device normalization.
- On-device forward propagation.
- On-device backward propagation.
- Adam parameter updates.
- Evaluation without changing model weights.
- Trained model parameter retrieval.

### 22.3 Full-Dataset Convergence Verification

Full-dataset training has been successfully performed for 100 epochs using:

- Python reference CNN.
- PC C++ CNN.
- Arduino USB-based CNN.

Approximate results at epoch 100, estimated from the convergence figure:

| Metric | Python | PC C++ | Arduino |
|---|---:|---:|---:|
| Training CE loss | Near zero | Near zero | Near zero |
| Training regularization loss | 0.026 | 0.028 | 0.031 |
| Training total loss | 0.026 | 0.028 | 0.031 |
| Training accuracy | Approximately 100% | Approximately 100% | Approximately 100% |
| Validation CE loss | 0.03 | 0.03 | 0.10 |
| Validation accuracy | Approximately 99% | Approximately 99% | Approximately 98–99% |

All three implementations exhibit comparable training convergence.

The Arduino implementation initially converges slightly more slowly, but eventually reaches almost identical training accuracy.

The results establish the functional feasibility of performing complete CNN training directly on Arduino Nano 33 BLE Sense.

Exact final test-set metrics should be obtained from the exported test results rather than inferred from the validation curves.

### 22.4 Validation Loss Difference

Arduino exhibits a higher validation cross-entropy loss than the Python and PC C++ implementations, despite achieving comparable validation accuracy.

Cross-entropy measures the predicted probability assigned to the correct class, while classification accuracy measures whether the predicted class is correct.

The difference may therefore result from:

- Lower confidence in correctly classified samples.
- Higher confidence in incorrectly classified samples.
- Different optimization trajectories.

Potential causes of different optimization trajectories include:

- Different mini-batch ordering.
- Normalization implementation differences.
- Floating-point accumulation order.
- Platform-dependent mathematical operations.

Individual prediction probabilities and synchronized training batches would be required for a more detailed numerical comparison.

The current experiment demonstrates functional convergence equivalence, rather than strict numerical equivalence.

The pooled-player validation experiment also does not establish generalization to completely unseen players.

### 22.5 Regularization Loss Comparison

At the end of training, Arduino exhibits a slightly higher regularization loss.

Since L2 regularization is proportional to the squared kernel weight norm, this indicates that Arduino has converged to a solution with a slightly larger combined kernel weight norm.

Different regularization trajectories are possible when the implementations use different mini-batch permutations.

These differences do not by themselves establish an implementation error.

---

## 23. Communication and Computation Performance

Representative measurements from the USB-based single-batch training experiment are:

| Operation | Approximate Time per Batch |
|---|---:|
| USB payload reception | 1,846 ms |
| CNN training computation | 314 ms |
| Complete round-trip time | 2,201 ms |

The complete batch size is eight samples.

The received payload contains 38,408 bytes.

The effective payload reception throughput is approximately:

```text
38408 / 1.846 = 20806 bytes/s

Approximately 20.3 KiB/s
```

The timing distribution is approximately:

```text
USB payload reception         84%

CNN training computation      14%

Other processing overhead      2%
```

These results indicate that USB communication is currently the primary performance bottleneck rather than CNN computation.

The average computational cost per sample during training is approximately:

```text
314 / 8 = 39.25 ms
```

This is the amortized training computation time per sample within a mini-batch.

The standalone evaluation computation requires approximately:

```text
109 / 8 = 13.6 ms per sample
```

These measurements are preliminary hardware-specific observations, not guaranteed maximum throughput or minimum latency.

### 23.1 Potential Communication Optimizations

Possible future improvements include:

- Replacing byte-wise reception with buffered reception.
- Reducing the number of acknowledgement operations.
- Optimizing chunk sizes independently for each direction.
- Using a sliding acknowledgement window.
- Investigating native USB buffering behavior.
- Reducing payload precision if numerical performance permits.
- Performing local training using data already available on Arduino.

Communication optimizations must preserve data integrity and prevent duplicated optimizer updates.

---

## 24. Memory Management

The implementation uses fixed-size numerical buffers.

The complete training dataset is stored on the PC.

Arduino only stores:

- Current model parameters.
- Parameter gradients.
- Adam optimizer states.
- Intermediate activation buffers.
- Intermediate gradient buffers.
- One input mini-batch.
- Batch labels.
- Normalization statistics.
- Temporary model parameter transfer buffer.

### 24.1 Input Buffer

```cpp
static float batch_data[
    MAX_BATCH_SIZE * INPUT_SIZE
];
```

For a batch size of eight:

```text
8 × 200 × 6 × 4 = 38400 bytes
```

### 24.2 Parameter-Related Memory

| Buffer | Memory |
|---|---:|
| Model parameters | 4,592 bytes |
| Parameter gradients | 4,592 bytes |
| Adam first moments | 4,592 bytes |
| Adam second moments | 4,592 bytes |
| Temporary weight transfer buffer | 4,592 bytes |
| Input batch | 38,400 bytes |
| Batch labels | 8 bytes |
| Normalization mean | 24 bytes |
| Normalization variance | 24 bytes |
| Inverse standard deviation | 24 bytes |
| Subtotal | 61,440 bytes |

The subtotal is approximately 60 KiB.

This calculation excludes:

- Intermediate CNN activations.
- Intermediate gradients.
- Scalar variables.
- Stack memory.
- Arduino runtime memory.
- USB communication buffers.

Actual memory consumption must be measured using the Arduino compilation report and, where necessary, runtime memory instrumentation.

Since the CNN processes samples sequentially and normalizes input in place, intermediate memory consumption does not scale proportionally with the complete dataset size.

---

## 25. Troubleshooting

### 25.1 CMake Not Found

Example:

```text
cmake is not recognized as an internal or external command
```

Check that CMake is installed and included in PATH.

```powershell
cmake --version
```

### 25.2 MinGW Compiler Not Found

Verify:

```powershell
g++ --version

mingw32-make --version
```

Ensure that the MinGW executable directory is included in PATH.

### 25.3 CMake Build Directory Does Not Exist

Example:

```text
Error: build is not a directory
```

Configure the build before compiling:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release
```

### 25.4 Undefined Reference During Linking

Check that:

- All required `.cpp` files contain their implementations.
- All required source files are included in `CMakeLists.txt`.
- Function declarations match their implementations.
- CNN source paths refer to `CppCNN/src/`.
- The build configuration has been regenerated after moving source files.

Header declarations alone do not provide function implementations.

### 25.5 CppCNN.h Not Found

Example:

```text
fatal error: CppCNN.h: No such file or directory
```

Check that:

- CppCNN is registered in the Arduino sketchbook.
- `library.properties` exists.
- `src/CppCNN.h` exists.
- The directory junction or symbolic link points to the correct repository.
- Arduino IDE has been restarted.

### 25.6 Duplicate setup() or loop()

Arduino IDE compiles all `.ino` files inside the same sketch directory.

Independent sketches must therefore be placed in separate directories:

```text
ArduinoCNN/ArduinoCNN.ino

TestCNN/TestCNN.ino
```

Do not place both sketches inside the same folder.

### 25.7 Serial Port Access Denied

Example:

```text
SerialException: could not open port 'COM5'

PermissionError: Access is denied
```

Close:

- Arduino Serial Monitor.
- Arduino Serial Plotter.
- Previous Python debugging sessions.
- Other programs accessing the same serial port.

List available ports:

```powershell
python -m serial.tools.list_ports -v
```

Reconnect Arduino if necessary.

### 25.8 Arduino Device Not Detected

Automatic serial port detection depends on recognizable device descriptions and USB vendor IDs.

Select the port manually if automatic detection fails:

```python
PORT = "COM5"
```

Verify the actual port using Arduino IDE or PySerial.

### 25.9 Dataset File Not Found

Check that:

```powershell
python export_dataset.py
```

has been executed inside:

```text
Verifying/TestC/
```

Ensure that the raw dataset files exist:

```text
X_train_raw.bin
X_val_raw.bin
X_test_raw.bin
```

The normalized datasets alone are insufficient for Arduino training.

### 25.10 Payload Reception Timeout

Example:

```text
ERROR_RX_TIMEOUT,38367,38400
```

This indicates that Arduino did not receive the complete expected payload.

Check:

- USB connection stability.
- Matching chunk sizes.
- Correct packet header format.
- Payload section boundaries.
- Acknowledgement handling.
- Matching Python and Arduino protocol versions.

Reset Arduino and restart the experiment if the communication state is no longer synchronized.

### 25.11 Model Weight Reception Timeout

Example:

```text
TimeoutError: Received 45/512 bytes
```

This error was observed during development of the original model weight retrieval mechanism.

The working implementation uses:

- Separate Arduino-to-PC transmission chunks.
- A 32-byte weight chunk size.
- Exact byte transmission.
- Metadata acknowledgement before binary transmission.
- Chunk-level acknowledgement.

Arduino configuration:

```cpp
constexpr size_t TX_CHUNK_SIZE = 32;
```

Python configuration:

```python
RX_CHUNK_SIZE = 32
```

The corresponding chunk sizes must match.

Also ensure that `handle_get_weights()` does not transmit the same chunk through both `Serial.write()` and `write_exact()`.

The revised protocol successfully completed the single-batch and full-dataset experiments. The precise root cause of the original USB transmission failure has not been independently isolated.

### 25.12 CRC32 Mismatch

Example:

```text
ERROR_CRC_MISMATCH
```

Check:

- Binary data types.
- Little-endian representation.
- Transmission boundaries.
- Duplicate or missing bytes.
- Matching communication protocol implementations.

Do not blindly retransmit training requests after communication errors.

### 25.13 Incorrect Optimizer Step

Example:

```text
Optimizer step mismatch
```

Check that:

- One Adam update is performed per training batch.
- Evaluation does not modify optimizer state.
- Model initialization is not repeated between epochs.
- Batch identifiers increase sequentially.
- No training requests are duplicated.

### 25.14 Unexpectedly High Training Loss

Check that:

- Raw measurements are transmitted to Arduino.
- Data is not normalized twice.
- Mean and variance are calculated from training data only.
- IMU channel ordering is consistent.
- Class label mappings are identical.
- Initial weights match the architecture.
- Kernel flattening order is consistent.
- Training hyperparameters are identical.

For detailed numerical debugging, compare the loss of exactly the same batch using identical model parameters and normalization statistics on PC and Arduino.

### 25.15 Different Convergence Curves

Identical random seeds do not guarantee identical batch permutations across different programming languages.

For strict comparison, export the shuffled sample indices for each epoch and load them in all three implementations.

Also verify that:

- The same normalization epsilon convention is used.
- Metrics are aggregated using the same sample weighting.
- Training metrics are collected at equivalent points in the optimizer update sequence.
- Validation metrics use a fixed model state.

---

## 26. Complete Execution Procedure

The following procedure summarizes the complete experiment.

### Step 1: Install Dependencies

```powershell
pip install numpy pandas pyserial matplotlib

pip install tensorflow scikit-learn
```

### Step 2: Prepare Datasets

From the repository root:

```powershell
cd Verifying/TestC

python export_dataset.py
```

### Step 3: Configure PC C++ Build

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
```

### Step 4: Compile PC C++

```powershell
cmake --build build --config Release
```

### Step 5: Run PC C++ Training

```powershell
.\build\train_pc.exe
```

### Step 6: Compare Python and PC C++

```powershell
python compare_results.py
```

### Step 7: Register Arduino Library

Register:

```text
Embed/CppCNN/
```

inside the Arduino sketchbook's `libraries/` directory.

Use a directory junction, symbolic link or library copy.

### Step 8: Verify Standalone Arduino CNN

Compile and upload:

```text
Embed/TestCNN/TestCNN.ino
```

Verify the standalone training output.

### Step 9: Upload Integrated Training Firmware

Compile and upload:

```text
Embed/ArduinoCNN/ArduinoCNN.ino
```

Close Arduino Serial Monitor.

### Step 10: Verify USB-Based Training

From `Verifying/TestC/`:

```powershell
cd ../TestArduino

python test_training.py
```

Alternatively, from the repository root:

```powershell
cd Verifying/TestArduino

python test_training.py
```

### Step 11: Run Full-Dataset Training

Configure:

```python
EPOCHS = 100

BATCH_SIZE = 8

INITIAL_VALIDATION = True

SAVE_CHECKPOINT = True
```

Execute:

```powershell
python train_arduino.py
```

For an unverified setup, first run a single epoch before starting the complete experiment.

### Step 12: Compare All Three Implementations

```powershell
python compare_results.py
```

Inspect the generated figures and result files:

```text
Verifying/TestArduino/results/
```

### Windows Command Summary

Once the dependencies and Arduino library have been installed:

```powershell
cd E:\Github\racket-ai\Verifying\TestC

python export_dataset.py

cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release

.\build\train_pc.exe

python compare_results.py
```

Upload `Embed/ArduinoCNN/ArduinoCNN.ino` through Arduino IDE before continuing.

```powershell
cd ../TestArduino

python test_training.py

python train_arduino.py

python compare_results.py
```

---

## 27. Future Federated Learning Integration

The USB-based implementation provides the required foundation for federated learning.

The current system supports both global model distribution and local model retrieval.

### 27.1 Federated Learning Architecture

```text
                    PC
               Global Model
                     │
          Distribute parameters
                     │
         ┌───────────┼───────────┐
         │           │           │
      Client A    Client B    Client C
         │           │           │
      Local       Local       Local
      Dataset     Dataset     Dataset
         │           │           │
      Local       Local       Local
      Training    Training    Training
         │           │           │
         └───────────┼───────────┘
                     │
            Retrieve parameters
                     │
                  FedAvg
                     │
              New Global Model
                     │
              Next Global Round
```

The clients may correspond to different badminton players.

### 27.2 Local Model Training

For each federated learning client:

```python
device.initialize_model(
    global_weights,
    global_mean,
    global_variance
)
```

Local training is performed using the client-specific dataset:

```python
for local_epoch in range(LOCAL_EPOCHS):

    for X_batch, y_batch in local_batches:

        result = device.train_batch(
            X_batch,
            y_batch
        )
```

The updated local model is retrieved:

```python
local_weights = device.get_weights()
```

The PC then aggregates local model parameters.

### 27.3 Federated Averaging

The global model is calculated as the sample-weighted average of local models:

```python
global_weights = np.zeros_like(
    local_models[0]
)

total_samples = sum(
    client_sample_counts
)

for weights, num_samples in zip(
    local_models,
    client_sample_counts
):

    aggregation_weight = (
        num_samples / total_samples
    )

    global_weights += (
        aggregation_weight * weights
    )
```

The aggregated global model is distributed at the beginning of the next federated round.

### 27.4 Model Transmission Frequency

Ordinary centralized training does not require model redistribution after each epoch.

Federated learning requires model distribution and retrieval after each global communication round.

| Operation | Centralized Training | Federated Learning |
|---|---|---|
| Distribute initial weights | Once | Every global round |
| Local training | Multiple epochs | Multiple local epochs per round |
| Retrieve weights | Optional checkpoint | Required after local training |
| Model aggregation | None | FedAvg on PC |
| Redistribute global weights | No | Yes |

For this reason, reliable model parameter transmission is an important part of the current experiment.

### 27.5 Optimizer State Management

The existing interface:

```python
device.initialize_model(
    weights,
    mean,
    variance
)
```

resets Adam optimizer states.

This is sufficient for a federated experiment that initializes the local optimizer at the beginning of each round.

Future extensions may include:

- `set_weights()` command.
- Separate optimizer reset command.
- Adam state retrieval.
- Adam state restoration.
- Retaining client-specific optimizer states.
- Independent normalization parameter updates.

These extensions would allow different federated optimization strategies to be investigated.

### 27.6 Global Normalization Statistics

For clients with different local normalization statistics, shared global statistics can be calculated using sample-weighted averaging.

```python
global_mean = sum(
    weight * client_mean
    for weight, client_mean
    in zip(client_weights, client_means)
)
```

The global variance must include both within-client variance and between-client mean differences:

```python
global_variance = sum(
    weight * (
        client_variance
        + (client_mean - global_mean) ** 2
    )
    for weight, client_mean, client_variance
    in zip(
        client_weights,
        client_means,
        client_variances
    )
)
```

The weighting must reflect the number of observations used to calculate each client's statistics. With equal-length IMU windows, sample-count weighting is appropriate.

The resulting global mean and variance can be transmitted together with the global model.

### 27.7 Current Federated Learning Limitation

The current USB experiment stores the complete datasets on the PC.

It can be extended to simulate multiple federated clients by sequentially training player-specific datasets on one Arduino.

Such an experiment would verify embedded local training and federated aggregation, but would not yet represent a fully distributed, privacy-preserving federated learning system.

A fully distributed implementation would require local data collection or storage on separate client devices.

---

## 28. Future Continual Learning Integration

The embedded CNN framework can also support continual learning.

Unlike federated learning, continual learning does not necessarily require model averaging.

A model may be sequentially adapted to newly collected IMU samples.

```text
Initial trained model
          │
          ▼
Collect new player data
          │
          ▼
On-device local training
          │
          ▼
Personalized model
          │
          ▼
Collect additional data
          │
          ▼
Further model adaptation
```

The existing training interface can be reused:

```python
device.train_batch(
    new_X_batch,
    new_y_batch
)
```

Potential future experiments include:

- Player-specific personalization.
- Sequential adaptation to different players.
- Few-shot onboarding.
- Replay-based continual learning.
- Catastrophic forgetting evaluation.
- Incremental training using newly recorded strokes.

The current model and optimizer persistence mechanism provides the required foundation.

---

## 29. Future Bluetooth Integration

The CNN core is independent of the communication transport.

USB serial communication can therefore be replaced with Bluetooth Low Energy without modifying the neural network computation framework.

```text
        Training Controller
                 │
         Training Protocol
                 │
         Transport Interface
          ┌──────┴──────┐
          │             │
       USB Serial      BLE
          │             │
          └──────┬──────┘
                 │
           Arduino CNN
```

The following protocol concepts can be reused:

- Model initialization.
- Model parameter distribution.
- Normalization parameter distribution.
- Training commands.
- Evaluation commands.
- Batch identifiers.
- Payload checksums.
- Application-level acknowledgement.
- Model parameter retrieval.

BLE-specific extensions may include:

- GATT services and characteristics.
- MTU-aware fragmentation.
- Explicit chunk identifiers.
- BLE-specific flow control.
- Connection recovery.
- Communication throughput measurements.

The current USB chunk sizes should not be assumed to be optimal for BLE.

BLE communication must be verified independently before integrating wireless federated learning.

---

## 30. Implementation Status

### Completed

- [x] Python reference CNN.
- [x] Custom C++ CNN implementation.
- [x] PC C++ build using CMake and MinGW.
- [x] Python and PC C++ convergence comparison.
- [x] Arduino library integration.
- [x] Standalone Arduino CNN training.
- [x] Automatic serial port detection.
- [x] Binary USB communication.
- [x] Exact byte reception and transmission.
- [x] Chunk-level acknowledgement.
- [x] CRC32 verification.
- [x] Batch identifier verification.
- [x] External model initialization.
- [x] On-device Z-normalization.
- [x] On-device CNN forward propagation.
- [x] On-device CNN backward propagation.
- [x] Mini-batch gradient accumulation.
- [x] L2 regularization.
- [x] Adam optimization.
- [x] On-device evaluation.
- [x] Optimizer step verification.
- [x] Bidirectional model parameter transmission.
- [x] Single-batch training verification using real IMU data.
- [x] Multi-epoch training controller.
- [x] Model checkpointing.
- [x] Batch-level and epoch-level metric logging.
- [x] 100-epoch full-dataset Arduino training.
- [x] Full-dataset convergence verification.
- [x] Python, PC C++ and Arduino convergence comparison.
- [x] Preliminary communication and computation latency measurements.

### Future Work

- [ ] Strict numerical comparison using identical batch permutations.
- [ ] Detailed comparison of final test-set metrics.
- [ ] Individual prediction and probability export.
- [ ] Macro F1 score and confusion matrix comparison.
- [ ] Investigation of validation cross-entropy differences.
- [ ] Extended communication stress testing.
- [ ] USB throughput optimization.
- [ ] Automatic communication error recovery.
- [ ] Complete optimizer state export and restoration.
- [ ] Independent model weight replacement command.
- [ ] USB-based embedded federated learning.
- [ ] Player-specific continual learning.
- [ ] BLE communication integration.
- [ ] Wireless model parameter exchange.
- [ ] Distributed federated learning using multiple physical devices.
- [ ] Real-time IMU stroke recognition and personalization.

---

## 31. Summary

The Arduino USB-based training implementation provides a complete functional pipeline for transferring raw IMU measurements from a PC to Arduino, performing on-device normalization and neural network training, and retrieving the updated model parameters.

The modular software architecture separates neural network computation, hardware communication and experiment management.

The Python reference implementation, PC C++ implementation and Arduino implementation have successfully demonstrated comparable training convergence over 100 epochs.

All three implementations achieve approximately 100% training accuracy and approximately 98–99% validation accuracy on the shared verification dataset.

The Arduino implementation performs the actual neural network training operations, including forward propagation, backward propagation, gradient accumulation, regularization and Adam optimization, directly on the embedded device.

The current experimental results establish the functional feasibility of embedded CNN training on Arduino Nano 33 BLE Sense.

Communication, rather than CNN computation, is currently the primary performance bottleneck.

The successful bidirectional model parameter transmission mechanism provides the required foundation for subsequent federated learning and continual learning experiments.

The next development stage is to extend the existing USB-based training architecture to player-specific local training and federated model aggregation, followed by Bluetooth-based communication.
