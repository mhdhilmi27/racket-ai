# RacketAI

RacketAI recognizes badminton strokes from IMU data (3-axis accelerometer and gyroscope) on an **Arduino Nano 33 BLE Sense**. A small CNN is trained **on the Arduino itself** with **federated learning**: every board trains on its own player's data, and a PC averages the boards' models over **Bluetooth (BLE)** after each epoch. Only model weights are shared during federated aggregation, never the raw training data.

The model classifies 4 classes: `forehand`, `backhand`, `overhead` and `idle`.

```
 Board 1 (player A) ──USB: training data──┐
 Board 2 (player B) ──USB: training data──┤  PC
       ▲                                 │
       └──── BLE: FedAvg global model ───┘
```

To collect new recordings, see [data_collector/README.md](data_collector/README.md).

---

## 1. Environment Setup

Complete the following steps when deploying RacketAI on a new computer.

The setup instructions cover both **Windows** and **macOS**.

### 1.1 Hardware Requirements

- Arduino Nano 33 BLE Sense (original version with LSM9DS1 IMU)
- Arduino TinyML Shield
- USB data cable
- Computer with Bluetooth Low Energy (BLE) support

### 1.2 Install Arduino IDE

Download and install Arduino IDE 2.x:

https://www.arduino.cc/en/software

### 1.3 Install Arduino Board Package

1. Open Arduino IDE.
2. Open **Boards Manager**.
3. Search for `Arduino Mbed OS Nano Boards`.
4. Install the board package.
5. Select the target board:

   Tools → Board → Arduino Mbed OS Nano Boards → Arduino Nano 33 BLE

### 1.4 Install Required Arduino Libraries

Open **Library Manager** in Arduino IDE and install the following libraries:

| Library | Purpose |
|---|---|
| ArduinoBLE | Bluetooth Low Energy communication |
| Harvard_TinyMLx | TinyML Shield hardware interface |

### 1.5 Clone the Repository

```bash
git clone https://github.com/mhdhilmi27/racket-ai.git
cd racket-ai
```

All subsequent commands should be executed from the repository root unless otherwise specified.

### 1.6 Install the Custom CppCNN Library

The firmware uses `CppCNN`, our custom C++ neural network framework for on-device training and inference.

Copy the entire `Embed/CppCNN` folder into your Arduino sketchbook's `libraries` directory.

Check the configured sketchbook location in Arduino IDE Preferences before copying the library.

#### macOS

The default Arduino library location is:

```text
~/Documents/Arduino/libraries/
```

Run:

```bash
mkdir -p ~/Documents/Arduino/libraries
cp -R Embed/CppCNN ~/Documents/Arduino/libraries/
```

#### Windows (PowerShell)

The default Arduino library location is:

```text
C:\Users\<username>\Documents\Arduino\libraries\
```

Run:

```powershell
New-Item -ItemType Directory -Force "$HOME\Documents\Arduino\libraries"

Copy-Item -Path ".\Embed\CppCNN" `
    -Destination "$HOME\Documents\Arduino\libraries\" `
    -Recurse -Force
```

If a different sketchbook location is configured, use its `libraries` directory instead.

Preserve the existing CppCNN library folder structure.

Copy the library again whenever `Embed/CppCNN` changes.

### 1.7 Configure Persistent Model Storage

RacketAI stores trained model weights and normalization parameters in the Arduino's internal flash memory.

The Arduino linker script must be modified to reserve a dedicated flash memory region for persistent model storage.

#### Locate the Linker Script

The linker script is provided by the installed `Arduino Mbed OS Nano Boards` package.

**Windows**

Press `Win + R` and enter:

```text
%LOCALAPPDATA%\Arduino15
```

Navigate to:

```text
packages\arduino\hardware\mbed_nano\<version>\variants\ARDUINO_NANO33BLE\linker_script.ld
```

**macOS**

Open Finder, press `Command + Shift + G`, and enter:

```text
~/Library/Arduino15/packages/arduino/hardware/mbed_nano/
```

Navigate to:

```text
<version>/variants/ARDUINO_NANO33BLE/linker_script.ld
```

Replace `<version>` with the installed board package version used by Arduino IDE.

#### Back Up the Linker Script

Before modifying the file, create a backup of the original linker script:

```text
linker_script.ld.bak
```

#### Modify the Linker Script

Open `linker_script.ld` using a text editor.

Replace the existing `MEMORY` block with the following configuration and add the two custom linker symbols immediately after the block:

```ld
MEMORY
{
  FLASH (rx) : ORIGIN = 0x10000, LENGTH = 0xe6000
  RAM_NVIC (rwx) : ORIGIN = 0x20000000, LENGTH = 0x100
  RAM_CRASH_DATA (rwx) : ORIGIN = (0x20000000 + 0x100), LENGTH = 0x100
  RAM (rwx) : ORIGIN = ((0x20000000 + 0x100) + 0x100), LENGTH = (0x40000 - (0x100 + 0x100))
}

__racket_model_flash_start = ORIGIN(FLASH) + LENGTH(FLASH);
__racket_model_flash_end = __racket_model_flash_start + 0x8000;
```

Keep all remaining sections of the linker script unchanged.

Save the modified file.

#### Flash Memory Layout

The modified linker script reserves 32 KiB of flash memory for persistent model storage.

| Memory region | Start address | End address (exclusive) | Size |
|---|---|---|---|
| Bootloader region | `0x00000` | `0x10000` | 64 KiB |
| Application firmware | `0x10000` | `0xF6000` | 920 KiB |
| RacketAI model storage | `0xF6000` | `0xFE000` | 32 KiB |
| Remaining flash | `0xFE000` | `0x100000` | 8 KiB |

The following linker symbols define the boundaries of the model storage region:

```text
__racket_model_flash_start = 0xF6000
__racket_model_flash_end   = 0xFE000
```

> **Important**
>
> - This modification is required on every new computer used to compile the RacketAI firmware.
> - Updating or reinstalling the Arduino board package may overwrite the modified linker script.
> - Verify compatibility with the installed board package version before applying the modification.
> - Do not apply this configuration to unrelated Arduino boards.

### 1.8 Set Up the Python Environment

Install Python 3 if it is not already available.

Create a virtual environment in the repository root and install the required Python packages.

#### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r federated_learning/requirements.txt
```

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r federated_learning/requirements.txt
```

Activate the virtual environment in every new terminal before running Python scripts.

**macOS:**

```bash
source .venv/bin/activate
```

**Windows:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1.9 Environment Setup Checklist

- [ ] Install Arduino IDE.
- [ ] Install Arduino Mbed OS Nano Boards.
- [ ] Install ArduinoBLE.
- [ ] Install Harvard_TinyMLx.
- [ ] Clone the RacketAI repository.
- [ ] Copy the custom CppCNN library.
- [ ] Back up the original linker script.
- [ ] Modify `linker_script.ld`.
- [ ] Install Python 3.
- [ ] Create a Python virtual environment.
- [ ] Install the required Python packages.

---

## 2. How to Run Federated Learning

Complete the environment setup in Section 1 before proceeding.

### 2.1 Upload the Firmware to Each Arduino

1. Open `Embed/ArduinoCNN/ArduinoCNN.ino` in Arduino IDE.

2. Give every board a **unique** BLE name near the top of the file:

   ```cpp
   constexpr const char* DEVICE_NAME = "RacketFL_01";
   // Second board: "RacketFL_02"
   ```

3. Connect the Arduino to the computer using a USB data cable.

4. Select **Arduino Nano 33 BLE** and the board's corresponding serial port.

5. Click **Verify** to compile the firmware.

6. Click **Upload** to upload the firmware.

7. Repeat the procedure for every participating board, using a unique BLE device name.

8. Close the Serial Monitor afterwards, because it blocks the serial port.

#### Find the Serial Ports

**macOS**

```bash
ls /dev/cu.usbmodem*
```

Example:

```text
/dev/cu.usbmodem1101
/dev/cu.usbmodem1201
```

**Windows**

Check the available COM ports in Arduino IDE under:

Tools → Port

Alternatively, run:

```powershell
[System.IO.Ports.SerialPort]::GetPortNames()
```

Example:

```text
COM3
COM4
```

### 2.2 Start the PC Coordinator (BLE FedAvg)

Start the coordinator first. It waits until all boards are found.

Make sure Bluetooth is enabled on the computer.

```bash
python federated_learning/training/fl_BLE_PC.py --devices <NUMBER_OF_BOARDS> --epochs <EPOCHS> --run-id <RUN_NAME>
```

Example with 2 boards and 50 epochs:

```bash
python federated_learning/training/fl_BLE_PC.py --devices 2 --epochs 50 --run-id alen_hilmi_50_epochs
```

### 2.3 Start Training on Each Arduino

Open one terminal per board and activate the Python virtual environment in each terminal.

```bash
python federated_learning/training/train_arduino_fl.py --port <PORT> --client-id <ID> --player <PLAYER> --epochs <EPOCHS> --run-id <RUN_NAME>
```

#### macOS Example

Terminal 2: board 1 trains on `hilmi`.

```bash
python federated_learning/training/train_arduino_fl.py --port /dev/cu.usbmodem1101 --client-id 0 --player hilmi --epochs 50 --run-id alen_hilmi_50_epochs
```

Terminal 3: board 2 trains on `alen`.

```bash
python federated_learning/training/train_arduino_fl.py --port /dev/cu.usbmodem1201 --client-id 1 --player alen --epochs 50 --run-id alen_hilmi_50_epochs
```

#### Windows Example

Terminal 2: board 1 trains on `hilmi`.

```powershell
python federated_learning/training/train_arduino_fl.py --port COM3 --client-id 0 --player hilmi --epochs 50 --run-id alen_hilmi_50_epochs
```

Terminal 3: board 2 trains on `alen`.

```powershell
python federated_learning/training/train_arduino_fl.py --port COM4 --client-id 1 --player alen --epochs 50 --run-id alen_hilmi_50_epochs
```

Replace the example serial ports with the actual ports assigned to your boards.

#### Training Rules

- `--epochs` and `--run-id` must be the **same** for the coordinator and every board.
- Every board needs its own `--client-id` (0, 1, 2, …) and `--port`.
- Every board needs its own unique BLE device name.
- `--player` is a folder in `data/ingestion_data/` (`hilmi`, `alen`, `ning`, `player_YunzheChen`).
- Use a **new** `--run-id` for every experiment. Existing results are never overwritten.

When a board finishes, it prints its test accuracy and the total time.

### 2.4 Results

Everything from one run is saved in one folder:

```text
federated_learning/training/results/<RUN_NAME>/
├── coordinator/
│   # Aggregation log, weights per round, final global_weights.bin
├── client_0/
│   # Training logs (CSV), test results,
│   # global_weights.bin, mean.bin, variance.bin
└── client_1/
```

To deploy the trained model or run inference, you only need `global_weights.bin` with the matching `mean.bin` and `variance.bin`.

---

## 3. Test the Model on the Arduino (Inference)

This loads a trained model onto a board and tests it on a player's held-out test data.

The terminal shows the actual class, the predicted class and its probability for each sample.

Activate the Python virtual environment before running inference.

```bash
python federated_learning/inference/run_inference.py --run-id <RUN_NAME> --model coordinator --norm-from client_0 --player <PLAYER>
```

Example:

```bash
python federated_learning/inference/run_inference.py --run-id alen_hilmi_50_epochs --model coordinator --norm-from client_0 --player ning
```

Results are saved in:

```text
federated_learning/inference/results/
```

Run the script without arguments to list the available runs and players.

| Test player | Accuracy (`alen_hilmi_50_epochs`) |
|---|---|
| alen (trained on) | 100% |
| hilmi (trained on) | 100% |
| ning (unseen) | 85% |
| player_YunzheChen (unseen) | 94% |

More detail: [federated_learning/readme.md](federated_learning/readme.md).