# RacketAI Documentation

Complete setup, practical commands, operating procedures and technical reference
for the Arduino hardware system. All shell examples assume the repository root
unless stated otherwise.

[Project overview](../README.md) · [Watch the demo](https://youtu.be/ZN2kE-pkD3c)

<a id="contents"></a>
## Contents

1. [Hardware and environment setup](#hardware-setup)
2. [Practical workflows and commands](#practical-workflows)
3. [Execution details and output formats](#execution-details)
4. [Standalone continual learning](#continual-learning)
5. [Troubleshooting](#troubleshooting)
6. [Verification and limitations](#verification)
7. [Historical technical reference](#historical-reference)

<!-- guide:setup:start -->
<a id="hardware-setup"></a>
## Hardware and environment setup

Complete the following steps when deploying RacketAI on a new computer.

The setup instructions cover both **Windows** and **macOS**.

#### 1.1 Hardware Requirements

- Arduino Nano 33 BLE Sense (original version with LSM9DS1 IMU)
- Arduino TinyML Shield
- USB data cable
- Computer with Bluetooth Low Energy (BLE) support

#### 1.2 Install Arduino IDE

Download and install Arduino IDE 2.x:

https://www.arduino.cc/en/software

#### 1.3 Install Arduino Board Package

1. Open Arduino IDE.
2. Open **Boards Manager**.
3. Search for `Arduino Mbed OS Nano Boards`.
4. Install the board package.
5. Select the target board:

   Tools → Board → Arduino Mbed OS Nano Boards → Arduino Nano 33 BLE

#### 1.4 Install Required Arduino Libraries

Open **Library Manager** in Arduino IDE and install the following libraries:

| Library | Purpose |
|---|---|
| ArduinoBLE | Bluetooth Low Energy communication |
| Harvard_TinyMLx | TinyML Shield hardware interface |

#### 1.5 Clone the Repository

```bash
git clone https://github.com/mhdhilmi27/racket-ai.git
cd racket-ai
```

All subsequent commands should be executed from the repository root unless otherwise specified.

#### 1.6 Install the Custom CppCNN Library

The firmware uses `CppCNN`, our custom C++ neural network framework for on-device training and inference.

Copy the entire `Embed/CppCNN` folder into your Arduino sketchbook's `libraries` directory.

Check the configured sketchbook location in Arduino IDE Preferences before copying the library.

##### macOS

The default Arduino library location is:

```text
~/Documents/Arduino/libraries/
```

Run:

```bash
mkdir -p ~/Documents/Arduino/libraries
cp -R Embed/CppCNN ~/Documents/Arduino/libraries/
```

##### Windows (PowerShell)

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

#### 1.7 Configure Persistent Model Storage

RacketAI stores trained model weights and normalization parameters in the Arduino's internal flash memory.

The Arduino linker script must be modified to reserve a dedicated flash memory region for persistent model storage.

##### Locate the Linker Script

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

##### Back Up the Linker Script

Before modifying the file, create a backup of the original linker script:

```text
linker_script.ld.bak
```

##### Modify the Linker Script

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

##### Flash Memory Layout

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

#### 1.8 Set Up the Python Environment

Install Python 3 if it is not already available.

Create a virtual environment in the repository root and install the required Python packages.

##### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

##### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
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

#### 1.9 Environment Setup Checklist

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

### Upload the integrated firmware to each Arduino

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

##### Find the Serial Ports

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


### Choose the correct firmware

- PC CSV recording (`racket.py collect`) requires `data_collector/firmware/firmware.ino`.
- Training, BLE aggregation, live recognition and continual learning require `Embed/ArduinoCNN/ArduinoCNN.ino`.
- Upload the integrated firmware again after completing PC CSV collection.
- Firmware upload remains an Arduino IDE operation; the launcher does not flash boards or edit linker scripts.

Run `python racket.py ports` to list ports. Close Serial Monitor before any Python operation.
Integrated firmware starts in learning mode (purple LED). Triple-click the Shield button
to cycle learning → live inference (white) → collection (off while waiting) → learning.
The BLE implementation runs in the firmware; `fl_BLE_PC.py` is the PC coordinator,
and `train_arduino_fl.py` streams each board's training samples over USB.

For PC CSV collection, double-click selects the class, single-click starts recording
after a two-second preparation period, and single-click again stops it. Perform
one stroke while the LED is yellow. This differs from integrated continual-learning collection.

See `README.md` in the repository root for practical launcher commands.

<!-- guide:setup:end -->

<a id="practical-workflows"></a>
## Practical workflows and commands

Complete the [hardware setup](#hardware-setup) once: install Arduino libraries,
reserve flash storage, and upload the appropriate firmware. The launcher runs Python
workflows; firmware upload remains in Arduino IDE.

From the repository root, create the environment once:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
Activate the environment in every terminal. Then open the interactive menu:

```bash
python racket.py
```

Or use the commands below. Replace example ports with your board's actual port
(`COM4` on Windows, for example). Close Arduino Serial Monitor and other serial
readers before running a command.

```bash
python racket.py --help
python racket.py ports
python racket.py guide setup
```

### 1. Collect recordings to the PC

Upload `data_collector/firmware/firmware.ino` first. Choose a player name:

```bash
python racket.py collect --player alen
python racket.py collect --player hilmi --port /dev/cu.usbmodem1101
```

Double-click the Shield button to select a class. Single-click to start, wait for
purple preparation to change to yellow, perform one stroke, then single-click to
stop. Each recording is saved under `data/raw/<class>/`. Ctrl+C closes the recording
and releases the port.

Inspect recordings with `Verifying/notebooks/IMU_data_visualization.ipynb` in Jupyter or VS Code.
Upload `Embed/ArduinoCNN/ArduinoCNN.ino` again before training or inference.

### 2. Prepare datasets

For solo training:

```bash
python racket.py export --mode single --players alen
```

For three-player federated training:

```bash
python racket.py export --mode federated --players alen hilmi ning
```

This exports raw windows, train/validation/test splits, initial weights and matching
normalization to `data/ingestion_data/<player>/`. Federated mode computes shared
normalization from the selected players' training splits. Export every participant
together. Exporting again replaces the selected players' dataset files.

The launcher always uses export-only mode; it does not run reference training.

### 3. Train one Arduino

Use integrated firmware in **learning mode (purple LED)**:

```bash
python racket.py train --players alen --epochs 50 --run-id solo_alen_50
python racket.py train --players alen hilmi ning --epochs 50 --run-id pooled_50 --port /dev/cu.usbmodem1101
```

Multiple players here are combined on **one board**. BLE is not required.
Use a new run ID for each experiment; omit `--run-id` for an automatic timestamp.
Outputs are saved under `federated_learning/training/results/<run-id>/on_device/`.
The existing trainer also saves the model to Arduino flash by default.

### 4. Federated learning: PC BLE and Arduino training

Each board needs integrated firmware, a unique `RacketFL_` BLE name, its own USB
port, and learning mode (purple). Enable Bluetooth. Keep only the participating
RacketFL boards powered; the coordinator discovers boards by their BLE prefix.

After exporting all three players together, start the complete run:

```bash
python racket.py fl --run-id fl3_new_50 --epochs 50 --client alen /dev/cu.usbmodem1101 --client hilmi /dev/cu.usbmodem1201 --client ning /dev/cu.usbmodem1301
```

The launcher starts **one PC BLE coordinator and three USB trainers** concurrently.
Client IDs are assigned in `--client` order: 0, 1, 2. Output is labeled by process.
Add `--quiet` to hide per-batch trainer progress. Ctrl+C stops the entire group;
a failed process also stops the others. Reset boards after an interrupted FL run,
then use a new run ID. Starting a complete run checks datasets, shared normalization,
initial weights and output-folder availability before launching processes.

Alternatively, run each component in its own activated terminal. Start the coordinator
first, then start the trainers without waiting for the coordinator to finish:

```bash
# Terminal 1: PC BLE coordinator
python racket.py fl-coordinator --devices 3 --epochs 50 --run-id fl3_manual_50

# Terminal 2: Arduino 0 / alen
python racket.py fl-client --port /dev/cu.usbmodem1101 --client-id 0 --player alen --epochs 50 --run-id fl3_manual_50

# Terminal 3: Arduino 1 / hilmi
python racket.py fl-client --port /dev/cu.usbmodem1201 --client-id 1 --player hilmi --epochs 50 --run-id fl3_manual_50

# Terminal 4: Arduino 2 / ning
python racket.py fl-client --port /dev/cu.usbmodem1301 --client-id 2 --player ning --epochs 50 --run-id fl3_manual_50
```

Use the same run ID and epochs everywhere. Arduino BLE runs inside the firmware;
it is not an additional PC process. USB carries samples; BLE exchanges weights.
Manual commands manage only their own process: stop the other terminals yourself
if one fails. Results go to `training/results/<run-id>/coordinator/` and `client_N/`.

### 5. Evaluate a saved model on recorded test data

Connect one board in learning mode:

```bash
python racket.py evaluate --run-id solo_alen_50 --model on_device --player alen
python racket.py evaluate --run-id fl3_globalnorm_50_epochs --model client_0 --player ning
python racket.py evaluate --run-id fl3_globalnorm_50_epochs --model coordinator --norm-from client_0 --player player_YunzheChen
```

Add `--port PORT` if needed or `--no-save` to print without writing a report.
The command uploads the selected weights for evaluation, prints accuracy and a
confusion matrix, and saves predictions under `federated_learning/inference/results/`.
The test player's exported dataset must already exist. Evaluation does not replace
the explicit upload-and-save step for standalone deployment.

### 6. Upload a model for live inference

Stop the BLE coordinator and close other serial connections. Keep the board purple:

```bash
python racket.py upload --run-id fl3_globalnorm_50_epochs --model client_0
python racket.py upload --run-id fl3_globalnorm_50_epochs --model coordinator --norm-from client_0
python racket.py upload --run-id solo_alen_50 --model on_device
```

For a standalone model folder:

```bash
python racket.py upload --model-dir federated_learning/training/results/solo_alen_50/on_device/trained_model --weights-file weights.bin
```

Add `--port PORT` for a specific board. The command uploads weights and matching
normalization, reads the weights back to verify them, and saves to flash. Wait for
`MODEL UPLOAD COMPLETED`. No weight-file renaming is required for saved runs.
Uploading the original model again also restores it after personalization.

### 7. Display live predictions

After uploading, triple-click the Shield button from purple to **white**:

```bash
python racket.py live
python racket.py live --port /dev/cu.usbmodem1101
```

Only readable `Stroke: ...` lines are displayed. Ctrl+C stops the terminal reader;
it does not stop recognition on the board. Triple-click the Shield button to leave
live mode. Once saved to flash, the model can recognize strokes without the PC.
After power-on, triple-click from purple to white again.

### 8. Continual learning

```bash
python racket.py guide continual
```

This prints the button procedure. With a trained model loaded, triple-click from
live mode to collection mode, collect two samples per class (eight total), then
double-click to train. After successful training and saving, the board returns to
live mode. This feature runs on the Arduino; no Python training process is needed.
See the [complete procedure](#continual-learning).

### 9. Delete a saved Arduino model

With the board in learning mode:

```bash
python racket.py erase
python racket.py erase --port /dev/cu.usbmodem1101
```

The existing erase script requires typing `DELETE`. This removes the flash model
and invalidates the active model; it does not remove firmware. Load or train a model
again before inference.

### 10. View runs and preview commands

```bash
python racket.py results
python racket.py results --run-id fl3_globalnorm_50_epochs
python racket.py upload --run-id fl3_globalnorm_50_epochs --model client_0 --dry-run
python racket.py fl --run-id preview_3p --epochs 50 --client alen COM4 --client hilmi COM5 --client ning COM6 --dry-run
```

`--dry-run` prints the underlying commands without opening hardware, running training,
validating dataset contents or writing files. Every executable launcher command
supports it. Help is available for each command, for example `python racket.py upload --help`.

The launcher uses the current Python interpreter and resolves script paths from
its location. You can also invoke it by absolute path from another directory.

Detailed explanations, original script commands, output formats, setup, troubleshooting,
and preserved reference documents are in [docs](#contents).

<a id="execution-details"></a>
## Execution workflows and implementation details

### Launcher behavior

`racket.py` uses only the Python standard library until a feature needs a dependency.
It invokes existing scripts with the same Python interpreter (`sys.executable -u`),
without shell evaluation. Children run from the repository root. Explicit filesystem
arguments are resolved relative to the caller's directory before launching children.
Model run IDs and player names are single folder names, not paths.

Run without arguments for the menu, or use a subcommand. `--help` describes each
command. `--dry-run` prints commands and performs argument validation only; it does
not check datasets, contact a board or create outputs.

### Script mapping and direct commands

These commands bypass the launcher and remain supported. Run from the repository root.

```bash
python data_collector/collect_data.py --player alen --port COM4
python federated_learning/training/export_data.py --mode single --players alen --export-only
python federated_learning/training/export_data.py --mode federated --players alen hilmi ning --export-only
python federated_learning/training/train_arduino.py --players alen --epochs 50 --run-id solo_new --port COM4
python federated_learning/training/fl_BLE_PC.py --devices 3 --epochs 50 --run-id fl_new
python federated_learning/training/train_arduino_fl.py --player alen --client-id 0 --port COM4 --epochs 50 --run-id fl_new
python federated_learning/inference/run_inference.py --run-id fl_new --model coordinator --norm-from client_0 --player ning --port COM4
python federated_learning/inference/load_trained_model.py --run-id fl_new --model client_0 --port COM4
python federated_learning/inference/live_inference.py --port COM4
python Verifying/TestArduino/delete_save_model.py --port COM4
```

Run one FL trainer for each participating board with a unique ID and port. The
example client above is only one of the three needed by that coordinator.

The exporter, solo trainer and uploader retain their previous configuration defaults
when invoked directly without arguments. The root launcher explicitly requests
players/models to avoid silently using those defaults. The old loader under
`Verifying/TestArduino` is preserved; use the copy under `federated_learning/inference`
for the new command-line arguments.

The launcher exposes existing custom FL options too:

```bash
python racket.py fl-client --data-dir /path/to/export --client-id 0 --num-clients 1 --seed 42 --quiet --port COM4 --epochs 50 --run-id custom_run
python racket.py fl-coordinator --devices 1 --epochs 50 --run-id custom_run --save /existing/folder/additional_weights.npy
python racket.py upload --model-dir /path/to/model --weights-file weights.bin --norm-dir /path/to/normalization --port COM4
```

`--num-clients` is an optional dataset shard count, not the number of boards. Leave
it at 1 for one player's entire training split per board. `--save` is an additional
coordinator export; the normal run outputs are still saved. Existing output files
are rejected by the underlying scripts.

### Data preparation and normalization

Raw recordings are stored as class-specific CSVs under `data/raw`. Player names
identify recordings. Each input window is `(200, 6)`, with accelerometer and gyroscope
channels. Classes are forehand=0, backhand=1, overhead=2, idle=3.

The exporter performs stratified 60/20/20 train/validation/test splits. Statistics
use training data only. Single mode exports each player's local mean and variance;
federated mode calculates pooled statistics, including between-player mean differences,
and writes the same global mean and variance for all selected participants. Every
participant receives identical initial model weights.

Exports include `X_*_raw.bin`, normalized `X_*.bin`, `y_*.bin`, `initial_weights.bin`,
`mean.bin`, `variance.bin`, `std.bin` and `dataset_info.txt`. Floats use little-endian
float32. Arduino training receives raw windows and normalizes on the board.

Re-export after changing recordings or participants. Exporting overwrites selected
players' ingestion files, so retain the original experiment inputs when reproducibility
is needed. Existing training results retain their own normalization files.

### Solo training

The trainer combines the selected players' training splits on one Arduino and
calculates normalization from that combined training data. It trains and evaluates
on-device, exports final weights, and saves the model to flash by default. This is
USB-only operation. No BLE coordinator is started.

### Federated training

The USB trainers send samples and collect metrics. The coordinator uses BLE for
sample-weighted FedAvg after each local epoch. The firmware in `Embed/ArduinoCNN`
handles both transports. A unique BLE name must be compiled into each board.
The current coordinator discovers the first requested number of `RacketFL_` boards;
run only one experiment nearby with only its participating boards powered.

The complete `fl` command assigns client IDs in command order, shares a single run
ID and epoch count, and verifies all selected datasets before starting. Initial
weights and normalization must be identical across participants. It rejects duplicate
players/ports and existing run folders. It starts the coordinator first, then all
trainers; scanning and training proceed concurrently.

Output readers continuously drain each process and prefix lines with its label.
If any process exits unsuccessfully, remaining children are stopped. Ctrl+C also
stops all children: the launcher sends an interrupt, waits up to ten seconds, then
terminates and finally kills children that have not exited. Interrupted hardware
may still need resetting to leave BLE synchronization state. Partial results are
kept. Always use a new run ID to retry.

Separate `fl-coordinator` and `fl-client` commands retain the original manual-terminal
workflow; they do not supervise each other. Match run IDs/epochs manually and stop
all terminals on failure. Never start multiple processes on the same USB port.

### Model selection, evaluation and deployment

Saved-run loading supports `global_weights.bin`, legacy `arduino_trained_weights.bin`,
and solo `trained_model/weights.bin`. Normalization is taken from beside the weights
unless `--norm-from` selects another participant in that run. Coordinator folders
need `--norm-from client_N`; for global-normalized training all participating clients
have identical statistics. Older locally normalized models need the corresponding
normalization profile. Do not mix files from unrelated models.

Evaluation sends a saved model and a player's held-out raw test data to the Arduino.
It reports predictions, accuracy and a confusion matrix. It does not explicitly save
the evaluated model to flash. Upload performs initialization, exact weight read-back
verification, and explicit flash saving. Use upload to deploy or restore a model.

Live display reads only `Stroke:` lines and does not upload weights or switch firmware
modes. Ctrl+C releases the terminal connection; recognition continues on the board.
Erasing flash requires typing `DELETE` in the existing erase tool.

### Outputs

| Operation | Output |
|---|---|
| Collection | `data/raw/<class>/<player>_<timestamp>.csv` |
| Export | `data/ingestion_data/<player>/` |
| Solo training | `federated_learning/training/results/<run>/on_device/` |
| FL coordinator | `federated_learning/training/results/<run>/coordinator/` |
| FL client | `federated_learning/training/results/<run>/client_N/` |
| Evaluation | `federated_learning/inference/results/<run>__<model>__<player>__<timestamp>/` |
| Deployment | Arduino flash; no new PC training run |
| Live display | Terminal only |
| Continual learning | Personalized model saved to Arduino flash |

Training folders contain metrics, model binaries and `metadata.json`. Check
`status: completed`; a folder's presence alone does not mean training succeeded.
The coordinator also saves per-round `.npy` aggregates; an aggregate saved before
an interrupted broadcast may not have reached every board. Prefer completed final
model bundles for deployment. Evaluation writes `predictions.csv` and `summary.json`.
`racket.py results` lists statuses, final weight filenames and evaluation accuracy.

<!-- guide:continual:start -->
<a id="continual-learning"></a>
## Standalone continual learning

This feature uses the integrated `Embed/ArduinoCNN` firmware and an already trained
model. It runs on the Arduino. `python racket.py guide continual` prints this guide;
it does not send a command to start training.

1. Load and save a model with `python racket.py upload --run-id YOUR_RUN --model client_0`.
2. Stop any BLE coordinator. Reset the board if a previous FL session left it busy.
3. Starting from learning mode (purple), triple-click the Shield button for live
   recognition (white). Try the current model.
4. Triple-click again to enter collection mode (LED off while waiting).
5. Hold still during automatic idle collection. The firmware stores up to two idle windows.
6. Single-click to begin forehand preparation. The class LED blinks during preparation
   and becomes solid during recording. Perform the stroke, then single-click to
   finish the recording and advance to preparation for the next available class:
   forehand (red), backhand (green), overhead (blue), then idle.
7. Repeat the class cycle to collect two examples per class, eight samples total.
   Full classes are skipped. Keep the racket mounting orientation consistent.
8. Once back in idle collection and recording has finished, double-click to start
   continual learning. The firmware checks that each class has data; its current
   minimum is one sample per class, with capacity for two. Use the complete eight-sample
   session described above for the intended workflow.
9. Wait through purple learning mode. After successful training and flash saving,
   the dataset buffer is released and the board returns to white live mode.

The board uses the existing model's normalization, performs local Adam updates,
and saves personalized weights to flash. Epochs and batch size are firmware settings
in `continual_learning.cpp`; they are not launcher arguments. Keep power connected
while training and saving.

Triple-click cycles collection → learning → live → collection. At power-on, a valid
flash model is restored but the board starts in learning mode; triple-click to enter
live recognition. Only model weights and normalization persist, not optimizer state.

If personalization is unsatisfactory, upload the original saved model again. Deleting
flash is a separate operation: `python racket.py erase`, followed by typing `DELETE`.
The normal `live` terminal reader filters out collection/training diagnostics; use
Arduino Serial Monitor for those details, closing it before running a Python serial tool.

<!-- guide:continual:end -->

<a id="troubleshooting"></a>
## Execution troubleshooting

### No Arduino, wrong port or port busy

Run `python racket.py ports`. Set `--port` explicitly when multiple boards are
connected. Close Serial Monitor, Serial Plotter, `screen`, and other Python serial
readers. `ports` lists all serial ports, including non-Arduino devices. Verify that
USB cables support data. Use the active virtual environment for launcher commands.

### ERROR_BLE_BUSY or a federated run is waiting

Stop the coordinator and every board trainer, then reset the boards. Return to
learning mode (purple). Check that every board has a unique BLE name, that only
participating boards are powered, and that Bluetooth is enabled. After an interrupted
run, use a new run ID. Starting a solo operation while a board awaits FL synchronization
can fail; the launcher does not bypass firmware synchronization.

### Complete FL launch rejects normalization

Export all selected players in one command:

```bash
python racket.py export --mode federated --players alen hilmi ning
```

The complete launcher requires identical initial weights and normalization across
clients. Mixing exports from different groups or from single mode can violate this.
The separate manual client/coordinator commands retain their existing behavior.

### Model files are missing

Run `python racket.py results`. Solo models use `--model on_device`, not coordinator.
Use a completed run. `coordinator` requires `--norm-from client_N`. Loading a run
uses final trained weights only and does not fall back to initial weights.
For a custom directory use `--model-dir`, `--weights-file`, and optionally `--norm-dir`.
The upload tool checks dimensions, finite values and nonnegative variance before
connecting. It will not report successful upload if read-back verification fails.

### Live output is quiet

Upload and save a model first. Triple-click from purple to white, then perform a
stroke. `live` only displays readable predictions; it hides startup and diagnostic
messages. Ctrl+C stops the reader, while the physical button changes firmware mode.
Use Serial Monitor separately when you need diagnostics such as `NO_SAVED_MODEL`.

### Wrong data collection behavior

PC CSV recording uses `data_collector/firmware/firmware.ino`. Standalone continual
learning collection uses `Embed/ArduinoCNN/ArduinoCNN.ino` and stores samples in RAM.
The button behavior differs; follow the guide for the firmware currently installed.

### Missing Python dependencies

Activate `.venv`, then install the root `requirements.txt`. TensorFlow and visualkeras
are only used by `Verifying/model_training/` and the reference notebook, not by the launcher workflows.
The menu and dry-run command generation use the standard library, while actual export,
training and hardware connections import their respective dependencies.

### Existing run ID or interrupted outputs

Choose a new run ID. The launcher never deletes previous results to retry. Check
`metadata.json` for completed/failed/interrupted status. Combined FL stops sibling
processes on failure; manual separate terminals need to be stopped manually.

### Saved model disappears after power-off

Check for successful flash saving before disconnecting. Follow the linker-script
instructions in [hardware setup](#hardware-setup). Recheck the reserved flash region
if the Arduino board package was upgraded or reinstalled. Flash deployment requires
the compatible integrated firmware, not the PC data collector sketch.

<a id="verification"></a>
## Launcher verification

Validation date: 2026-12-17. Platform: macOS, using the repository `.venv`.

The temporary launcher test suite checks the real Python execution paths while
replacing serial and BLE devices where hardware is required. Dataset export tests
read the existing raw recordings and write only to temporary directories. Process
supervision tests start real short-lived Python children, without hardware access.

### Final result: 36 tests passed, 0 failed

- Temporary launcher suite: **28 passed** (17.46 seconds on the final run).
- Existing inference model-loading suite: **5 passed**.
- Existing Arduino prediction/evaluation suite: **3 passed**.
- `git diff --check`: passed.
- Real serial-port listing: passed; no Arduino appeared among the available ports.

The first launcher-suite run had two failures: a link to this not-yet-created
report, and a test expectation that did not resolve macOS's `/var` → `/private/var`
alias. The report was added and the path expectation corrected; all 28 checks
passed on the next run. No failures remain in the final suite.

The temporary test script was removed after validation, as requested. Existing
repository tests remain. Their commands are:

```bash
python -B -m unittest discover -s federated_learning/inference/tests -v
python -B -m unittest discover -s Verifying/TestArduino/tests -v
```

### Coverage

All checks in the following table **passed**. A mock-device pass verifies the
Python workflow, not physical hardware behavior.

| Feature | Verification |
|---|---|
| Interactive menu | Every menu route parses and maps to the intended command; invalid choices and EOF handled |
| Command-line interface | Launcher and underlying scripts support help; README execution examples parse and dry-run |
| PC collection | Mock serial messages create a correctly labeled CSV, reject a malformed row and close the port |
| Dataset export | Real alen/hilmi/ning recordings export with shared normalization; solo export statistics match training data |
| Solo training | One complete epoch, evaluation, final model export, metadata and flash-save call with a mock device |
| FL client | Local epoch, BLE sync call, optimizer reset, evaluation, export, FL disable and connection cleanup with a mock device |
| PC BLE coordinator | Three mock BLE sessions, sample-weighted averaging, broadcasts and final model export |
| Complete FL launcher | Shared run/epochs, unique IDs, preflight data validation, duplicate rejection and normalization checks |
| Process management | Four real child processes complete; failure stops a peer; spawn failure and Ctrl+C clean up children |
| Model upload | Saved-run/custom-folder/default loading, exact verification, flash-save call and cleanup on failures |
| Evaluation | Mock predictions produce accuracy, CSV/JSON reports and close the connection |
| Live display | Raw LIVE/STROKE lines filtered; readable fragmented Stroke lines reconstructed; connection closed |
| Model deletion | Cancellation opens no connection; DELETE sends the expected packet and waits for acknowledgment |
| Results and guides | Saved status listing, unknown-run handling, setup and continual-learning guide display |
| Paths and docs | External working directory, paths with spaces, Python syntax and current-document links |

### Hardware boundary

These checks do **not** establish physical USB/BLE communication, real training
accuracy, flash persistence after power loss, recognition timing, or button-driven
continual learning. No Arduino was available for those checks. Firmware compilation
and upload were not performed. Windows commands are documented, but Windows process
handling was not executed on this macOS machine.

For hardware acceptance, follow the root README with a new one-epoch solo run,
a new one-epoch FL run, model upload/read-back, a power-cycle/live prediction check,
and a complete continual-learning session. Inspect saved run metadata and compare
predictions before undertaking long training runs. Deletion is optional and requires
explicit DELETE confirmation.

<a id="historical-reference"></a>
## Historical technical reference

The earlier detailed documents are preserved below in expandable sections so their
protocol descriptions, architecture notes and experimental results are not lost.
They describe different stages of the project and may contain obsolete commands,
paths or implementation status. Use the current sections above to operate the system.
Simulation and comparison experiments are historical reference only, not launcher features.

<a id="reference-embed-arduinocnn-live-interference-introduction-md"></a>
<details>
<summary>Arduino Live Inference and Persistent Model Storage</summary>

## Arduino Live Inference and Persistent Model Storage

### 1. Overview

The live inference module enables standalone badminton stroke recognition on the Arduino Nano 33 BLE Sense with the TinyML Shield.

After training or receiving a CNN model from the PC, the Arduino can save the model parameters into its internal flash memory and perform real-time stroke recognition without being connected to a computer.

The implementation supports four classification categories:

- Forehand
- Backhand
- Overhead
- Idle

The CNN contains 1,148 trainable parameters and accepts a 200-sample IMU window with six input channels.

### 2. File Structure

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

#### Module Responsibilities

| File | Responsibility |
|---|---|
| `ArduinoCNN.ino` | Main application, communication protocol, model initialization and mode transitions |
| `mode_manager.h/.cpp` | Button detection, operating mode switching and RGB LED control |
| `imu_buffer.h/.cpp` | IMU sampling, circular buffering, stroke detection and window extraction |
| `live_inference.h/.cpp` | Input normalization, CNN inference, classification and LED indication |
| `model_storage.h/.cpp` | Persistent model storage and restoration using internal flash memory |
| `trainer.h/.cpp` | CNN training, batch evaluation, single-sample prediction and parameter management |

### 3. Operating Modes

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

### 4. Live Inference Architecture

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

### 5. IMU Sampling and Stroke Detection

#### 5.1 Sampling Configuration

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

#### 5.2 Gyroscope Threshold Detection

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

#### 5.3 Stroke Capture

Once a potential stroke is detected:

1. Retain the previous 100 IMU samples.
2. Capture 300 samples starting from the trigger sample.
3. Search the captured post-trigger samples for the maximum gyroscope peak.
4. Extract a 200-sample window centered around the detected peak.

If the maximum peak occurs near the end of the capture period, additional samples are collected until a complete CNN input window is available.

#### 5.4 Peak-centered Window Extraction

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

#### 5.5 Rearming

After completing a stroke capture, the detector enters a rearming state.

A new stroke is accepted only after the gyroscope metric remains below the rearming threshold for the configured number of consecutive samples.

This prevents repeated detection of the same stroke.

### 6. CNN Inference

#### 6.1 Input Normalization

Before CNN inference, the extracted IMU window is normalized using the mean and variance associated with the trained model.

```text
X_norm[t, c] = (X[t, c] - mean[c]) * inv_std[c]

inv_std[c] = 1 / max(sqrt(variance[c]), epsilon)
```

The normalization statistics are calculated during training and transferred together with the model weights.

The same normalization parameters must be used during training, evaluation and live inference.

#### 6.2 CNN Architecture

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

#### 6.3 Classification and LED Indication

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

### 7. Persistent Model Storage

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

#### 7.1 Model Saving

When a model has been initialized or updated through training, it is marked as dirty.

The model can be saved:

- Automatically when switching from on-device learning to live inference.
- Explicitly through the SAVE_MODEL communication command.

After writing the model to flash, the storage implementation reads the stored record back and verifies its contents.

#### 7.2 Model Restoration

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

### 8. Required Linker Script Modification

**IMPORTANT: This step is required on every computer used to compile and upload the firmware with the current persistent model storage implementation.**

The default Arduino Mbed OS configuration provides a small internal key-value storage region. This region is insufficient for the current model record when using the default TDBStore configuration.

Therefore, an additional dedicated 32 KiB flash region must be reserved.

#### 8.1 Locate the Linker Script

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

#### 8.2 Modify the Application Flash Region

Find the following original flash configuration inside the `MEMORY` block:

```ld
FLASH (rx) : ORIGIN = 0x10000, LENGTH = 0xf0000
```

Replace it with:

```ld
FLASH (rx) : ORIGIN = 0x10000, LENGTH = 0xe6000
```

Leave the RAM configuration and the remaining linker script unchanged.

#### 8.3 Add Model Storage Symbols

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

#### 8.4 Resulting Flash Memory Layout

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

#### 8.5 Important Notes

- The linker script is located outside this Git repository.
- Cloning the repository does not automatically apply this modification.
- Each developer must modify their local Arduino board package.
- Updating or reinstalling the Arduino Mbed OS board package may overwrite the modification.
- Adding ArduinoBLE does not normally require another linker script modification.
- Re-uploading firmware may erase the stored model, depending on the upload procedure.
- The specified flash addresses must be revalidated if the board or board package configuration changes.

### 9. Standalone Operation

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

### 10. Serial Debugging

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

### 11. Configuration Summary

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

### 12. Integration Considerations

When integrating the Bluetooth federated learning implementation, the following requirements should be maintained:

- USB and BLE communication must use consistent command definitions if they share a protocol.
- SAVE_MODEL must not conflict with END_EPOCH.
- Training and live inference must not access the shared CNN instance concurrently.
- Received model weights must be associated with the correct normalization parameters.
- The model should be marked as dirty whenever its parameters are updated.
- BLE memory consumption must be considered alongside the existing CNN and IMU buffers.

### 13. Verification Status

Flash model writing and immediate read-back verification have been demonstrated successfully.

The following integration tests should also be completed:

- Model restoration after disconnecting and reconnecting power.
- Standalone inference without USB communication.
- Live stroke classification accuracy.
- Missed IMU samples during inference.
- BLE communication with persistent model storage enabled.
- Full firmware compilation and RAM usage after BLE integration.

</details>

<a id="reference-embed-cppcnn-readme-cppcnn-md"></a>
<details>
<summary>Embedded C++ CNN Framework</summary>

## Embedded C++ CNN Framework

### 1. Introduction

This project implements a lightweight convolutional neural network (CNN) framework from scratch in C++ for embedded machine learning applications.

Unlike conventional embedded machine learning frameworks that primarily focus on inference, this implementation supports both forward and backward propagation, allowing neural network training to be performed directly on resource-constrained microcontrollers.

The framework is developed as part of the RacketAI project, which investigates badminton stroke recognition using inertial measurement unit (IMU) data, with an emphasis on on-device training, federated learning and continual learning.

The implementation does not depend on external machine learning or linear algebra libraries such as TensorFlow Lite, PyTorch or Eigen. All neural network operations, gradient calculations and parameter updates are explicitly implemented in C++.

#### Design objectives

- Platform-independent implementation.
- Support for both training and inference.
- Static memory allocation.
- Low memory consumption.
- Modular neural network operations.
- Mini-batch gradient accumulation.
- External model parameter initialization.
- Efficient model parameter serialization.
- Compatibility with federated and continual learning.
- Deployment on Arduino Nano 33 BLE Sense.

### 2. Directory Structure

```text
CppCNN/
├── README.md
│
├── models/
│   ├── cnn.h
│   └── cnn.cpp
│
└── src/
    ├── model_config.h
    │
    ├── layers/
    │   ├── activation.h
    │   ├── activation.cpp
    │   ├── convolution.h
    │   ├── convolution.cpp
    │   ├── dense.h
    │   ├── dense.cpp
    │   ├── pooling.h
    │   └── pooling.cpp
    │
    ├── losses/
    │   ├── cross_entropy.h
    │   └── cross_entropy.cpp
    │
    ├── optimizers/
    │   ├── adam.h
    │   └── adam.cpp
    │
    └── training/
        ├── trainer.h
        └── trainer.cpp
```

The framework is divided into several functional modules:

| Module | Responsibility |
|---|---|
| `model_config.h` | Model dimensions, parameter offsets and hyperparameters |
| `models/` | CNN architecture, forward propagation and backward propagation |
| `layers/` | Individual neural network operations |
| `losses/` | Loss calculation and output gradients |
| `optimizers/` | Model parameter optimization |
| `training/` | External training and evaluation interfaces |

Dataset loading, experiment scheduling, communication and performance visualization are intentionally excluded from the CNN core.

### 3. Software Architecture

The framework follows a hierarchical and modular software architecture.

```text
Application
    │
    │  initialize_training()
    │  train_batch()
    │  evaluate_batch()
    │  get_model_weights()
    │  set_model_weights()
    │
    ▼
Training Interface
    │
    ├── CNN Model
    │     │
    │     ├── Convolution
    │     ├── Activation
    │     ├── Pooling
    │     └── Dense
    │
    ├── Cross-Entropy Loss
    │
    └── Adam Optimizer
```

The application interacts with the CNN through the public functions declared in `trainer.h`.

The trainer manages the training procedure, while the CNN model organizes the individual neural network layers. Each layer implements its own mathematical operations without knowledge of the complete network architecture or optimization algorithm.

This separation allows the same CNN implementation to be reused in different applications, including PC verification and embedded training.

### 4. Model Configuration

File:

```text
src/model_config.h
```

This file defines the model architecture, tensor dimensions, parameter offsets and training hyperparameters.

All major dimensions are defined using `constexpr`, allowing memory requirements and parameter positions to be determined at compile time.

Example configuration:

```cpp
constexpr int WINDOW_SIZE = 200;
constexpr int INPUT_CHANNELS = 6;
constexpr int NUM_CLASSES = 4;

constexpr int CONV_FILTERS = 16;
constexpr int CONV_KERNEL_SIZE = 10;
constexpr int CONV_STRIDE = 4;

constexpr int POOL_SIZE = 2;
constexpr int DENSE_UNITS = 8;

constexpr int BATCH_SIZE = 8;

constexpr float LEARNING_RATE = 0.001f;
constexpr float L2_REG = 0.001f;
```

Derived dimensions and parameter offsets are automatically calculated from these constants.

This approach avoids runtime memory allocation and reduces the possibility of inconsistent tensor dimensions.

The current implementation supports configurable dimensions within a fixed CNN layer sequence. Changing the network topology, such as introducing an additional convolutional layer, requires modifying the CNN model implementation.

### 5. CNN Model

Files:

```text
models/cnn.h
models/cnn.cpp
```

The `CNN` class connects the individual layer operations into a complete neural network.

#### 5.1 Current network architecture

```text
Input (200, 6)
       │
       ▼
Conv1D (16 filters, kernel=10, stride=4)
       │
       ▼
ReLU (48, 16)
       │
       ▼
Average Pooling (24, 16)
       │
       ▼
Global Max Pooling (16,)
       │
       ▼
Dense (8,)
       │
       ▼
ReLU (8,)
       │
       ▼
Dense (4,)
       │
       ▼
Output Logits
```

The network produces four output logits corresponding to the following classes:

| Label | Class |
|---|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

Softmax is calculated separately for inference or combined with cross-entropy during training.

#### 5.2 Model responsibilities

The CNN class is responsible for:

- Organizing the network architecture.
- Managing intermediate activation buffers.
- Managing intermediate gradient buffers.
- Forward propagation.
- Backward propagation.
- Local random weight initialization.
- Parameter gradient accumulation.
- Gradient scaling.
- L2 regularization.

The CNN class does not independently allocate trainable parameters or optimizer states. Instead, it receives pointers to externally allocated parameter and gradient buffers.

```cpp
CNN(
    float* weight_buffer,
    float* gradient_buffer
);
```

This allows the trainer to control parameter storage and optimizer operations.

### 6. Neural Network Layers

Files:

```text
src/layers/
```

Individual layers are implemented using independent C++ functions rather than heavyweight layer objects.

Each function receives pointers to its input, output, parameters and gradient buffers, together with the corresponding tensor dimensions.

The layer functions do not perform dynamic memory allocation.

#### 6.1 Convolution Layer

Files:

```text
convolution.h
convolution.cpp
```

Implemented operations:

```cpp
conv1d_forward();
conv1d_backward();
```

The convolution layer performs one-dimensional temporal convolution over multichannel input data.

For each output position, the convolution operation extracts a temporal window and combines information from all input channels.

The implementation directly accesses the input and kernel arrays through index calculations, avoiding the explicit construction of large convolution extraction matrices or im2col buffers.

The convolution kernel uses the following logical dimensions:

```text
(kernel_size, input_channels, output_filters)
```

During backward propagation, parameter gradients are accumulated across both temporal convolution windows and training samples.

Calculation of the gradient with respect to the input is optional. Since the first convolutional layer receives raw input features, the corresponding input gradient can be omitted to reduce computation and memory usage.

#### 6.2 Dense Layer

Files:

```text
dense.h
dense.cpp
```

Implemented operations:

```cpp
dense_forward();
dense_backward();
```

The dense layer performs a fully connected linear transformation with a bias term.

The weight matrix uses the logical dimensions:

```text
(input_dim, output_dim)
```

Backward propagation calculates:

- Weight gradients.
- Bias gradients.
- Input gradients.

Weight and bias gradients are accumulated into shared parameter gradient buffers, while intermediate input gradients are overwritten for each sample.

#### 6.3 Activation Layer

Files:

```text
activation.h
activation.cpp
```

Implemented operations:

```cpp
relu_forward();
relu_backward();
```

The rectified linear unit (ReLU) is implemented using in-place operations.

During forward propagation, negative activation values are replaced with zero.

During backward propagation, gradients associated with inactive neurons are set to zero.

The activated output is sufficient to determine the ReLU gradient. Consequently, an additional buffer for storing pre-activation values is not required.

#### 6.4 Pooling Layers

Files:

```text
pooling.h
pooling.cpp
```

Implemented operations:

```cpp
average_pool_forward();
average_pool_backward();

global_max_pool_forward();
global_max_pool_backward();
```

Average pooling reduces the temporal resolution by averaging consecutive non-overlapping input windows.

During backward propagation, each output gradient is distributed equally among the corresponding input elements.

Global max pooling extracts the maximum activation along the temporal dimension for each channel.

Only the maximum temporal index of each channel needs to be stored for backward propagation. The corresponding gradient is propagated to that position, while all other positions receive zero gradient.

### 7. Model Parameter Organization

All trainable parameters are stored in a single contiguous one-dimensional array.

The model parameters and their corresponding gradients and optimizer states use identical memory layouts.

```cpp
static float weights[NUM_PARAMS];
static float gradients[NUM_PARAMS];

static float adam_m[NUM_PARAMS];
static float adam_v[NUM_PARAMS];
```

The current model contains 1,148 trainable parameters.

#### 7.1 Parameter arrangement

| Parameter | Logical Shape | Offset | Elements |
|---|---|---:|---:|
| Conv1D weights | (10, 6, 16) | 0 | 960 |
| Conv1D biases | (16,) | 960 | 16 |
| Dense 1 weights | (16, 8) | 976 | 128 |
| Dense 1 biases | (8,) | 1104 | 8 |
| Dense 2 weights | (8, 4) | 1112 | 32 |
| Dense 2 biases | (4,) | 1144 | 4 |
| Total | | | 1,148 |

The physical memory layout is:

```text
weights[1148]

┌────────┬──────┬────────┬──────┬────────┬──────┐
│ Conv W │Conv b│  FC1 W │ FC1 b│  FC2 W │ FC2 b│
└────────┴──────┴────────┴──────┴────────┴──────┘
0       960    976     1104   1112     1144  1148
```

Each layer accesses its own parameters by receiving a pointer to the corresponding offset.

For example:

```cpp
weights + FC1_W_OFFSET
```

points to the first element of the hidden dense weight matrix.

No additional parameter copying is required.

#### 7.2 Multidimensional indexing

Although parameters are physically stored in one-dimensional arrays, their logical multidimensional structures are preserved through index calculations.

For dense weights:

```cpp
int index = i * output_dim + j;
```

For convolution weights:

```cpp
int index =
    (k * input_channels + c) * filters + f;
```

This indexing convention follows NumPy's row-major (C-order) memory layout.

#### 7.3 Advantages

The contiguous parameter representation simplifies:

- Parameter memory management.
- Gradient accumulation.
- Adam optimization.
- Parameter initialization.
- Binary serialization.
- Model transmission between devices.
- Federated model averaging.

The complete model parameter array requires only 4,592 bytes when stored using float32.

### 8. Loss Function

Files:

```text
src/losses/cross_entropy.h
src/losses/cross_entropy.cpp
```

Implemented operations:

```cpp
softmax_forward();
softmax_cross_entropy();
```

The framework uses a combined softmax and cross-entropy implementation.

The fused loss function calculates:

1. Softmax probabilities.
2. Cross-entropy loss.
3. Gradient with respect to the output logits.

The gradient of the cross-entropy loss with respect to the logits is directly calculated as the predicted probability minus the corresponding one-hot target value.

This avoids constructing the full softmax Jacobian matrix.

Numerical stability is improved by subtracting the maximum logit before calculating exponential values.

### 9. Optimizer

Files:

```text
src/optimizers/adam.h
src/optimizers/adam.cpp
```

The framework implements the Adam optimization algorithm.

The optimizer maintains two persistent state arrays:

```cpp
float adam_m[NUM_PARAMS];
float adam_v[NUM_PARAMS];
```

These arrays represent the first and second moment estimates of the parameter gradients.

The optimizer also maintains:

- Learning rate.
- Beta1 and beta2 coefficients.
- Epsilon.
- Update counter.
- Recursive beta powers for bias correction.

Because all parameters are stored in a contiguous array, Adam performs parameter updates using a single loop.

```cpp
optimizer.step(weights, gradients);
```

The optimizer is independent of the CNN architecture and does not need to distinguish convolution weights, dense weights or biases.

The beta powers are updated recursively, avoiding repeated power calculations.

The optimizer states can also be explicitly reset:

```cpp
reset_optimizer();
```

This is useful when initializing a new training session or starting a new federated learning round.

### 10. Training Interface

Files:

```text
src/training/trainer.h
src/training/trainer.cpp
```

The trainer provides the public application-level interface of the CNN framework.

#### 10.1 Model initialization

```cpp
bool initialize_training(
    bool use_external_weights = false,
    const float* initial_weights = nullptr,
    uint32_t num_params = 0,
    uint32_t seed = 42
);
```

Two initialization modes are supported.

Local random initialization:

```cpp
initialize_training();
```

External parameter initialization:

```cpp
initialize_training(
    true,
    initial_weights,
    NUM_PARAMS
);
```

Both initialization modes reset accumulated gradients and Adam optimizer states.

External initialization allows multiple devices to start training from the same global model.

#### 10.2 Batch training

```cpp
TrainingResult train_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size
);
```

The input data is arranged as:

```text
batch_data:   (B, 200, 6)
batch_labels: (B,)
```

The actual batch size may be smaller than the configured maximum batch size, allowing incomplete final batches to be processed.

The training function assumes that the input samples have already been normalized.

#### 10.3 Evaluation

```cpp
TrainingResult evaluate_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size
);
```

This function calculates classification accuracy and loss without performing backward propagation or updating model parameters.

#### 10.4 Training results

Both training and evaluation return the following structure:

```cpp
struct TrainingResult
{
    float ce_loss;
    float reg_loss;
    float total_loss;
    float accuracy;

    bool success;
};
```

The structure allows the application to monitor classification performance and detect invalid training or evaluation operations.

#### 10.5 Parameter management

Export current model parameters:

```cpp
void get_model_weights(float* output);
```

Import model parameters:

```cpp
void set_model_weights(const float* input);
```

Reset optimizer states:

```cpp
void reset_optimizer();
```

Retrieve the optimizer update counter:

```cpp
uint32_t get_optimizer_step();
```

Importing model parameters through `set_model_weights()` does not automatically reset Adam states. This allows different training strategies to control model parameters and optimizer states independently.

The caller must provide correctly sized parameter buffers.

### 11. Mini-Batch Gradient Accumulation

A key feature of this framework is its memory-efficient mini-batch training implementation.

Conventional batch-vectorized implementations may store intermediate activations and gradients for multiple samples simultaneously.

Instead, this framework processes one sample at a time and accumulates parameter gradients directly into a shared gradient buffer.

The training procedure is:

```text
Reset accumulated gradients
          │
          ▼
Process sample 1
    Forward propagation
    Calculate loss
    Backward propagation
    Accumulate gradients
          │
          ▼
Process sample 2
    Forward propagation
    Calculate loss
    Backward propagation
    Accumulate gradients
          │
          ▼
         ...
          │
          ▼
Process sample B
    Forward propagation
    Calculate loss
    Backward propagation
    Accumulate gradients
          │
          ▼
Average accumulated gradients
          │
          ▼
Add L2 regularization gradients
          │
          ▼
Perform one Adam update
```

The parameter gradient accumulation is implemented directly inside the backward functions of the trainable layers.

For example, dense weight gradients are accumulated using:

```cpp
dW[index] += x[i] * dy[j];
```

Convolution weight gradients are accumulated using:

```cpp
dW[w_index] += x[x_index] * g;
```

After processing the complete mini-batch:

```cpp
model.scale_gradients(1.0f / batch_size);

model.add_regularization_gradients(L2_REG);

optimizer.step(weights, gradients);
```

This is mathematically equivalent to averaging the individual sample gradients when model parameters remain fixed throughout the batch.

Only one Adam update is performed per mini-batch.

Intermediate activation and input-gradient buffers are reused between samples, substantially reducing memory consumption compared with storing the complete batch's intermediate tensors.

### 12. L2 Regularization

L2 regularization is implemented inside the CNN model.

The regularization loss is calculated from the convolution and dense kernel weights.

Bias parameters are excluded from regularization.

The total training objective consists of:

```text
Total loss = Mean cross-entropy loss + L2 regularization loss
```

The regularization gradient is added after averaging the accumulated sample gradients and before the Adam update.

Consequently, regularization is applied once per mini-batch.

### 13. Memory Management

The implementation avoids dynamic memory allocation in the CNN core.

All major arrays have sizes determined at compile time.

#### 13.1 Persistent memory

Persistent buffers include:

- Model parameters.
- Accumulated parameter gradients.
- Adam first moments.
- Adam second moments.
- Intermediate activation buffers.
- Intermediate backward propagation buffers.
- Global max pooling indices.

#### 13.2 Memory lifetime

| Buffer | Lifetime |
|---|---|
| Model weights | Across training batches |
| Parameter gradients | One mini-batch |
| Adam first moments | Across training batches |
| Adam second moments | Across training batches |
| Intermediate activations | One sample |
| Intermediate input gradients | One sample |
| Input batch | Until batch processing completes |

The input sample is accessed through a pointer rather than copied into an additional internal buffer. It must remain valid until its corresponding backward propagation is completed.

#### 13.3 Estimated numerical memory requirement

For the current network configuration:

| Component | Memory |
|---|---:|
| Model parameters | 4,592 bytes |
| Parameter gradients | 4,592 bytes |
| Adam first moments | 4,592 bytes |
| Adam second moments | 4,592 bytes |
| Forward activation buffers and pooling indices | 4,752 bytes |
| Backward propagation buffers | 4,704 bytes |
| Softmax and loss working arrays | 32 bytes |
| Total CNN numerical buffers | 27,856 bytes |
| Input batch, batch size 8 | 38,400 bytes |
| Batch labels | 8 bytes |
| Total numerical buffers including input batch | 66,264 bytes |

The total estimated numerical buffer requirement is approximately 64.7 KiB.

This estimate excludes scalar variables, pointers, alignment, function call stacks, operating system memory and communication libraries.

Actual embedded memory consumption must be measured after compiling the firmware.

### 14. Computational Complexity

The principal computational cost comes from the convolutional layer.

For the current network configuration:

| Layer | Inference MACs |
|---|---:|
| Conv1D | 46,080 |
| Hidden dense layer | 128 |
| Output dense layer | 32 |
| Total | 46,240 |

The MAC count covers convolution and dense multiply-accumulate operations for one input sample.

It excludes activation functions, pooling, bias addition, softmax, normalization and optimizer operations.

Training requires additional computation for backward propagation, gradient accumulation, regularization and Adam updates.

### 15. Platform Independence

The CNN core is independent of hardware-specific interfaces.

It does not directly depend on:

- Arduino libraries.
- Bluetooth communication.
- USB serial communication.
- IMU drivers.
- Operating system-specific interfaces.
- External neural network libraries.

Hardware-specific operations are handled by the application layer.

```text
                 C++ CNN Core
                      │
          ┌───────────┴───────────┐
          │                       │
    PC Verification       Arduino Application
          │                       │
    Binary datasets         IMU measurements
    CMake executable        USB / BLE packets
    CSV logging             Embedded training
```

This design allows the mathematical implementation to be verified on a PC before being deployed to an embedded device.

The same CNN source files are intended to be reused without duplicating the neural network implementation.

### 16. Federated Learning Support

The framework is designed to support federated learning through external parameter initialization and model parameter exchange.

A central server can initialize a global model and distribute the same parameter vector to multiple embedded devices.

Each device independently performs local training using its own dataset.

After local training, the updated model parameters are returned to the server.

```text
              Global Model
                   │
          ┌────────┼────────┐
          │        │        │
       Client A Client B Client C
          │        │        │
       Training Training Training
          │        │        │
          └────────┼────────┘
                   │
          Federated Averaging
                   │
          Updated Global Model
```

Since all model parameters are stored in a contiguous array, federated averaging can be performed directly on the flattened parameter vectors.

Only the model parameters need to be exchanged for conventional FedAvg. Parameter gradients and Adam moment estimates can remain local.

The server may also distribute shared normalization mean and variance parameters so that all devices operate in the same normalized feature space.

Federated aggregation and communication are handled outside the CNN core.

### 17. Continual Learning Support

The framework also supports sequential training without reinitializing the model.

Model parameters and Adam optimizer states persist across calls to `train_batch()`.

Consequently, a device can receive new batches of training data and continue updating its existing model.

```cpp
initialize_training();

// Initial training
train_batch(batch_1, labels_1, batch_size);
train_batch(batch_2, labels_2, batch_size);

// Additional training data
train_batch(batch_3, labels_3, batch_size);
```

This provides the basic training mechanism required for continual learning.

However, strategies for mitigating catastrophic forgetting, such as replay buffers or additional regularization methods, are not currently implemented.

### 18. PC Verification

The framework has been functionally verified on a PC using the existing Python CNN implementation as a reference.

The verification module is located at:

```text
Verifying/TestC/
```

Both implementations were trained using the same network architecture, training dataset, normalization parameters and initial model parameters.

The comparison experiment demonstrated closely matching:

- Training cross-entropy loss.
- L2 regularization loss.
- Total training loss.
- Training accuracy.
- Validation cross-entropy loss.
- Validation accuracy.

Both implementations achieved approximately 100% training accuracy and 99% validation accuracy in the current pooled dataset experiment.

These results provide strong evidence of consistent end-to-end training behavior between the Python and C++ implementations.

Detailed instructions for reproducing the verification experiment are available in:

```text
Verifying/TestC/README.md
```

The convergence experiment does not constitute a complete element-wise numerical gradient verification or an evaluation of generalization to unseen players.

### 19. Future Development

The next development stage focuses on deploying the verified CNN framework to Arduino Nano 33 BLE Sense.

Planned additional modules include:

```text
src/
└── preprocessing/
    ├── normalization.h
    └── normalization.cpp
```

The normalization module will perform in-place Z-normalization using externally supplied channel-wise mean and variance parameters.

The Arduino application will receive raw training batches sequentially from the PC, perform normalization and local training, and return training results.

The PC will remain responsible for dataset management, batch scheduling, experiment logging and federated aggregation.


### 20. Summary

The embedded C++ CNN framework provides a lightweight and trainable neural network implementation designed for resource-constrained devices.

Its modular architecture, contiguous parameter representation, static memory allocation and sample-wise gradient accumulation make it suitable for investigating on-device learning.

The successful PC convergence experiment establishes a verified functional foundation for subsequent Arduino deployment, federated learning and continual learning experiments.

</details>

<a id="reference-readme-md"></a>
<details>
<summary>RacketAI</summary>

## RacketAI

RacketAI recognizes badminton strokes from IMU data (3-axis accelerometer and gyroscope) on an **Arduino Nano 33 BLE Sense**. A small CNN is trained **on the Arduino itself** with **federated learning**: every board trains on its own player's data, and a PC averages the boards' models over **Bluetooth (BLE)** after each epoch. Only model weights are shared during federated aggregation, never the raw training data.

The model classifies 4 classes: `forehand`, `backhand`, `overhead` and `idle`.

```
 Board 1 (player A) ──USB: training data──┐
 Board 2 (player B) ──USB: training data──┤  PC
       ▲                                 │
       └──── BLE: FedAvg global model ───┘
```

To collect new recordings, see [data_collector/README.md](#reference-data-collector-readme-md).

---

### 1. Environment Setup

Complete the following steps when deploying RacketAI on a new computer.

The setup instructions cover both **Windows** and **macOS**.

#### 1.1 Hardware Requirements

- Arduino Nano 33 BLE Sense (original version with LSM9DS1 IMU)
- Arduino TinyML Shield
- USB data cable
- Computer with Bluetooth Low Energy (BLE) support

#### 1.2 Install Arduino IDE

Download and install Arduino IDE 2.x:

https://www.arduino.cc/en/software

#### 1.3 Install Arduino Board Package

1. Open Arduino IDE.
2. Open **Boards Manager**.
3. Search for `Arduino Mbed OS Nano Boards`.
4. Install the board package.
5. Select the target board:

   Tools → Board → Arduino Mbed OS Nano Boards → Arduino Nano 33 BLE

#### 1.4 Install Required Arduino Libraries

Open **Library Manager** in Arduino IDE and install the following libraries:

| Library | Purpose |
|---|---|
| ArduinoBLE | Bluetooth Low Energy communication |
| Harvard_TinyMLx | TinyML Shield hardware interface |

#### 1.5 Clone the Repository

```bash
git clone https://github.com/mhdhilmi27/racket-ai.git
cd racket-ai
```

All subsequent commands should be executed from the repository root unless otherwise specified.

#### 1.6 Install the Custom CppCNN Library

The firmware uses `CppCNN`, our custom C++ neural network framework for on-device training and inference.

Copy the entire `Embed/CppCNN` folder into your Arduino sketchbook's `libraries` directory.

Check the configured sketchbook location in Arduino IDE Preferences before copying the library.

##### macOS

The default Arduino library location is:

```text
~/Documents/Arduino/libraries/
```

Run:

```bash
mkdir -p ~/Documents/Arduino/libraries
cp -R Embed/CppCNN ~/Documents/Arduino/libraries/
```

##### Windows (PowerShell)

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

#### 1.7 Configure Persistent Model Storage

RacketAI stores trained model weights and normalization parameters in the Arduino's internal flash memory.

The Arduino linker script must be modified to reserve a dedicated flash memory region for persistent model storage.

##### Locate the Linker Script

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

##### Back Up the Linker Script

Before modifying the file, create a backup of the original linker script:

```text
linker_script.ld.bak
```

##### Modify the Linker Script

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

##### Flash Memory Layout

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

#### 1.8 Set Up the Python Environment

Install Python 3 if it is not already available.

Create a virtual environment in the repository root and install the required Python packages.

##### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

##### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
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

#### 1.9 Environment Setup Checklist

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

### 2. How to Run Federated Learning

Complete the environment setup in Section 1 before proceeding.

#### 2.1 Upload the Firmware to Each Arduino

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

##### Find the Serial Ports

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

#### 2.2 Start the PC Coordinator (BLE FedAvg)

Start the coordinator first. It waits until all boards are found.

Make sure Bluetooth is enabled on the computer.

```bash
python federated_learning/training/fl_BLE_PC.py --devices <NUMBER_OF_BOARDS> --epochs <EPOCHS> --run-id <RUN_NAME>
```

Example with 2 boards and 50 epochs:

```bash
python federated_learning/training/fl_BLE_PC.py --devices 2 --epochs 50 --run-id alen_hilmi_50_epochs
```

#### 2.3 Start Training on Each Arduino

Open one terminal per board and activate the Python virtual environment in each terminal.

```bash
python federated_learning/training/train_arduino_fl.py --port <PORT> --client-id <ID> --player <PLAYER> --epochs <EPOCHS> --run-id <RUN_NAME>
```

##### macOS Example

Terminal 2: board 1 trains on `hilmi`.

```bash
python federated_learning/training/train_arduino_fl.py --port /dev/cu.usbmodem1101 --client-id 0 --player hilmi --epochs 50 --run-id alen_hilmi_50_epochs
```

Terminal 3: board 2 trains on `alen`.

```bash
python federated_learning/training/train_arduino_fl.py --port /dev/cu.usbmodem1201 --client-id 1 --player alen --epochs 50 --run-id alen_hilmi_50_epochs
```

##### Windows Example

Terminal 2: board 1 trains on `hilmi`.

```powershell
python federated_learning/training/train_arduino_fl.py --port COM3 --client-id 0 --player hilmi --epochs 50 --run-id alen_hilmi_50_epochs
```

Terminal 3: board 2 trains on `alen`.

```powershell
python federated_learning/training/train_arduino_fl.py --port COM4 --client-id 1 --player alen --epochs 50 --run-id alen_hilmi_50_epochs
```

Replace the example serial ports with the actual ports assigned to your boards.

##### Training Rules

- `--epochs` and `--run-id` must be the **same** for the coordinator and every board.
- Every board needs its own `--client-id` (0, 1, 2, …) and `--port`.
- Every board needs its own unique BLE device name.
- `--player` is a folder in `data/ingestion_data/` (`hilmi`, `alen`, `ning`, `player_YunzheChen`).
- Use a **new** `--run-id` for every experiment. Existing results are never overwritten.

When a board finishes, it prints its test accuracy and the total time.

#### 2.4 Results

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

### 3. Test the Model on the Arduino (Inference)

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

More detail: [federated_learning/readme.md](#reference-federated-learning-readme-md).

</details>

<a id="reference-userinstruction-md"></a>
<details>
<summary>RacketAI – Arduino Operating Modes</summary>

## RacketAI – Arduino Operating Modes

### 1. Overview

RacketAI supports three operating modes on the Arduino Nano 33 BLE Sense:

- Data Collection
- On-device Learning
- Live Inference

The firmware uses the custom CppCNN framework to perform CNN training and inference directly on the Arduino.

Users can train their own models, deploy existing pre-trained models, recognize badminton strokes in real time, and personalize their models through continual learning (CL).

Once a trained model has been saved in the Arduino's internal flash memory, live inference, data collection and continual learning can operate independently without a PC or Bluetooth connection.

For environment setup, Arduino library installation, linker script configuration and firmware installation, see the [main README](#practical-workflows).

---

### 2. Getting Started

Before using Live Inference or Continual Learning, a trained CNN model must be available on the Arduino.

RacketAI provides three approaches to obtaining an initial trained model.

| Approach | Required scripts | Description |
|---|---|---|
| Solo on-device training | `export_data.py`, `train_arduino.py` | Train a CNN independently on one Arduino |
| Federated learning | `export_data.py`, `train_arduino_fl.py`, `fl_BLE_PC.py` | Train a shared CNN using multiple Arduino boards |
| Load a pre-trained model | `load_trained_model.py` | Skip dataset preparation and initial training |

#### 2.1 Export the Training Data

Before performing solo on-device training or federated learning, prepare and export the IMU dataset using:

```bash
python export_data.py
```

Run the command from the script's containing directory.

If you want to collect your own badminton stroke recordings, see [data_collector/README.md](#reference-data-collector-readme-md).

The dataset export procedure prepares:

- IMU observation windows with dimensions (200, 6).
- Training, validation and test datasets.
- Corresponding class labels.
- Normalization mean and variance.
- Initial CNN weights.

For solo training, prepare the dataset for the selected player or players.

For federated learning, prepare the individual datasets for all participating players.

The Arduino receives raw IMU windows through USB and performs normalization internally using the exported normalization parameters.

Re-export the datasets whenever the original recordings or dataset configuration changes.

> If you only want to use an existing pre-trained model, skip this step and proceed directly to Section 2.4.

#### 2.2 Solo On-device Training

If you want to train your own model using a single Arduino, first export the training data using `export_data.py`, then use:

```text
train_arduino.py
```

The PC transfers training samples to the Arduino through USB serial communication.

The Arduino performs:

- Data normalization.
- CNN forward propagation.
- Loss calculation.
- CNN backward propagation.
- Adam optimization.
- Model evaluation.

All CNN training computations are performed on the Arduino itself.

Bluetooth and a federated learning coordinator are not required for solo training.

#### 2.3 Federated Learning

If you want to train a shared model using multiple Arduino boards, first export the training datasets using `export_data.py`.

Then use:

```text
train_arduino_fl.py
```

Together with the BLE coordinator:

```text
fl_BLE_PC.py
```

Each Arduino trains the CNN using its own player's training data.

After each epoch, the Arduino boards exchange model weights with the PC coordinator through Bluetooth Low Energy (BLE).

The coordinator performs federated averaging (FedAvg) and distributes the updated global model to the boards.

Each Arduino then continues training from the aggregated global model.

Only model weights are exchanged during federated aggregation, not the raw training datasets.

For detailed federated learning commands and instructions, see the [main README](#practical-workflows).

#### 2.4 Load a Pre-trained Model (Skip Initial Training)

If you do not want to train a model on the Arduino yourself or perform federated learning, you can directly deploy an existing pre-trained model using:

```text
load_trained_model.py
```

This is the recommended approach for users who simply want to:

- Try real-time badminton stroke recognition.
- Use the Arduino independently without a PC.
- Personalize an existing model through continual learning.

When using a pre-trained model, the following steps are not required:

- Collecting the initial training dataset.
- Running `export_data.py`.
- Running `train_arduino.py`.
- Running `train_arduino_fl.py`.
- Running `fl_BLE_PC.py`.

A pre-trained model can directly serve as the starting point for Live Inference and Continual Learning.

#### 2.5 Model Preparation Workflow

```text
                  Start
                    |
                    v
       Do you have a trained model?
              /            \
            Yes             No
             |               |
             |               v
             |      Prepare IMU dataset
             |               |
             |               v
             |        export_data.py
             |               |
             |        ┌──────┴──────┐
             |        |             |
             |       Solo          FL
             |        |             |
             v        v             v
load_trained_model.py |    train_arduino_fl.py
             |        |    fl_BLE_PC.py
             |   train_arduino.py   |
             |        |             |
             └────────┴─────────────┘
                      |
                      v
               Trained CNN model
                      |
                      v
              Save model into flash
                      |
                      v
               Live Inference
                      |
                      v
          Optional Continual Learning
```

---

### 3. Operating Modes

#### 3.1 Mode Overview

The current operating mode is indicated by the RGB LED on the Arduino.

| Mode | Name | RGB LED | Purpose |
|---|---|---|---|
| 1 | Data Collection | Off when waiting | Collect personal training samples for continual learning |
| 2 | On-device Learning | Purple | USB training, federated learning and model management |
| 3 | Live Inference | White when waiting | Real-time badminton stroke recognition |

The default operating mode after powering on or resetting the Arduino is On-device Learning.

#### 3.2 Switch Between Modes

Quickly press the button on the TinyML Shield three times to switch to the next operating mode.

```text
     ┌───────────────────────────────┐
     │                               │
     ▼                               │
Data Collection                      │
     │                               │
     │ Triple-click                  │
     ▼                               │
On-device Learning                   │
     │                               │
     │ Triple-click                  │
     ▼                               │
Live Inference                       │
     │                               │
     └──────── Triple-click ─────────┘
```

#### 3.3 Button Operations

| Button operation | Operating mode | Function |
|---|---|---|
| Single-click | Data Collection | Control training sample collection |
| Double-click | Data Collection | Start continual learning |
| Triple-click | All modes | Switch operating mode |

Perform consecutive button presses quickly when switching modes or starting continual learning.

A trained model must be available before entering Live Inference or performing Continual Learning.

---

### 4. Mode 2 – On-device Learning

**RGB LED: Purple**

On-device Learning is the default operating mode when the Arduino starts.

In this mode, the Arduino communicates with the PC through USB serial communication.

The following operations are supported:

- Solo on-device training.
- Federated learning.
- Model evaluation.
- Model weight export.
- Loading trained models.
- Saving trained models.
- Deleting saved models.

#### 4.1 PC-side Scripts

| Script | Purpose |
|---|---|
| `export_data.py` | Prepare and export training datasets |
| `train_arduino.py` | Train a CNN independently on one Arduino |
| `train_arduino_fl.py` | Perform on-device federated learning |
| `fl_BLE_PC.py` | Coordinate federated averaging over BLE |
| `load_trained_model.py` | Load an existing trained model |
| `delete_save_model.py` | Delete the model saved in flash memory |
| `evaluate_arduino.py` | Evaluate a model using an existing dataset |

#### 4.2 Prepare the Arduino and Python Environment

Before running the Arduino communication scripts:

1. Connect the Arduino to the computer through USB.
2. Ensure the Arduino is in On-device Learning mode (purple LED).
3. Close Arduino Serial Monitor.
4. Activate the Python virtual environment.

Activate the virtual environment from the repository root.

**macOS:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

Run each Python script from its containing directory or provide its repository-relative path.

#### 4.3 Solo On-device Training

To train a model on one Arduino without federated learning:

1. Prepare the required IMU dataset.
2. Run `export_data.py`.
3. Connect the Arduino through USB.
4. Ensure the Arduino is in On-device Learning mode.
5. Run `train_arduino.py` with the required training arguments.

The PC is responsible for:

- Loading the exported IMU dataset.
- Sending training and evaluation batches.
- Receiving training metrics.
- Exporting trained model parameters.

The Arduino is responsible for:

- Normalizing received IMU samples.
- Executing CNN forward propagation.
- Calculating training loss.
- Executing CNN backward propagation.
- Updating the CNN parameters.
- Evaluating the trained model.

The model is trained locally on one Arduino without model aggregation or BLE communication.

#### 4.4 Federated Learning

To train a global model using multiple Arduino boards:

1. Prepare the required player datasets.
2. Run `export_data.py`.
3. Connect the Arduino boards through USB.
4. Ensure every board is in On-device Learning mode.
5. Start `fl_BLE_PC.py`.
6. Start `train_arduino_fl.py` for each participating board.
7. Wait until the training sessions have completed.

Each board must have a unique BLE device name.

The boards perform local training independently and exchange model weights with the PC coordinator after each epoch.

For detailed commands and training instructions, see the [main README](#practical-workflows).

#### 4.5 Load a Pre-trained Model

If you do not want to perform the initial model training yourself, use `load_trained_model.py` to directly deploy an existing trained model.

No dataset export or initial training is required.

The model-loading script expects three binary files:

```text
weights.bin
mean.bin
variance.bin
```

| File | Description |
|---|---|
| `weights.bin` | Trained CNN weights |
| `mean.bin` | Normalization mean of the six IMU channels |
| `variance.bin` | Normalization variance of the six IMU channels |

The expected filenames are defined in `load_trained_model.py`:

```python
WEIGHTS_FILE = "weights.bin"
MEAN_FILE = "mean.bin"
VARIANCE_FILE = "variance.bin"
```

If you want to deploy a global model obtained through federated learning, copy and rename `global_weights.bin` to `weights.bin`.

The model weights and normalization parameters must correspond to the same trained model.

##### Deployment Procedure

1. Prepare the three required model files.
2. Connect the Arduino to the computer through USB.
3. Enter On-device Learning mode (purple LED).
4. Close Arduino Serial Monitor.
5. Activate the Python virtual environment.
6. Run `load_trained_model.py`.
7. Verify that the model has been successfully loaded and saved.
8. Triple-click the TinyML Shield button to enter Live Inference mode.

Once the model has been saved in flash memory, the Arduino can operate independently.

The user can now perform live badminton stroke recognition and personalize the model through continual learning.

The same script can be used to restore the original model after continual learning.

#### 4.6 Evaluate a Model

Use `evaluate_arduino.py` to evaluate a CNN model on the Arduino using an existing labeled dataset.

Unlike Live Inference, this procedure uses previously collected IMU samples to evaluate model performance.

#### 4.7 Delete a Saved Model

Use `delete_save_model.py` to delete the model stored in the Arduino's internal flash memory.

1. Connect the Arduino to the computer through USB.
2. Enter On-device Learning mode (purple LED).
3. Close Arduino Serial Monitor.
4. Activate the Python virtual environment.
5. Run `delete_save_model.py`.
6. Restart the Arduino to verify that the saved model has been removed.

Deleting the saved model does not remove the Arduino firmware.

A new model must be loaded or trained before Live Inference or Continual Learning can be used.

---

### 5. Mode 3 – Live Inference

**RGB LED: White when waiting for a stroke**

Live Inference mode performs real-time badminton stroke recognition directly on the Arduino.

Once a valid model is available, no PC connection, USB data communication or BLE connection is required.

The Arduino only requires a suitable power supply.

#### 5.1 Start Live Inference

1. Ensure that a trained model has been loaded or saved on the Arduino.
2. Power on the Arduino.
3. Wait until the purple LED appears.
4. Quickly press the TinyML Shield button three times.
5. Wait until the LED turns white.
6. Hold the racket with the Arduino attached and perform badminton strokes.

The Arduino automatically detects strokes, performs CNN inference and displays classification results using the RGB LED.

#### 5.2 Supported Stroke Classes

The CNN classifies four different classes:

| Class ID | Class |
|---|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

After recognizing a stroke, the RGB LED temporarily displays the color associated with the predicted class.

The LED then returns to white, indicating that the Arduino is waiting for the next stroke.

The classification colors, confidence threshold and LED display duration are configured in `live_inference.cpp`.

#### 5.3 IMU Configuration

| Parameter | Value |
|---|---|
| IMU | LSM9DS1 |
| Sampling frequency | 100 Hz |
| Accelerometer channels | 3 |
| Gyroscope channels | 3 |
| Total input channels | 6 |
| Window duration | 2 seconds |
| Samples per window | 200 |
| CNN input shape | (200, 6) |

Each IMU sample contains six channels:

```text
ax, ay, az, gx, gy, gz
```

#### 5.4 Live Inference Pipeline

```text
Continuous IMU sampling
          |
          v
Gyroscope threshold detection
          |
          v
Capture pre-trigger and post-trigger samples
          |
          v
Find maximum gyroscope peak
          |
          v
Extract centered 200-sample window
          |
          v
Normalize IMU data
          |
          v
CNN forward propagation
          |
          v
Calculate class probabilities
          |
          v
Display predicted class using RGB LED
```

The Arduino continuously samples the accelerometer and gyroscope using a background IMU sampling thread.

When a stroke is detected, the Arduino captures the required IMU samples before and after the trigger.

The maximum gyroscope peak is used to align the 200-sample observation window with the stroke.

Before CNN inference, each IMU channel is normalized using the mean and variance associated with the currently loaded model.

The normalized observation window is passed through the CNN to calculate the probabilities of the four classes.

#### 5.5 Stop Live Inference

Quickly press the TinyML Shield button three times.

The Arduino switches to Data Collection mode.

---

### 6. Mode 1 – Data Collection

**RGB LED: Off when waiting**

Data Collection mode collects new labeled IMU samples directly on the Arduino for standalone continual learning.

Unlike the original PC-based data collection procedure, the collected samples are stored locally in the Arduino's memory.

A PC or Bluetooth connection is not required.

#### 6.1 Enter Data Collection Mode

Starting from Live Inference mode:

1. Quickly press the TinyML Shield button three times.
2. Check that the white LED turns off.
3. The Arduino is now in Data Collection mode.

#### 6.2 Training Dataset

Each continual learning session collects two training samples from each of the four classes.

| Class ID | Class | Number of samples |
|---|---|---:|
| 0 | Forehand | 2 |
| 1 | Backhand | 2 |
| 2 | Overhead | 2 |
| 3 | Idle | 2 |
| | **Total** | **8** |

Each training sample contains a 2-second IMU observation window sampled at 100 Hz.

The complete local training dataset has the following dimensions:

```text
Training data:   (8, 200, 6)
Training labels: (8,)
```

Where:

- 8 is the number of training samples.
- 200 is the number of time steps per sample.
- 6 is the number of IMU channels.

The dataset contains an equal number of samples from each class to provide balanced local training data.

#### 6.3 Collect Training Samples

Use single-click operations on the TinyML Shield button to control data collection.

Follow the class-selection and recording LED indications provided by the firmware.

Collect the following samples:

1. Two forehand samples.
2. Two backhand samples.
3. Two overhead samples.
4. Two idle samples.

For each stroke sample:

1. Prepare for the selected stroke.
2. Wait for the recording preparation period.
3. Perform the corresponding badminton stroke.
4. Allow the Arduino to complete sample acquisition.
5. Repeat until two valid samples have been collected for the class.

For idle samples, hold the racket still or perform representative non-stroke movements.

Maintain the same Arduino mounting orientation used during live inference.

#### 6.4 Start Continual Learning

After collecting all eight training samples:

1. Wait until the current recording operation finishes.
2. Double-click the TinyML Shield button.
3. The RGB LED turns purple.
4. The Arduino starts continual learning.

The collected dataset remains in the Arduino's memory until training and model saving have completed successfully.

---

### 7. Continual Learning (CL)

#### 7.1 Overview

Continual Learning allows a player to personalize an existing CNN using newly collected IMU data.

Different players may have different stroke patterns, movement speeds, techniques and racket orientations.

An existing trained model provides the starting point for personalization.

The initial model can be obtained through:

- Solo on-device training.
- Federated learning.
- Loading a pre-trained model.

Continual learning adapts the existing model to an individual player without requiring the original training dataset or a PC connection.

```text
Existing trained model
          |
          v
Save model into Arduino flash
          |
          v
Live Inference
          |
          | Triple-click
          v
Data Collection
          |
          | Collect 8 personal training samples
          |
          | Double-click
          v
Continual Learning
          |
          v
Save personalized model into flash
          |
          v
Live Inference with personalized model
```

#### 7.2 Prerequisites

Before starting continual learning:

- A trained CNN model must already be available.
- The Arduino must be in Data Collection mode.
- Collect two samples from each of the four classes.
- Allow the current recording operation to finish.

Continual learning updates an existing trained model instead of initializing a new randomly generated model.

If you do not have a trained model, use `load_trained_model.py` to deploy a pre-trained model without performing initial training yourself.

#### 7.3 Training Configuration

| Parameter | Value |
|---|---|
| Number of classes | 4 |
| Samples per class | 2 |
| Total training samples | 8 |
| Training dataset shape | (8, 200, 6) |
| Training label shape | (8,) |
| IMU sampling frequency | 100 Hz |
| Window duration | 2 seconds |
| Training epochs per CL session | Configured in `continual_learning.cpp` |
| Batch size | Defined by the firmware |
| Optimizer | Adam |
| Initial model weights | Existing model weights |
| Normalization | Existing model mean and variance |
| Training platform | Arduino Nano 33 BLE Sense |
| PC connection required | No |
| BLE connection required | No |
| Automatic model saving | Yes |

The complete training process is executed on the Arduino.

The number of training epochs is predefined in the continual learning implementation.

Users do not need to configure training epochs or other training parameters when starting a standalone CL session.

#### 7.4 How to Perform Continual Learning

1. Ensure that a trained model is available.

2. If necessary, use `load_trained_model.py` to load an existing pre-trained model.

3. Power on the Arduino.

4. Triple-click the TinyML Shield button to enter Live Inference mode.

5. Test the existing model by performing several badminton strokes.

6. Triple-click again to enter Data Collection mode.

7. Collect eight labeled training samples:
   - Two forehand samples.
   - Two backhand samples.
   - Two overhead samples.
   - Two idle samples.

8. Wait until the current recording operation finishes.

9. Double-click the TinyML Shield button.

10. The Arduino temporarily enters On-device Learning mode and the RGB LED turns purple.

11. Wait until training and model saving have completed.

12. After successful training, the Arduino automatically enters Live Inference mode.

13. The RGB LED turns white.

14. Test the personalized model by performing badminton strokes again.

No Python script is required during standalone continual learning.

#### 7.5 Continual Learning Pipeline

```text
Collect 8 labeled IMU samples
          |
          v
Validate local training dataset
          |
          v
Stop IMU data acquisition
          |
          v
Reuse the existing CNN model
          |
          v
Normalize collected training samples
          |
          v
┌─────────────────────────────┐
│ CNN forward propagation     │
│             |               │
│             v               │
│ Calculate training loss     │
│             |               │
│             v               │
│ CNN backward propagation    │
│             |               │
│             v               │
│ Update weights using Adam   │
└─────────────────────────────┘
          |
          | Repeat for configured epochs
          v
Save updated model into flash
          |
          v
Clear collected training samples
          |
          v
Start Live Inference
```

The existing model weights, current optimizer state and normalization parameters are reused during continual learning.

The normalization parameters are not recalculated from the eight newly collected training samples.

Instead, the local training data is normalized using the mean and variance associated with the existing model.

The CNN parameters are updated through forward propagation, backward propagation and Adam optimization.

After training, the updated model weights and existing normalization parameters are saved into internal flash memory.

The collected dataset is cleared only after both training and model saving have completed successfully.

#### 7.6 Repeat Continual Learning

Continual learning can be performed multiple times.

After testing the personalized model:

1. Triple-click to return to Data Collection mode.
2. Collect another eight training samples.
3. Double-click to start another training session.
4. Wait for training and model saving to complete.
5. Test the updated model in Live Inference mode.

Each successful session continues training from the currently available personalized model.

```text
Initial trained model
          |
          v
CL Session 1
8 new training samples
          |
          v
Personalized model 1
          |
          v
CL Session 2
8 new training samples
          |
          v
Personalized model 2
          |
          v
         ...
```

#### 7.7 Recommendations

- Collect all eight training samples for each session.
- Maintain a consistent Arduino mounting orientation.
- Collect representative examples of normal badminton strokes.
- Avoid incorrect class labels.
- Include representative idle movements.
- Test the personalized model after each session.
- Keep a copy of the original trained model on the PC.

Continual learning may improve recognition accuracy for an individual player.

However, excessive personalization using a small dataset may reduce the model's ability to recognize other players' strokes.

The original trained model can be restored using `load_trained_model.py`.

---

### 8. Persistent Model Storage

#### 8.1 Overview

RacketAI stores trained CNN models in the Arduino's internal flash memory.

The stored model contains:

- CNN weights.
- Normalization mean.
- Normalization variance.
- Model metadata.
- CRC32 checksum.

A dedicated 32 KiB flash memory region is reserved for persistent model storage.

| Parameter | Value |
|---|---|
| Start address | `0xF6000` |
| End address (exclusive) | `0xFE000` |
| Reserved capacity | 32 KiB |

The Arduino linker script must be modified before compiling the firmware.

See the [main README](#practical-workflows) for the required linker script configuration.

#### 8.2 Automatic Model Restoration

When the Arduino is powered on or reset, it attempts to restore the saved model from internal flash memory.

If a valid saved model is found, the Arduino restores the CNN weights and normalization parameters.

The Arduino starts in On-device Learning mode with a purple LED.

Triple-click the TinyML Shield button to enter Live Inference mode.

When USB serial communication is available, successful model restoration is indicated by:

```text
MODEL_RESTORED
```

If no saved model is available:

```text
NO_SAVED_MODEL
```

In this case, either train a new model or use `load_trained_model.py` to deploy an existing one.

#### 8.3 Automatic Model Saving

The firmware automatically attempts to save the model in the following situations:

- When switching from On-device Learning to Live Inference after the model parameters have changed.
- After a successful continual learning session.

Successful model saving during a mode transition is indicated by:

```text
MODEL_SAVED
```

Successful model saving after continual learning is indicated by:

```text
CONTINUAL_MODEL_SAVED
```

Once successfully saved, the model remains available after disconnecting the power supply or resetting the Arduino.

Do not disconnect the power supply during training or flash memory operations.

#### 8.4 Restore the Original Model

If the personalized model does not provide satisfactory recognition performance, the original trained model can be restored.

1. Connect the Arduino to the computer through USB.
2. Switch to On-device Learning mode (purple LED).
3. Close Arduino Serial Monitor.
4. Prepare the original model files:

   ```text
   weights.bin
   mean.bin
   variance.bin
   ```

5. Run `load_trained_model.py`.
6. Verify that the model has been successfully loaded and saved.
7. Triple-click to enter Live Inference mode.

#### 8.5 Delete the Saved Model

Use `delete_save_model.py` to remove the model stored in the Arduino's internal flash memory.

After deleting the model, restart the Arduino to verify that no saved model is restored.

The Arduino firmware is not removed by this operation.

---

### 9. Quick Start

#### 9.1 Train a Model on One Arduino

```text
Prepare IMU dataset
          |
          v
Run export_data.py
          |
          v
Connect Arduino through USB
          |
          v
Purple LED: On-device Learning
          |
          v
Run train_arduino.py
          |
          v
Complete training
          |
          | Triple-click
          v
White LED: Live Inference
```

#### 9.2 Train a Model through Federated Learning

```text
Prepare player datasets
          |
          v
Run export_data.py
          |
          v
Connect Arduino boards
          |
          v
Purple LED: On-device Learning
          |
          v
Start fl_BLE_PC.py
          |
          v
Run train_arduino_fl.py for each board
          |
          v
Complete federated training
          |
          | Triple-click
          v
White LED: Live Inference
```

#### 9.3 Use a Pre-trained Model

```text
Prepare weights.bin, mean.bin, variance.bin
          |
          v
Connect Arduino to computer
          |
          v
Purple LED: On-device Learning
          |
          v
Run load_trained_model.py
          |
          v
Load and save existing model
          |
          | Triple-click
          v
White LED: Live Inference
          |
          v
Perform badminton strokes
```

This approach skips dataset export, solo on-device training and federated learning.

#### 9.4 Use an Already Saved Model

```text
Power on Arduino
          |
          v
Automatically restore saved model
          |
          v
Purple LED
          |
          | Triple-click
          v
White LED
          |
          v
Perform badminton strokes
```



#### 9.5 Personalize a Model

```text
White LED: Live Inference
          |
          | Triple-click
          v
LED off: Data Collection 
Idle samples are collected automatically whenever the Arduino is waiting in Data Collection mode (LED off).
          |
          | Single-click collection cycle
          v
Collect 1 forehand samples
          |
          | Single-click collection cycle
          v
Collect 1 backhand samples
          |
          | Single-click collection cycle
          v
Collect 1 overhead samples
          |
          | Single-click collection cycle
          
LED off: Data Collection
          |
          | Single-click collection cycle
          v
Collect 1 forehand samples
          |
          | Single-click collection cycle
          v
Collect 1 backhand samples
          |
          | Single-click collection cycle
          v
Collect 1 overhead samples
          |
          | Single-click collection cycle
          |
          v
Dataset ready: 8 training samples
          |
          | Double-click
          v
Purple LED: Continual Learning
          |
          | Training and saving complete
          v
White LED: Live Inference
          |
          v
Test personalized model
```


Use single-click operations to progress through the
data collection cycle and collect two valid samples
for each class.

After collecting all eight samples, double-click
the TinyML Shield button to start continual learning.

The Arduino automatically saves the personalized
model and returns to Live Inference mode after
successful training and saving.

Repeat the entire procedure if further model
personalization is desired.

#### 9.6 Return to PC-based Training

```text
White LED: Live Inference
          |
          | Triple-click
          v
LED off: Data Collection
          |
          | Triple-click
          v
Purple LED: On-device Learning
          |
          v
Connect to computer through USB
          |
          v
Run train_arduino.py
or train_arduino_fl.py
```

#### 9.7 Remove a Saved Model

```text
Connect Arduino to computer
          |
          v
Purple LED: On-device Learning
          |
          v
Run delete_save_model.py
          |
          v
Remove saved model from flash
          |
          v
Restart Arduino
```

---

### 10. Firmware Structure

| File | Responsibility |
|---|---|
| `ArduinoCNN.ino` | Main firmware, mode transitions, USB protocol and FL integration |
| `mode_manager.h/.cpp` | Button operations and operating mode management |
| `imu_buffer.h/.cpp` | Background IMU sampling and stroke window extraction |
| `live_inference.h/.cpp` | Real-time CNN inference and classification LED control |
| `data_collection_cl.h/.cpp` | Local training sample collection |
| `continual_learning.h/.cpp` | Standalone continual learning |
| `model_storage.h/.cpp` | Persistent model saving, loading and deletion |
| `fl_ble.h/.cpp` | BLE communication and federated model synchronization |

The CNN implementation is provided by the custom CppCNN library located in:

```text
Embed/CppCNN/
```

The same CNN framework supports:

- Solo on-device training.
- Federated learning.
- Standalone continual learning.
- Live inference.

---

### 11. PC-side Script Summary

| Script | Purpose |
|---|---|
| `export_data.py` | Export datasets before initial training |
| `train_arduino.py` | Solo on-device training |
| `train_arduino_fl.py` | On-device federated learning |
| `fl_BLE_PC.py` | Federated learning coordinator |
| `load_trained_model.py` | Load a pre-trained model or restore an existing model |
| `delete_save_model.py` | Delete a model saved in Arduino flash memory |
| `evaluate_arduino.py` | Evaluate the CNN using an existing dataset |
| `run_inference.py` | Test a trained model using held-out data |

---

### 12. Standalone Operation Summary

| Operation | PC required | BLE required |
|---|---|---|
| Dataset export | Yes | No |
| Initial solo on-device training | Yes | No |
| Federated learning | Yes | Yes |
| Loading a pre-trained model | Yes | No |
| Deleting a saved model using the Python script | Yes | No |
| Live Inference | No | No |
| Local Data Collection | No | No |
| Continual Learning | No | No |
| Automatic model saving | No | No |
| Automatic model restoration | No | No |

Once the initial trained model has been deployed, the Arduino can independently collect training data, perform continual learning, save personalized models and recognize badminton strokes in real time.

</details>

<a id="reference-verifying-pythoncnn-readme-cnn-md"></a>
<details>
<summary>PythonCNN — CNN Training Framework from Scratch</summary>

Below is a `README.md` for your `Verifying/PythonCNN/` directory. It covers both centralized and federated training using your custom NumPy CNN framework.

## PythonCNN — CNN Training Framework from Scratch

### 1. Overview

PythonCNN is a lightweight Convolutional Neural Network (CNN) framework implemented from scratch using NumPy, without relying on TensorFlow, Keras or PyTorch for neural network operations.

The framework is developed for badminton stroke recognition using six-channel IMU data. It also serves as a verification platform before implementing CNN inference and training in C/C++ on the Arduino Nano 33 BLE Sense.

The framework supports:

- Manual forward propagation and backpropagation.
- Configurable CNN architectures.
- Centralized training.
- Federated learning using Federated Averaging (FedAvg).
- SGD and Adam optimizers.
- L2 regularization.
- Channel-wise Z-normalization.
- Model parameter export for embedded deployment.
- Training performance and client model update analysis.

### 2. Project Structure

```
RacketAI/
├── data/
│   ├── raw/
│   └── processed/
├── data_collector/
│   └── process_data.py
├── model_training/
├── notebooks/
├── results/
│   ├── PythonCNN/
│   └── PythonCNN_Federated/
└── Verifying/
    └── PythonCNN/
        ├── layers/
        │   ├── base.py
        │   ├── dense.py
        │   ├── convolution.py
        │   ├── activation.py
        │   └── pooling.py
        ├── losses/
        │   └── cross_entropy.py
        ├── models/
        │   └── sequential.py
        ├── optimizers/
        │   ├── sgd.py
        │   └── adam.py
        ├── model_builder.py
        ├── train.py
        ├── train_federated.py
        └── README.md
```

#### Framework Modules

| Module                    | Description                                 |
| ------------------------- | ------------------------------------------- |
| `layers/base.py`          | Common layer interface and regularization   |
| `layers/dense.py`         | Fully connected layer                       |
| `layers/convolution.py`   | 1D convolution layer                        |
| `layers/activation.py`    | ReLU and Softmax activation functions       |
| `layers/pooling.py`       | Max, average and global pooling             |
| `losses/cross_entropy.py` | Cross-entropy loss and its gradient         |
| `models/sequential.py`    | Model construction, training and evaluation |
| `optimizers/sgd.py`       | Stochastic gradient descent                 |
| `optimizers/adam.py`      | Adam optimizer                              |
| `model_builder.py`        | Configuration-driven CNN construction       |
| `train.py`                | Centralized training                        |
| `train_federated.py`      | Federated training                          |

### 3. Environment Setup

#### 3.1 Python Environment

Python 3.10 or later is recommended.

From the root directory of the RacketAI project, create a virtual environment if one does not already exist:

```
python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```
source .venv/bin/activate
```

#### 3.2 Install Dependencies

```
python -m pip install numpy pandas scikit-learn matplotlib
```

If the existing IMU data loader requires additional dependencies, install them as well.

| Package      | Purpose                                                     |
| ------------ | ----------------------------------------------------------- |
| NumPy        | CNN operations, gradient calculations and model aggregation |
| Pandas       | IMU CSV data processing, if required by the loader          |
| Scikit-learn | Dataset splitting and evaluation metrics                    |
| Matplotlib   | Training curves and confusion matrix visualization          |

TensorFlow is not required for the custom CNN training framework.

### 4. Dataset Preparation

The framework reuses the existing `IMUDataLoader` implemented in:

```
data_collector/process_data.py
```

Raw IMU recordings should be stored in:

```
data/raw/
```

The expected CSV format is:

```
timestamp_ms,ax,ay,az,gx,gy,gz,label
```

The six input channels consist of:

- Three-axis acceleration: `ax`, `ay`, `az`.
- Three-axis angular velocity: `gx`, `gy`, `gz`.

#### Classification Labels

| Label | Stroke class |
| ----- | ------------ |
| 0     | Forehand     |
| 1     | Backhand     |
| 2     | Overhead     |
| 3     | Idle         |

#### Window Extraction

The default configuration is:

```
MAX_SAMPLES = 2000
WINDOW_SIZE = 200
```

At a sampling frequency of 100 Hz, each extracted window represents approximately two seconds of IMU data.

The resulting dataset dimensions are:

```
X: (N, 200, 6)
y: (N,)
```

Where:

- `N` is the number of extracted samples.
- `200` is the number of temporal samples per window.
- `6` is the number of IMU channels.

The existing data loader handles recording loading and window extraction.

### 5. CNN Configuration

Both centralized and federated training use the same configuration-driven model builder.

The CNN architecture can be modified through the following dictionary:

```
config = {
    "filters": [16],
    "kernel_sizes": [10],
    "strides": [4],
    "dense_units": 8,
    "pool_size": 2,
    "pooling_type": "average",
    "global_pooling": "max",
    "l2_reg": 0.001,
    "dropout_rate": 0,
    "spatial_dropout_rate": 0,
    "learning_rate": 0.001
}
```

#### Configuration Parameters

| Parameter              | Description                                      |
| ---------------------- | ------------------------------------------------ |
| `filters`              | Number of filters in each convolution layer      |
| `kernel_sizes`         | Kernel size of each convolution layer            |
| `strides`              | Stride of each convolution layer                 |
| `dense_units`          | Number of hidden dense neurons                   |
| `pool_size`            | Local pooling window size                        |
| `pooling_type`         | Local pooling method: `max`, `average` or `none` |
| `global_pooling`       | Global pooling method: `max` or `average`        |
| `l2_reg`               | L2 regularization coefficient                    |
| `dropout_rate`         | Dense dropout probability                        |
| `spatial_dropout_rate` | Spatial dropout probability                      |
| `learning_rate`        | Adam learning rate                               |

The lengths of `filters`, `kernel_sizes` and `strides` must be identical.

Dropout and spatial dropout are currently disabled and should remain zero until their training and inference behavior is fully integrated.

#### Default CNN Architecture

```
Input (200 × 6)
        |
Conv1D (16 filters, kernel=10, stride=4)
        |
ReLU
        |
AveragePooling1D (pool_size=2)
        |
GlobalMaxPooling1D
        |
Dense (8)
        |
ReLU
        |
Dense (4)
        |
Softmax
```

#### Model Complexity

Assuming valid convolution padding:

| Layer              | Output shape  | Parameters |
| ------------------ | ------------- | ---------- |
| Input              | `(B, 200, 6)` | 0          |
| Conv1D             | `(B, 48, 16)` | 976        |
| ReLU               | `(B, 48, 16)` | 0          |
| AveragePooling1D   | `(B, 24, 16)` | 0          |
| GlobalMaxPooling1D | `(B, 16)`     | 0          |
| Dense              | `(B, 8)`      | 136        |
| ReLU               | `(B, 8)`      | 0          |
| Dense              | `(B, 4)`      | 36         |
| Softmax            | `(B, 4)`      | 0          |
| **Total**          | <br>          | **1,148**  |

- Inference MACs: 46,240 per sample.
- Float32 parameter memory: 4,592 bytes (4.48 KiB).
- Estimated parameter-related training memory with Adam: 18,368 bytes (17.94 KiB).

The memory estimates exclude intermediate activations, gradients, pooling indices, input buffers and temporary working memory.

### 6. Centralized Training

#### 6.1 Select Players

Modify `SELECTED_PLAYERS` in `train.py`:

```
SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]
```

All selected players' recordings are combined into a centralized dataset.

#### 6.2 Configure Training Parameters

```
RANDOM_STATE = 42

EPOCHS = 100
BATCH_SIZE = 8

PLOT_HISTORY = True
SAVE_MODEL = True
```

#### 6.3 Run Centralized Training

From the project root:

```
python Verifying/PythonCNN/train.py
```

Alternatively, navigate to the PythonCNN directory:

```
cd Verifying/PythonCNN
python train.py
```

The script uses absolute project paths derived from its location, provided that the project-path setup has been added to `train.py`.

#### 6.4 Training Procedure

1. Load raw IMU recordings.
2. Extract fixed-length IMU windows.
3. Combine the selected players' datasets.
4. Perform stratified dataset splitting.
5. Calculate channel-wise normalization parameters.
6. Construct the CNN from the configuration dictionary.
7. Perform forward propagation.
8. Calculate cross-entropy and regularization losses.
9. Perform backpropagation.
10. Update model parameters using Adam.
11. Evaluate training, validation and test performance.
12. Save trained model parameters and experimental results.

The default dataset split is:

| Dataset    | Percentage |
| ---------- | ---------- |
| Training   | 60%        |
| Validation | 20%        |
| Test       | 20%        |

Normalization statistics are calculated exclusively from the training dataset and applied to all three datasets.

#### 6.5 Centralized Training Output

Results are saved in:

```
results/PythonCNN/
```

| File                      | Description                                 |
| ------------------------- | ------------------------------------------- |
| `cnn_config.json`         | CNN architecture and training configuration |
| `cnn_model.npz`           | Model weights and normalization parameters  |
| `training_history.npz`    | Epoch-wise training history                 |
| `evaluation_results.json` | Final evaluation metrics                    |
| `training_history.png`    | Training and validation curves              |
| `confusion_matrix.png`    | Test confusion matrix                       |

### 7. Federated Learning

#### 7.1 Overview

Federated learning trains multiple local CNN models using independent player datasets.

Each player represents an individual federated client. A central server maintains the global model and aggregates locally trained model parameters.

Unlike centralized training, the clients' raw training datasets are not combined for model optimization.

The current implementation simulates all clients and the server on a single computer.

#### 7.2 Configure Federated Training

Modify the following parameters in `train_federated.py`:

```
NUM_ROUNDS = 30
LOCAL_EPOCHS = 3
BATCH_SIZE = 8
```

| Parameter      | Description                                   |
| -------------- | --------------------------------------------- |
| `NUM_ROUNDS`   | Number of global aggregation rounds           |
| `LOCAL_EPOCHS` | Local training epochs per communication round |
| `BATCH_SIZE`   | Number of samples per local training batch    |

The cumulative training epochs per client are:

```
Cumulative epochs = NUM_ROUNDS × LOCAL_EPOCHS
```

For the default configuration, each client performs 90 local epochs in total.

#### 7.3 Run Federated Training

From the project root:

```
python Verifying/PythonCNN/train_federated.py
```

Alternatively:

```
cd Verifying/PythonCNN
python train_federated.py
```

#### 7.4 Federated Training Procedure

```
Initialize global CNN
        |
Broadcast global model parameters
        |
  +-----+-----+-----+-----+
  |           |           |
Client A   Client B   Other clients
  |           |           |
Local CNN  Local CNN  Local CNN
Training   Training   Training
  |           |           |
  +-----------+-----------+
              |
     Weighted Federated Averaging
              |
      Update global model
              |
      Evaluate global model
              |
      Next communication round
```

For every communication round:

1. Each client receives the same global model parameters.
2. Each client independently trains its local CNN.
3. The server collects the updated local model parameters.
4. The server performs weighted federated averaging.
5. The global model is updated.
6. Global model performance is evaluated on each client's validation dataset.
7. Model drift and update similarity are recorded.

Adam optimizer states are reset for every client at the beginning of each communication round.

#### 7.5 Federated Averaging

The global model parameters are calculated as:

```
W_global = Σ (N_i / N_total) × W_i
```

Where:

- `W_i` is the locally trained model parameter tensor.
- `N_i` is the number of training samples on client `i`.
- `N_total` is the total number of training samples across all clients.

Both weights and biases are aggregated.

#### 7.6 Federated Normalization

Each client calculates its own channel-wise mean and variance using its local training dataset.

The global normalization parameters are obtained from the aggregated local statistics:

```
global_mean = Σ α_i × local_mean_i

global_var = Σ α_i × (
    local_var_i
    + (local_mean_i - global_mean)²
)

global_std = sqrt(global_var)
```

The aggregation coefficient `α_i` is proportional to the number of temporal observations on client `i`.

All clients use the same global normalization parameters:

```
X_normalized = (X - global_mean) / global_std
```

This allows clients to operate in a consistent normalized feature space.

#### 7.7 Federated Training Output

Results are saved in:

```
results/PythonCNN_Federated/
```

| File                    | Description                                 |
| ----------------------- | ------------------------------------------- |
| `federated_config.json` | CNN and federated training configuration    |
| `federated_model.npz`   | Global weights and normalization parameters |
| `federated_history.npz` | Round-wise global training history          |
| `client_history.json`   | Individual client performance               |
| `test_results.json`     | Final global and per-client test results    |
| `ce_loss.png`           | Cross-entropy learning curves               |
| `total_loss.png`        | Total loss learning curves                  |
| `accuracy.png`          | Global model accuracy                       |
| `model_update.png`      | Local and global parameter update norms     |
| `update_cosine.png`     | Client update cosine similarity             |
| `client_accuracy.png`   | Validation accuracy per client              |
| `client_f1.png`         | Validation macro F1 per client              |

### 8. Evaluation Metrics

#### Classification Metrics

The framework records:

- Cross-entropy loss.
- L2 regularization loss.
- Total loss.
- Classification accuracy.
- Macro F1 score.
- Confusion matrix.
- Per-class F1 score for centralized training.
- Individual client performance for federated training.

The total loss is defined as:

```
Total loss = CE loss + Regularization loss
```

The L2 regularization term is:

```
Regularization loss = λ × Σ W²
```

#### Federated Learning Metrics

Additional metrics are recorded during federated training.

| Metric               | Description                                                         |
| -------------------- | ------------------------------------------------------------------- |
| Weighted accuracy    | Accuracy weighted by client dataset size                            |
| Mean accuracy        | Average accuracy across clients                                     |
| Mean macro F1        | Average client-level macro F1                                       |
| Pooled macro F1      | Macro F1 calculated from combined predictions                       |
| Mean local drift     | Average parameter distance between local and previous global models |
| Global weight update | Parameter distance between consecutive global models                |
| Mean update cosine   | Mean pairwise cosine similarity between client updates              |

These metrics help analyze client heterogeneity, convergence behavior and the effect of local training epochs.

### 9. Federated Learning Experiments

To investigate the influence of local training epochs, keep the total cumulative training epochs constant while varying the aggregation frequency.

| Experiment | Local epochs | Communication rounds | Cumulative epochs |
| ---------- | ------------ | -------------------- | ----------------- |
| A          | 1            | 100                  | 100               |
| B          | 2            | 50                   | 100               |
| C          | 4            | 25                   | 100               |
| D          | 5            | 20                   | 100               |
| E          | 10           | 10                   | 100               |
| F          | 20           | 5                    | 100               |

For each experiment, compare:

- Validation cross-entropy loss.
- Global model accuracy.
- Macro F1.
- Individual client performance.
- Local model drift.
- Global parameter update.
- Client update cosine similarity.
- Communication requirements.

Keep the random seed, dataset splits, CNN architecture, batch size and learning rate unchanged when comparing different configurations.

Archive the result directory between experiments to avoid overwriting previous results.

### 10. Loading a Trained Model

The saved model can be reconstructed without retraining.

```
import json
import numpy as np

from pathlib import Path
from model_builder import build_model

CNN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CNN_DIR.parent.parent

RESULT_DIR = PROJECT_ROOT / "results" / "PythonCNN"

with open(RESULT_DIR / "cnn_config.json", "r") as f:
    config = json.load(f)

model = build_model(
    config,
    input_channels=config["input_channels"],
    num_classes=config["num_classes"]
)

with np.load(RESULT_DIR / "cnn_model.npz") as saved:

    weights = [
        saved[f"weight_{i}"]
        for i in range(len(model.get_weights()))
    ]

    mean = saved["mean"]
    std = saved["std"]

model.set_weights(weights)
```

For a federated model, change the directory and filenames to:

```
RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "PythonCNN_Federated"
)

CONFIG_FILE = "federated_config.json"
MODEL_FILE = "federated_model.npz"
```

Use the corresponding filenames when loading the configuration and model archive.

#### Inference

```
# X_new: (N, 200, 6)

X_new = (
    (X_new - mean) / std
).astype(np.float32)

probabilities = model.predict(X_new)

predictions = np.argmax(
    probabilities,
    axis=1
)
```

The saved model contains the trained weights and normalization parameters but does not contain Adam optimizer states.

### 11. Centralized vs. Federated Training

| Property              | Centralized            | Federated                           |
| --------------------- | ---------------------- | ----------------------------------- |
| Training script       | `train.py`             | `train_federated.py`                |
| CNN implementation    | NumPy                  | NumPy                               |
| CNN architecture      | Configurable           | Configurable                        |
| Dataset organization  | Combined dataset       | Independent client datasets         |
| Normalization         | Centralized statistics | Aggregated client statistics        |
| Optimizer             | Adam                   | Local Adam                          |
| Parameter update      | Every mini-batch       | Local training and global averaging |
| Communication rounds  | Not applicable         | Configurable                        |
| Client drift analysis | No                     | Yes                                 |

For a strict comparison between centralized and federated learning, both approaches should use identical per-player training, validation and test splits.

The current centralized script splits the combined dataset, whereas the federated script splits each player's dataset independently. Therefore, their default dataset splits are not necessarily identical.

### 12. Troubleshooting

#### ModuleNotFoundError: data_collector

Check that the project root is added to the Python import path before importing `IMUDataLoader`.

```
import sys
from pathlib import Path

CNN_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = CNN_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
```

#### Data Directory Not Found

Ensure the raw dataset exists at:

```
RacketAI/data/raw/
```

Use an absolute path:

```
DATA_DIR = PROJECT_ROOT / "data" / "raw"
```

#### Player Not Found

Check the available player names printed by `IMUDataLoader` and update `SELECTED_PLAYERS` accordingly.

Player names are case-sensitive.

#### Stratified Splitting Error

A player may have insufficient recordings for one or more stroke classes.

Check the class distribution and collect additional recordings if necessary.

#### Unexpected Argument: validation_data

Ensure that `Sequential.fit()` supports:

```
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_data=(X_val, y_val)
)
```

#### Unexpected Argument: l2_reg

Ensure that the `Dense`, `Conv1D` and base `Layer` implementations support the L2 regularization interface.

#### Training Loss Becomes NaN

Check the following:

- Input data contains no NaN or infinite values.
- Normalization standard deviations are not zero.
- Learning rate is appropriate.
- Softmax uses numerically stable exponential calculations.
- Cross-entropy avoids taking the logarithm of zero.
- Forward and backward propagation dimensions are consistent.

### 13. Current Limitations

- Federated learning is simulated on a single computer.
- Actual Bluetooth communication is not implemented.
- On-device CNN training is not implemented yet.
- Dropout and spatial dropout are not fully integrated.
- The framework supports sequential CNN architectures rather than arbitrary computational graphs.
- Adam states are reset in each federated communication round.
- The default evaluation measures performance on participating players, not unseen-player generalization.
- Exact numerical equivalence with TensorFlow requires matching initialization, dataset splits, batch order, optimizer settings and numerical precision.

### 14. Future Development

- Numerical gradient checking for all trainable layers.
- Forward and backward propagation verification against TensorFlow.
- Hyperparameter grid search.
- Cross-player generalization testing.
- Persistent local optimizer states in federated learning.
- Continual learning and player-specific personalization.
- C/C++ implementation of CNN operations.
- Embedded memory and computational complexity optimization.
- Bluetooth-based model parameter exchange.
- On-device training on Arduino Nano 33 BLE Sense.

### 15. Quick Start

Activate the existing virtual environment, install dependencies and run the training scripts from the project root.

**Install dependencies:**

```
python -m pip install numpy pandas scikit-learn matplotlib
```

**Centralized training:**

```
python Verifying/PythonCNN/train.py
```

**Federated training:**

```
python Verifying/PythonCNN/train_federated.py
```

**View results:**

```
results/PythonCNN/
results/PythonCNN_Federated/
```

The primary objective of this framework is to verify CNN mathematical operations and federated learning algorithms independently of high-level deep learning frameworks before deploying them on resource-constrained embedded devices.

Save this as:

```
RacketAI/Verifying/PythonCNN/README.md
```

The documentation assumes you have applied the project-path modifications to `train.py` and the previously discussed regularization and validation updates to `Sequential`. The commands and module interfaces are based on our implementation above; they have not been tested against your local repository.

</details>

<a id="reference-verifying-testarduino-readmetestondevicetraining-md"></a>
<details>
<summary>Arduino USB-Based On-Device CNN Training and Verification</summary>

## Arduino USB-Based On-Device CNN Training and Verification

### 1. Introduction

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

### 2. Directory Structure

```text
racket-ai/
├── data/
│   └── raw/
│
├── data_collector/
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

#### 2.1 Module Responsibilities

| Module | Responsibility |
|---|---|
| `data/raw/` | Collected raw badminton IMU measurements |
| `data_collector/` | IMU data loading and preprocessing |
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

### 3. System Architecture

#### 3.1 Overall Architecture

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

#### 3.2 Shared C++ Implementation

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

### 4. Hardware and Software Requirements

#### 4.1 Hardware

- Arduino Nano 33 BLE Sense.
- USB data cable.
- PC with an available USB port.
- Previously collected badminton IMU datasets.

#### 4.2 PC Software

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

#### 4.3 Arduino Software

- Arduino IDE.
- Arduino Mbed OS Nano Boards package.
- CppCNN library registered in the Arduino sketchbook.

The Arduino board package can be installed through Arduino IDE's Boards Manager.

Select the board corresponding to the actual Nano 33 BLE Sense hardware revision.

---

### 5. CNN Architecture

The model configuration is defined in:

```text
Embed/CppCNN/src/model_config.h
```

#### 5.1 Input Data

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

#### 5.2 Output Classes

| Label | Class |
|---|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

The idle class represents non-stroke activities.

#### 5.3 Network Configuration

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

#### 5.4 Trainable Parameters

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

#### 5.5 Flattened Parameter Layout

| Parameter | Shape | Offset | Length |
|---|---|---:|---:|
| Conv1D kernel | (10, 6, 16) | 0 | 960 |
| Conv1D bias | (16,) | 960 | 16 |
| Dense 1 kernel | (16, 8) | 976 | 128 |
| Dense 1 bias | (8,) | 1104 | 8 |
| Dense 2 kernel | (8, 4) | 1112 | 32 |
| Dense 2 bias | (4,) | 1144 | 4 |

The flattened layout must remain consistent across Python, PC C++ and Arduino.

#### 5.6 Training Configuration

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

### 6. Prepare the Shared Dataset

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

#### 6.1 Dataset Directory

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

#### 6.2 Binary Data Format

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

#### 6.3 Raw and Normalized Datasets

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

#### 6.4 Experimental Consistency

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

### 7. Build and Run the PC C++ Implementation

The PC C++ implementation verifies the shared CNN framework independently of Arduino hardware and communication.

Its source files are located in:

```text
Verifying/TestC/
```

#### 7.1 Install Build Tools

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

#### 7.2 Navigate to the C++ Verification Directory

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

#### 7.3 Configure CMake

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

#### 7.4 Shared CNN Source Configuration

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

#### 7.5 Compile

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

#### 7.6 Run PC C++ Training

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

#### 7.7 Compare Python and PC C++ Training

Execute:

```powershell
python compare_results.py
```

The comparison verifies whether the custom C++ implementation achieves comparable convergence to the Python reference model.

The comparison should be completed before deploying the C++ CNN to Arduino.

#### 7.8 Rebuild After Source Modifications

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

#### 7.9 Linux and macOS

With an appropriate C++ compiler and CMake installed:

```bash
cd Verifying/TestC

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

cmake --build build --parallel

./build/train_pc
```

These are suggested portable build commands. The verified build procedure for the current experiment uses Windows and MinGW.

---

### 8. Register CppCNN as an Arduino Library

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

#### 8.1 Preserve the Existing Arduino Sketchbook

It is not necessary to change the existing Arduino sketchbook location.

Open Arduino IDE:

```text
File → Preferences → Sketchbook location
```

Identify the existing sketchbook directory.

#### 8.2 Windows Directory Junction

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

#### 8.3 Linux and macOS Symbolic Link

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

### 9. Standalone Arduino CNN Verification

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

### 10. USB-Based Arduino Training Firmware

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

#### 10.1 Firmware Configuration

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

#### 10.2 Firmware Structure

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

#### 10.3 Main Communication Loop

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

### 11. USB Communication Protocol

The communication protocol uses binary transmission for IMU measurements and model parameters.

Text responses are used for processing metrics, metadata and error messages.

Binary transmission avoids the additional data size and parsing overhead associated with CSV or JSON representations.

#### 11.1 Commands

| Command | ID | Function |
|---|---|---|
| `INIT_MODEL` | 0x01 | Initialize model weights and normalization statistics |
| `TRAIN_BATCH` | 0x02 | Execute one training batch |
| `EVAL_BATCH` | 0x03 | Execute one evaluation batch |
| `GET_WEIGHTS` | 0x04 | Retrieve current model parameters |

#### 11.2 Packet Header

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

#### 11.3 Model Initialization Payload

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

#### 11.4 Training and Evaluation Payload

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

### 12. Reliable Binary Transmission

#### 12.1 Chunk-Level Acknowledgement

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

#### 12.2 Exact Byte Reception

The Arduino implements:

```cpp
bool read_exact(
    uint8_t* destination,
    size_t num_bytes
);
```

This function continues receiving bytes until the complete requested size has been received or the communication timeout is reached.

The function writes directly into the destination memory buffer.

#### 12.3 Exact Byte Transmission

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

#### 12.4 CRC32 Verification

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

#### 12.5 Batch ID Verification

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

### 13. On-Device Z-Normalization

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

#### 13.1 Initialize Inverse Standard Deviation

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

#### 13.2 Normalize Input Measurements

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

### 14. Python Communication Interface

The Python communication interface is located at:

```text
Verifying/TestArduino/arduino_client.py
```

The `ArduinoClient` class provides the application-level interface.

#### 14.1 Public Interfaces

| Function | Responsibility |
|---|---|
| `ArduinoClient()` | Detect and connect to Arduino |
| `initialize_model()` | Transmit initial weights and normalization statistics |
| `train_batch()` | Execute one training batch |
| `evaluate_batch()` | Execute one evaluation batch |
| `get_weights()` | Retrieve current model parameters |
| `close()` | Release the serial connection |

#### 14.2 Example Usage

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

#### 14.3 Automatic Serial Port Detection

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

#### 14.4 Batch Response Format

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

### 15. Bidirectional Model Parameter Transmission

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

#### 15.1 Retrieve Current Model Parameters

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

#### 15.2 Weight Transmission Procedure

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

#### 15.3 Weight Retrieval Does Not Modify Training State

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

#### 15.4 Motivation for Weight Retrieval

The mechanism supports:

- Initial weight verification.
- Evaluation consistency verification.
- Intermediate checkpointing.
- Final trained model export.
- Future federated model aggregation.
- Future model deployment.

---

### 16. Compile and Upload USB Training Firmware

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

### 17. Verify USB-Based Single-Batch Training

Before performing full-dataset training, execute:

```text
Verifying/TestArduino/test_training.py
```

From the repository root:

```powershell
cd Verifying/TestArduino

python test_training.py
```

#### 17.1 Experiment Procedure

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

#### 17.2 Example Output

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

### 18. Full-Dataset On-Device Training

The complete training controller is located at:

```text
Verifying/TestArduino/train_arduino.py
```

#### 18.1 Configuration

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

#### 18.2 Run Training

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

#### 18.3 Complete Training Workflow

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

#### 18.4 Initial Validation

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

#### 18.5 Training Batch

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

#### 18.6 Validation and Testing

The Python controller sends:

```python
result = device.evaluate_batch(
    X_batch,
    y_batch
)
```

Arduino performs normalization and forward propagation without executing backward propagation or Adam updates.

The optimizer step counter must remain unchanged.

#### 18.7 Optimizer Step Verification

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

#### 18.8 Epoch-Level Metric Aggregation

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

### 19. Model Parameter Persistence and Checkpointing

#### 19.1 Persistent Training State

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

#### 19.2 Retrieve Weights After Each Epoch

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

#### 19.3 Optional Checkpoint Interval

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

#### 19.4 Checkpoint Limitations

The current checkpoint contains model weights only.

Adam first moments, second moments and optimizer step state are not exported.

Consequently, the current checkpoint cannot reproduce an interrupted training trajectory exactly.

Exact training resumption requires exporting and restoring the complete optimizer state.

---

### 20. Experimental Results and Output Files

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

#### 20.1 Performance Metrics

The training controller records:

- Cross-entropy loss.
- L2 regularization loss.
- Total loss.
- Classification accuracy.
- Number of processed samples.
- Number of processed batches.
- Adam optimizer step.

#### 20.2 Timing Measurements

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

#### 20.3 Final Model Export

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

### 21. Compare Python, PC C++ and Arduino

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

#### 21.1 Convergence Comparison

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

#### 21.2 Experimental Figure

Python, PC C++ and Arduino convergence comparison (historical path: `../../../../Verifying/TestArduino/results/convergence_comparison.png`)

#### 21.3 Latency Comparison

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

### 22. Experimental Verification Results

#### 22.1 Standalone Arduino Training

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

#### 22.2 USB-Based Single-Batch Training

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

#### 22.3 Full-Dataset Convergence Verification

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

#### 22.4 Validation Loss Difference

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

#### 22.5 Regularization Loss Comparison

At the end of training, Arduino exhibits a slightly higher regularization loss.

Since L2 regularization is proportional to the squared kernel weight norm, this indicates that Arduino has converged to a solution with a slightly larger combined kernel weight norm.

Different regularization trajectories are possible when the implementations use different mini-batch permutations.

These differences do not by themselves establish an implementation error.

---

### 23. Communication and Computation Performance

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

#### 23.1 Potential Communication Optimizations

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

### 24. Memory Management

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

#### 24.1 Input Buffer

```cpp
static float batch_data[
    MAX_BATCH_SIZE * INPUT_SIZE
];
```

For a batch size of eight:

```text
8 × 200 × 6 × 4 = 38400 bytes
```

#### 24.2 Parameter-Related Memory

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

### 25. Troubleshooting

#### 25.1 CMake Not Found

Example:

```text
cmake is not recognized as an internal or external command
```

Check that CMake is installed and included in PATH.

```powershell
cmake --version
```

#### 25.2 MinGW Compiler Not Found

Verify:

```powershell
g++ --version

mingw32-make --version
```

Ensure that the MinGW executable directory is included in PATH.

#### 25.3 CMake Build Directory Does Not Exist

Example:

```text
Error: build is not a directory
```

Configure the build before compiling:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release
```

#### 25.4 Undefined Reference During Linking

Check that:

- All required `.cpp` files contain their implementations.
- All required source files are included in `CMakeLists.txt`.
- Function declarations match their implementations.
- CNN source paths refer to `CppCNN/src/`.
- The build configuration has been regenerated after moving source files.

Header declarations alone do not provide function implementations.

#### 25.5 CppCNN.h Not Found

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

#### 25.6 Duplicate setup() or loop()

Arduino IDE compiles all `.ino` files inside the same sketch directory.

Independent sketches must therefore be placed in separate directories:

```text
ArduinoCNN/ArduinoCNN.ino

TestCNN/TestCNN.ino
```

Do not place both sketches inside the same folder.

#### 25.7 Serial Port Access Denied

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

#### 25.8 Arduino Device Not Detected

Automatic serial port detection depends on recognizable device descriptions and USB vendor IDs.

Select the port manually if automatic detection fails:

```python
PORT = "COM5"
```

Verify the actual port using Arduino IDE or PySerial.

#### 25.9 Dataset File Not Found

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

#### 25.10 Payload Reception Timeout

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

#### 25.11 Model Weight Reception Timeout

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

#### 25.12 CRC32 Mismatch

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

#### 25.13 Incorrect Optimizer Step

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

#### 25.14 Unexpectedly High Training Loss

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

#### 25.15 Different Convergence Curves

Identical random seeds do not guarantee identical batch permutations across different programming languages.

For strict comparison, export the shuffled sample indices for each epoch and load them in all three implementations.

Also verify that:

- The same normalization epsilon convention is used.
- Metrics are aggregated using the same sample weighting.
- Training metrics are collected at equivalent points in the optimizer update sequence.
- Validation metrics use a fixed model state.

---

### 26. Complete Execution Procedure

The following procedure summarizes the complete experiment.

#### Step 1: Install Dependencies

```powershell
pip install numpy pandas pyserial matplotlib

pip install tensorflow scikit-learn
```

#### Step 2: Prepare Datasets

From the repository root:

```powershell
cd Verifying/TestC

python export_dataset.py
```

#### Step 3: Configure PC C++ Build

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
```

#### Step 4: Compile PC C++

```powershell
cmake --build build --config Release
```

#### Step 5: Run PC C++ Training

```powershell
.\build\train_pc.exe
```

#### Step 6: Compare Python and PC C++

```powershell
python compare_results.py
```

#### Step 7: Register Arduino Library

Register:

```text
Embed/CppCNN/
```

inside the Arduino sketchbook's `libraries/` directory.

Use a directory junction, symbolic link or library copy.

#### Step 8: Verify Standalone Arduino CNN

Compile and upload:

```text
Embed/TestCNN/TestCNN.ino
```

Verify the standalone training output.

#### Step 9: Upload Integrated Training Firmware

Compile and upload:

```text
Embed/ArduinoCNN/ArduinoCNN.ino
```

Close Arduino Serial Monitor.

#### Step 10: Verify USB-Based Training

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

#### Step 11: Run Full-Dataset Training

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

#### Step 12: Compare All Three Implementations

```powershell
python compare_results.py
```

Inspect the generated figures and result files:

```text
Verifying/TestArduino/results/
```

#### Windows Command Summary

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

### 27. Future Federated Learning Integration

The USB-based implementation provides the required foundation for federated learning.

The current system supports both global model distribution and local model retrieval.

#### 27.1 Federated Learning Architecture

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

#### 27.2 Local Model Training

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

#### 27.3 Federated Averaging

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

#### 27.4 Model Transmission Frequency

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

#### 27.5 Optimizer State Management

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

#### 27.6 Global Normalization Statistics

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

#### 27.7 Current Federated Learning Limitation

The current USB experiment stores the complete datasets on the PC.

It can be extended to simulate multiple federated clients by sequentially training player-specific datasets on one Arduino.

Such an experiment would verify embedded local training and federated aggregation, but would not yet represent a fully distributed, privacy-preserving federated learning system.

A fully distributed implementation would require local data collection or storage on separate client devices.

---

### 28. Future Continual Learning Integration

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

### 29. Future Bluetooth Integration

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

### 30. Implementation Status

#### Completed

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

#### Future Work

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

### 31. Summary

The Arduino USB-based training implementation provides a complete functional pipeline for transferring raw IMU measurements from a PC to Arduino, performing on-device normalization and neural network training, and retrieving the updated model parameters.

The modular software architecture separates neural network computation, hardware communication and experiment management.

The Python reference implementation, PC C++ implementation and Arduino implementation have successfully demonstrated comparable training convergence over 100 epochs.

All three implementations achieve approximately 100% training accuracy and approximately 98–99% validation accuracy on the shared verification dataset.

The Arduino implementation performs the actual neural network training operations, including forward propagation, backward propagation, gradient accumulation, regularization and Adam optimization, directly on the embedded device.

The current experimental results establish the functional feasibility of embedded CNN training on Arduino Nano 33 BLE Sense.

Communication, rather than CNN computation, is currently the primary performance bottleneck.

The successful bidirectional model parameter transmission mechanism provides the required foundation for subsequent federated learning and continual learning experiments.

The next development stage is to extend the existing USB-based training architecture to player-specific local training and federated model aggregation, followed by Bluetooth-based communication.

</details>

<a id="reference-data-collector-readme-md"></a>
<details>
<summary>RacketAI</summary>

## RacketAI

### Project Description

RacketAI is a Machine Learning for IoT project focused on badminton stroke recognition using IMU data from an Arduino Nano 33 BLE Sense with the TinyML Shield. The system collects three-axis accelerometer and three-axis gyroscope measurements for machine learning. The project explores TinyML, federated learning, and, if feasible, continual learning.

The initial dataset consists of three stroke classes and one stand for idle(no stroke performing):

| Class ID | Stroke   |
|----------|----------|
| 0        | Forehand |
| 1        | Backhand |
| 2        | Overhead |
| 3        | Idle     |

### How to Collect Data

#### 1. Set up the Python environment

Open a terminal in the repository root. Activate your existing ML IoT Python environment or create a new virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

#### 2. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

#### 3. Upload the Arduino firmware

Open `data_collector/firmware/firmware.ino` in Arduino IDE. Select the correct board and serial port, compile the sketch, and upload it to the Arduino.

The firmware uses the `Harvard_TinyMLx` and `Arduino_LSM9DS1` libraries. Install them through Arduino Library Manager if needed. The latter is for the original Nano 33 BLE Sense; Rev2 requires the appropriate IMU library and firmware adjustment.

#### 4. Configure the data collector

Open `data_collector/collect_data.py` and change `PLAYER_ID` to your name or unique participant ID:

```python
PLAYER_ID = "your_name"
```

This identifies the participant who collected each recording, which is important for federated learning. The stroke class is selected using the shield button.

Also check that `PORT` matches your Arduino's serial port (for example, `/dev/cu.usbmodem1101` on macOS or `COM3` on Windows).

#### 5. Understand the LED indicators

| LED color | Meaning                        |
|-----------|--------------------------------|
| 🔴 Red    | Forehand selected              |
| 🟢 Green  | Backhand selected              |
| 🔵 Blue   | Overhead selected              |
| ⚪ White  | Idle selected                  |
| 🟣 Purple | Preparation period (2 seconds) |
| 🟡 Yellow | Recording in progress          |

#### 6. Run the data collector

Close Arduino Serial Monitor and Serial Plotter before running the Python script. Only one application should read the serial port at a time.

From the repository root:

```bash
python -u data_collector/collect_data.py
```

Alternatively, from inside `data_collector/`:

```bash
python -u collect_data.py
```

The Arduino reads the IMU and transmits measurements over USB serial. Python receives the measurements and writes them to CSV files, offloading file storage and management from the Arduino.

#### 7. Select the stroke class

Double-click the TinyML Shield button to cycle through Forehand, Backhand, Overhead, and Idle. Check the RGB LED and the Python terminal to confirm the selected class.

#### 8. Start a recording

Single-click the button to start. The LED turns purple during the two-second preparation period. Hold the racket still and get ready.

#### 9. Perform one stroke

Wait until the LED turns **yellow** before performing the stroke.

Start from a stationary position, perform **one stroke only**, and return to a stationary position. Keep the sensor mounting position and orientation consistent across recordings.

#### 10. Stop the recording

Single-click the button again after completing the stroke. The LED returns to the selected class color, and Python closes the CSV file. Check the terminal for the number of samples saved and the file path.

Repeat the procedure for each stroke. Each CSV file should contain only one stroke, with a short stationary period before and after it.

#### 11. Example of a good recording

The following example shows a forehand recording with a stationary period at the beginning, a clear stroke movement in the middle, and a return to a relatively stationary state at the end.

![Example forehand IMU recording](images/forehand-example.png)

#### 12. Visualize the recorded data

Open `IMU_data_visualization.ipynb` in VS Code or Jupyter Notebook and select the correct Python environment as the kernel. Run the setup and function-definition cells, then call:

```python
plot_imu("forehand", 0)
```

The first argument is the stroke class (`forehand`, `backhand`, or `overhead`). The second argument is the zero-based file index, with CSV files sorted by filename. Index `0` selects the first file, `1` the second, and so on.

The notebook plots the three accelerometer axes and three gyroscope axes against time, with the filename in the figure title. Use it to check that each recording contains one complete stroke and stationary periods before and after the movement.

</details>

<a id="reference-federated-learning-finalresults-readme-md"></a>
<details>
<summary>Final results: 1-player training vs 2- and 3-player federated learning</summary>

## Final results: 1-player training vs 2- and 3-player federated learning

This folder collects the final runs used for the report. Every run uses
**z-score normalization computed from its own training data**:

- **1-player (1p)**: the mean/variance of that player's training split.
- **Federated (2p / 3p)**: the global mean/variance, aggregated (sample-weighted)
  across the participating players' training splits (`export_data.py --mode federated`).
  Every client uses the same values.

Older runs that used per-player normalization in FL (`fl3_50_epochs`,
`alen_hilmi_50_epochs`) are left out on purpose.

These are copies. The originals remain in `training/results/` and `inference/results/`.
They were renamed here for clarity. `metadata.json` and `summary.json` inside each
folder are unchanged, so they still show the original run ID and paths (see the table below).

### Common setup

| Item | Value |
|---|---|
| Hardware | Arduino Nano 33 BLE Sense (one board per participant) |
| Model | 1D CNN, 1,148 parameters, identical initial weights (seed 42) |
| Optimizer | Adam, lr 0.001, L2 0.001, batch size 8 |
| Epochs | 50 |
| FL | FedAvg over BLE after **every** local epoch (50 rounds), weighted by training samples |
| 1p training | `training/train_arduino.py` over USB, no BLE |
| Test players | Each player's X_test. `player_YunzheChen` (51 windows) is never used in any training, so it is the **common unseen test player** for all models. alen, hilmi and ning are unseen for the models they did not train. |

### Folder map

| Folder | Players | Original run ID | Boards / ports |
|---|---|---|---|
| `training/1p_alen` | alen | `single_alen_50_epochs` | COM4 |
| `training/1p_hilmi` | hilmi | `single_hilmi_50_epochs` | COM5 |
| `training/1p_ning` | ning | `single_ning_50_epochs` | COM6 |
| `training/2p_fl_alen_hilmi` | client_0 alen, client_1 hilmi | `fl2_globalnorm_50_epochs` | RacketFL_01, RacketFL_02 |
| `training/2p_fl_alen_ning` | client_0 alen, client_1 ning | `fl2_alen_ning_globalnorm_50_epochs` | RacketFL_01, RacketFL_03 |
| `training/2p_fl_hilmi_ning` | client_0 hilmi, client_1 ning | `fl2_hilmi_ning_globalnorm_50_epochs` | RacketFL_02, RacketFL_03 |
| `training/3p_fl_alen_hilmi_ning` | client_0 alen, client_1 hilmi, client_2 ning | `fl3_globalnorm_50_epochs` | RacketFL_01, 02, 03 |

`inference/<model>__test_<player>/` holds `predictions.csv` (per-window prediction
and class probabilities) and `summary.json` (accuracy and confusion matrix). It tests
the model in `training/<model>` on that player's X_test. Every model is tested on every
player it was **not** trained on: YunzheChen for all models, plus the other
training players for the 1p and 2p models.

Files inside a training folder:

- 1p (`on_device/`): `arduino_trained_weights.bin` = final weights (same as
  `trained_model/weights.bin`), `mean.bin`, `variance.bin`, `arduino_history.csv`
  (per epoch), `arduino_batch_history.csv` (per batch, including timing),
  `arduino_test_results.csv`.
- FL: `coordinator/global_weights.bin` = final global model,
  `coordinator/global_weights_round_XXXX.npy` = model after each round,
  `coordinator/aggregation_history.csv` = samples and BLE sync time per round,
  `client_N/` = that player's history, test results and `mean.bin`/`variance.bin`.

### Results overview

1. **Common unseen test player (YunzheChen)**: all 7 models are tested on the same
   data, so this is the fairest single comparison of 1p vs 2p FL vs 3p FL.
2. **All unseen players (cross-player)**: each 1p and 2p model is also tested on the
   training players it did not see. This shows the FL gain is not specific to YunzheChen.
3. **Participants' own held-out test splits**: how well each model serves the players it was trained on.

### 1. Common unseen test player: YunzheChen (51 test windows)

| Model | Training players | Accuracy | Forehand /14 | Backhand /11 | Overhead /13 | Idle /13 |
|---|---|---|---|---|---|---|
| 1p | alen | 27/51 = 52.9% | 14 | 1 | 4 | 8 |
| 1p | hilmi | 34/51 = 66.7% | 10 | 0 | 12 | 12 |
| 1p | ning | 30/51 = 58.8% | 14 | 2 | 2 | 12 |
| **1p mean ± SD** | | **59.5% ± 6.9** | | | | |
| 2p FL | alen + hilmi | 43/51 = 84.3% | 14 | 5 | 12 | 12 |
| 2p FL | alen + ning | 44/51 = 86.3% | 14 | 10 | 8 | 12 |
| 2p FL | hilmi + ning | 37/51 = 72.5% | 13 | 3 | 10 | 11 |
| **2p FL mean ± SD** | | **81.0% ± 7.4** | | | | |
| **3p FL** | alen + hilmi + ning | **42/51 = 82.4%** | 14 | 7 | 10 | 11 |

Class columns show correct predictions per class. SD is the sample standard deviation across models.

### 2. All unseen players: cross-player results (model × test player)

Rows are models and columns are test players (X_test of each player).
**Bold** = unseen player (not used in training; from `inference/`).
*(seen)* = a training participant's own held-out 20% test split, measured at the end
of training (see section 3).

| Model | alen (34) | hilmi (40) | ning (40) | YunzheChen (51) | Mean over unseen players |
|---|---|---|---|---|---|
| 1p alen | 100% *(seen)* | **40.0%** (16) | **52.5%** (21) | **52.9%** (27) | 48.5% |
| 1p hilmi | **73.5%** (25) | 97.5% *(seen)* | **60.0%** (24) | **66.7%** (34) | 66.7% |
| 1p ning | **79.4%** (27) | **37.5%** (15) | 100% *(seen)* | **58.8%** (30) | 58.6% |
| 2p FL alen + hilmi | 100% *(seen)* | 100% *(seen)* | **82.5%** (33) | **84.3%** (43) | 83.4% |
| 2p FL alen + ning | 100% *(seen)* | **55.0%** (22) | 100% *(seen)* | **86.3%** (44) | 70.6% |
| 2p FL hilmi + ning | **91.2%** (31) | 100% *(seen)* | 100% *(seen)* | **72.5%** (37) | 81.9% |
| 3p FL alen + hilmi + ning | 100% *(seen)* | 100% *(seen)* | 97.5% *(seen)* | **82.4%** (42) | 82.4% |


**FL model vs. its own participants trained alone, on the same unseen player:**

| Unseen test player | 1p models of the two participants | 2p FL model of the same two participants |
|---|---|---|
| ning | alen 52.5%, hilmi 60.0% | alen + hilmi **82.5%** |
| hilmi | alen 40.0%, ning 37.5% | alen + ning **55.0%** |
| alen | hilmi 73.5%, ning 79.4% | hilmi + ning **91.2%** |
| YunzheChen | alen 52.9%, hilmi 66.7% | alen + hilmi **84.3%** |
| YunzheChen | alen 52.9%, ning 58.8% | alen + ning **86.3%** |
| YunzheChen | hilmi 66.7%, ning 58.8% | hilmi + ning **72.5%** |

In all six cases the FL model beats both participants' single-player models.

### 3. Participants' own held-out test splits

Measured at the end of training on each participant's 20% test split (never used for training).

| Model | Test accuracy per participant | Training time |
|---|---|---|
| 1p alen | alen 100% (34/34) | 35 min |
| 1p hilmi | hilmi 97.5% (39/40) | 41 min |
| 1p ning | ning 100% (40/40) | 43 min |
| 2p FL alen + hilmi | alen 100%, hilmi 100% | 71 min |
| 2p FL alen + ning | alen 100%, ning 100% | 72 min |
| 2p FL hilmi + ning | hilmi 100%, ning 100% | 78 min |
| 3p FL alen + hilmi + ning | alen 100%, hilmi 100%, ning 97.5% | 79 min |

### Reproducing the inference

`run_inference.py` reads models from `training/results/<run-id>/`, so use the original run ID:

```bash
python federated_learning/inference/run_inference.py --run-id single_alen_50_epochs --model on_device --player player_YunzheChen
python federated_learning/inference/run_inference.py --run-id fl2_alen_ning_globalnorm_50_epochs --model coordinator --norm-from client_0 --player player_YunzheChen
python federated_learning/inference/run_inference.py --run-id fl2_alen_ning_globalnorm_50_epochs --model coordinator --norm-from client_0 --player hilmi
```

</details>

<a id="reference-federated-learning-inference-readme-md"></a>
<details>
<summary>Federated and solo model inference</summary>

## Federated and solo model inference

### Load a model for live inference

`load_trained_model.py` uploads trained weights and their matching normalization,
reads the weights back to verify them, and saves the model to Arduino flash.
It copies the behavior of `Verifying/TestArduino/load_trained_model.py`.

The default model is `fl3_globalnorm_50_epochs/client_0/global_weights.bin`, with
`mean.bin` and `variance.bin` from the same folder. To select another model, edit
`MODEL_DIR` and `WEIGHTS_FILE` near the top of the script. `PORT = None` detects one
Arduino automatically; set it to a serial port when multiple boards are connected.

Put the Arduino in learning mode (purple LED), stop any BLE coordinator, and close
Serial Monitor, `screen`, or `live_inference.py` before uploading. From the repository root:

```bash
python federated_learning/inference/load_trained_model.py
```

Or, from this `inference` directory:

```bash
python load_trained_model.py
```

Wait for `Weight verification successful`, `Model saved successfully`, and
`MODEL UPLOAD COMPLETED`. Triple-click the Shield button to enter live inference
(white LED), then run `live_inference.py` to view predictions. No retraining or
firmware upload is needed to load a saved model.

### Live sensor output

`live_inference.py` displays only the readable `Stroke: ...` lines from the model
already running on the Arduino. It hides `LIVE,...`, `STROKE,...`, and startup
diagnostics without changing the firmware or uploading a model.

Close Serial Monitor, `screen`, and other programs using the serial port, then run:

```bash
python federated_learning/inference/live_inference.py
python federated_learning/inference/live_inference.py --port /dev/cu.usbmodem1101
```

The first command auto-detects one Arduino; use `--port` when multiple boards are
connected. Enter live inference using the Shield button (purple LED: triple-click
to white). The terminal stays quiet until a readable prediction arrives, including
idle predictions. Press **Ctrl+C** to exit and release the port.

### Recorded test data

`run_inference.py` tests a trained model **on the Arduino** with one player's held-out
`X_test`. Flash `Embed/ArduinoCNN` first (it needs the `PREDICT` command), then:

```bash
python federated_learning/inference/run_inference.py                      # list runs, models, players
python federated_learning/inference/run_inference.py --run-id run_01 --model client_0 --player ning
python federated_learning/inference/run_inference.py --run-id run_01 --model coordinator --norm-from client_0 --player ning
python federated_learning/inference/run_inference.py --run-id <solo_run_id> --model on_device --player alen
```

The PC sends the model's weights, mean and variance, then the player's raw `X_test`; the
Arduino normalizes, predicts and returns each sample's class probabilities. The terminal
shows actual vs predicted with probability, accuracy and a confusion matrix. Each run is
saved (never overwritten) to `results/<run_id>__<model>__<player>__<UTC time>/` as
`predictions.csv` and `summary.json`; use `--no-save` to only print.

Completed models are in `../training/results/<run_id>/`. Each `client_<id>/` folder includes
`global_weights.bin`, that player's `mean.bin` and `variance.bin`, and `metadata.json`
with class order and input dimensions. Use a completed bundle's normalization when
loading its weights. `coordinator/` contains the averaged weights without a shared
normalization profile.

Solo training (`training/train_arduino.py`) writes the same `global_weights.bin`,
`mean.bin`, and `variance.bin` bundle under `on_device/`. Select it with
`--model on_device`; no `--norm-from` or file renaming is needed. The existing
`on_device/trained_model/` deployment bundle is also preserved. Older solo runs
are supported directly through `trained_model/weights.bin` and the normalization
files beside it, so retraining is unnecessary.

Use the run ID printed by the training script. A solo run has no coordinator;
an interrupted federated run may have a coordinator folder but no final weights.
Keep the Arduino in on-device learning mode (purple LED) and close Serial Monitor
before running inference.

The historical model is `../training/results/legacy_before_reorganization/client_0/arduino_trained_weights.bin`
(with `mean.bin` and `variance.bin` next to it); its original player and run date are unknown.

</details>

<a id="reference-federated-learning-readme-md"></a>
<details>
<summary>Federated Learning over BLE & USB Serial (`racket-ai`)</summary>

## Federated Learning over BLE & USB Serial (`racket-ai`)

This module implements on-device **Federated Averaging (FedAvg)** for badminton stroke classification on **Arduino Nano 33 BLE Sense** (`nRF52840`) boards coordinated by a central PC.

To balance high-throughput dataset streaming with wireless model aggregation on a 256 KB SRAM microcontroller, the system uses a **decoupled two-plane architecture**:
1. **USB Serial Data Plane (`train_arduino_fl.py` + `arduino_client.py`):** Streams initial weights, normalization statistics, local training mini-batches, and evaluation batches between the PC and each Arduino at `115200` baud.
2. **BLE FedAvg Synchronization Plane (`fl_ble.h`/`fl_ble.cpp` + `fl_ble_PC.py`):** Transfers the **1,148 `float32` model parameters (`4,592` bytes)** wirelessly at the end of every epoch, computes the sample-weighted global average on the PC, and broadcasts the updated weights back to all boards with end-to-end **CRC-32** verification.

---

### 1. Repository & File Layout

```text
racket-ai/
├── federated_learning/
│   ├── training/
│   │   ├── export_data.py              # Export SELECTED_PLAYERS
│   │   ├── train_arduino_fl.py         # Serial training, --player selects data
│   │   ├── fl_BLE_PC.py                # BLE FedAvg coordinator
│   │   └── results/<run_id>/           # Everything from one run: logs, scores AND trained model
│   │       ├── coordinator/            # Round weights + final global_weights.bin/.npy
│   │       └── client_<id>/            # CSV logs + global weights + player's mean/variance
│   ├── inference/                     # Reserved for the future inference workflow
│   │   └── results/
│   ├── shared/
│   │   ├── arduino_client.py           # USB Serial protocol
│   │   └── run_paths.py                # Paths, run folders, provenance helpers
│   ├── tests/
│   └── requirements.txt
├── data/
│   ├── raw/                           # Original player CSV recordings
│   └── ingestion_data/<player>/       # Player-specific exported datasets
├── Embed/
│   ├── ArduinoCNN/
│   │   ├── ArduinoCNN.ino              # On-device training loop + Serial/BLE bridge
│   │   ├── fl_ble.h                    # Arduino BLE peripheral interface
│   │   └── fl_ble.cpp                  # GATT service, 192B chunking, and CRC-32 engine
│   └── CppCNN/                         # C++ 1D CNN forward/backward engine & Adam optimizer
│       └── src/
│           └── model_config.h          # Model dimensions (200x6 input, 4 classes, 1,148 params)
└── Verifying/                         # Separate Python/C++ verification experiments
```

#### Model & Payload Dimensions (`model_config.h`)

| Parameter / Tensor | Shape / Layout | Count (`float32`) | Size (Bytes) |
| :--- | :--- | :---: | :---: |
| `CONV_W` + `CONV_B` | `(16, 10, 6)` + `(16,)` | 976 | 3,904 |
| `FC1_W` + `FC1_B` | `(8, 16)` + `(8,)` | 136 | 544 |
| `FC2_W` + `FC2_B` | `(4, 8)` + `(4,)` | 36 | 144 |
| **Total Model Payload** | **Contiguous `model_weights[]`** | **1,148** | **4,592** |

* **Input Window:** `200` samples $\times$ `6` IMU channels (`ax, ay, az, gx, gy, gz`) = `1,200` floats (`4,800` bytes/sample).
* **Exported Classes (`4`):** `forehand` (`0`), `backhand` (`1`), `overhead` (`2`), `idle` (`3`), matching `IMUDataLoader`.
* **BLE Chunking:** `4,592` bytes $\div$ `192` data bytes/packet = **24 chunks** (`23` chunks of `192` B + `1` final chunk of `176` B).

---

### 2. BLE GATT Configuration

Each Arduino Nano 33 BLE Sense operates as a **BLE Peripheral (GATT Server)** advertising a unique name with the `RacketFL_` prefix (e.g., `RacketFL_01`, `RacketFL_02`). The PC runs `fl_ble_PC.py` as a **BLE Central (GATT Client)** maintaining persistent concurrent connections to all boards.

* **Custom Service UUID:** `19B10000-E8F2-537E-4F6C-D104768A1214`
* **Max Data Payload per Packet (`CHUNK_DATA_BYTES`):** `192` bytes (`48` IEEE-754 `float32` weights)
* **Max ATT Characteristic Packet Size (`PACKET_MAX_BYTES`):** `196` bytes (`4`-byte header + `192`-byte payload)

| Characteristic | UUID | Properties | Max Size | Direction & Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **`ctrlChar`** (Control & Status) | `19B10001-E8F2-537E-4F6C-D104768A1214` | `Read \| Write \| Notify` | `16 B` | **PC $\rightarrow$ Arduino:** Writes command opcodes (`0x02`–`0x04`).<br>**Arduino $\rightarrow$ PC:** Notifies 16-byte status packets (`STATUS_*`, chunk count, sample count, CRC-32). |
| **`uploadChar`** (Weight Upload) | `19B10002-E8F2-537E-4F6C-D104768A1214` | `Notify` | `196 B` | **Arduino $\rightarrow$ PC:** Streams indexed local weight chunks (`[chunk_idx][len][weights]`) on request. |
| **`downloadChar`** (Weight Download) | `19B10003-E8F2-537E-4F6C-D104768A1214` | `Write` | `196 B` | **PC $\rightarrow$ Arduino:** Writes indexed global FedAvg weight chunks directly into `model_weights[]`. |

---

### 3. Command Opcodes & Status Codes

All multi-byte integer and floating-point fields use **little-endian (`<`)** byte ordering.

#### A. BLE Control Commands (`PC -> Arduino` via `ctrlChar`)

| Opcode | Constant | Payload Length | Payload Format (`struct`) | Action on Arduino |
| :---: | :--- | :---: | :--- | :--- |
| `0x02` | `CMD_REQUEST_CHUNK` | `3 B` | `<BH` (`cmd`, `chunk_idx`) | Copies `192` bytes (or `176` bytes for chunk `23`) at `chunk_idx * 192` and notifies `uploadChar`. |
| `0x03` | `CMD_BEGIN_DOWNLOAD` | `9 B` | `<BII` (`cmd`, `total_bytes`, `expected_crc`) | Verifies `total_bytes == 4592`, stores `g_expected_crc`, and notifies `STATUS_DOWNLOAD_READY` (`0x02`). |
| `0x04` | `CMD_COMMIT_DOWNLOAD` | `1 B` | `<B` (`cmd`) | Computes CRC-32 over `model_weights[]`; if valid, sets `g_new_weights = true`, clears `g_busy = false`, and notifies `STATUS_COMMITTED` (`0x03`). |

#### B. BLE Status Codes (`Arduino -> PC` via `ctrlChar` Notify)

| Code | Constant | `val1` (`uint32`) | `val2` (`uint32`) | Meaning |
| :---: | :--- | :--- | :--- | :--- |
| `0x00` | `STATUS_IDLE` | `0` | `0` | Initialized in `fl_ble_init()`; advertising and waiting for training. |
| `0x01` | `STATUS_EPOCH_READY` | `samples_in_epoch` | `local_weights_crc32` | Local epoch finished (`END_EPOCH` received); `g_busy = true` locks training until global weights return. |
| `0x02` | `STATUS_DOWNLOAD_READY` | `total_bytes` (`4592`) | `expected_crc32` | Board validated incoming byte count and is ready to receive `24` chunks on `downloadChar`. |
| `0x03` | `STATUS_COMMITTED` | `actual_crc32` | `0` | All `24` global chunks verified via CRC-32; `ArduinoCNN.ino` reloads weights and unblocks next epoch. |
| `0xFF` | `STATUS_CRC_ERROR` | `actual_val` | `expected_val` | Byte-length mismatch on `CMD_BEGIN_DOWNLOAD` or CRC-32 mismatch on `CMD_COMMIT_DOWNLOAD`. |

#### C. USB Serial Commands (`PC -> Arduino` via `arduino_client.py`)

| Opcode | Constant | Purpose |
| :---: | :--- | :--- |
| `0x01` | `CMD_INIT_MODEL` | Loads initial weights (`1,148` floats) and channel `mean`/`variance` (`6` floats each) into `CppCNN`. |
| `0x02` | `CMD_TRAIN_BATCH` | Runs one forward/backward/Adam step on a mini-batch and replies with `BATCH_OK,...`. |
| `0x03` | `CMD_EVAL_BATCH` | Runs inference-only forward pass on validation/test batches without updating weights. |
| `0x04` | `CMD_GET_WEIGHTS` | Optional Serial weight readout (superseded during FL rounds by BLE upload). |
| `0x05` | `CMD_END_EPOCH` | Triggers `fl_ble_notify_epoch_ready(epoch_samples)` and prints `EPOCH_READY_BLE,...`. |

---

### 4. Byte-Level Binary Packet Structures

#### 1. BLE Status Notification Packet (`ctrlChar`, Arduino $\rightarrow$ PC, Fixed `16 Bytes`)

```text
Byte Offset:  0        1          2..3            4..7            8..11           12..15
            +--------+----------+---------------+---------------+---------------+---------------+
Field:      | status | reserved | total_chunks  |     val1      |     val2      |    padding    |
Type:       | uint8  |  uint8   |    uint16     |    uint32     |    uint32     |   4 x uint8   |
            +--------+----------+---------------+---------------+---------------+---------------+
```
*Python unpack format:* `status, _, total_chunks, val1, val2 = struct.unpack("<BBHII", pkt[:12])`

#### 2. BLE Weight Data Chunk Packet (`uploadChar` & `downloadChar`, `4` to `196 Bytes`)

```text
Byte Offset:  0..1              2..3              4..(4 + data_len - 1)
            +-----------------+-----------------+-----------------------------------------------+
Field:      |    chunk_idx    |    data_len     |                 weight_bytes                  |
Type:       |     uint16      |     uint16      |   IEEE-754 float32[] (up to 192 B / 48 floats)|
            +-----------------+-----------------+-----------------------------------------------+
            |<--- 4-Byte Chunk Header --------->|<-------------- Up to 192 Bytes -------------->|
```
* **Chunks `0`–`22`:** `data_len = 192` bytes (`48` floats) $\rightarrow 23 \times 192 = 4,416$ bytes.
* **Chunk `23` (final):** `data_len = 176` bytes (`44` floats) $\rightarrow 4,416 + 176 = \mathbf{4,592\text{ bytes}}$.

#### 3. USB Serial Frame Header (`PC -> Arduino`, Fixed `19 Bytes`)

```text
Byte Offset:  0..3          4         5..8         9..10        11..14         15..18
            +-------------+---------+------------+------------+--------------+--------------+
Field:      |    magic    |   cmd   |  batch_id  | batch_size | payload_len  |   crc32      |
Value/Type: | 0x52414943  |  uint8  |   uint32   |   uint16   |    uint32    |   uint32     |
            +-------------+---------+------------+------------+--------------+--------------+
```
Payloads following the header are transmitted in `512`-byte chunks, each acknowledged by the Arduino with a single `0x06` (`ACK`) byte.

---

### 5. End-to-End Synchronization Flow

```text
PC Serial Feeders          Board 1 (RacketFL_01)         PC BLE Coordinator          Board 2 (RacketFL_02)
(train_arduino_fl.py)         (ArduinoCNN.ino)              (fl_ble_PC.py)              (ArduinoCNN.ino)
        |                            |                             |                            |
        |== 1. Open COM Port =======>| (Unblocks !Serial, starts   |                            |
        |                            |  BLE advertising)           |<== 1. Open COM Port =======|
        |                            |<== 2. BLE Connect & Sub ====|=== 2. BLE Connect & Sub ==>|
        |== 3. CMD_INIT_MODEL ======>|                             |<== 3. CMD_INIT_MODEL ======|
        |                            |                             |                            |
        |== 4. CMD_TRAIN_BATCH (xN)=>| [Local SGD / Adam updates]  |<== 4. CMD_TRAIN_BATCH (xN)=|
        |== 5. CMD_END_EPOCH =======>|                             |<== 5. CMD_END_EPOCH =======|
        |                            |-- Notify: STATUS_EPOCH_READY|                            |
        |                            |   (0x01, n_1, crc_1) ------>|                            |
        |                            |   [g_busy = true]           |                            |
        |                            |<== Pull 24 Chunks (0x02) ===|                            |
        |                            |   [Verify CRC-32_1]         |<-- Notify: STATUS_EPOCH_READY
        |                            |                             |    (0x01, n_2, crc_2) -----|
        |                            |   [Waits at asyncio.gather] |=== Pull 24 Chunks (0x02) =>|
        |                            |                             |    [Verify CRC-32_2]        |
        |                            |                             |                            |
        |                            |                  [6. FedAvg: W = sum(n_k/N * W_k)]       |
        |                            |                             |                            |
        |                            |<== 7. CMD_BEGIN_DOWNLOAD ===|=== 7. CMD_BEGIN_DOWNLOAD =>|
        |                            |-- Notify: DOWNLOAD_READY -->|<- Notify: DOWNLOAD_READY --|
        |                            |<== Push 24 Global Chunks ===|=== Push 24 Global Chunks =>|
        |                            |<== CMD_COMMIT_DOWNLOAD =====|=== CMD_COMMIT_DOWNLOAD ===>|
        |                            |-- Notify: STATUS_COMMITTED->|<- Notify: STATUS_COMMITTED --|
        |                            |   [Reload CppCNN weights &  |   [Reload CppCNN weights & |
        |                            |    reset Adam step = 0]     |    reset Adam step = 0]    |
        |<- GLOBAL_WEIGHTS_APPLIED --|                             |-- GLOBAL_WEIGHTS_APPLIED ->|
        |== 8. CMD_EVAL_BATCH ======>| [Val/Test Evaluation]       |<== 8. CMD_EVAL_BATCH ======|
```

---

### 6. Setup & Running Instructions

#### 1. Flash Arduino Firmware
1. The firmware and its `fl_ble.h` / `fl_ble.cpp` dependencies are in `Embed/ArduinoCNN/`.
2. Set a unique BLE device name in `ArduinoCNN.ino` before flashing each board:
   * **Board 1:** `fl_ble_init("RacketFL_01", model_weights, NUM_PARAMS);`
   * **Board 2:** `fl_ble_init("RacketFL_02", model_weights, NUM_PARAMS);`
3. Compile and upload `Embed/ArduinoCNN/ArduinoCNN.ino` to each **Arduino Nano 33 BLE Sense**.

#### 2. Install PC Dependencies
```bash
python -m pip install -r requirements.txt
```

#### 3. Export Selected Players

Edit `SELECTED_PLAYERS` near the top of `federated_learning/training/export_data.py`. For example:

```python
SELECTED_PLAYERS = ["hilmi", "alen"]
```

From the repository root, run:

```bash
python federated_learning/training/export_data.py --export-only
```

The exporter creates `data/ingestion_data/hilmi/` and `data/ingestion_data/alen/`.
It loads the raw recordings using the existing preprocessing code, then exports
only the selected players. Each player gets a stratified 60/20/20 train/validation/test
split and these files, using the same binary formats as the TestC exporter:

* `X_train_raw.bin`, `X_val_raw.bin`, `X_test_raw.bin`: raw windows for Arduino.
* `X_train.bin`, `X_val.bin`, `X_test.bin`: normalized windows for Python/C++ checks.
* `y_train.bin`, `y_val.bin`, `y_test.bin`: class labels.
* `mean.bin`, `std.bin`, `variance.bin`: statistics from that player's training split.
* `initial_weights.bin`: identical initial model weights for every player.
* `dataset_info.txt`: six lines containing split sizes and model input dimensions.

Rerunning overwrites these files in each selected player's folder. Other player
folders and unrelated files are left untouched. Without `--export-only`, the script
also runs the Python reference training for each player and writes
`python_history.npz` and `python_trained_weights.bin`. An export-only run does not
refresh existing Python reference results.

The original `Verifying/TestC/export_dataset.py` remains available for the older
verification workflow. FL selects an exported player with `--player NAME`; `--data-dir PATH` is an alternative for a custom dataset.

#### 4. Launch the Three Coordinated Processes
Open three terminals on the PC (replace `COM5` / `COM6` with your assigned serial ports):

* **Terminal 1 — Central BLE FedAvg Coordinator (from repo root):**
  ```bash
  python federated_learning/training/fl_BLE_PC.py --devices 2 --epochs 10 --run-id run_01
  ```
* **Terminal 2 — Board 1 Serial Trainer (`RacketFL_01`, Hilmi):**
  ```bash
  python federated_learning/training/train_arduino_fl.py --port COM5 --client-id 0 --player hilmi --epochs 10 --run-id run_01
  ```
* **Terminal 3 — Board 2 Serial Trainer (`RacketFL_02`, Alen):**
  ```bash
  python federated_learning/training/train_arduino_fl.py --port COM6 --client-id 1 --player alen --epochs 10 --run-id run_01
  ```

Use the **same `--run-id` and `--epochs` in all terminals**, and a different
`--client-id` for each board. Export each selected player before launching training.
On macOS, replace `COM5` / `COM6` with the actual `/dev/cu.usbmodem...` ports.

`--player hilmi` resolves to `data/ingestion_data/hilmi/` relative to the repository,
regardless of your working directory. It uses that player's entire training split.
Validation and test splits stay separate. `--player` and `--data-dir` cannot be combined.
The old TestC dataset is no longer silently selected by default.

`--num-clients` now defaults to **1** (no additional dataset slicing). It is only
needed to split a single shared dataset: set it to the shard count and use client
IDs from 0 to count minus 1. The coordinator's `--devices` sets the number of BLE boards.

For single-board FL, use `--devices 1` on the coordinator and launch one trainer.

#### Run naming and saved outputs

`run_01` above is a name you choose for one complete experiment, including all
rounds. For another experiment use `run_02` or another new name. Reusing an existing
run/client combination is rejected before connecting to hardware; old results are
never overwritten. An interrupted run is retained too; start again with a new name.

If you omit `--run-id` on the coordinator, it creates and prints a unique UTC timestamp
name, such as `run_20261211_143000_123456Z`. Copy that name into **every** trainer's
`--run-id`. Omitting the option on a trainer creates an independent timestamp folder;
it does not automatically discover the coordinator's run. Run IDs group PC output
files; they do not change the BLE protocol or isolate simultaneous experiments.

For a completed run:

Logs, scores and the trained model of one participant are all kept in one folder:

- `training/results/<run_id>/client_<id>/`:
  - logs: `arduino_initial_results.csv`, `arduino_batch_history.csv`,
    `arduino_history.csv`, `arduino_test_results.csv`
  - model: final `global_weights.bin` retrieved from the Arduino (little-endian float32),
    `initial_weights.bin`, and that player's `mean.bin` and `variance.bin`
  - `metadata.json`
  Final global weights are written after final testing completes; check metadata for
  `status: completed`.
- `training/results/<run_id>/coordinator/`:
  - logs: each round's aggregated weights as `global_weights_round_0001.npy`, etc., and
    `aggregation_history.csv` (timing/sample counts). A round weight file is saved before
    broadcast; `completed_epochs` records successful broadcasts, so a failed run may
    contain one uncommitted aggregate.
  - model: final `global_weights.bin` (little-endian float32) and `global_weights.npy`
  - `metadata.json`

To deploy or run inference, only `global_weights.bin`, `mean.bin` and `variance.bin`
of a client folder are needed; the CSV logs stay on the PC.

Client metadata records the player, dataset path and SHA-256 hashes, seed, sample
counts, epochs, serial port, class order, and elapsed time. It preserves which input
files were used even if ingestion files are later regenerated; hashes identify the
input version but do not store a copy of the complete dataset.

Each client keeps its **own player's normalization statistics**. The coordinator
averages model weights only. For future inference, use the appropriate client's
normalization with the global weights; there is no invented shared mean/variance.
The coordinator's optional `--save PATH` makes an additional `.npy` copy and refuses
to replace existing files.

#### Preserved historical outputs

All seven original files from `FL/results/client_0/` (the folder is now `federated_learning/`) were moved without changing
contents to `federated_learning/training/results/legacy_before_reorganization/client_0/`.
`archive_manifest.json` records their original locations, sizes, and SHA-256 hashes.
In this legacy folder the trained model is named `arduino_trained_weights.bin`
(newer runs use `global_weights.bin`). The original run date and player were not
recorded, so they remain unknown.

The inference folder is prepared for later work; this reorganization does not add
an inference command. Dataset exports remain under `data/ingestion_data/<player>/`.

#### Checks without Arduino hardware

```bash
python -m unittest discover -s federated_learning/tests -v
python federated_learning/training/train_arduino_fl.py --help
python federated_learning/training/fl_BLE_PC.py --help
python federated_learning/training/export_data.py --help
```

The trainer/coordinator tests simulate devices; they do not open serial or BLE connections.

---

### 7. Critical Implementation Notes

* **Windows BLE Write-Echo Filtering:** Because `CTRL_UUID` supports both `BLEWrite` and `BLENotify`, Windows's Bluetooth stack echoes outgoing PC commands (`1`, `3`, or `9` bytes) back into the notification callback. All genuine Arduino status packets are strictly **16 bytes**, so `_on_ctrl_notify` filters `len(data) == 16` to prevent queue corruption.
* **Non-Blocking `handle_end_epoch()`:** `ArduinoCNN.ino` must call `fl_ble_notify_epoch_ready()` inside `handle_end_epoch()` and immediately return to `loop()` so `fl_ble_poll()` services incoming GATT reads/writes continuously while waiting for the second board.
* **Adam Optimizer Step Reset After Sync:** When `fl_ble_has_new_global_weights()` fires, `ArduinoCNN.ino` calls `initialize_training(true, model_weights, NUM_PARAMS)` to load the averaged weights into `CppCNN`, resetting the internal Adam step counter to `0`. `train_arduino_fl.py` resets `expected_step = 0` upon receiving `GLOBAL_WEIGHTS_APPLIED` so subsequent batches stay synchronized.
* **End-to-End CRC-32 Integrity:** Both `fl_ble.cpp` (polynomial `0xEDB88320`) and `fl_ble_PC.py` (`zlib.crc32`) validate the full `4,592`-byte buffer on every upload and download so wireless bit errors are never committed to `model_weights[]`.

</details>

<a id="reference-model-training-federal-learning-readme-md"></a>
<details>
<summary>Federated Learning for IMU-Based Badminton Stroke Recognition</summary>

## Federated Learning for IMU-Based Badminton Stroke Recognition

### 1. Introduction

This experiment investigates the effectiveness of Federated Learning (FL) for IMU-based badminton stroke recognition using TensorFlow/Keras.

The primary objective is to determine whether multiple players can collaboratively train a shared CNN model through Federated Averaging (FedAvg), without combining their raw training datasets for centralized model optimization.

Since different players may have different stroke patterns, movement characteristics, recording conditions and class distributions, a CNN trained exclusively on one player's data may generalize poorly to other players.

Federated learning is investigated as a potential solution to this problem.

The experiment also provides a reference implementation for future verification of the custom NumPy CNN framework and embedded federated learning on Arduino.

### 2. Experiment Objectives

The main objectives of this experiment are:

- Evaluate the classification performance of independently trained player-specific CNN models.
- Investigate the cross-player generalization capability of individual models.
- Determine whether federated learning improves classification performance compared with independent training.
- Investigate the influence of local training epochs and communication frequency.
- Analyze federated model convergence.
- Investigate the differences between client model update directions.
- Evaluate the effect of client-specific and shared normalization parameters.
- Establish a reference for future embedded federated learning implementations.

### 3. Experiment Methods

Three training methods are supported.

#### 3.1 Independent Local Training

Each player trains an independent CNN using only their own training dataset.

Each model uses normalization parameters calculated from its own training data.

All independently trained models start from identical initial weights.

After training, each model is evaluated on the test datasets of all selected players.

```text
Player A dataset → Model A
Player B dataset → Model B
Player C dataset → Model C
Player D dataset → Model D
```

Cross-player evaluation:

```text
             Test datasets
             A    B    C    D

Model A      ✓    ✓    ✓    ✓
Model B      ✓    ✓    ✓    ✓
Model C      ✓    ✓    ✓    ✓
Model D      ✓    ✓    ✓    ✓
```

This experiment establishes two baseline measurements:

- **Own-player performance:** The model is trained and tested on different samples from the same player.
- **Cross-player performance:** The model is trained on one player and tested on another player.

During cross-player evaluation, normalization parameters from the trained model are used instead of those from the test player.

#### 3.2 Independent Training with Global Normalization

This optional control experiment uses the same independent training procedure, but all players share globally aggregated normalization parameters.

Each model is still trained exclusively on its corresponding player's training dataset.

This experiment helps distinguish improvements caused by shared normalization from improvements caused by federated model aggregation.

Enable this experiment using:

```python
independent_global_norm_flag = True
```

#### 3.3 Federated Learning

Each player represents an individual federated client.

A central server maintains a global CNN model and distributes its parameters to all participating clients.

Each client independently trains a local CNN using its own dataset. The locally trained parameters are subsequently aggregated into a new global model.

```text
                 Global CNN
                     |
             Distribute weights
                     |
       +------+------+------+------+
       |             |             |
    Client A      Client B      Other clients
       |             |             |
    Local CNN     Local CNN     Local CNN
    Training      Training      Training
       |             |             |
       +-------------+-------------+
                     |
                  FedAvg
                     |
             Updated global CNN
                     |
              Next training round
```

All clients participate in every communication round.

A fresh local optimizer is initialized at the beginning of each round.

### 4. Dataset

The experiment uses the existing `IMUDataLoader`:

```python
from data_collector.process_data import IMUDataLoader
```

Raw IMU recordings are loaded from:

```text
data/raw/
```

#### 4.1 Input Dimensions

The default dataset configuration is:

```python
WINDOW_SIZE = 200
NUM_CHANNELS = 6
NUM_CLASSES = 4
MAX_SAMPLES = 2000
```

Each extracted IMU sample has the following dimensions:

```text
(200, 6)
```

The six channels represent:

| Channel | Description |
|---|---|
| ax | X-axis acceleration |
| ay | Y-axis acceleration |
| az | Z-axis acceleration |
| gx | X-axis angular velocity |
| gy | Y-axis angular velocity |
| gz | Z-axis angular velocity |

#### 4.2 Classification Classes

| Label | Class |
|---:|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

#### 4.3 Player Selection

The participating players can be configured using:

```python
selected_players = [
    "alen",
    "hilmi",
    "player_YunzheChen",
    "ning"
]
```

Each selected player is treated as an independent client.

#### 4.4 Dataset Partitioning

Each player's dataset is independently divided into training, validation and test datasets.

| Dataset | Ratio |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Test | 20% |

Stratified sampling is used to preserve the class distribution as much as possible.

```python
RANDOM_STATE = 42

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2
```

The same dataset partitions are reused across independent and federated training experiments.

Training indices, validation indices, test indices and local normalization parameters are saved to support reproducibility.

### 5. Dataset Caching

To avoid repeatedly loading raw CSV files and extracting IMU windows, the processed dataset can be cached in:

```text
data/processed/federated_dataset.npz
```

The following flags control caching:

```python
load_npz_flag = True
save_npz_flag = True
```

| Flag | Description |
|---|---|
| `load_npz_flag` | Load an existing cached dataset |
| `save_npz_flag` | Save extracted windows to the cache |

The cached dataset contains player names, extracted IMU windows, class labels, window size and maximum sample settings.

The script checks whether the cached window size and maximum sample settings match the current configuration.

If new raw recordings are added, disable cache loading to regenerate the dataset:

```python
load_npz_flag = False
save_npz_flag = True
```

### 6. CNN Architecture

The CNN is constructed using the existing TensorFlow model builder:

```python
from Verifying.model_training.cnn_model import build_cnn
```

The currently effective CNN configuration is:

```python
config = {
    "filters": [10],
    "kernel_sizes": [10],
    "strides": [4],
    "dense_units": 16,
    "pool_size": 2,
    "pooling_type": "average",
    "global_pooling": "max",
    "l2_reg": 0.001,
    "dropout_rate": 0,
    "spatial_dropout_rate": 0,
    "learning_rate": 0.001
}
```

The configuration controls the convolutional layers, pooling operations, dense layer, regularization and learning rate.

An alternative configuration is:

```python
config = {
    "filters": [16],
    "kernel_sizes": [10],
    "strides": [4],
    "dense_units": 8,
    "pool_size": 2,
    "pooling_type": "average",
    "global_pooling": "max",
    "l2_reg": 0.001,
    "dropout_rate": 0,
    "spatial_dropout_rate": 0,
    "learning_rate": 0.001
}
```

Only one configuration should be active at a time.

The script currently contains both configuration assignments. Python uses the second assignment, which overwrites the first one.

The CNN architecture is printed using:

```python
initial_model.summary()
```

### 7. Data Normalization

#### 7.1 Local Z-Normalization

Each player calculates its channel-wise mean and variance using only its local training dataset.

The normalization operation is:

```text
X_normalized = (X - mean) / (std + epsilon)
```

The same normalization parameters are applied to the corresponding training, validation and test datasets.

The numerical stability constant is:

```python
EPSILON = 1e-8
```

Validation and test datasets are not used to calculate normalization parameters.

#### 7.2 Federated Global Normalization

For federated training, all clients use a common set of normalization parameters.

Instead of combining raw IMU recordings, the server aggregates the statistical information calculated independently by each client.

The aggregation weight is:

```text
alpha_i = observations_i / total_observations
```

The global mean is:

```text
global_mean = Σ alpha_i × local_mean_i
```

Using the law of total variance, the global variance is:

```text
global_var = Σ alpha_i × [
    local_var_i
    + (local_mean_i - global_mean)²
]
```

The global standard deviation is:

```text
global_std = sqrt(global_var)
```

The aggregated variance accounts for both:

- Variation within individual client datasets.
- Differences between individual client means.

All federated clients subsequently normalize their data using the same global mean and standard deviation.

This ensures that all local CNN models operate within a common normalized feature space.

### 8. Federated Averaging

During each communication round, all clients receive the same global model parameters.

Each client performs local training for a predefined number of epochs.

The server aggregates the resulting local model parameters using sample-weighted averaging.

```text
global_weights = Σ (N_i / N_total) × local_weights_i
```

Where:

- `N_i` is the number of training samples on client `i`.
- `N_total` is the total number of training samples across all clients.
- `local_weights_i` contains the trained parameters of client `i`.

The aggregation applies to all model parameter tensors, including convolutional kernels, dense weights and biases.

The implementation is:

```python
def fedavg(local_weights, sample_counts):

    total_samples = sum(sample_counts)

    aggregated_weights = [
        np.zeros_like(w)
        for w in local_weights[0]
    ]

    for weights, num_samples in zip(
        local_weights,
        sample_counts
    ):

        alpha = num_samples / total_samples

        for i, w in enumerate(weights):

            aggregated_weights[i] += alpha * w

    return aggregated_weights
```

### 9. Federated Learning Experiment Design

#### 9.1 Training Budget

The total number of local training epochs per client is fixed across all experiments.

```python
BATCH_SIZE = 8

TOTAL_EPOCHS = 100

LOCAL_EPOCHS_LIST = [
    5, 10, 20
]

INDEPENDENT_EPOCHS = TOTAL_EPOCHS
```

The number of communication rounds is automatically calculated as:

```python
num_rounds = TOTAL_EPOCHS // local_epochs
```

#### 9.2 Experiment Schedule

| Method | Local epochs per round | Communication rounds | Total epochs per client |
|---|---:|---:|---:|
| Independent | 100 | 0 | 100 |
| FedAvg_E5 | 5 | 20 | 100 |
| FedAvg_E10 | 10 | 10 | 100 |
| FedAvg_E20 | 20 | 5 | 100 |

Keeping the cumulative local epochs constant allows the influence of aggregation frequency to be investigated under the same per-client epoch budget.

A smaller number of local epochs results in more frequent communication and model aggregation.

A larger number of local epochs reduces communication requirements but may increase the divergence between local models.

#### 9.3 Common Initial Weights

All independent models and federated configurations start from the same initial model parameters.

```python
tf.keras.utils.set_random_seed(RANDOM_STATE)

initial_model = build_cnn(config)

initial_weights = initial_model.get_weights()
```

This reduces the influence of different random initializations when comparing training methods.

Each federated experiment is restarted from these common initial weights.

### 10. Model Evaluation

#### 10.1 Classification Metrics

The following metrics are calculated for each evaluated model:

| Metric | Description |
|---|---|
| Accuracy | Overall classification accuracy |
| Macro F1 | Mean F1 score across all four classes |
| Present-class F1 | Mean F1 across classes present in the evaluation dataset |
| Forehand F1 | F1 score for forehand strokes |
| Backhand F1 | F1 score for backhand strokes |
| Overhead F1 | F1 score for overhead strokes |
| Idle F1 | F1 score for idle samples |
| CE loss | Pure cross-entropy loss |
| Regularization loss | Model regularization penalty |
| Total loss | Cross-entropy plus regularization loss |

The present-class F1 metric is useful when individual players do not have recordings for every classification category.

#### 10.2 Loss Decomposition

TensorFlow's model evaluation reports the total loss, including regularization.

The script separates the cross-entropy and regularization components:

```python
total_loss = float(evaluation["loss"])

reg_loss = (
    float(tf.add_n(model.losses).numpy())
    if model.losses
    else 0.0
)

ce_loss = total_loss - reg_loss
```

This allows classification convergence to be analyzed separately from the weight regularization penalty.

#### 10.3 Global Model Evaluation

The global CNN is evaluated before federated training begins, at communication round zero.

After every aggregation round, the updated global CNN is evaluated on the training and validation datasets of all participating clients.

The following summary metrics are recorded:

- Sample-weighted training cross-entropy loss.
- Sample-weighted validation cross-entropy loss.
- Mean training accuracy across players.
- Mean validation accuracy across players.
- Mean training macro F1 across players.
- Mean validation macro F1 across players.

Cross-entropy losses are weighted by the corresponding dataset sizes, while classification metrics give equal importance to every player.

### 11. Client Model Update Analysis

In addition to classification performance, the experiment investigates how local CNN models evolve during federated training.

#### 11.1 Local Model Drift

Local model drift is the Euclidean distance between a locally trained model and the global model before aggregation.

```text
local_drift_i = ||local_weights_i - global_weights||₂
```

The mean local drift is calculated across all participating clients.

A large local drift indicates that a client has significantly modified the received global parameters during local training.

#### 11.2 Global Model Update

The global model update is the Euclidean distance between consecutive global models.

```text
global_update = ||global_weights_new - global_weights_old||₂
```

This metric describes how much the global model changes after each communication round.

#### 11.3 Client Update Cosine Similarity

The update vector of client `i` is:

```text
delta_i = local_weights_i - global_weights
```

The cosine similarity between two client updates is:

```text
cosine(i, j) =
    dot(delta_i, delta_j)
    / (norm(delta_i) × norm(delta_j))
```

The mean pairwise cosine similarity is recorded for every communication round.

| Cosine similarity | Interpretation |
|---|---|
| Close to +1 | Client updates have similar directions |
| Close to 0 | Client updates are approximately orthogonal |
| Negative | Client updates partially oppose each other |
| Close to -1 | Client updates have opposite directions |

These metrics help investigate client heterogeneity and the influence of local training epochs on federated convergence.

A small global update combined with large local drift may indicate that different client updates are partially cancelling each other during aggregation.

### 12. Federated Learning Gain

The federated model is compared against independently trained models using three performance references:

1. Own-player independent model performance.
2. Mean cross-player independent model performance.
3. Federated global model performance.

#### Accuracy Gain

```text
accuracy_gain =
    federated_accuracy - own_player_accuracy
```

```text
cross_accuracy_gain =
    federated_accuracy - mean_cross_player_accuracy
```

#### F1 Gain

```text
f1_gain =
    federated_f1 - own_player_f1
```

#### Cross-Entropy Reduction

```text
ce_reduction =
    own_player_ce - federated_ce
```

Positive gains indicate an improvement over the corresponding baseline.

This comparison makes it possible to investigate whether federated learning improves cross-player robustness and whether such improvements come at the cost of player-specific classification performance.

### 13. Experiment Configuration Flags

The experiment can be controlled through the flags defined at the beginning of the script.

```python
load_npz_flag = True
save_npz_flag = True

independent_training_flag = True
federated_training_flag = True

independent_global_norm_flag = False

save_results_flag = True
save_models_flag = True
plot_flag = True
```

| Flag | Function |
|---|---|
| `load_npz_flag` | Load cached IMU windows |
| `save_npz_flag` | Save processed dataset |
| `independent_training_flag` | Run independent local training |
| `federated_training_flag` | Run FedAvg experiments |
| `independent_global_norm_flag` | Run the independent global-normalization control experiment |
| `save_results_flag` | Save experiment settings, metrics, histories and figures |
| `save_models_flag` | Save trained Keras models |
| `plot_flag` | Generate result visualizations |

#### Run Independent Training Only

```python
independent_training_flag = True
federated_training_flag = False
independent_global_norm_flag = False
```

#### Run Federated Learning Only

```python
independent_training_flag = False
federated_training_flag = True
independent_global_norm_flag = False
```

#### Run All Comparison Experiments

```python
independent_training_flag = True
federated_training_flag = True
independent_global_norm_flag = True
```

### 14. How to Run

#### 14.1 Install Dependencies

Activate the existing project virtual environment and install the required packages:

```bash
python -m pip install numpy pandas tensorflow scikit-learn matplotlib
```

#### 14.2 Project Structure

The simulation lives in `Verifying/model_training/`. It reads raw recordings from
`data/raw/` and writes its cache and results next to the scripts:

```text
racket-ai/
├── data/
│   └── raw/
├── data_collector/
│   └── process_data.py
└── Verifying/
    └── model_training/
        ├── cnn_model.py
        ├── federal_learning.py      # federated learning simulation
        ├── training_python.py       # centralized training / grid search
        ├── processed/               # dataset cache (git-ignored)
        └── results/
            └── federated/
```

The project root is automatically determined using:

```python
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]
```

#### 14.3 Run the Experiment

From the project root:

```bash
python Verifying/model_training/federal_learning.py
python Verifying/model_training/training_python.py   # centralized baseline
```

Before execution, configure the selected players, CNN architecture, experiment flags and local epoch settings.

The script automatically creates the required processed-data and result directories.

### 15. Experiment Outputs

Every experiment execution creates a timestamped output directory:

```text
results/federated/YYYYMMDD_HHMMSS/
```

This prevents normal successive experiment executions from overwriting previous results.

#### 15.1 Reproducibility Files

| File | Description |
|---|---|
| `experiment_config.json` | Complete saved experiment configuration |
| `dataset_partitions.npz` | Per-player dataset indices and normalization statistics |
| `initial_weights.npz` | Common initial CNN parameters |
| `global_normalization.npz` | Aggregated normalization parameters |

#### 15.2 Performance Results

| File | Description |
|---|---|
| `independent_results.csv` | Independent model evaluation results |
| `independent_globalnorm_results.csv` | Optional global-normalization control results |
| `all_results.csv` | Combined evaluation results |
| `accuracy_matrix.csv` | Cross-player accuracy comparison |
| `macro_f1_matrix.csv` | Cross-player macro F1 comparison |
| `present_class_f1_matrix.csv` | Present-class F1 comparison |
| `ce_loss_matrix.csv` | Cross-entropy loss comparison |
| `total_loss_matrix.csv` | Total loss comparison |
| `reg_loss_matrix.csv` | Regularization loss comparison |
| `forehand_f1_matrix.csv` | Forehand classification performance |
| `backhand_f1_matrix.csv` | Backhand classification performance |
| `overhead_f1_matrix.csv` | Overhead classification performance |
| `idle_f1_matrix.csv` | Idle classification performance |
| `federated_gain.csv` | Per-player federated learning gains |
| `mean_federated_gain.csv` | Mean federated learning gains |
| `federated_summary.csv` | Summary of federated configurations |

Files are generated according to the enabled experiment and saving flags.

#### 15.3 Federated Training Histories

Each federated configuration generates separate history files.

For example:

```text
FedAvg_E5_test_results.csv
FedAvg_E5_round_history.csv
FedAvg_E5_client_history.csv
FedAvg_E5_summary_history.csv
```

The combined histories are saved as:

```text
all_round_history.csv
all_client_history.csv
all_summary_history.csv
```

These files distinguish between:

- Local model performance before aggregation.
- Global model performance after aggregation.
- Per-player classification performance.
- Overall federated convergence.
- Model parameter distances and update similarity.

#### 15.4 Saved Models

Independent models are saved separately for each player.

```text
Independent_alen.keras
Independent_alen_normalization.npz

Independent_hilmi.keras
Independent_hilmi_normalization.npz
```

Federated global models are saved for each local epoch configuration:

```text
FedAvg_E5.keras
FedAvg_E5_normalization.npz

FedAvg_E10.keras
FedAvg_E10_normalization.npz

FedAvg_E20.keras
FedAvg_E20_normalization.npz
```

Each normalization archive contains the corresponding mean, standard deviation and epsilon.

### 16. Visualization

All generated figures are saved in:

```text
results/federated/YYYYMMDD_HHMMSS/figures/
```

The experiment produces several categories of visualizations.

#### 16.1 Cross-Player Comparison Matrices

Heatmaps compare independently trained models and federated models across all selected players.

The rows represent trained models, while the columns represent test players.

The final column reports the mean performance across players.

#### 16.2 Independent Training Curves

Training and validation loss and accuracy curves are generated for independently trained models.

#### 16.3 Federated Convergence

Federated convergence is plotted against cumulative local training epochs rather than communication rounds.

This allows different local epoch configurations to be compared using the same training budget.

The convergence figures include:

- Weighted training cross-entropy loss.
- Weighted validation cross-entropy loss.
- Mean training and validation accuracy.
- Mean training and validation macro F1.
- Mean local weight distance.
- Global weight distance.
- Mean client update cosine similarity.

#### 16.4 Individual Player Convergence

The convergence behavior of the global model is visualized separately for each player.

This helps identify whether the federated model benefits all clients equally or whether certain clients experience lower classification performance.

#### 16.5 Final Performance versus Local Epochs

Final classification accuracy, macro F1 and cross-entropy loss are plotted against the number of local epochs per communication round.

Independent own-player and cross-player performance are included as reference baselines when available.

### 17. Selection of Federated Configuration

The script summarizes the final performance of every federated configuration.

The best configuration is selected primarily using the final mean validation macro F1 score.

If two configurations have the same validation F1, the configuration with lower validation cross-entropy loss is preferred.

```python
ranked_df = federated_summary_df.sort_values(
    [
        "final_val_f1",
        "final_val_ce"
    ],
    ascending=[
        False,
        True
    ]
)
```

Test performance is reported separately and is not used as the configuration-ranking criterion.

### 18. Experimental Considerations

The experiment is designed to provide a controlled comparison between independent training and federated learning.

The following conditions are maintained across training methods:

- Identical CNN architecture.
- Identical initial model weights.
- Identical per-player dataset partitions.
- Identical batch size.
- Identical configured learning rate.
- Identical cumulative local epoch budget.

However, independent training uses a continuous optimizer state, while federated training resets the local optimizer at every communication round.

Consequently, changing the local epoch setting also changes the optimizer reset frequency.

The optional independent global-normalization experiment is recommended when investigating whether performance improvements originate from federated model aggregation or shared normalization.

### 19. Current Limitations

- Federated clients and the server are simulated on a single computer.
- Actual Bluetooth communication is not implemented.
- All selected clients participate in every communication round.
- Local optimizer states are reset after each round.
- Only a single configured CNN architecture is evaluated per execution.
- No differential privacy or secure aggregation mechanism is implemented.
- Federated test evaluation uses held-out samples from participating players rather than entirely unseen players.
- Equal cumulative epochs do not necessarily imply identical numbers of optimizer updates across clients.
- Cached data must be regenerated when the underlying raw dataset changes.

The experiment verifies the federated learning algorithm and its classification performance rather than providing a complete distributed deployment system.

### 20. Future Development

The TensorFlow implementation provides a reference for subsequent development:

- Verification against the custom NumPy CNN framework.
- Manual forward and backward propagation.
- Comparison of TensorFlow and custom CNN gradients.
- C/C++ implementation of CNN operations.
- Embedded local training and inference.
- Bluetooth-based model parameter exchange.
- Server-side federated averaging.
- Continual learning for new players.
- Player-specific model personalization.
- Evaluation on resource-constrained embedded devices.

The long-term objective is to implement collaborative badminton stroke recognition in which individual embedded devices can perform local model training and exchange trained model parameters with a central aggregation server.

</details>

