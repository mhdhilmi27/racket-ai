# RacketAI

**Learn from multiple players. Recognize strokes. Adapt to each player.**

![Platform](https://img.shields.io/badge/board-Arduino%20Nano%2033%20BLE%20Sense-00979D)
![Python](https://img.shields.io/badge/python-3.13-3776AB)
![Learning](https://img.shields.io/badge/learning-on--device%20%7C%20federated%20%7C%20continual-6f42c1)

RacketAI brings badminton stroke recognition and model training to an Arduino Nano
33 BLE Sense mounted on a racket. A compact CNN uses accelerometer and gyroscope
data to recognize **forehand, backhand, overhead, and idle** movements.

Each board can train locally or join **federated learning**, where a PC averages
the boards' model weights over Bluetooth Low Energy (BLE). Raw player data never
leaves its own board's training process. A saved model runs standalone on the racket
and can be **personalized on the device** with a few new samples.

[Watch the demo for live inference](https://youtu.be/ZN2kE-pkD3c)· [demo for continual learning](https://www.youtube.com/watch?v=9drA3x2wTNQ) · [Quick start](#quick-start) · [Usage](#usage) · [Full documentation](docs/documentation.md)

## System overview

![RacketAI system overview: collect recordings over USB, train models on Arduino boards with BLE federated averaging, then deploy for live recognition and continual learning.](docs/diagrams/racketai_system_overview_horizontal.png)

## Demo

[![Watch the RacketAI demo on YouTube](https://img.youtube.com/vi/ZN2kE-pkD3c/hqdefault.jpg)](https://youtu.be/ZN2kE-pkD3c)

## Features

| Feature | Description |
|---|---|
| **On-device training** | Train the CNN directly on the Arduino; the PC only streams labeled samples over USB. |
| **Federated learning** | Several boards train on their own player's data; the PC averages weights over BLE (FedAvg). |
| **Live recognition** | Classify strokes on the racket and show predictions through LEDs or the terminal. |
| **Continual learning** | Personalize a loaded model with 8 new samples, trained entirely on the board. |
| **Persistent models** | Weights and normalization are saved to flash and survive power-off. |
| **One launcher** | `racket.py` covers collection, datasets, training, evaluation, deployment and results. |

---

## Quick start

### 1. Requirements

| Hardware | Software |
|---|---|
| Arduino Nano 33 BLE Sense (original, LSM9DS1 IMU) | Arduino IDE 2.x + `Arduino Mbed OS Nano Boards` |
| Arduino TinyML Shield | Arduino libraries: `ArduinoBLE`, `Harvard_TinyMLx` |
| USB **data** cable | Python 3 (tested on 3.13) |
| Computer with Bluetooth LE (for federated learning) | macOS, Windows or Linux |

### 2. One-time board setup

Do these once per computer and board. Step-by-step instructions are in the
[hardware setup guide](docs/documentation.md#hardware-setup), and you can also print them with `python racket.py guide setup`.

1. Install Arduino IDE, the board package and the two libraries above.
2. Copy `Embed/CppCNN` into your Arduino `libraries` folder.
3. **Edit the board's linker script** to reserve flash for model storage (back it up first).
4. Upload the firmware to each board:

| Firmware | Used by | Notes |
|---|---|---|
| `Embed/ArduinoCNN/ArduinoCNN.ino` | `train`, `fl`, `evaluate`, `upload`, `live`, `erase`, continual learning | Give each board a unique `DEVICE_NAME` (`RacketFL_01`, `RacketFL_02`, …) |
| `data_collector/firmware/firmware.ino` | `collect` only | Re-upload `ArduinoCNN` afterwards |

> Close the Arduino **Serial Monitor** before running any command, because it blocks the port.

### 3. Install the Python environment

```bash
git clone https://github.com/mhdhilmi27/racket-ai.git
cd racket-ai

python3 -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Activate the environment in every new terminal. Run all commands from the repository root.

### 4. Try it with the included model (no training needed)

The repository ships with a finished 3-player federated model (`fl3_globalnorm_50_epochs`).
With `ArduinoCNN` firmware uploaded and the board in learning mode (purple LED):

```bash
python racket.py ports                                   # find your board
python racket.py upload --run-id fl3_globalnorm_50_epochs --model coordinator --norm-from client_0
# triple-click the Shield button: purple → white (live mode)
python racket.py live                                    # swing the racket
```

---

## Usage

All features go through one launcher, `racket.py`. You can use it in two ways:

**Interactive menu:** run it with no arguments and answer the prompts.

```bash
python racket.py
```

```text
RacketAI
1. Collect recordings to PC
2. Prepare datasets
3. Train one Arduino
4. Federated learning (PC BLE + Arduino trainers)
5. Evaluate a saved model
6. Upload / restore a model
7. Display live predictions
8. Continual learning instructions
9. Delete saved Arduino model
10. View runs and results
11. Hardware setup instructions
12. List serial ports
0. Exit
```

**Direct commands:** `python racket.py <command> [options]`.

| Command | What it does | Board state |
|---|---|---|
| [`ports`](#ports--list-serial-ports) | List serial ports | any |
| [`collect`](#collect--record-labeled-strokes) | Record labeled stroke CSVs to the PC | collector firmware |
| [`export`](#export--prepare-datasets) | Build train/val/test splits, normalization and initial weights | none |
| [`train`](#train--train-one-arduino) | Train on one Arduino over USB | learning (purple) |
| [`fl`](#fl--federated-learning) | Run a full federated session (coordinator + all boards) | learning (purple) |
| [`fl-coordinator`, `fl-client`](#manual-federated-learning) | Run federated components in separate terminals | learning (purple) |
| [`evaluate`](#evaluate--test-a-model) | Test a saved model on a player's held-out data | learning (purple) |
| [`upload`](#upload--deploy-a-model) | Upload, verify and save a model to flash | learning (purple) |
| [`live`](#live--show-predictions) | Show live stroke predictions | live (white) |
| [`erase`](#erase--delete-the-saved-model) | Delete the model stored in flash | learning (purple) |
| [`results`](#results--view-runs) | List training runs and evaluation scores | none |
| [`guide`](#guide--built-in-instructions) | Print setup or continual-learning instructions | none |

**Options available on every hardware command**

| Option | Description |
|---|---|
| `--port PORT` | Serial port, e.g. `/dev/cu.usbmodem1101` or `COM4`. If omitted, one connected Arduino is auto-detected. |
| `--dry-run` | Print the underlying commands without touching hardware or writing files. |
| `-h`, `--help` | Show the command's options, e.g. `python racket.py train --help`. |

**Board modes:** triple-click the Shield button to cycle
learning (purple) → live inference (white) → collection (LED off) → learning.

### `ports` — list serial ports

```bash
python racket.py ports
```

### `collect` — record labeled strokes

Requires `data_collector/firmware/firmware.ino`.

| Option | Required | Description |
|---|---|---|
| `--player NAME` | ✔ | Player name; recordings are tagged with it |
| `--port PORT` | | Serial port |

```bash
python racket.py collect --player alen
python racket.py collect --player hilmi --port /dev/cu.usbmodem1101
```

On the board: **double-click** selects the class, **single-click** starts (purple = get ready),
perform **one stroke while the LED is yellow**, then single-click to stop.
Files are saved to `data/raw/<class>/`. Press Ctrl+C to finish. Inspect recordings with
`Verifying/notebooks/IMU_data_visualization.ipynb`.

### `export` — prepare datasets

| Option | Required | Description |
|---|---|---|
| `--players NAME [NAME ...]` | ✔ | One or more players |
| `--mode single\|federated` | ✔ | `single`: per-player normalization. `federated`: shared normalization computed across all listed players |

```bash
python racket.py export --mode single --players alen
python racket.py export --mode federated --players alen hilmi ning
```

The output goes to `data/ingestion_data/<player>/`. For federated runs, export **all participants in one command**.
Included players: `alen`, `hilmi`, `ning`, `player_YunzheChen`.

### `train` — train one Arduino

| Option | Required | Default | Description |
|---|---|---|---|
| `--players NAME [NAME ...]` | ✔ | | Player data to train on; several players are pooled on this one board |
| `--epochs N` | | `50` | Training epochs |
| `--run-id ID` | | timestamp | Name of the output folder |
| `--port PORT` | | auto | Serial port |

```bash
python racket.py train --players alen --epochs 50 --run-id solo_alen_50
python racket.py train --players alen hilmi ning --epochs 50 --run-id pooled_50 --port /dev/cu.usbmodem1101
```

Results are saved to `federated_learning/training/results/<run-id>/on_device/`, and the model is saved to flash.

### `fl` — federated learning

Starts **one PC BLE coordinator and one USB trainer per board** together.
Each board needs `ArduinoCNN` firmware with a unique `RacketFL_` name, its own USB port, and Bluetooth enabled on the PC.

| Option | Required | Default | Description |
|---|---|---|---|
| `--client PLAYER PORT` | ✔ | | Add one board, repeating once per board; client IDs are 0, 1, 2… in order |
| `--run-id ID` | ✔ | | Output folder name (use a new one each run) |
| `--epochs N` | | `50` | Federated rounds |
| `--quiet` | | | Hide per-batch trainer output |

```bash
# 1. export all participants together
python racket.py export --mode federated --players alen hilmi ning

# 2. run federated training (macOS ports shown; Windows uses COM4, COM5, …)
python racket.py fl --run-id fl3_new_50 --epochs 50 \
  --client alen  /dev/cu.usbmodem1101 \
  --client hilmi /dev/cu.usbmodem1201 \
  --client ning  /dev/cu.usbmodem1301
```

Ctrl+C stops every process. If a run is interrupted, reset the boards and use a new `--run-id`.
Results are saved to `federated_learning/training/results/<run-id>/coordinator/` and `client_N/`.

<a id="manual-federated-learning"></a>
#### Manual federated learning (one terminal per process)

Use this mode for debugging. Start the coordinator first, then the clients, using the same `--run-id` and `--epochs` everywhere.

| `fl-coordinator` option | Required | Description |
|---|---|---|
| `--devices N` | ✔ | Number of boards to wait for |
| `--run-id ID` | ✔ | Output folder name |
| `--epochs N` | | Rounds (default `50`) |
| `--save FILE` | | Extra `.npy` export of the global weights |

| `fl-client` option | Required | Description |
|---|---|---|
| `--client-id N` | ✔ | Board index (0, 1, 2…) |
| `--player NAME` / `--data-dir DIR` | ✔ (one) | Training data source |
| `--run-id ID` | ✔ | Same as the coordinator |
| `--epochs N` | | Default `50` |
| `--num-clients N` | | Dataset shard count (default `1`), not the board count |
| `--seed N` | | Default `42` |
| `--quiet`, `--port PORT` | | As above |

```bash
python racket.py fl-coordinator --devices 3 --epochs 50 --run-id fl3_manual_50                                     # terminal 1
python racket.py fl-client --port /dev/cu.usbmodem1101 --client-id 0 --player alen  --epochs 50 --run-id fl3_manual_50  # terminal 2
python racket.py fl-client --port /dev/cu.usbmodem1201 --client-id 1 --player hilmi --epochs 50 --run-id fl3_manual_50  # terminal 3
python racket.py fl-client --port /dev/cu.usbmodem1301 --client-id 2 --player ning  --epochs 50 --run-id fl3_manual_50  # terminal 4
```

### `evaluate` — test a model

Uploads the selected weights temporarily, runs the player's test split on the board,
and prints accuracy and a confusion matrix.

| Option | Required | Default | Description |
|---|---|---|---|
| `--run-id ID` | ✔ | | Training run to load |
| `--player NAME` | ✔ | | Test player (dataset must be exported) |
| `--model NAME` | | `client_0` | `client_N`, `coordinator` or `on_device` |
| `--norm-from NAME` | | | Normalization source; **required for `coordinator`** (e.g. `client_0`) |
| `--no-save` | | | Print only; do not write a report |
| `--port PORT` | | auto | Serial port |

```bash
python racket.py evaluate --run-id solo_alen_50 --model on_device --player alen
python racket.py evaluate --run-id fl3_globalnorm_50_epochs --model client_0 --player ning
python racket.py evaluate --run-id fl3_globalnorm_50_epochs --model coordinator --norm-from client_0 --player player_YunzheChen
```

Reports are saved to `federated_learning/inference/results/`.

### `upload` — deploy a model

Uploads weights and normalization, reads the weights back to verify them, then saves to flash.
Stop any BLE coordinator first. Wait for `MODEL UPLOAD COMPLETED`.

| Option | Required | Default | Description |
|---|---|---|---|
| `--run-id ID` / `--model-dir DIR` | ✔ (one) | | Load from a training run or from any model folder |
| `--model NAME` | | `client_0` | With `--run-id`: `client_N`, `coordinator` or `on_device` |
| `--norm-from NAME` | | | Normalization source; required for `coordinator` |
| `--weights-file FILE` | | | With `--model-dir`: weights filename |
| `--norm-dir DIR` | | model dir | With `--model-dir`: folder holding normalization files |
| `--port PORT` | | auto | Serial port |

```bash
python racket.py upload --run-id fl3_globalnorm_50_epochs --model client_0
python racket.py upload --run-id fl3_globalnorm_50_epochs --model coordinator --norm-from client_0
python racket.py upload --run-id solo_alen_50 --model on_device
python racket.py upload --model-dir federated_learning/training/results/solo_alen_50/on_device/trained_model --weights-file weights.bin
```

Uploading the original model again also restores it after on-device personalization.

### `live` — show predictions

Triple-click the Shield button from purple to **white**, then:

```bash
python racket.py live
python racket.py live --port /dev/cu.usbmodem1101
```

Only `Stroke: ...` lines are shown. Ctrl+C stops the reader but not the board; the racket keeps
recognizing strokes without the PC.

### Continual learning — personalize on the board

Continual learning runs on the Arduino itself and needs no Python process. To print the button procedure:

```bash
python racket.py guide continual
```

In short: load a model → triple-click from live mode to collection mode → record **2 samples per class**
(8 in total) → double-click to train. The board saves the new model and returns to live mode.
See the [full procedure](docs/documentation.md#continual-learning).

### `erase` — delete the saved model

```bash
python racket.py erase
python racket.py erase --port /dev/cu.usbmodem1101
```

You must type `DELETE` to confirm. This removes the model from flash but keeps the firmware.

### `results` — view runs

```bash
python racket.py results                                     # all runs and evaluation scores
python racket.py results --run-id fl3_globalnorm_50_epochs   # one run
```

### `guide` — built-in instructions

```bash
python racket.py guide setup       # hardware and firmware setup
python racket.py guide continual   # on-device personalization steps
```

### Preview without hardware

Add `--dry-run` to any command to see what it would run:

```bash
python racket.py fl --run-id preview --epochs 5 --client alen COM4 --client hilmi COM5 --dry-run
```

---

## Typical workflows

**Solo:** one player, one board

```bash
python racket.py export --mode single --players alen
python racket.py train  --players alen --epochs 50 --run-id solo_alen_50
python racket.py evaluate --run-id solo_alen_50 --model on_device --player alen
python racket.py upload --run-id solo_alen_50 --model on_device
python racket.py live
```

**Federated:** three players, three boards

```bash
python racket.py export --mode federated --players alen hilmi ning
python racket.py fl --run-id fl3_50 --epochs 50 --client alen PORT1 --client hilmi PORT2 --client ning PORT3
python racket.py evaluate --run-id fl3_50 --model coordinator --norm-from client_0 --player player_YunzheChen
python racket.py upload --run-id fl3_50 --model coordinator --norm-from client_0
python racket.py live
```

## Project structure

```text
racket-ai/
├── racket.py                  # launcher for every feature
├── Embed/
│   ├── ArduinoCNN/            # main firmware: training, BLE FL, live inference, continual learning
│   └── CppCNN/                # custom C++ CNN library (Arduino + PC)
├── data_collector/            # collector firmware and PC recording scripts
├── data/                      # raw recordings, processed and exported datasets
├── federated_learning/
│   ├── training/              # export, USB trainers, BLE coordinator, results/
│   ├── inference/             # evaluation and model upload, results/
│   └── finalresults/          # 1-player vs 2/3-player FL comparison
├── Verifying/                 # Python / PC C++ / Arduino verification
│   ├── model_training/        # TensorFlow reference CNN and FL simulation (PC only)
│   └── notebooks/             # data visualization and model reference
└── docs/                      # documentation.md and diagrams
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Port busy / no Arduino found | Close Serial Monitor, check the cable is a data cable, run `racket.py ports`, pass `--port` |
| `ERROR_BLE_BUSY` or FL waits forever | Power only the participating `RacketFL_` boards, reset them, use a new `--run-id` |
| FL rejects normalization | Re-export all participants together with `--mode federated` |
| Live output is quiet | Make sure the board is white (live mode) and a model has been uploaded |
| Model gone after power-off | The linker script was not modified; see [setup](docs/documentation.md#hardware-setup) |

More cases are covered in [docs/documentation.md#troubleshooting](docs/documentation.md#troubleshooting).

## Documentation

Everything else is in **[docs/documentation.md](docs/documentation.md)**:
[Setup](docs/documentation.md#hardware-setup) ·
[Workflows](docs/documentation.md#practical-workflows) ·
[Execution details](docs/documentation.md#execution-details) ·
[Continual learning](docs/documentation.md#continual-learning) ·
[Troubleshooting](docs/documentation.md#troubleshooting) ·
[Verification](docs/documentation.md#verification) ·
[Technical reference](docs/documentation.md#historical-reference)
