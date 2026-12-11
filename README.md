# RacketAI

RacketAI recognizes badminton strokes from IMU data (3-axis accelerometer and gyroscope) on an **Arduino Nano 33 BLE Sense**. A small CNN is trained **on the Arduino itself** with **federated learning**: every board trains on its own player's data, and a PC averages the boards' models over **Bluetooth (BLE)** after each epoch. Only model weights are shared, never the raw data.

The model classifies 4 classes: `forehand`, `backhand`, `overhead` and `idle`.

```
 Board 1 (player A) ──USB: training data──┐
 Board 2 (player B) ──USB: training data──┤  PC
        ▲                                 │
        └──── BLE: FedAvg global model ───┘
```

To collect new recordings, see [data_collector/README.md](data_collector/README.md).

---

## How to run federated learning

### 0. Set up the Python environment (once)

```bash
cd racket-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r federated_learning/requirements.txt
```

Activate the environment (`source .venv/bin/activate`) in every new terminal.

### 1. Copy CppCNN to the Arduino library folder

The firmware uses the `CppCNN` library, so copy `Embed/CppCNN` into your Arduino libraries folder:

```bash
cp -R Embed/CppCNN ~/Documents/Arduino/libraries/
```

Copy it again whenever `Embed/CppCNN` changes.

### 2. Upload the code to each Arduino

1. Open `Embed/ArduinoCNN/ArduinoCNN.ino` in the Arduino IDE.
2. Give every board a **unique** BLE name near the top of the file:
   ```cpp
   constexpr const char* DEVICE_NAME = "RacketFL_01";   // second board: "RacketFL_02"
   ```
3. Select **Arduino Nano 33 BLE** and the board's port, then click **Upload**.
4. Close the Serial Monitor afterwards, because it blocks the port.

Find the ports of the connected boards:

```bash
ls /dev/cu.usbmodem*        # macOS; on Windows, look for COM ports
```

### 3. Start the PC coordinator (BLE FedAvg)

Start this first. It waits until all boards are found.

```bash
python federated_learning/training/fl_BLE_PC.py --devices <NUMBER_OF_BOARDS> --epochs <EPOCHS> --run-id <RUN_NAME>
```

Example with 2 boards and 50 epochs:

```bash
python federated_learning/training/fl_BLE_PC.py --devices 2 --epochs 50 --run-id alen_hilmi_50_epochs
```

### 4. Start training on each Arduino

Open one terminal per board:

```bash
python federated_learning/training/train_arduino_fl.py --port <PORT> --client-id <ID> --player <PLAYER> --epochs <EPOCHS> --run-id <RUN_NAME>
```

Example (2 terminals):

```bash
# Terminal 2: board 1 trains on hilmi
python federated_learning/training/train_arduino_fl.py --port /dev/cu.usbmodem1101 --client-id 0 --player hilmi --epochs 50 --run-id alen_hilmi_50_epochs

# Terminal 3: board 2 trains on alen
python federated_learning/training/train_arduino_fl.py --port /dev/cu.usbmodem1201 --client-id 1 --player alen --epochs 50 --run-id alen_hilmi_50_epochs
```

Rules:

- `--epochs` and `--run-id` must be the **same** for the coordinator and every board.
- Every board needs its own `--client-id` (0, 1, 2, …) and `--port`.
- `--player` is a folder in `data/ingestion_data/` (`hilmi`, `alen`, `ning`, `player_YunzheChen`).
- Use a **new** `--run-id` for every experiment. Existing results are never overwritten.

When a board finishes, it prints its test accuracy and the total time.

### 5. Results

Everything from one run is saved in one folder:

```
federated_learning/training/results/<RUN_NAME>/
├── coordinator/     # aggregation log, weights per round, final global_weights.bin
├── client_0/        # training logs (CSV), test results, global_weights.bin, mean.bin, variance.bin
└── client_1/
```

To deploy the trained model or run inference, you only need `global_weights.bin` with the matching `mean.bin` and `variance.bin`.

---

## Test the model on the Arduino (inference)

This loads a trained model onto a board and tests it on a player's held-out test data. The terminal shows the actual class, the predicted class and its probability for each sample.

```bash
python federated_learning/inference/run_inference.py --run-id <RUN_NAME> --model coordinator --norm-from client_0 --player <PLAYER>
```

Example:

```bash
python federated_learning/inference/run_inference.py --run-id alen_hilmi_50_epochs --model coordinator --norm-from client_0 --player ning
```

Results are saved in `federated_learning/inference/results/`. Run the script without arguments to list the available runs and players.

| Test player | Accuracy (`alen_hilmi_50_epochs`) |
|---|---|
| alen (trained on) | 100% |
| hilmi (trained on) | 100% |
| ning (unseen) | 85% |
| player_YunzheChen (unseen) | 94% |

More detail: [federated_learning/readme.md](federated_learning/readme.md).
