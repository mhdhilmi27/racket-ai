# Racket-AI: Hybrid USB-Serial + BLE Federated Learning on Arduino Nano 33 BLE Sense

On-device Federated Learning (**FedAvg**) for badminton stroke classification (`backhand`, `forehand`, `overhead`, `idle`) running natively on **Arduino Nano 33 BLE Sense** microcontrollers.

To work around the nRF52840's **1 MB Flash** limit while preserving a realistic distributed Federated Learning setup, this system separates **local data feeding** from **wireless model aggregation**:
* **Data Plane (USB Serial — `serial_data_feeder.py`):** Streams local player mini-batches (`8 × 200 × 6` IMU windows) from a host PC to each Arduino over USB CDC (`115200` baud). Raw sensor data never leaves the local client machine.
* **Control & Aggregation Plane (Wireless BLE GATT — `fl_ble_PC.py`):** At the end of each local epoch, each Arduino locks its trained weights (`1,148` floats = `4,592` bytes) and notifies a central BLE coordinator over Bluetooth Low Energy. The central server waits at a synchronization barrier for all boards, computes sample-weighted **FedAvg**, and broadcasts the global model back to every board.

---

## 1. System Architecture

```text
[Client Host A: serial_data_feeder.py]                [Client Host B: serial_data_feeder.py]
  Streams Player 1 batches over COM3                    Streams Player 2 batches over COM4
  Sends END_EPOCH (0x05)                                Sends END_EPOCH (0x05)
  Blocks for "GLOBAL_WEIGHTS_APPLIED"                   Blocks for "GLOBAL_WEIGHTS_APPLIED"
                 │                                                     │
            (USB Serial)                                          (USB Serial)
                 ▼                                                     ▼
      ┌─────────────────────┐                               ┌─────────────────────┐
      │     RacketFL_01     │                               │     RacketFL_02     │
      │  (Arduino Nano 33)  │                               │  (Arduino Nano 33)  │
      │  CppCNN + fl_ble    │                               │  CppCNN + fl_ble    │
      └──────────┬──────────┘                               └──────────┬──────────┘
                 │                                                     │
                 └───────────────────┐             ┌───────────────────┘
                                  (Wireless BLE GATT)
                                           ▼
                         [Central Server: fl_ble_PC.py]
                           1. Waits for STATUS_EPOCH_READY from all boards
                           2. Pulls 24 weight chunks (4,592 B) via UPLOAD_UUID
                           3. Computes sample-weighted FedAvg
                           4. Pushes global weights back via DOWNLOAD_UUID
```

---

## 2. Repository Structure

```text
racket-ai/
├── data/
│   └── raw/
│       ├── backhand/               # Raw IMU CSV recordings (*_ax..gz)
│       ├── forehand/
│       ├── overhead/
│       └── idle/
├── Embed/
│   ├── ArduinoCNN/
│   │   ├── ArduinoCNN.ino          # Merged hybrid firmware (Serial batching + BLE FL hooks)
│   │   ├── fl_ble.h                # BLE GATT peripheral interface
│   │   └── fl_ble.cpp              # BLE chunked upload/download + CRC-32 state machine
│   └── CppCNN/
│       ├── model_config.h          # Network dimensions, parameter offsets, Adam hyperparameters
│       └── src/                    # Forward/backward layers, cross-entropy loss, Adam trainer
├── fl_ble_PC.py                    # Central BLE FedAvg aggregation server (bleak)
├── serial_data_feeder.py           # Per-board USB Serial dataset streamer & evaluator (pyserial)
└── README.md
```

---

## 3. On-Device CNN Model (`CppCNN`)

Defined in `Embed/CppCNN/model_config.h`:

* **Input Tensor:** `(200, 6)` (`WINDOW_SIZE = 200` timesteps @ ~104–119 Hz, `INPUT_CHANNELS = 6`: `ax, ay, az, gx, gy, gz`)
* **Architecture:**
  1. `Conv1D(filters=16, kernel_size=10, stride=4)` + `ReLU` $\rightarrow$ `(48, 16)`
  2. `AveragePooling1D(pool_size=2)` $\rightarrow$ `(24, 16)`
  3. `GlobalMaxPooling1D` $\rightarrow$ `(16,)`
  4. `Dense(units=8)` + `ReLU` $\rightarrow$ `(8,)`
  5. `Dense(units=4)` + `Softmax` $\rightarrow$ `(4,)`
* **Contiguous Parameter Layout (`NUM_PARAMS = 1,148` floats / `4,592 bytes`):**

| Offset (Floats) | Layer Tensor | Shape | Count | Bytes |
| :--- | :--- | :--- | :--- | :--- |
| `0 – 959` | `CONV_W` | `(10, 6, 16)` | 960 | 3,840 B |
| `960 – 975` | `CONV_B` | `(16,)` | 16 | 64 B |
| `976 – 1103` | `FC1_W` | `(16, 8)` | 128 | 512 B |
| `1104 – 1111` | `FC1_B` | `(8,)` | 8 | 32 B |
| `1112 – 1143` | `FC2_W` | `(8, 4)` | 32 | 128 B |
| `1144 – 1147` | `FC2_B` | `(4,)` | 4 | 16 B |
| **Total** | **`model_weights[]`** | **Flat `float32`** | **1,148** | **4,592 B** |

Because all parameters reside in a single contiguous `float` buffer in SRAM, `fl_ble` transmits the raw buffer directly with zero serialization overhead.

---

## 4. Communication Protocols

### A. USB Serial Data Protocol (`serial_data_feeder.py` $\leftrightarrow$ `ArduinoCNN.ino`)
* **Framing:** Every packet begins with a **19-byte little-endian header** (`<IBIHII`):
  `[Magic: 0x52414943 (4B)] [Cmd (1B)] [Batch ID (4B)] [Batch Size (2B)] [Payload Len (4B)] [CRC-32 (4B)]`
* **Flow Control:** Payloads are sent in **512-byte chunks**, with the Arduino replying `0x06` (`CHUNK_ACK`) after each chunk while polling `fl_ble_poll()` to keep the BLE radio alive.

| Opcode | Command | Payload | Arduino Response |
| :--- | :--- | :--- | :--- |
| `0x01` | `INIT_MODEL` | Initial weights (`4,592 B`) + channel `mean` (`24 B`) + `variance` (`24 B`) | `INIT_OK,<crc>` |
| `0x02` | `TRAIN_BATCH` | Input windows (`B × 1200 × 4 B`) + `uint8` labels (`B × 1 B`) | `BATCH_OK,<id>,<B>,...,<loss>,<acc>,<step>` |
| `0x03` | `EVAL_BATCH` | Evaluation windows + labels (forward pass only) | `BATCH_OK,<id>,<B>,...,<loss>,<acc>,<step>` |
| `0x04` | `GET_WEIGHTS` | None (`0 B`) | `WEIGHTS_OK,1148,<crc>` + 32 B chunks |
| `0x05` | `END_EPOCH` | None (`0 B`) — triggers `fl_ble_notify_epoch_ready()` | `EPOCH_READY_BLE,<n_samples>` $\rightarrow$ `GLOBAL_WEIGHTS_APPLIED,<w0>` |

---

### B. BLE GATT Specification (`fl_ble.cpp` $\leftrightarrow$ `fl_ble_PC.py`)

* **Service UUID:** `19B10000-E8F2-537E-4F6C-D104768A1214`
* **Chunking:** `4,592 bytes` split into **24 indexed packets** (`23 × 192 B` + `1 × 176 B`). Each packet is **196 bytes max**: `[chunk_idx (2B)] [data_len (2B)] [float32 payload (<= 192B)]`.

| Characteristic | UUID | Properties | Max Size | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Control & Status** | `19B10001-E8F2-537E-4F6C-D104768A1214` | Read \| Write \| Notify | 16 B | PC writes opcodes; Arduino notifies 16 B status packets |
| **Weight Upload** | `19B10002-E8F2-537E-4F6C-D104768A1214` | Notify | 196 B | Arduino streams local weight chunks (`Arduino -> PC`) |
| **Weight Download** | `19B10003-E8F2-537E-4F6C-D104768A1214` | Write | 196 B | PC writes global averaged chunks (`PC -> Arduino`) |

#### BLE Opcodes & Status Codes

| Direction | Code | Name | Packet Format (Little-Endian) |
| :--- | :--- | :--- | :--- |
| PC $\rightarrow$ Board | `0x02` | `CMD_REQUEST_CHUNK` | `[0x02 (1B)] [chunk_idx (uint16)]` |
| PC $\rightarrow$ Board | `0x03` | `CMD_BEGIN_DOWNLOAD` | `[0x03 (1B)] [total_bytes (uint32)] [expected_crc32 (uint32)]` |
| PC $\rightarrow$ Board | `0x04` | `CMD_COMMIT_DOWNLOAD` | `[0x04 (1B)]` |
| Board $\rightarrow$ PC | `0x00` | `STATUS_IDLE` | 16 B status notification |
| Board $\rightarrow$ PC | `0x01` | `STATUS_EPOCH_READY` | `[0x01] [0x00] [total_chunks (u16)] [n_samples (u32)] [crc32 (u32)] [0 (u32)]` |
| Board $\rightarrow$ PC | `0x02` | `STATUS_DOWNLOAD_READY` | `[0x02] [0x00] [total_chunks (u16)] [total_bytes (u32)] [crc32 (u32)] [0 (u32)]` |
| Board $\rightarrow$ PC | `0x03` | `STATUS_COMMITTED` | `[0x03] [0x00] [total_chunks (u16)] [actual_crc32 (u32)] [0 (u64)]` |
| Board $\rightarrow$ PC | `0xFF` | `STATUS_CRC_ERROR` | `[0xFF] [0x00] [total_chunks (u16)] [actual_val (u32)] [expected_val (u32)] [0 (u32)]` |

---

## 5. Setup & Running Instructions

### Step 1: Flash the Arduino Boards
1. Ensure `fl_ble.h` and `fl_ble.cpp` are inside `Embed/ArduinoCNN/` alongside `ArduinoCNN.ino`, and `CppCNN` is installed in your Arduino `libraries/` folder.
2. In the Arduino IDE, select **Board:** `Arduino Nano 33 BLE` (under *Arduino Mbed OS Nano Boards*).
3. Flash **Board 1** with `DEVICE_NAME = "RacketFL_01"`, then change `DEVICE_NAME` to `"RacketFL_02"` and flash **Board 2**.
4. **Close the Arduino IDE Serial Monitor** before running Python scripts so the COM ports are unlocked.

### Step 2: Install Python Dependencies
```powershell
python -m pip install bleak pyserial numpy pandas
```

### Step 3: Launch the Central Server & Per-Board Data Feeders
Open three separate terminals (either on one PC or across separate client PCs):

* **Terminal 1 — Central BLE FedAvg Server:**
  ```powershell
  python fl_ble_PC.py --devices 2 --epochs 5
  ```
* **Terminal 2 — Board 1 Serial Data Feeder (`alen`):**
  ```powershell
  python serial_data_feeder.py --port COM3 --player alen --epochs 5
  ```
* **Terminal 3 — Board 2 Serial Data Feeder (`hilmi`):**
  ```powershell
  python serial_data_feeder.py --port COM4 --player hilmi --epochs 5
  ```

*(Tip: Pass `--synthetic` to both `serial_data_feeder.py` commands first to run a fast 32-sample synthetic smoke test that verifies Serial chunking, CRC-32 checks, and BLE FedAvg synchronization before running on `data/raw/`.)*

---

## 6. Troubleshooting

* **`SerialException: could not open port 'COMx': PermissionError(13, 'Access is denied.')`**
  Another application (usually the Arduino IDE Serial Monitor) holds a lock on that COM port. Close the Serial Monitor tab or run `python -m serial.tools.list_ports -v` to verify the active port numbers.
* **BLE Disconnects During Large Serial Transfers**
  `read_exact()` and `write_exact()` in `ArduinoCNN.ino` call `fl_ble_poll()` inside their transfer loops to keep the nRF52840 BLE link serviced while streaming `38.4 KB` mini-batches.
* **Windows BLE Write-Echo Packets**
  Because `CTRL_UUID` supports both `BLEWrite` and `BLENotify`, Windows occasionally echoes outgoing 1–9 byte writes back to the notification handler. `fl_ble_PC.py` filters strictly for `len(data) == 16` to process only genuine Arduino status packets.
