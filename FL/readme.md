# Federated Learning over BLE & USB Serial (`racket-ai`)

This module implements on-device **Federated Averaging (FedAvg)** for badminton stroke classification on **Arduino Nano 33 BLE Sense** (`nRF52840`) boards coordinated by a central PC.

To balance high-throughput dataset streaming with wireless model aggregation on a 256 KB SRAM microcontroller, the system uses a **decoupled two-plane architecture**:
1. **USB Serial Data Plane (`train_arduino_fl.py` + `arduino_client.py`):** Streams initial weights, normalization statistics, local training mini-batches, and evaluation batches between the PC and each Arduino at `115200` baud.
2. **BLE FedAvg Synchronization Plane (`fl_ble.h`/`fl_ble.cpp` + `fl_ble_PC.py`):** Transfers the **1,148 `float32` model parameters (`4,592` bytes)** wirelessly at the end of every epoch, computes the sample-weighted global average on the PC, and broadcasts the updated weights back to all boards with end-to-end **CRC-32** verification.

---

## 1. Repository & File Layout

```text
racket-ai/
├── fl_ble_PC.py                        # Central asynchronous BLE FedAvg coordinator (bleak)
├── Embed/
│   ├── ArduinoCNN/
│   │   ├── ArduinoCNN.ino              # On-device training loop + Serial/BLE bridge
│   │   ├── fl_ble.h                    # Arduino BLE peripheral interface
│   │   └── fl_ble.cpp                  # GATT service, 192B chunking, and CRC-32 engine
│   └── CppCNN/                         # C++ 1D CNN forward/backward engine & Adam optimizer
│       └── src/
│           └── model_config.h          # Model dimensions (200x6 input, 4 classes, 1,148 params)
└── Verifying/
    ├── TestArduino/
    │   ├── train_arduino_fl.py         # Per-board Serial data feeder, evaluator & CSV logger
    │   └── arduino_client.py           # Framed Serial client (19B header + 512B ACK chunks)
    └── TestC/
        └── test_data/                  # Pre-exported little-endian .bin tensors & init weights
```

### Model & Payload Dimensions (`model_config.h`)

| Parameter / Tensor | Shape / Layout | Count (`float32`) | Size (Bytes) |
| :--- | :--- | :---: | :---: |
| `CONV_W` + `CONV_B` | `(16, 10, 6)` + `(16,)` | 976 | 3,904 |
| `FC1_W` + `FC1_B` | `(8, 16)` + `(8,)` | 136 | 544 |
| `FC2_W` + `FC2_B` | `(4, 8)` + `(4,)` | 36 | 144 |
| **Total Model Payload** | **Contiguous `model_weights[]`** | **1,148** | **4,592** |

* **Input Window:** `200` samples $\times$ `6` IMU channels (`ax, ay, az, gx, gy, gz`) = `1,200` floats (`4,800` bytes/sample).
* **Output Classes (`4`):** `backhand` (`0`), `forehand` (`1`), `overhead` (`2`), `idle` (`3`).
* **BLE Chunking:** `4,592` bytes $\div$ `192` data bytes/packet = **24 chunks** (`23` chunks of `192` B + `1` final chunk of `176` B).

---

## 2. BLE GATT Configuration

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

## 3. Command Opcodes & Status Codes

All multi-byte integer and floating-point fields use **little-endian (`<`)** byte ordering.

### A. BLE Control Commands (`PC -> Arduino` via `ctrlChar`)

| Opcode | Constant | Payload Length | Payload Format (`struct`) | Action on Arduino |
| :---: | :--- | :---: | :--- | :--- |
| `0x02` | `CMD_REQUEST_CHUNK` | `3 B` | `<BH` (`cmd`, `chunk_idx`) | Copies `192` bytes (or `176` bytes for chunk `23`) at `chunk_idx * 192` and notifies `uploadChar`. |
| `0x03` | `CMD_BEGIN_DOWNLOAD` | `9 B` | `<BII` (`cmd`, `total_bytes`, `expected_crc`) | Verifies `total_bytes == 4592`, stores `g_expected_crc`, and notifies `STATUS_DOWNLOAD_READY` (`0x02`). |
| `0x04` | `CMD_COMMIT_DOWNLOAD` | `1 B` | `<B` (`cmd`) | Computes CRC-32 over `model_weights[]`; if valid, sets `g_new_weights = true`, clears `g_busy = false`, and notifies `STATUS_COMMITTED` (`0x03`). |

### B. BLE Status Codes (`Arduino -> PC` via `ctrlChar` Notify)

| Code | Constant | `val1` (`uint32`) | `val2` (`uint32`) | Meaning |
| :---: | :--- | :--- | :--- | :--- |
| `0x00` | `STATUS_IDLE` | `0` | `0` | Initialized in `fl_ble_init()`; advertising and waiting for training. |
| `0x01` | `STATUS_EPOCH_READY` | `samples_in_epoch` | `local_weights_crc32` | Local epoch finished (`END_EPOCH` received); `g_busy = true` locks training until global weights return. |
| `0x02` | `STATUS_DOWNLOAD_READY` | `total_bytes` (`4592`) | `expected_crc32` | Board validated incoming byte count and is ready to receive `24` chunks on `downloadChar`. |
| `0x03` | `STATUS_COMMITTED` | `actual_crc32` | `0` | All `24` global chunks verified via CRC-32; `ArduinoCNN.ino` reloads weights and unblocks next epoch. |
| `0xFF` | `STATUS_CRC_ERROR` | `actual_val` | `expected_val` | Byte-length mismatch on `CMD_BEGIN_DOWNLOAD` or CRC-32 mismatch on `CMD_COMMIT_DOWNLOAD`. |

### C. USB Serial Commands (`PC -> Arduino` via `arduino_client.py`)

| Opcode | Constant | Purpose |
| :---: | :--- | :--- |
| `0x01` | `CMD_INIT_MODEL` | Loads initial weights (`1,148` floats) and channel `mean`/`variance` (`6` floats each) into `CppCNN`. |
| `0x02` | `CMD_TRAIN_BATCH` | Runs one forward/backward/Adam step on a mini-batch and replies with `BATCH_OK,...`. |
| `0x03` | `CMD_EVAL_BATCH` | Runs inference-only forward pass on validation/test batches without updating weights. |
| `0x04` | `CMD_GET_WEIGHTS` | Optional Serial weight readout (superseded during FL rounds by BLE upload). |
| `0x05` | `CMD_END_EPOCH` | Triggers `fl_ble_notify_epoch_ready(epoch_samples)` and prints `EPOCH_READY_BLE,...`. |

---

## 4. Byte-Level Binary Packet Structures

### 1. BLE Status Notification Packet (`ctrlChar`, Arduino $\rightarrow$ PC, Fixed `16 Bytes`)

```text
Byte Offset:  0        1          2..3            4..7            8..11           12..15
            +--------+----------+---------------+---------------+---------------+---------------+
Field:      | status | reserved | total_chunks  |     val1      |     val2      |    padding    |
Type:       | uint8  |  uint8   |    uint16     |    uint32     |    uint32     |   4 x uint8   |
            +--------+----------+---------------+---------------+---------------+---------------+
```
*Python unpack format:* `status, _, total_chunks, val1, val2 = struct.unpack("<BBHII", pkt[:12])`

### 2. BLE Weight Data Chunk Packet (`uploadChar` & `downloadChar`, `4` to `196 Bytes`)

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

### 3. USB Serial Frame Header (`PC -> Arduino`, Fixed `19 Bytes`)

```text
Byte Offset:  0..3          4         5..8         9..10        11..14         15..18
            +-------------+---------+------------+------------+--------------+--------------+
Field:      |    magic    |   cmd   |  batch_id  | batch_size | payload_len  |   crc32      |
Value/Type: | 0x52414943  |  uint8  |   uint32   |   uint16   |    uint32    |   uint32     |
            +-------------+---------+------------+------------+--------------+--------------+
```
Payloads following the header are transmitted in `512`-byte chunks, each acknowledged by the Arduino with a single `0x06` (`ACK`) byte.

---

## 5. End-to-End Synchronization Flow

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

## 6. Setup & Running Instructions

### 1. Flash Arduino Firmware
1. Copy `fl_ble.h` and `fl_ble.cpp` into `Embed/ArduinoCNN/` alongside `ArduinoCNN.ino`.
2. Set a unique BLE device name in `ArduinoCNN.ino` before flashing each board:
   * **Board 1:** `fl_ble_init("RacketFL_01", model_weights, NUM_PARAMS);`
   * **Board 2:** `fl_ble_init("RacketFL_02", model_weights, NUM_PARAMS);`
3. Compile and upload `Embed/ArduinoCNN/ArduinoCNN.ino` to each **Arduino Nano 33 BLE Sense**.

### 2. Install PC Dependencies
```bash
pip install bleak pyserial numpy
```

### 3. Launch the Three Coordinated Processes
Open three terminals on the PC (replace `COM5` / `COM6` with your assigned serial ports):

* **Terminal 1 — Central BLE FedAvg Coordinator (from repo root):**
  ```bash
  python fl_ble_PC.py --devices 2 --epochs 10
  ```
* **Terminal 2 — Board 1 Serial Trainer (`RacketFL_01`, Shard 0):**
  ```bash
  cd Verifying/TestArduino
  python train_arduino_fl.py --port COM5 --client-id 0 --num-clients 2 --epochs 10
  ```
* **Terminal 3 — Board 2 Serial Trainer (`RacketFL_02`, Shard 1):**
  ```bash
  cd Verifying/TestArduino
  python train_arduino_fl.py --port COM6 --client-id 1 --num-clients 2 --epochs 10
  ```

*(For single-board verification, pass `--devices 1` to `fl_ble_PC.py` and `--client-id 0 --num-clients 1` to `train_arduino_fl.py`.)*

---

## 7. Critical Implementation Notes

* **Windows BLE Write-Echo Filtering:** Because `CTRL_UUID` supports both `BLEWrite` and `BLENotify`, Windows's Bluetooth stack echoes outgoing PC commands (`1`, `3`, or `9` bytes) back into the notification callback. All genuine Arduino status packets are strictly **16 bytes**, so `_on_ctrl_notify` filters `len(data) == 16` to prevent queue corruption.
* **Non-Blocking `handle_end_epoch()`:** `ArduinoCNN.ino` must call `fl_ble_notify_epoch_ready()` inside `handle_end_epoch()` and immediately return to `loop()` so `fl_ble_poll()` services incoming GATT reads/writes continuously while waiting for the second board.
* **Adam Optimizer Step Reset After Sync:** When `fl_ble_has_new_global_weights()` fires, `ArduinoCNN.ino` calls `initialize_training(true, model_weights, NUM_PARAMS)` to load the averaged weights into `CppCNN`, resetting the internal Adam step counter to `0`. `train_arduino_fl.py` resets `expected_step = 0` upon receiving `GLOBAL_WEIGHTS_APPLIED` so subsequent batches stay synchronized.
* **End-to-End CRC-32 Integrity:** Both `fl_ble.cpp` (polynomial `0xEDB88320`) and `fl_ble_PC.py` (`zlib.crc32`) validate the full `4,592`-byte buffer on every upload and download so wireless bit errors are never committed to `model_weights[]`.