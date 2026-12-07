# Federated Learning over BLE (`RacketFL`) — BLE Protocol & Architecture

This document specifies the Bluetooth Low Energy (BLE) GATT configuration, binary packet structures, state/status codes, and end-to-end synchronization flow used between **Arduino Nano 33 BLE Sense** peripheral nodes (`fl_ble.cpp` / `fl_ble.h`) and the central **Python `asyncio` + `bleak`** coordinator (`fl_ble_PC.py`).

## 1. BLE Configuration

* **Role Architecture:**

  * **Arduino Nano 33 BLE Sense:** BLE Peripheral (GATT Server) advertising the Federated Learning service.

  * **PC (`fl_ble_PC.py`):** BLE Central (GATT Client) scanning for peripherals matching `DEVICE_PREFIX` and maintaining concurrent `BleakClient` connections.

* **Advertising Configuration:**

  * **Local Name Prefix:** `RacketFL_` (e.g., `RacketFL_01`, `RacketFL_02`)

  * **Advertised Service UUID:** `19B10000-E8F2-537E-4F6C-D104768A1214`

* **Transfer & Integrity Parameters:**

  * **Endianness:** Little-endian (`<` in Python `struct`, native ARM Cortex-M4 memory layout on Arduino)

  * **Chunk Payload Size (`CHUNK_DATA_BYTES`):** `192` bytes (`48` `float32` weights per packet)

  * **Max Data Packet Size (`PACKET_MAX_BYTES`):** `196` bytes (`4`-byte header + `192`-byte payload)

  * **Integrity Check:** IEEE 802.3 CRC-32 (polynomial `0xEDB88320`, matching Python `zlib.crc32(data) & 0xFFFFFFFF`)

### GATT Service & Characteristics

| Characteristic | UUID | Properties | Max Size | Direction | Role | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Control (`CTRL`)** | `19B10001-E8F2-537E-4F6C-D104768A1214` | `Read`, `Write`, `Notify` | `16` bytes | Bidirectional | Receives 1/3/9-byte commands from PC; sends 16-byte status notifications from Arduino | 
| **Upload (`UPLOAD`)** | `19B10002-E8F2-537E-4F6C-D104768A1214` | `Notify` | `196` bytes | Board $\rightarrow$ PC | Streams local model weight chunks to the PC | 
| **Download (`DOWNLOAD`)** | `19B10003-E8F2-537E-4F6C-D104768A1214` | `Write` | `196` bytes | PC $\rightarrow$ Board | Streams aggregated FedAvg global weight chunks to the board | 

> **Windows BLE Write-Echo Note:** Because `CTRL` enables both `BLEWrite` and `BLENotify`, the Windows Bluetooth stack echoes outgoing PC writes (1, 3, or 9 bytes) back into the `CTRL` notification callback. The PC filters strictly for `len(data) == 16` so only genuine Arduino status packets are processed.

## 2. Status Codes & Command Opcodes

### Board Status Codes (`FlStatus` — Arduino $\rightarrow$ PC)

| Code | Constant | Meaning | `val1` (`uint32`) | `val2` (`uint32`) | 
| ----- | ----- | ----- | ----- | ----- | 
| `0x00` | `STATUS_IDLE` | Initialized and advertising; ready for training | `0` | `0` | 
| `0x01` | `STATUS_EPOCH_READY` | Local epoch finished; `g_busy = true`; weights ready for upload | `samples_in_epoch` | `weights_crc32` | 
| `0x02` | `STATUS_DOWNLOAD_READY` | Byte count matched `g_total_bytes`; ready to receive `DOWNLOAD` chunks | `g_total_bytes` | `g_expected_crc` | 
| `0x03` | `STATUS_COMMITTED` | Downloaded weights passed CRC-32; `g_new_weights = true`, `g_busy = false` | `actual_crc` | `0` | 
| `0xFF` | `STATUS_CRC_ERROR` | Size mismatch on `BEGIN_DOWNLOAD` or CRC-32 mismatch on `COMMIT_DOWNLOAD` | `incoming_bytes` or `actual_crc` | `g_total_bytes` or `g_expected_crc` | 

### PC Command Opcodes (`FlCommand` — PC $\rightarrow$ Arduino)

| Opcode | Constant | Target Char | Payload Length | Meaning | 
| ----- | ----- | ----- | ----- | ----- | 
| `0x02` | `CMD_REQUEST_CHUNK` | `CTRL` | `3` bytes | Requests chunk `chunk_idx` to be notified back on `UPLOAD` | 
| `0x03` | `CMD_BEGIN_DOWNLOAD` | `CTRL` | `9` bytes | Announces incoming global weight byte size and expected CRC-32 | 
| `0x04` | `CMD_COMMIT_DOWNLOAD` | `CTRL` | `1` byte | Triggers CRC-32 verification over `g_weights` and unlocks next epoch | 

## 3. Binary Packet Structures

### A. Status Packet (`CTRL` Notify / Read — Fixed `16` Bytes)

```
Offset:  0        1        2      3        4   5   6   7        8   9   10  11       12  13  14  15
       +--------+--------+---------------+--------------------+--------------------+--------------------+
Field: | status |  0x00  | total_chunks  |        val1        |        val2        |      Reserved      |
       +--------+--------+---------------+--------------------+--------------------+--------------------+
Type:    uint8    uint8       uint16             uint32               uint32              4 x uint8

```

* **`status` (Byte 0):** One of `FlStatus` (`0x00`, `0x01`, `0x02`, `0x03`, `0xFF`).

* **`total_chunks` (Bytes 2–3):** $\lceil \text{g\_total\_bytes} / 192 \rceil$.

* **`val1` (Bytes 4–7) & `val2` (Bytes 8–11):** Context-dependent 32-bit metadata (see table above).

### B. Command Packets (`CTRL` Write — PC $\rightarrow$ Arduino)

1. **`CMD_REQUEST_CHUNK` (`3` bytes — struct `<BH`):**

   ```
   +--------+---------------+
   |  0x02  |   chunk_idx   |
   +--------+---------------+
     uint8       uint16
   
   ```

2. **`CMD_BEGIN_DOWNLOAD` (`9` bytes — struct `<BII`):**

   ```
   +--------+--------------------+--------------------+
   |  0x03  |    total_bytes     |    expected_crc    |
   +--------+--------------------+--------------------+
     uint8          uint32               uint32
   
   ```

3. **`CMD_COMMIT_DOWNLOAD` (`1` byte — struct `<B`):**

   ```
   +--------+
   |  0x04  |
   +--------+
     uint8
   
   ```

### C. Weight Data Chunk Packet (`UPLOAD` Notify & `DOWNLOAD` Write — `5` to `196` Bytes)

```
Offset:  0      1        2      3        4 ... (4 + data_len - 1)
       +---------------+---------------+---------------------------------------+
Field: |   chunk_idx   |   data_len    |        Raw float32 Weight Bytes       |
       +---------------+---------------+---------------------------------------+
Type:       uint16          uint16                uint8[data_len] (<= 192)

```

* **`chunk_idx` (Bytes 0–1):** Zero-based chunk index (`0` to `total_chunks - 1`).

* **`data_len` (Bytes 2–3):** Number of valid weight bytes in this packet (`192` for full chunks; remainder for the final chunk).

* **Payload (Bytes 4+):** Contiguous little-endian IEEE-754 `float32` (`<f4`) model weights copied at byte offset `chunk_idx * 192`.

## 4. End-to-End Communication Flow

```
   Arduino Peripheral (Board k)                         PC Central (fl_ble_PC.py)
   ============================                         =========================
                |                                                   |
   [1] fl_ble_init() -> STATUS_IDLE (0x00)                          |
       BLE.advertise("RacketFL_0k")   -------- Advertise -------->  | [2] BleakScanner.discover()
                |                     <------- Connect -----------  |     Subscribe CTRL & UPLOAD
                |                                                   |
   [3] Local Training Loop                                          |
       (!fl_ble_is_busy())                                          |
       ... epoch finishes ...                                       |
       g_busy = true                                                |
       compute CRC-32(g_weights)                                    |
   [4] Notify STATUS_EPOCH_READY      --- CTRL (0x01, N, CRC) --->  | [5] Receive 16B status in ctrl_q
       (0x01)                                                       |
                |                                                   | [6] Pull Loop (idx = 0..M-1):
                |                     <-- CTRL: CMD_REQUEST_CHUNK - |     Write (0x02, idx)
       send_weight_chunk(idx)         --- UPLOAD: [idx, len, data]->|     Verify rx_idx == idx
                |                                                   |     Verify CRC-32(raw_buffer)
                |                                                   |
                |                                                   | [7] asyncio.gather() barrier:
                |                                                   |     Wait for all K boards
                |                                                   |     Compute FedAvg global weights
                |                                                   |
                |                     <-- CTRL: CMD_BEGIN_DOWNLOAD -| [8] Write (0x03, bytes, CRC)
       Check incoming_bytes == total                                |
   [9] Notify STATUS_DOWNLOAD_READY   --- CTRL (0x02, bytes, CRC)-> |     Await 0x02 confirmation
                |                                                   |
                |                     <-- DOWNLOAD: [idx, len, data]| [10] Push Loop (idx = 0..M-1):
       on_download_written()                                        |      Write all chunks to g_weights
                |                                                   |
                |                     <-- CTRL: CMD_COMMIT_DOWNLOAD | [11] Write (0x04)
       compute actual_crc(g_weights)                                |
       if actual_crc == expected_crc:                               |
         g_new_weights = true                                       |
         g_busy = false                                             |
  [12] Notify STATUS_COMMITTED        --- CTRL (0x03, CRC, 0) --->  |      Await 0x03 confirmation
                |                                                   |
  [13] Loop detects new weights ->                                  | [14] Advance to Epoch + 1
       Starts next training epoch                                   |

```

### Step-by-Step Lifecycle

1. **Initialization & Discovery:** Each Arduino calls `fl_ble_init()`, sets `CTRL` to `STATUS_IDLE` (`0x00`), and advertises with prefix `RacketFL_`. The PC scans until `EXPECTED_DEVICES` boards are found, connects via `AsyncExitStack`, and subscribes to notifications on `CTRL` and `UPLOAD`.

2. **Local Training & Epoch Barrier:** Each board trains locally while `fl_ble_is_busy()` is `false`. Upon completing an epoch, the board calls `fl_ble_notify_epoch_ready(samples)`, locking `g_busy = true` and sending a 16-byte `STATUS_EPOCH_READY` (`0x01`) packet containing the sample count and local weight CRC-32.

3. **Chunked Upload:** For each chunk `0 .. total_chunks - 1`, the PC writes `CMD_REQUEST_CHUNK` (`0x02`) to `CTRL` and awaits the matching `UPLOAD` notification. After assembling all chunks, the PC validates the payload against `expected_crc`.

4. **FedAvg Aggregation:** `asyncio.gather()` synchronizes all connected `BoardSession` tasks. Once every board's weights are verified, the PC computes the sample-weighted average:
   

   $$
   \mathbf{w}_{\text{global}} = \sum_{k=1}^{K} \frac{n_k}{N_{\text{total}}} \mathbf{w}_k
   $$

5. **Chunked Download & Atomic Commit:** The PC initiates the download via `CMD_BEGIN_DOWNLOAD` (`0x03`), waits for `STATUS_DOWNLOAD_READY` (`0x02`), writes all 192-byte chunks to `DOWNLOAD`, and sends `CMD_COMMIT_DOWNLOAD` (`0x04`). The Arduino verifies the CRC-32 of its updated `g_weights` buffer; if valid, it sets `g_new_weights = true`, clears `g_busy = false`, and replies with `STATUS_COMMITTED` (`0x03`) to start the next epoch.