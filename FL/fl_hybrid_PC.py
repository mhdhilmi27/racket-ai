import argparse
import asyncio
from contextlib import AsyncExitStack
import glob
import os
import struct
import threading
import time
import zlib

from bleak import BleakClient, BleakScanner
import numpy as np
import pandas as pd
import serial


# ============================================================
# 1. Hardware & Model Configuration (matches model_config.h)
# ============================================================

BOARDS = [
    {"ble_name": "RacketFL_01", "serial_port": "COM3", "player": "alen"},
    {"ble_name": "RacketFL_02", "serial_port": "COM4", "player": "hilmi"},
]
HELD_OUT_PLAYER = "yunzhe"  # Evaluated after each FedAvg round

BAUD_RATE = 115200
NUM_EPOCHS = 5

WINDOW_SIZE = 200
INPUT_CHANNELS = 6
NUM_CLASSES = 4
INPUT_SIZE = WINDOW_SIZE * INPUT_CHANNELS  # 1200
BATCH_SIZE = 8
NUM_PARAMS = 1148  # 960 + 16 + 128 + 8 + 32 + 4

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)  # Step up one folder
DATA_DIR = os.path.join(ROOT_DIR, "data", "raw")
CLASSES = ["backhand", "forehand", "overhead", "idle"]


# ============================================================
# 2. Serial Protocol Constants (matches ArduinoCNN.ino)
# ============================================================

MAGIC_NUMBER = 0x52414943
HEADER_FMT = "<IBIHII"  # magic(4), cmd(1), batch_id(4), batch_size(2), len(4), crc(4) = 19B
SERIAL_CHUNK_SIZE = 512
CHUNK_ACK = 0x06

CMD_INIT_MODEL = 0x01
CMD_TRAIN_BATCH = 0x02
CMD_EVAL_BATCH = 0x03
CMD_GET_WEIGHTS = 0x04
CMD_END_EPOCH = 0x05


# ============================================================
# 3. BLE Protocol Constants (matches fl_ble.cpp)
# ============================================================

BLE_CHUNK_BYTES = 192

CTRL_UUID = "19B10001-E8F2-537E-4F6C-D104768A1214"
UPLOAD_UUID = "19B10002-E8F2-537E-4F6C-D104768A1214"
DOWNLOAD_UUID = "19B10003-E8F2-537E-4F6C-D104768A1214"

BLE_CMD_REQUEST_CHUNK = 0x02
BLE_CMD_BEGIN_DOWNLOAD = 0x03
BLE_CMD_COMMIT_DOWNLOAD = 0x04

STATUS_EPOCH_READY = 0x01
STATUS_DOWNLOAD_READY = 0x02
STATUS_COMMITTED = 0x03
STATUS_CRC_ERROR = 0xFF


# ============================================================
# 4. Dataset Loading & Weight Initialization
# ============================================================

def extract_player(filepath: str) -> str:
    base = os.path.basename(filepath).lower()
    if base.startswith("alen"):
        return "alen"
    if base.startswith("hilmi"):
        return "hilmi"
    if "yunzhe" in base:
        return "yunzhe"
    return "unknown"


def align_window(seq: np.ndarray, window_size: int = WINDOW_SIZE, is_idle: bool = False) -> np.ndarray:
    n = len(seq)
    if n == window_size:
        return seq
    if n < window_size:
        pad = np.zeros((window_size - n, seq.shape[1]), dtype=np.float32)
        return np.vstack([seq, pad])
    if is_idle:
        start = (n - window_size) // 2
    else:
        acc_mag = np.linalg.norm(seq[:, :3], axis=1)
        peak_idx = int(np.argmax(acc_mag))
        start = max(0, min(peak_idx - int(window_size * 0.35), n - window_size))
    return seq[start : start + window_size]


def load_badminton_dataset(data_dir: str = DATA_DIR):
    X_list, y_list, players_list = [], [], []
    for label_idx, class_name in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(data_dir, class_name, "*.csv")))
        for fp in files:
            df = pd.read_csv(fp)
            imu_cols = [c for c in df.columns if c.lower() in ["ax", "ay", "az", "gx", "gy", "gz"]]
            if len(imu_cols) != 6:
                imu_cols = df.select_dtypes(include=[np.number]).columns[-6:]
            seq = df[imu_cols].to_numpy(dtype=np.float32)
            seq = seq[~np.isnan(seq).any(axis=1)]
            window = align_window(seq, WINDOW_SIZE, is_idle=(class_name == "idle"))
            X_list.append(window.reshape(-1))  # Flatten (200, 6) -> (1200,)
            y_list.append(label_idx)
            players_list.append(extract_player(fp))

    if not X_list:
        raise FileNotFoundError(f"No CSV recordings found under '{data_dir}'.")

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.uint8),
        np.array(players_list),
    )


def generate_synthetic_dataset(samples_per_board: int = 32):
    """Generates synthetic (1200,) IMU windows for hardware pipeline smoke tests."""
    rng = np.random.default_rng(42)
    X_list, y_list, players_list = [], [], []
    all_players = [b["player"] for b in BOARDS] + [HELD_OUT_PLAYER]
    for p in all_players:
        n = samples_per_board if p != HELD_OUT_PLAYER else 16
        labels = rng.integers(0, NUM_CLASSES, size=n, dtype=np.uint8)
        windows = rng.normal(0.0, 1.0, size=(n, WINDOW_SIZE, INPUT_CHANNELS)).astype(np.float32)
        for i, lbl in enumerate(labels):
            windows[i, 60:90, lbl % INPUT_CHANNELS] += 2.5
        X_list.append(windows.reshape(n, INPUT_SIZE))
        y_list.append(labels)
        players_list.extend([p] * n)
    return np.vstack(X_list), np.concatenate(y_list), np.array(players_list)


def init_he_uniform_weights(seed: int = 42) -> np.ndarray:
    """Initializes the 1,148 parameters matching model_config.h layout."""
    rng = np.random.default_rng(seed)
    w = np.zeros(NUM_PARAMS, dtype=np.float32)

    def fill_kernel(offset: int, count: int, fan_in: int):
        limit = np.sqrt(6.0 / fan_in)
        w[offset : offset + count] = rng.uniform(-limit, limit, size=count).astype(np.float32)

    fill_kernel(0, 960, 10 * 6)     # CONV_W (biases at 960..975 stay 0)
    fill_kernel(976, 128, 16)       # FC1_W  (biases at 1104..1111 stay 0)
    fill_kernel(1112, 32, 8)        # FC2_W  (biases at 1144..1147 stay 0)
    return w


# ============================================================
# 5. Serial Transport Helpers (512-Byte Chunk + ACK Protocol)
# ============================================================

class SerialBoardClient:
    """Thread-safe USB Serial client implementing the 19B header + 512B chunk ACK protocol."""

    def __init__(self, port: str, name: str, baud: int = BAUD_RATE):
        self.port = port
        self.name = name
        self.lock = threading.Lock()
        self.ser = serial.Serial(port, baud, timeout=10.0, write_timeout=10.0)
        self.next_batch_id = 1

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()

    def drain_startup_banner(self, wait_sec: float = 2.0):
        """Reads ARDUINO_READY if freshly booted, or flushes residual bytes."""
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            if self.ser.in_waiting > 0:
                line = self.ser.readline().decode("utf-8", errors="replace").strip()
                if line:
                    print(f"  [{self.name} | {self.port}] Serial boot: {line}")
                if line.startswith("ARDUINO_READY"):
                    return
            time.sleep(0.02)

    def _expect_ack(self, context: str):
        ack = self.ser.read(1)
        if len(ack) != 1 or ack[0] != CHUNK_ACK:
            extra = self.ser.readline().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"[{self.name}] Expected ACK (0x06) during {context}, got {ack!r} {extra}"
            )

    def _read_status_line(self, expected_prefix: str) -> str:
        while True:
            raw = self.ser.readline()
            if not raw:
                raise TimeoutError(f"[{self.name}] Timed out waiting for '{expected_prefix}'")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("ERROR_"):
                raise RuntimeError(f"[{self.name}] Arduino reported Serial error: {line}")
            if line.startswith(expected_prefix):
                return line
            print(f"  [{self.name} | Serial log] {line}")

    def _send_header(self, command: int, batch_id: int, batch_size: int, payload_len: int, crc: int):
        hdr = struct.pack(
            HEADER_FMT, MAGIC_NUMBER, command, batch_id, batch_size, payload_len, crc
        )
        self.ser.write(hdr)
        self.ser.flush()

    def _send_chunked_buffer(self, data: bytes, label: str):
        """Matches one receive_payload() call on Arduino (512B chunks, 1B ACK per chunk)."""
        for offset in range(0, len(data), SERIAL_CHUNK_SIZE):
            chunk = data[offset : offset + SERIAL_CHUNK_SIZE]
            self.ser.write(chunk)
            self.ser.flush()
            self._expect_ack(f"{label} @ offset {offset}")

    def send_init_model(self, weights: np.ndarray, mean: np.ndarray, variance: np.ndarray):
        with self.lock:
            w_bytes = weights.astype("<f4").tobytes()
            m_bytes = mean.astype("<f4").tobytes()
            v_bytes = variance.astype("<f4").tobytes()

            crc = zlib.crc32(w_bytes)
            crc = zlib.crc32(m_bytes, crc)
            crc = zlib.crc32(v_bytes, crc) & 0xFFFFFFFF

            total_len = len(w_bytes) + len(m_bytes) + len(v_bytes)
            self._send_header(CMD_INIT_MODEL, 0, 0, total_len, crc)
            self._expect_ack("INIT_MODEL header")

            # Must match the 3 separate receive_payload() calls in handle_initialization()
            self._send_chunked_buffer(w_bytes, "init weights")
            self._send_chunked_buffer(m_bytes, "init mean")
            self._send_chunked_buffer(v_bytes, "init variance")

            resp = self._read_status_line("INIT_OK,")
            print(f"  [{self.name} | {self.port}] {resp}")

    def send_batch(self, X_batch: np.ndarray, y_batch: np.ndarray, is_train: bool = True):
        with self.lock:
            B = len(X_batch)
            x_bytes = X_batch.astype("<f4").tobytes()
            y_bytes = y_batch.astype("<u1").tobytes()

            crc = zlib.crc32(x_bytes)
            crc = zlib.crc32(y_bytes, crc) & 0xFFFFFFFF

            cmd = CMD_TRAIN_BATCH if is_train else CMD_EVAL_BATCH
            bid = self.next_batch_id
            self.next_batch_id += 1

            self._send_header(cmd, bid, B, len(x_bytes) + len(y_bytes), crc)
            self._expect_ack(f"batch {bid} header")

            # Matches the 2 separate receive_payload() calls in handle_batch()
            self._send_chunked_buffer(x_bytes, f"batch {bid} input")
            self._send_chunked_buffer(y_bytes, f"batch {bid} labels")

            resp = self._read_status_line("BATCH_OK,")
            parts = resp.split(",")
            return {
                "batch_size": int(parts[2]),
                "total_loss": float(parts[9]),
                "accuracy": float(parts[10]),
            }

    def send_end_epoch(self):
        with self.lock:
            self._send_header(CMD_END_EPOCH, 0, 0, 0, 0)
            resp = self._read_status_line("EPOCH_READY_BLE,")
            return resp

    def wait_global_weights_applied(self):
        with self.lock:
            resp = self._read_status_line("GLOBAL_WEIGHTS_APPLIED,")
            print(f"  [{self.name} | {self.port}] {resp}")


def stream_epoch_over_serial(
    ser_client: SerialBoardClient, X_local: np.ndarray, y_local: np.ndarray, seed: int
):
    """Runs inside a background worker thread so asyncio BLE stays non-blocking."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_local))
    X_shuf = X_local[perm]
    y_shuf = y_local[perm]

    loss_sum = 0.0
    acc_sum = 0.0
    total_n = 0

    for offset in range(0, len(X_shuf), BATCH_SIZE):
        xb = X_shuf[offset : offset + BATCH_SIZE]
        yb = y_shuf[offset : offset + BATCH_SIZE]
        metrics = ser_client.send_batch(xb, yb, is_train=True)
        b = metrics["batch_size"]
        loss_sum += metrics["total_loss"] * b
        acc_sum += metrics["accuracy"] * b
        total_n += b

    ser_client.send_end_epoch()
    return loss_sum / total_n, acc_sum / total_n, total_n


def evaluate_over_serial(ser_client: SerialBoardClient, X_eval: np.ndarray, y_eval: np.ndarray):
    """Evaluates global weights on held-out player data using EVAL_BATCH (0x03)."""
    loss_sum = 0.0
    acc_sum = 0.0
    total_n = 0
    for offset in range(0, len(X_eval), BATCH_SIZE):
        xb = X_eval[offset : offset + BATCH_SIZE]
        yb = y_eval[offset : offset + BATCH_SIZE]
        metrics = ser_client.send_batch(xb, yb, is_train=False)
        b = metrics["batch_size"]
        loss_sum += metrics["total_loss"] * b
        acc_sum += metrics["accuracy"] * b
        total_n += b
    return loss_sum / total_n, acc_sum / total_n


# ============================================================
# 6. BLE FedAvg Session (192-Byte Chunks + CRC-32 Verification)
# ============================================================

class BleBoardSession:
    """Manages one persistent BLE connection and its dedicated notification queues."""

    def __init__(self, device):
        self.device = device
        self.name = device.name
        self.client = BleakClient(device)
        self.ctrl_q = asyncio.Queue()
        self.chunk_q = asyncio.Queue()

    def _on_ctrl_notify(self, _, data: bytearray):
        # Genuine Arduino status packets are always 16B; ignore 1/3/9B Windows write-echoes
        if len(data) == 16:
            self.ctrl_q.put_nowait(bytes(data))

    async def start_notifications(self):
        await self.client.start_notify(CTRL_UUID, self._on_ctrl_notify)
        await self.client.start_notify(
            UPLOAD_UUID, lambda _, data: self.chunk_q.put_nowait(bytes(data))
        )

    async def _wait_for_status(self, expected_status: int, timeout: float = 30.0) -> bytes:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(
                    f"[{self.name}] Timed out waiting for BLE status {expected_status:#x}"
                )
            pkt = await asyncio.wait_for(self.ctrl_q.get(), timeout=remaining)
            status = pkt[0]
            if status == expected_status:
                return pkt
            if status == STATUS_CRC_ERROR:
                _, _, _, val1, val2 = struct.unpack("<BBHII", pkt[:12])
                raise RuntimeError(
                    f"[{self.name}] Board BLE CRC/size error: val1={val1:#x}, val2={val2:#x}"
                )

    async def wait_and_pull_epoch_weights(self):
        st_pkt = None
        while not self.ctrl_q.empty():
            pkt = self.ctrl_q.get_nowait()
            if pkt[0] == STATUS_EPOCH_READY:
                st_pkt = pkt
                break

        if st_pkt is None:
            current_ctrl = bytes(await self.client.read_gatt_char(CTRL_UUID))
            if len(current_ctrl) == 16 and current_ctrl[0] == STATUS_EPOCH_READY:
                st_pkt = current_ctrl

        if st_pkt is None:
            st_pkt = await self._wait_for_status(STATUS_EPOCH_READY, timeout=60.0)

        _, _, total_chunks, n_samples, expected_crc = struct.unpack("<BBHII", st_pkt[:12])
        print(
            f"  [BLE] {self.name} Epoch Ready ({n_samples} samples). "
            f"Pulling {total_chunks} chunks..."
        )

        raw_buffer = bytearray()
        for idx in range(total_chunks):
            req = struct.pack("<BH", BLE_CMD_REQUEST_CHUNK, idx)
            await self.client.write_gatt_char(CTRL_UUID, req, response=True)
            pkt = await asyncio.wait_for(self.chunk_q.get(), timeout=5.0)

            rx_idx, data_len = struct.unpack("<HH", pkt[:4])
            if rx_idx != idx:
                raise RuntimeError(f"[{self.name}] BLE chunk mismatch: expected {idx}, got {rx_idx}")
            raw_buffer.extend(pkt[4 : 4 + data_len])

        actual_crc = zlib.crc32(raw_buffer) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise RuntimeError(
                f"[{self.name}] BLE upload CRC mismatch: {actual_crc:#x} != {expected_crc:#x}"
            )

        weights = np.frombuffer(raw_buffer, dtype="<f4").copy()
        print(f"  [BLE] <- {self.name} weights verified (weight[0] = {weights[0]:.6f})")
        return n_samples, weights

    async def push_global_weights(self, global_weights: np.ndarray):
        raw_bytes = global_weights.astype("<f4").tobytes()
        total_bytes = len(raw_bytes)
        crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF

        begin_pkt = struct.pack("<BII", BLE_CMD_BEGIN_DOWNLOAD, total_bytes, crc)
        await self.client.write_gatt_char(CTRL_UUID, begin_pkt, response=True)
        await self._wait_for_status(STATUS_DOWNLOAD_READY, timeout=5.0)

        total_chunks = (total_bytes + BLE_CHUNK_BYTES - 1) // BLE_CHUNK_BYTES
        for idx in range(total_chunks):
            offset = idx * BLE_CHUNK_BYTES
            chunk = raw_bytes[offset : offset + BLE_CHUNK_BYTES]
            pkt = struct.pack("<HH", idx, len(chunk)) + chunk
            await self.client.write_gatt_char(DOWNLOAD_UUID, pkt, response=True)

        await self.client.write_gatt_char(
            CTRL_UUID, bytes([BLE_CMD_COMMIT_DOWNLOAD]), response=True
        )
        await self._wait_for_status(STATUS_COMMITTED, timeout=5.0)
        print(f"  [BLE] -> {self.name} global weights committed (weight[0] = {global_weights[0]:.6f})")


# ============================================================
# 7. Main Hybrid Orchestration Loop
# ============================================================

async def run_hybrid_fl(use_synthetic: bool = False):
    # 1. Load dataset & compute training channel normalization statistics
    if use_synthetic or not os.path.isdir(DATA_DIR):
        print("Using synthetic IMU dataset for pipeline verification...")
        X_all, y_all, players_all = generate_synthetic_dataset(samples_per_board=32)
    else:
        print(f"Loading badminton dataset from '{DATA_DIR}'...")
        X_all, y_all, players_all = load_badminton_dataset(DATA_DIR)

    train_players = {b["player"] for b in BOARDS}
    train_mask = np.isin(players_all, list(train_players))
    X_train_all = X_all[train_mask].reshape(-1, WINDOW_SIZE, INPUT_CHANNELS)

    norm_mean = X_train_all.mean(axis=(0, 1)).astype(np.float32)
    norm_variance = X_train_all.var(axis=(0, 1)).astype(np.float32)

    board_datasets = {}
    for b in BOARDS:
        mask = players_all == b["player"]
        board_datasets[b["ble_name"]] = (X_all[mask], y_all[mask])
        print(f"  Partition [{b['ble_name']} / {b['player']}]: {np.sum(mask)} samples")

    test_mask = players_all == HELD_OUT_PLAYER
    X_test, y_test = X_all[test_mask], y_all[test_mask]
    print(f"  Held-out test [{HELD_OUT_PLAYER}]: {len(X_test)} samples\n")

    # 2. Open USB Serial ports first so Arduino setup() unblocks `while (!Serial)` and starts BLE
    serial_clients = {}
    try:
        print("Opening USB Serial ports...")
        for b in BOARDS:
            sc = SerialBoardClient(b["serial_port"], b["ble_name"], BAUD_RATE)
            sc.drain_startup_banner(wait_sec=2.0)
            serial_clients[b["ble_name"]] = sc

        # 3. Discover & connect to all target BLE peripherals
        target_names = {b["ble_name"] for b in BOARDS}
        print(f"\nScanning for BLE peripherals: {sorted(target_names)}...")
        found_devices = {}
        while len(found_devices) < len(target_names):
            discovered = await BleakScanner.discover(timeout=3.0)
            for d in discovered:
                if d.name in target_names and d.name not in found_devices:
                    found_devices[d.name] = d
                    print(f"  Found BLE: {d.name} ({d.address})")

        async with AsyncExitStack() as stack:
            ble_sessions = []
            for b in BOARDS:
                name = b["ble_name"]
                session = BleBoardSession(found_devices[name])
                await stack.enter_async_context(session.client)
                await session.start_notifications()
                ble_sessions.append(session)
                print(f"  Connected & subscribed over BLE: {name}")

            # 4. Initialize all boards with identical starting weights & norm stats
            print("\nSending INIT_MODEL over Serial to all boards...")
            initial_weights = init_he_uniform_weights(seed=42)
            await asyncio.gather(
                *(
                    asyncio.to_thread(
                        serial_clients[b["ble_name"]].send_init_model,
                        initial_weights,
                        norm_mean,
                        norm_variance,
                    )
                    for b in BOARDS
                )
            )

            # 5. Federated Learning Epoch Loop
            for epoch in range(1, NUM_EPOCHS + 1):
                print(f"\n==================== FL EPOCH {epoch}/{NUM_EPOCHS} ====================")
                t_epoch = time.perf_counter()

                # Step A: Stream local mini-batches & END_EPOCH over Serial concurrently
                serial_tasks = [
                    asyncio.to_thread(
                        stream_epoch_over_serial,
                        serial_clients[b["ble_name"]],
                        board_datasets[b["ble_name"]][0],
                        board_datasets[b["ble_name"]][1],
                        seed=100 * epoch + idx,
                    )
                    for idx, b in enumerate(BOARDS)
                ]
                local_stats = await asyncio.gather(*serial_tasks)
                for b, (tr_loss, tr_acc, n_tr) in zip(BOARDS, local_stats):
                    print(
                        f"  [Serial] {b['ble_name']} local epoch done ({n_tr} samples) | "
                        f"loss={tr_loss:.4f}, acc={tr_acc * 100:.1f}%"
                    )

                # Step B: Pull local weights over BLE & compute sample-weighted FedAvg
                ble_results = await asyncio.gather(
                    *(s.wait_and_pull_epoch_weights() for s in ble_sessions)
                )
                total_samples = sum(n for n, _ in ble_results)
                global_weights = sum((n / total_samples) * w for n, w in ble_results).astype(
                    np.float32
                )
                print(
                    f"  [FedAvg] Aggregated {total_samples} samples "
                    f"(global weight[0] = {global_weights[0]:.6f})"
                )

                # Step C: Push global weights back over BLE & verify commit
                await asyncio.gather(
                    *(s.push_global_weights(global_weights) for s in ble_sessions)
                )

                # Step D: Confirm Arduino reloaded global weights into CppCNN
                await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            serial_clients[b["ble_name"]].wait_global_weights_applied
                        )
                        for b in BOARDS
                    )
                )

                # Step E: Evaluate global model on held-out player via Board 1 (EVAL_BATCH)
                if len(X_test) > 0:
                    eval_loss, eval_acc = await asyncio.to_thread(
                        evaluate_over_serial,
                        serial_clients[BOARDS[0]["ble_name"]],
                        X_test,
                        y_test,
                    )
                    print(
                        f"  [Global Eval on '{HELD_OUT_PLAYER}'] "
                        f"loss={eval_loss:.4f}, acc={eval_acc * 100:.2f}%"
                    )

                dt = time.perf_counter() - t_epoch
                print(f"  Epoch {epoch} round-trip completed in {dt:.2f}s")

            print("\nAll Federated Learning epochs complete!")

    finally:
        for sc in serial_clients.values():
            sc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Serial + BLE FedAvg Coordinator")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run with synthetic IMU windows instead of reading data/raw/*.csv",
    )
    args = parser.parse_args()
    asyncio.run(run_hybrid_fl(use_synthetic=args.synthetic))