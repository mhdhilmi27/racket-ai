import argparse
import glob
import os
import struct
import time
import zlib

import numpy as np
import pandas as pd
import serial


# ============================================================
# Model & Serial Protocol Constants (matches model_config.h & ArduinoCNN.ino)
# ============================================================

BAUD_RATE = 115200
WINDOW_SIZE = 200
INPUT_CHANNELS = 6
NUM_CLASSES = 4
INPUT_SIZE = WINDOW_SIZE * INPUT_CHANNELS  # 1200
BATCH_SIZE = 8
NUM_PARAMS = 1148

DATA_DIR = "data/raw"
CLASSES = ["backhand", "forehand", "overhead", "idle"]

MAGIC_NUMBER = 0x52414943
HEADER_FMT = "<IBIHII"  # 19 bytes
SERIAL_CHUNK_SIZE = 512
CHUNK_ACK = 0x06

CMD_INIT_MODEL = 0x01
CMD_TRAIN_BATCH = 0x02
CMD_EVAL_BATCH = 0x03
CMD_END_EPOCH = 0x05


# ============================================================
# Dataset & Weight Initialization Helpers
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


def load_dataset(data_dir: str):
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
            X_list.append(window.reshape(-1))
            y_list.append(label_idx)
            players_list.append(extract_player(fp))

    if not X_list:
        raise FileNotFoundError(f"No CSV recordings found under '{data_dir}'.")

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.uint8),
        np.array(players_list),
    )


def generate_synthetic_data(player: str, eval_player: str):
    rng = np.random.default_rng(42)
    X_list, y_list, players_list = [], [], []
    for p, n in [(player, 32), (eval_player, 16)]:
        labels = rng.integers(0, NUM_CLASSES, size=n, dtype=np.uint8)
        windows = rng.normal(0.0, 1.0, size=(n, WINDOW_SIZE, INPUT_CHANNELS)).astype(np.float32)
        for i, lbl in enumerate(labels):
            windows[i, 60:90, lbl % INPUT_CHANNELS] += 2.5
        X_list.append(windows.reshape(n, INPUT_SIZE))
        y_list.append(labels)
        players_list.extend([p] * n)
    return np.vstack(X_list), np.concatenate(y_list), np.array(players_list)


def init_he_uniform_weights(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros(NUM_PARAMS, dtype=np.float32)

    def fill_kernel(offset: int, count: int, fan_in: int):
        limit = np.sqrt(6.0 / fan_in)
        w[offset : offset + count] = rng.uniform(-limit, limit, size=count).astype(np.float32)

    fill_kernel(0, 960, 10 * 6)
    fill_kernel(976, 128, 16)
    fill_kernel(1112, 32, 8)
    return w


# ============================================================
# USB Serial Client (19B Header + 512B Chunk ACK Protocol)
# ============================================================

class SerialFeeder:
    def __init__(self, port: str, baud: int = BAUD_RATE):
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=10.0, write_timeout=10.0)
        self.next_batch_id = 1

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()

    def wait_boot(self, timeout: float = 2.5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.ser.in_waiting > 0:
                line = self.ser.readline().decode("utf-8", errors="replace").strip()
                if line:
                    print(f"[{self.port}] {line}")
                if line.startswith("ARDUINO_READY"):
                    return
            time.sleep(0.02)

    def _expect_ack(self, context: str):
        ack = self.ser.read(1)
        if len(ack) != 1 or ack[0] != CHUNK_ACK:
            extra = self.ser.readline().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"[{self.port}] Expected ACK during {context}, got {ack!r} {extra}")

    def read_status(self, prefix: str, timeout: float = 120.0) -> str:
        old_timeout = self.ser.timeout
        self.ser.timeout = timeout
        try:
            while True:
                raw = self.ser.readline()
                if not raw:
                    raise TimeoutError(f"[{self.port}] Timed out waiting for '{prefix}'")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("ERROR_"):
                    raise RuntimeError(f"[{self.port}] Arduino error: {line}")
                if line.startswith(prefix):
                    return line
                print(f"[{self.port} | log] {line}")
        finally:
            self.ser.timeout = old_timeout

    def _send_header(self, cmd: int, batch_id: int, batch_size: int, payload_len: int, crc: int):
        hdr = struct.pack(HEADER_FMT, MAGIC_NUMBER, cmd, batch_id, batch_size, payload_len, crc)
        self.ser.write(hdr)
        self.ser.flush()

    def _send_chunks(self, data: bytes, label: str):
        for offset in range(0, len(data), SERIAL_CHUNK_SIZE):
            self.ser.write(data[offset : offset + SERIAL_CHUNK_SIZE])
            self.ser.flush()
            self._expect_ack(f"{label} @ {offset}")

    def send_init(self, weights: np.ndarray, mean: np.ndarray, variance: np.ndarray):
        w_bytes = weights.astype("<f4").tobytes()
        m_bytes = mean.astype("<f4").tobytes()
        v_bytes = variance.astype("<f4").tobytes()

        crc = zlib.crc32(w_bytes)
        crc = zlib.crc32(m_bytes, crc)
        crc = zlib.crc32(v_bytes, crc) & 0xFFFFFFFF

        self._send_header(CMD_INIT_MODEL, 0, 0, len(w_bytes) + len(m_bytes) + len(v_bytes), crc)
        self._expect_ack("INIT_MODEL header")
        self._send_chunks(w_bytes, "weights")
        self._send_chunks(m_bytes, "mean")
        self._send_chunks(v_bytes, "variance")
        print(f"[{self.port}] {self.read_status('INIT_OK,', timeout=10.0)}")

    def send_batch(self, xb: np.ndarray, yb: np.ndarray, is_train: bool = True):
        B = len(xb)
        x_bytes = xb.astype("<f4").tobytes()
        y_bytes = yb.astype("<u1").tobytes()

        crc = zlib.crc32(x_bytes)
        crc = zlib.crc32(y_bytes, crc) & 0xFFFFFFFF

        cmd = CMD_TRAIN_BATCH if is_train else CMD_EVAL_BATCH
        bid = self.next_batch_id
        self.next_batch_id += 1

        self._send_header(cmd, bid, B, len(x_bytes) + len(y_bytes), crc)
        self._expect_ack(f"batch {bid} header")
        self._send_chunks(x_bytes, f"batch {bid} x")
        self._send_chunks(y_bytes, f"batch {bid} y")

        parts = self.read_status("BATCH_OK,", timeout=15.0).split(",")
        return int(parts[2]), float(parts[9]), float(parts[10])

    def trigger_end_epoch_and_wait_ble(self):
        self._send_header(CMD_END_EPOCH, 0, 0, 0, 0)
        print(f"[{self.port}] {self.read_status('EPOCH_READY_BLE,', timeout=60.0)}")
        print(f"[{self.port}] Waiting for BLE FedAvg global weights...")
        print(f"[{self.port}] {self.read_status('GLOBAL_WEIGHTS_APPLIED,', timeout=120.0)}")


def main():
    parser = argparse.ArgumentParser(description="Per-Board USB Serial Dataset Feeder")
    parser.add_argument("--port", required=True, help="COM port (e.g. COM3 or COM4)")
    parser.add_argument("--player", required=True, help="Local player split (e.g. alen or hilmi)")
    parser.add_argument(
        "--norm-players",
        nargs="+",
        default=["alen", "hilmi"],
        help="Players used to compute shared channel normalization stats",
    )
    parser.add_argument("--eval-player", default="yunzhe", help="Held-out player for evaluation")
    parser.add_argument("--epochs", type=int, default=5, help="Number of FL epochs")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic IMU windows")
    args = parser.parse_args()

    if args.synthetic or not os.path.isdir(DATA_DIR):
        X_all, y_all, players_all = generate_synthetic_data(args.player, args.eval_player)
    else:
        X_all, y_all, players_all = load_dataset(DATA_DIR)

    # Shared channel normalization stats so both boards operate in the same feature scale
    norm_mask = np.isin(players_all, args.norm_players)
    if not np.any(norm_mask):
        norm_mask = players_all == args.player
    X_norm_ref = X_all[norm_mask].reshape(-1, WINDOW_SIZE, INPUT_CHANNELS)
    norm_mean = X_norm_ref.mean(axis=(0, 1)).astype(np.float32)
    norm_variance = X_norm_ref.var(axis=(0, 1)).astype(np.float32)

    local_mask = players_all == args.player
    X_local, y_local = X_all[local_mask], y_all[local_mask]
    eval_mask = players_all == args.eval_player
    X_eval, y_eval = X_all[eval_mask], y_all[eval_mask]

    print(f"[{args.port}] Loaded {len(X_local)} samples for '{args.player}' (eval '{args.eval_player}': {len(X_eval)})")

    feeder = SerialFeeder(args.port, BAUD_RATE)
    try:
        feeder.wait_boot()
        feeder.send_init(init_he_uniform_weights(seed=42), norm_mean, norm_variance)

        for epoch in range(1, args.epochs + 1):
            rng = np.random.default_rng(100 + epoch)
            perm = rng.permutation(len(X_local))
            X_shuf, y_shuf = X_local[perm], y_local[perm]

            loss_sum, acc_sum, n_total = 0.0, 0.0, 0
            for offset in range(0, len(X_shuf), BATCH_SIZE):
                b, loss, acc = feeder.send_batch(
                    X_shuf[offset : offset + BATCH_SIZE],
                    y_shuf[offset : offset + BATCH_SIZE],
                    is_train=True,
                )
                loss_sum += loss * b
                acc_sum += acc * b
                n_total += b

            print(
                f"[{args.port} | Epoch {epoch}/{args.epochs}] Local train: "
                f"loss={loss_sum / n_total:.4f}, acc={(acc_sum / n_total) * 100:.1f}%"
            )

            # Notify BLE server and block until FedAvg global weights are applied
            feeder.trigger_end_epoch_and_wait_ble()

            # Evaluate updated global weights on held-out player
            if len(X_eval) > 0:
                ev_loss_sum, ev_acc_sum, ev_n = 0.0, 0.0, 0
                for offset in range(0, len(X_eval), BATCH_SIZE):
                    b, loss, acc = feeder.send_batch(
                        X_eval[offset : offset + BATCH_SIZE],
                        y_eval[offset : offset + BATCH_SIZE],
                        is_train=False,
                    )
                    ev_loss_sum += loss * b
                    ev_acc_sum += acc * b
                    ev_n += b
                print(
                    f"[{args.port} | Epoch {epoch}/{args.epochs}] Global eval ('{args.eval_player}'): "
                    f"loss={ev_loss_sum / ev_n:.4f}, acc={(ev_acc_sum / ev_n) * 100:.2f}%\n"
                )

        print(f"[{args.port}] Finished all {args.epochs} epochs!")
    finally:
        feeder.close()


if __name__ == "__main__":
    main()