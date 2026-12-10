import struct
import time
import zlib

import numpy as np
import serial

from serial.tools import list_ports


# ============================================================
# 1. Configuration
# ============================================================

MAGIC_NUMBER = 0x52414943

INIT_MODEL = 0x01
TRAIN_BATCH = 0x02
EVAL_BATCH = 0x03
GET_WEIGHTS = 0x04
END_EPOCH = 0x05
PREDICT_BATCH = 0x06

WINDOW_SIZE = 200
INPUT_CHANNELS = 6
NUM_CLASSES = 4
NUM_PARAMS = 1148
MAX_BATCH_SIZE = 8

CHUNK_SIZE = 512

# Keep the firmware's 512-byte ACK boundary, but pace USB writes so
# the Nano's receive buffer can drain between bursts.
USB_WRITE_SIZE = 32
USB_WRITE_DELAY = 0.002


RX_CHUNK_SIZE = 32
CHUNK_ACK = b"\x06"

HEADER_FORMAT = "<IBIHII"

HEADER_SIZE = struct.calcsize(
    HEADER_FORMAT
)

assert HEADER_SIZE == 19


# ============================================================
# 2. Automatically detect Arduino port
# ============================================================

def find_arduino_port():

    candidates = []

    for port in list_ports.comports():

        description = (
            port.description or ""
        ).lower()

        manufacturer = (
            port.manufacturer or ""
        ).lower()

        product = (
            port.product or ""
        ).lower()

        if (
            port.vid in (0x2341, 0x2A03)
            or "arduino" in description
            or "arduino" in manufacturer
            or "arduino" in product
        ):
            candidates.append(port)

    if len(candidates) != 1:

        raise RuntimeError(
            "Expected one Arduino device, found: "
            + str([
                p.device for p in candidates
            ])
        )

    port = candidates[0]

    print("Arduino detected:", port.description)

    print("Serial port:", port.device)

    return port.device


# ============================================================
# 3. Arduino communication client
# ============================================================

class ArduinoClient:

    def __init__(
        self,
        port=None,
        baudrate=115200,
        timeout=30
    ):

        if port is None:

            port = find_arduino_port()

        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=timeout,
            write_timeout=timeout
        )

        self.batch_id = 0

        print(f"Connected to {port}")

        time.sleep(2)

        self.ser.reset_input_buffer()


    def close(self):

        if self.ser.is_open:

            self.ser.close()


    # ========================================================
    # 4. Low-level communication
    # ========================================================

    def write_exact(self, data):

        sent = 0

        while sent < len(data):

            written = self.ser.write(
                data[sent:sent + USB_WRITE_SIZE]
            )

            if not written:

                raise RuntimeError("Incomplete serial write")

            sent += written
            self.ser.flush()
            time.sleep(USB_WRITE_DELAY)


    def read_exact(self, length):

        data = bytearray()

        while len(data) < length:

            chunk = self.ser.read(
                length - len(data)
            )

            if not chunk:

                raise TimeoutError(
                    f"Received {len(data)}/{length} bytes"
                )

            data.extend(chunk)

        return bytes(data)


    def wait_ack(self):

        ack = self.ser.read(1)

        if ack == CHUNK_ACK:

            return

        if not ack:

            raise TimeoutError(
                "Arduino ACK timeout"
            )

        # Retrieve detailed Arduino error message
        message = (
            ack + self.ser.readline()
        ).decode(
            "ascii",
            errors="replace"
        ).strip()

        raise RuntimeError(message)


    def receive_response(self):

        raw = self.ser.readline()

        if not raw or not raw.endswith(b"\n"):

            raise TimeoutError(
                "Incomplete Arduino response"
            )

        response = raw.decode(
            "ascii"
        ).strip()

        if response.startswith("ERROR"):

            raise RuntimeError(response)

        return response


    # ========================================================
    # 5. Send acknowledged packet
    # ========================================================

    def send_packet(
        self,
        command,
        batch_id,
        batch_size,
        sections
    ):

        payload = b"".join(sections)

        expected_crc = zlib.crc32(
            payload
        ) & 0xFFFFFFFF

        header = struct.pack(
            HEADER_FORMAT,

            MAGIC_NUMBER,

            command,

            batch_id,

            batch_size,

            len(payload),

            expected_crc
        )


        # Send header and wait for acceptance
        self.write_exact(header)

        self.wait_ack()


        # Send each payload section separately
        for section in sections:

            for start in range(
                0,
                len(section),
                CHUNK_SIZE
            ):

                chunk = section[
                    start:start + CHUNK_SIZE
                ]

                self.write_exact(chunk)

                self.wait_ack()

        return expected_crc


    # ========================================================
    # 6. Initialize model
    # ========================================================

    def initialize_model(
        self,
        weights,
        mean,
        variance
    ):

        weights = np.asarray(
            weights,
            dtype="<f4"
        ).reshape(-1)

        mean = np.asarray(
            mean,
            dtype="<f4"
        ).reshape(-1)

        variance = np.asarray(
            variance,
            dtype="<f4"
        ).reshape(-1)

        assert weights.size == NUM_PARAMS

        assert mean.size == INPUT_CHANNELS

        assert variance.size == INPUT_CHANNELS

        assert np.all(np.isfinite(weights))

        assert np.all(np.isfinite(mean))

        assert np.all(np.isfinite(variance))

        assert np.all(variance >= 0)


        # Separate sections match Arduino receive buffers
        sections = [
            weights.tobytes(),
            mean.tobytes(),
            variance.tobytes()
        ]

        expected_crc = self.send_packet(
            command=INIT_MODEL,
            batch_id=0,
            batch_size=0,
            sections=sections
        )

        response = self.receive_response()

        fields = response.split(",")

        if (
            len(fields) != 2
            or fields[0] != "INIT_OK"
        ):

            raise RuntimeError(response)

        if int(fields[1]) != expected_crc:

            raise RuntimeError(
                "Initialization CRC mismatch"
            )

        self.batch_id = 0

        print("CNN initialization successful")


    # ========================================================
    # 7. Send training or evaluation batch
    # ========================================================

    def send_batch(
        self,
        X_batch,
        y_batch,
        command
    ):

        X_batch = np.ascontiguousarray(
            X_batch,
            dtype="<f4"
        )

        y_batch = np.ascontiguousarray(
            y_batch,
            dtype=np.uint8
        ).reshape(-1)

        B = len(y_batch)

        assert 0 < B <= MAX_BATCH_SIZE

        assert X_batch.shape == (
            B,
            WINDOW_SIZE,
            INPUT_CHANNELS
        )

        assert np.all(np.isfinite(X_batch))

        assert np.all(y_batch < NUM_CLASSES)

        assert command in (
            TRAIN_BATCH,
            EVAL_BATCH,
            PREDICT_BATCH
        )

        self.batch_id += 1

        sections = [
            X_batch.tobytes(),
            y_batch.tobytes()
        ]

        start_time = time.perf_counter()


        # Send complete batch
        expected_crc = self.send_packet(
            command=command,
            batch_id=self.batch_id,
            batch_size=B,
            sections=sections
        )


        # Wait for actual CNN computation
        response = self.receive_response()

        elapsed = (
            time.perf_counter() - start_time
        )


        # Parse returned metrics
        fields = response.split(",")

        if (
            len(fields) != 12
            or fields[0] != "BATCH_OK"
        ):

            raise RuntimeError(response)

        if int(fields[1]) != self.batch_id:

            raise RuntimeError(
                "Incorrect batch ID"
            )

        if int(fields[2]) != B:

            raise RuntimeError(
                "Incorrect batch size"
            )

        if int(fields[3]) != expected_crc:

            raise RuntimeError(
                "Batch CRC mismatch"
            )

        result = {
            "batch_id": int(fields[1]),

            "batch_size": B,

            "receive_time_ms":
                int(fields[4]) / 1000,

            "normalization_time_ms":
                int(fields[5]) / 1000,

            "compute_time_ms":
                int(fields[6]) / 1000,

            "ce_loss": float(fields[7]),

            "reg_loss": float(fields[8]),

            "total_loss": float(fields[9]),

            "accuracy": float(fields[10]),

            "optimizer_step": int(fields[11]),

            "round_trip_time_ms":
                elapsed * 1000
        }

        for key in (
            "ce_loss",
            "reg_loss",
            "total_loss",
            "accuracy"
        ):

            if not np.isfinite(result[key]):

                raise RuntimeError(
                    f"Invalid metric: {key}"
                )

        if command == PREDICT_BATCH:
            result["predictions"] = self.read_predictions(y_batch)

        return result

    def read_predictions(self, labels):
        predictions = []
        for index, label in enumerate(labels):
            fields = self.receive_response().split(",")
            if len(fields) != 5 + NUM_CLASSES or fields[0] != "PREDICTION":
                raise RuntimeError("Invalid prediction response")
            batch_id, sample_index, actual, predicted = map(int, fields[1:5])
            probabilities = np.asarray(fields[5:], dtype=float)
            if (batch_id != self.batch_id or sample_index != index
                    or actual != int(label)):
                raise RuntimeError("Prediction does not match the requested sample")
            if (not np.all(np.isfinite(probabilities))
                    or np.any(probabilities < 0) or np.any(probabilities > 1)
                    or not np.isclose(probabilities.sum(), 1.0, atol=1e-6)
                    or predicted not in range(NUM_CLASSES)):
                raise RuntimeError("Invalid prediction probabilities")
            # Decimal serialization may round near-equal probabilities to a tie.
            if probabilities[predicted] < probabilities.max() - 1e-7:
                raise RuntimeError("Prediction disagrees with probabilities")
            predictions.append({
                "actual_id": actual,
                "predicted_id": predicted,
                "probabilities": probabilities.tolist(),
            })
        return predictions

    def predict_batch(self, X_batch, y_batch):
        """Evaluate labeled samples and return probabilities without training."""
        return self.send_batch(X_batch, y_batch, command=PREDICT_BATCH)


    # ========================================================
    # 8. Public training interface
    # ========================================================

    def train_batch(self, X_batch, y_batch):

        return self.send_batch(
            X_batch,
            y_batch,
            command=TRAIN_BATCH
        )


    # ========================================================
    # 9. Public evaluation interface
    # ========================================================

    def evaluate_batch(self, X_batch, y_batch):

        return self.send_batch(
            X_batch,
            y_batch,
            command=EVAL_BATCH
        )


    # ========================================================
    # 10. Retrieve trained model parameters
    # ========================================================

    def get_weights(self):

        self.send_packet(
            command=GET_WEIGHTS,
            batch_id=0,
            batch_size=0,
            sections=[]
        )

        # Receive response metadata
        response = self.receive_response()

        fields = response.split(",")

        if (
                len(fields) != 3
                or fields[0] != "WEIGHTS_OK"
        ):
            raise RuntimeError(response)

        num_params = int(fields[1])

        expected_crc = int(fields[2])

        if num_params != NUM_PARAMS:
            raise RuntimeError(
                "Incorrect number of model parameters"
            )

        num_bytes = num_params * 4

        payload = bytearray()

        # NEW: Tell Arduino that PC is ready
        # to receive binary model parameters
        self.write_exact(CHUNK_ACK)

        # Receive acknowledged 32-byte chunks
        while len(payload) < num_bytes:
            remaining = num_bytes - len(payload)

            chunk_size = min(
                RX_CHUNK_SIZE,
                remaining
            )

            chunk = self.read_exact(
                chunk_size
            )

            payload.extend(chunk)

            # Acknowledge this chunk
            self.write_exact(CHUNK_ACK)

            # Temporary debugging information
            print(
                f"Receiving weights: "
                f"{len(payload)}/{num_bytes} bytes"
            )

        # Verify CRC32
        actual_crc = zlib.crc32(
            payload
        ) & 0xFFFFFFFF

        if actual_crc != expected_crc:
            raise RuntimeError(
                "Weight CRC mismatch"
            )

        weights = np.frombuffer(
            payload,
            dtype="<f4"
        ).copy()

        if not np.all(np.isfinite(weights)):
            raise RuntimeError(
                "Invalid model weights"
            )

        return weights