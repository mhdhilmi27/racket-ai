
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

# USB command IDs
INIT_MODEL = 0x01
TRAIN_BATCH = 0x02
EVAL_BATCH = 0x03
GET_WEIGHTS = 0x04
END_EPOCH = 0x05
PREDICT = 0x06

# Persistent model storage
SAVE_MODEL = 0x07

# Federated learning control
ENABLE_FL = 0x08
DISABLE_FL = 0x09


# CNN configuration
WINDOW_SIZE = 200
INPUT_CHANNELS = 6
NUM_CLASSES = 4
NUM_PARAMS = 1148
MAX_BATCH_SIZE = 8


# ============================================================
# USB communication configuration
# ============================================================

# Arduino acknowledges every 512-byte payload chunk.
CHUNK_SIZE = 512

# Split each chunk into smaller physical USB writes.
#
# This allows the Arduino receive buffer to drain
# between consecutive writes.
USB_WRITE_SIZE = 32
USB_WRITE_DELAY = 0.002

# Arduino-to-PC weight transfer chunk size.
RX_CHUNK_SIZE = 32

CHUNK_ACK = b"\x06"

# Packet header:
#
# magic:          uint32
# command:        uint8
# batch_id:       uint32
# batch_size:     uint16
# payload_length: uint32
# crc:            uint32
#
# Total: 19 bytes
HEADER_FORMAT = "<IBIHII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

assert HEADER_SIZE == 19


# ============================================================
# 2. Automatically detect Arduino port
# ============================================================

def find_arduino_port():

    candidates = []

    for port in list_ports.comports():

        description = (port.description or "").lower()
        manufacturer = (port.manufacturer or "").lower()
        product = (port.product or "").lower()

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
            + str([p.device for p in candidates])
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

        self.port = port

        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=timeout,
            write_timeout=timeout,
        )

        # Last successfully processed batch ID.
        self.batch_id = 0

        # Application state tracked by this client.
        self.model_initialized = False
        self.fl_enabled = False
        self.fl_round_pending = False

        self.device_name = None

        print(f"Connected to {port}")

        # Allow Arduino startup and flash restoration.
        time.sleep(4)

        # Remove startup diagnostic messages.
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

                raise RuntimeError(
                    "Incomplete serial write"
                )

            sent += written

            # Ensure data has been passed to the serial driver.
            self.ser.flush()

            # Preserve the existing USB write pacing.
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

        # If Arduino rejects a command before sending an ACK,
        # read the remaining error message.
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
            "ascii",
            errors="replace"
        ).strip()

        if response.startswith("ERROR"):

            raise RuntimeError(response)

        return response


    # ========================================================
    # 5. Wait for a specific response
    # ========================================================
    #
    # Used for operations that may generate additional
    # diagnostic messages before the final response.
    #
    # For example:
    #
    # FLASH_SAVE_STARTED
    # FLASH_SAVE_RESULT,0
    # FLASH_VERIFY_SUCCESS
    # FLASH_SAVE_SUCCESS
    # SAVE_MODEL_OK
    #
    # The timeout applies to the complete waiting period,
    # rather than restarting after every diagnostic line.
    # ========================================================

    def wait_for_response(
        self,
        expected_tag,
        timeout=30.0
    ):

        if timeout <= 0:

            raise ValueError(
                "Timeout must be positive"
            )

        old_timeout = self.ser.timeout

        deadline = time.monotonic() + timeout

        line_buffer = bytearray()

        try:

            while True:

                remaining = deadline - time.monotonic()

                if remaining <= 0:

                    raise TimeoutError(
                        f"[{self.port}] Timeout waiting for "
                        f"{expected_tag}"
                    )

                # Use short reads while enforcing an
                # overall operation deadline.
                self.ser.timeout = min(
                    remaining,
                    1.0
                )

                raw = self.ser.readline()

                if not raw:
                    continue

                # Preserve incomplete lines across reads.
                line_buffer.extend(raw)

                if not line_buffer.endswith(b"\n"):
                    continue

                response = line_buffer.decode(
                    "ascii",
                    errors="replace"
                ).strip()

                line_buffer.clear()

                if not response:
                    continue

                if response.startswith("ERROR"):

                    raise RuntimeError(response)

                # Match either the exact response tag
                # or a CSV response starting with that tag.
                if (
                    response == expected_tag
                    or response.startswith(
                        expected_tag + ","
                    )
                ):

                    return response

                # Other lines are diagnostic information.
                print(
                    f"[{self.port} | info] {response}"
                )

        finally:

            self.ser.timeout = old_timeout


    # ========================================================
    # 6. Send acknowledged packet
    # ========================================================

    def send_packet(
        self,
        command,
        batch_id,
        batch_size,
        sections
    ):

        if not 0 <= command <= 0xFF:

            raise ValueError(
                "Command must fit uint8"
            )

        if not 0 <= batch_id <= 0xFFFFFFFF:

            raise ValueError(
                "Batch ID must fit uint32"
            )

        if not 0 <= batch_size <= 0xFFFF:

            raise ValueError(
                "Batch size must fit uint16"
            )

        # Calculate CRC over all payload sections.
        payload = b"".join(sections)

        expected_crc = (
            zlib.crc32(payload) & 0xFFFFFFFF
        )

        # Construct the 19-byte little-endian header.
        header = struct.pack(
            HEADER_FORMAT,
            MAGIC_NUMBER,
            command,
            batch_id,
            batch_size,
            len(payload),
            expected_crc,
        )

        # Send header and wait for acceptance.
        self.write_exact(header)

        self.wait_ack()

        # Each section has its own 512-byte chunk boundaries.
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
    # 7. Enable federated learning
    # ========================================================
    #
    # Command: ENABLE_FL (0x08)
    #
    # Payload: None
    #
    # Response:
    #
    # ACK
    # FL_ENABLED,DEVICE_NAME
    #
    # The Arduino initializes BLE and starts advertising.
    # ========================================================

    def enable_fl(self, timeout=30.0):

        if self.fl_round_pending:

            raise RuntimeError(
                "Federated synchronization is pending"
            )

        self.send_packet(
            command=ENABLE_FL,
            batch_id=0,
            batch_size=0,
            sections=[],
        )

        response = self.wait_for_response(
            expected_tag="FL_ENABLED",
            timeout=timeout
        )

        fields = response.split(",")

        if len(fields) != 2 or not fields[1]:

            raise RuntimeError(
                f"Invalid ENABLE_FL response: {response}"
            )

        self.device_name = fields[1]

        self.fl_enabled = True

        print(
            f"[{self.port}] Federated learning enabled"
        )

        print(
            f"[{self.port}] BLE device: "
            f"{self.device_name}"
        )

        return self.device_name


    # ========================================================
    # 8. Disable federated learning
    # ========================================================
    #
    # Command: DISABLE_FL (0x09)
    #
    # Payload: None
    #
    # Response:
    #
    # ACK
    # FL_DISABLED
    #
    # This logically disables federated synchronization.
    # Bluetooth may remain initialized on the Arduino.
    # ========================================================

    def disable_fl(self, timeout=30.0):

        if self.fl_round_pending:

            raise RuntimeError(
                "Cannot disable FL while a "
                "synchronization round is pending"
            )

        self.send_packet(
            command=DISABLE_FL,
            batch_id=0,
            batch_size=0,
            sections=[],
        )

        response = self.wait_for_response(
            expected_tag="FL_DISABLED",
            timeout=timeout
        )

        if response != "FL_DISABLED":

            raise RuntimeError(response)

        self.fl_enabled = False

        print(
            f"[{self.port}] Federated learning disabled"
        )

        return True


    # ========================================================
    # 9. Initialize CNN
    # ========================================================
    #
    # weights:  (1148,)
    # mean:     (6,)
    # variance: (6,)
    #
    # All arrays are little-endian float32.
    # ========================================================

    def initialize_model(
        self,
        weights,
        mean,
        variance
    ):

        if self.fl_round_pending:

            raise RuntimeError(
                "Cannot initialize model during "
                "federated synchronization"
            )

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

        if weights.size != NUM_PARAMS:

            raise ValueError(
                f"Expected {NUM_PARAMS} weights, "
                f"received {weights.size}"
            )

        if mean.size != INPUT_CHANNELS:

            raise ValueError(
                "Incorrect normalization mean shape"
            )

        if variance.size != INPUT_CHANNELS:

            raise ValueError(
                "Incorrect normalization variance shape"
            )

        if not np.all(np.isfinite(weights)):

            raise ValueError(
                "Model weights contain nonfinite values"
            )

        if not np.all(np.isfinite(mean)):

            raise ValueError(
                "Mean contains nonfinite values"
            )

        if not np.all(np.isfinite(variance)):

            raise ValueError(
                "Variance contains nonfinite values"
            )

        if not np.all(variance >= 0):

            raise ValueError(
                "Variance must be nonnegative"
            )

        sections = [
            weights.tobytes(),
            mean.tobytes(),
            variance.tobytes(),
        ]

        # Initialization is not considered successful
        # until INIT_OK and the CRC have been verified.
        self.model_initialized = False

        expected_crc = self.send_packet(
            command=INIT_MODEL,
            batch_id=0,
            batch_size=0,
            sections=sections,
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

        self.model_initialized = True

        print(
            f"[{self.port}] CNN initialization successful"
        )


    # ========================================================
    # 10. Send training, evaluation or prediction batch
    # ========================================================
    #
    # X_batch: (B, 200, 6), float32
    # y_batch: (B,), uint8
    #
    # TRAIN_BATCH:
    #     Forward + backward + optimizer update
    #
    # EVAL_BATCH:
    #     Forward propagation and loss calculation
    #
    # PREDICT:
    #     Evaluation + per-sample class probabilities
    # ========================================================

    def send_batch(
        self,
        X_batch,
        y_batch,
        command
    ):

        if self.fl_round_pending:

            raise RuntimeError(
                "Cannot process a batch while "
                "federated synchronization is pending"
            )

        X_batch = np.ascontiguousarray(
            X_batch,
            dtype="<f4"
        )

        # Validate labels before converting to uint8.
        #
        # This prevents negative or oversized labels from
        # silently wrapping around during conversion.
        y_batch = np.asarray(y_batch).reshape(-1)

        if not np.issubdtype(
            y_batch.dtype,
            np.number
        ):

            raise ValueError(
                "Labels must be numeric"
            )

        if not np.all(np.isfinite(y_batch)):

            raise ValueError(
                "Labels contain nonfinite values"
            )

        if not np.all(
            y_batch == np.floor(y_batch)
        ):

            raise ValueError(
                "Labels must be integers"
            )

        if not np.all(
            (y_batch >= 0)
            & (y_batch < NUM_CLASSES)
        ):

            raise ValueError(
                "Invalid classification labels"
            )

        y_batch = np.ascontiguousarray(
            y_batch,
            dtype=np.uint8
        )

        B = len(y_batch)

        if not 0 < B <= MAX_BATCH_SIZE:

            raise ValueError(
                f"Invalid batch size: {B}"
            )

        expected_shape = (
            B,
            WINDOW_SIZE,
            INPUT_CHANNELS
        )

        if X_batch.shape != expected_shape:

            raise ValueError(
                f"Expected input shape {expected_shape}, "
                f"received {X_batch.shape}"
            )

        if not np.all(np.isfinite(X_batch)):

            raise ValueError(
                "Input contains nonfinite values"
            )

        if command not in (
            TRAIN_BATCH,
            EVAL_BATCH,
            PREDICT
        ):

            raise ValueError(
                "Invalid batch command"
            )


        # ----------------------------------------------------
        # 10.1 Prepare batch ID and payload
        # ----------------------------------------------------

        next_batch_id = self.batch_id + 1

        sections = [
            X_batch.tobytes(),
            y_batch.tobytes(),
        ]


        # ----------------------------------------------------
        # 10.2 Send batch
        # ----------------------------------------------------

        start_time = time.perf_counter()

        expected_crc = self.send_packet(
            command=command,
            batch_id=next_batch_id,
            batch_size=B,
            sections=sections,
        )

        response = self.receive_response()

        elapsed = (
            time.perf_counter() - start_time
        )


        # ----------------------------------------------------
        # 10.3 Validate response format
        # ----------------------------------------------------

        fields = response.split(",")

        if command == PREDICT:

            expected_tag = "PREDICT_OK"

            expected_len = (
                12 + B * NUM_CLASSES
            )

        else:

            expected_tag = "BATCH_OK"

            expected_len = 12

        if (
            len(fields) != expected_len
            or fields[0] != expected_tag
        ):

            raise RuntimeError(response)

        if int(fields[1]) != next_batch_id:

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


        # ----------------------------------------------------
        # 10.4 Decode computation metrics
        # ----------------------------------------------------

        result = {
            "batch_id": int(fields[1]),
            "batch_size": B,

            "receive_time_ms":
                int(fields[4]) / 1000,

            "normalization_time_ms":
                int(fields[5]) / 1000,

            "compute_time_ms":
                int(fields[6]) / 1000,

            "ce_loss":
                float(fields[7]),

            "reg_loss":
                float(fields[8]),

            "total_loss":
                float(fields[9]),

            "accuracy":
                float(fields[10]),

            "optimizer_step":
                int(fields[11]),

            "round_trip_time_ms":
                elapsed * 1000,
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


        # ----------------------------------------------------
        # 10.5 Decode prediction probabilities
        # ----------------------------------------------------
        #
        # PREDICT_OK contains the standard 12 CSV fields,
        # followed by B * NUM_CLASSES probabilities.
        #
        # The probability array is reconstructed as:
        #
        # (B, NUM_CLASSES)
        # ----------------------------------------------------

        if command == PREDICT:

            probabilities = np.asarray(
                fields[12:],
                dtype=np.float32
            ).reshape(
                B,
                NUM_CLASSES
            )

            if not np.all(
                np.isfinite(probabilities)
            ):

                raise RuntimeError(
                    "Invalid probabilities"
                )

            if not np.all(
                (probabilities >= 0)
                & (probabilities <= 1)
            ):

                raise RuntimeError(
                    "Probabilities outside [0, 1]"
                )

            probability_sums = np.sum(
                probabilities,
                axis=1
            )

            # Arduino prints probabilities with six
            # decimal places, so allow rounding errors.
            if not np.allclose(
                probability_sums,
                1.0,
                atol=1e-5,
                rtol=0
            ):

                raise RuntimeError(
                    "Class probabilities do not sum to one"
                )

            result["probabilities"] = probabilities


        # ----------------------------------------------------
        # 10.6 Commit batch ID
        # ----------------------------------------------------
        #
        # Update the local counter only after receiving
        # and validating the Arduino response.
        # ----------------------------------------------------

        self.batch_id = next_batch_id

        return result


    # ========================================================
    # 11. Public training and evaluation interfaces
    # ========================================================

    def train_batch(self, X_batch, y_batch):

        return self.send_batch(
            X_batch,
            y_batch,
            command=TRAIN_BATCH
        )


    def evaluate_batch(self, X_batch, y_batch):

        return self.send_batch(
            X_batch,
            y_batch,
            command=EVAL_BATCH
        )


    def predict_batch(self, X_batch, y_batch):
        """
        Evaluate without parameter updates.

        result["probabilities"]:
            Shape (B, NUM_CLASSES)
        """

        return self.send_batch(
            X_batch,
            y_batch,
            command=PREDICT
        )


    # ========================================================
    # 12. Retrieve trained model parameters through USB
    # ========================================================
    #
    # Command: GET_WEIGHTS (0x04)
    #
    # Response:
    #
    # ACK
    # WEIGHTS_OK,NUM_PARAMS,crc
    #
    # PC then sends readiness ACK.
    #
    # Arduino returns 32-byte binary chunks.
    # ========================================================

    def get_weights(self):

        if self.fl_round_pending:

            raise RuntimeError(
                "Cannot retrieve weights during "
                "federated synchronization"
            )

        self.send_packet(
            command=GET_WEIGHTS,
            batch_id=0,
            batch_size=0,
            sections=[],
        )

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


        # ----------------------------------------------------
        # 12.1 Tell Arduino that the PC is ready
        # ----------------------------------------------------

        self.write_exact(CHUNK_ACK)


        # ----------------------------------------------------
        # 12.2 Receive acknowledged weight chunks
        # ----------------------------------------------------

        while len(payload) < num_bytes:

            remaining = (
                num_bytes - len(payload)
            )

            chunk = self.read_exact(
                min(RX_CHUNK_SIZE, remaining)
            )

            payload.extend(chunk)

            self.write_exact(CHUNK_ACK)


        # ----------------------------------------------------
        # 12.3 Verify received weights
        # ----------------------------------------------------

        actual_crc = (
            zlib.crc32(payload) & 0xFFFFFFFF
        )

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


    # ========================================================
    # 13. Trigger BLE FedAvg synchronization
    # ========================================================
    #
    # Command: END_EPOCH (0x05)
    #
    # Workflow:
    #
    # 1. PC sends END_EPOCH through USB.
    # 2. Arduino exports local weights into BLE buffer.
    # 3. BLE coordinator retrieves local weights.
    # 4. Coordinator calculates FedAvg global weights.
    # 5. Coordinator transfers global weights to Arduino.
    # 6. Arduino applies the global model.
    # 7. Arduino reports GLOBAL_WEIGHTS_APPLIED over USB.
    #
    # The function blocks until step 7 is completed.
    # ========================================================

    def sync_epoch_ble(
        self,
        samples_trained: int = 0,
        ble_timeout: float = 180.0
    ) -> float:

        if not self.fl_enabled:

            raise RuntimeError(
                "Federated learning is disabled. "
                "Call enable_fl() first."
            )

        if self.fl_round_pending:

            raise RuntimeError(
                "A federated round is already pending"
            )

        if not isinstance(
            samples_trained,
            (int, np.integer)
        ):

            raise ValueError(
                "Sample count must be an integer"
            )

        if not 0 <= samples_trained <= 0xFFFF:

            raise ValueError(
                "Sample count must fit uint16"
            )

        if ble_timeout <= 0:

            raise ValueError(
                "BLE timeout must be positive"
            )


        # ----------------------------------------------------
        # 13.1 Trigger federated synchronization
        # ----------------------------------------------------

        self.send_packet(
            command=END_EPOCH,
            batch_id=0,
            batch_size=int(samples_trained),
            sections=[],
        )

        # The Arduino has accepted END_EPOCH.
        #
        # Further training must not proceed until
        # the global model has been applied.
        self.fl_round_pending = True


        # ----------------------------------------------------
        # 13.2 Wait for EPOCH_READY_BLE
        # ----------------------------------------------------

        ready_resp = self.wait_for_response(
            expected_tag="EPOCH_READY_BLE",
            timeout=30.0
        )

        fields = ready_resp.split(",")

        if len(fields) != 2:

            raise RuntimeError(
                f"Invalid END_EPOCH response: {ready_resp}"
            )

        actual_samples = int(fields[1])

        if actual_samples <= 0:

            raise RuntimeError(
                "Arduino reported zero training samples"
            )

        if (
            samples_trained > 0
            and actual_samples != samples_trained
        ):

            raise RuntimeError(
                "Federated sample count mismatch"
            )

        print(
            f"[{self.port}] {ready_resp} "
            "-> Waiting for BLE FedAvg sync..."
        )


        # ----------------------------------------------------
        # 13.3 Wait for global model application
        # ----------------------------------------------------

        try:

            response = self.wait_for_response(
                expected_tag="GLOBAL_WEIGHTS_APPLIED",
                timeout=ble_timeout
            )

        except TimeoutError as error:

            # Do not clear the pending flag.
            #
            # Arduino may still be waiting for the
            # federated coordinator to return global weights.
            #
            # The current firmware has no cancellation
            # command, so recovery may require restarting
            # the board and initializing a new FL session.
            raise TimeoutError(
                f"[{self.port}] Federated synchronization "
                "timed out. The Arduino may still be busy."
            ) from error

        fields = response.split(",")

        if len(fields) != 2:

            raise RuntimeError(
                f"Invalid global weight response: {response}"
            )

        global_w0 = float(fields[1])

        if not np.isfinite(global_w0):

            raise RuntimeError(
                "Invalid global weight value"
            )


        # ----------------------------------------------------
        # 13.4 Complete synchronization
        # ----------------------------------------------------

        self.fl_round_pending = False

        print(
            f"[{self.port}] {response}"
        )

        # Arduino resets its Adam optimizer when applying
        # the global model.
        #
        # The caller should therefore reset its expected
        # optimizer step to zero.
        #
        # Batch IDs remain continuous.
        return global_w0


    # ========================================================
    # 14. Save current model to internal flash
    # ========================================================
    #
    # Command: SAVE_MODEL (0x07)
    #
    # Arduino saves:
    #
    # - CNN weights
    # - Normalization mean
    # - Normalization variance
    # - Metadata
    # - CRC32
    #
    # The Arduino may emit flash diagnostics before
    # returning SAVE_MODEL_OK.
    # ========================================================

    def save_model(self, timeout=60.0):

        if self.fl_round_pending:

            raise RuntimeError(
                "Cannot save model during "
                "federated synchronization"
            )

        self.send_packet(
            command=SAVE_MODEL,
            batch_id=0,
            batch_size=0,
            sections=[],
        )

        response = self.wait_for_response(
            expected_tag="SAVE_MODEL_OK",
            timeout=timeout
        )

        if response != "SAVE_MODEL_OK":

            raise RuntimeError(response)

        print(
            f"[{self.port}] Model successfully saved "
            "to internal flash"
        )

        return True
