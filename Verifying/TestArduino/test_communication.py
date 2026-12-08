from pathlib import Path

import numpy as np

from arduino_client import (
    ArduinoClient,
    TRAIN_BATCH,
    EVAL_BATCH
)


# ============================================================
# 1. Configuration
# ============================================================

PORT = None #port will be automatically set, keep it to None

BAUDRATE = 115200

BATCH_SIZE = 8

WINDOW_SIZE = 200

INPUT_CHANNELS = 6

# Set None to transmit the complete dataset
NUM_TEST_BATCHES = 100

TEST_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    TEST_DIR.parent
    / "TestC"
    / "test_data"
)


# ============================================================
# 2. Load initial model and normalization parameters
# ============================================================

weights = np.fromfile(
    DATA_DIR / "initial_weights.bin",
    dtype="<f4"
)

mean = np.fromfile(
    DATA_DIR / "mean.bin",
    dtype="<f4"
)

variance = np.fromfile(
    DATA_DIR / "variance.bin",
    dtype="<f4"
)

std = np.maximum(
    np.sqrt(variance),
    1e-8
)


# ============================================================
# 3. Load raw training data
# ============================================================

X_train = np.fromfile(
    DATA_DIR / "X_train_raw.bin",
    dtype="<f4"
).reshape(
    -1,
    WINDOW_SIZE,
    INPUT_CHANNELS
)

y_train = np.fromfile(
    DATA_DIR / "y_train.bin",
    dtype=np.uint8
)

assert len(X_train) == len(y_train)


print("Training data:", X_train.shape)

print("Training labels:", y_train.shape)

print("Mean:", mean)

print("Variance:", variance)


# ============================================================
# 4. Load raw test data
# ============================================================

X_test = np.fromfile(
    DATA_DIR / "X_test_raw.bin",
    dtype="<f4"
).reshape(
    -1,
    WINDOW_SIZE,
    INPUT_CHANNELS
)

y_test = np.fromfile(
    DATA_DIR / "y_test.bin",
    dtype=np.uint8
)

assert len(X_test) == len(y_test)


# ============================================================
# 5. Test dataset transmission
# ============================================================

def test_dataset(
    device,
    X,
    y,
    command,
    dataset_name
):

    total_batches = (
        len(X) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    if NUM_TEST_BATCHES is not None:

        total_batches = min(
            total_batches,
            NUM_TEST_BATCHES
        )


    print(f"\n{dataset_name.upper()} DATA")

    print("=" * 70)


    for batch_idx in range(total_batches):

        start = batch_idx * BATCH_SIZE

        end = start + BATCH_SIZE

        X_batch = X[start:end]

        y_batch = y[start:end]


        # ====================================================
        # Send raw data to Arduino
        # ====================================================
        print("Input shape:", X_batch.shape)
        print("Labels:", y_batch)
        print("NaN count:", np.isnan(X_batch).sum())
        print("Inf count:", np.isinf(X_batch).sum())

        print("Min:", np.min(X_batch))
        print("Max:", np.max(X_batch))

        assert np.all(np.isfinite(X_batch)), "Invalid input data"

        assert np.all(
            (y_batch >= 0) & (y_batch < 4)
        ), "Invalid labels"

        result = device.send_batch(
            X_batch,
            y_batch,
            command=command
        )


        # ====================================================
        # Verify normalization

        # Arduino returns the first six normalized values.
        # ====================================================

        expected = (
            X_batch[0, 0, :] - mean
        ) / std

        actual = result[
            "normalized_values"
        ]

        max_error = np.max(
            np.abs(expected - actual)
        )


        if not np.allclose(
            expected,
            actual,
            rtol=1e-5,
            atol=1e-5
        ):

            raise RuntimeError(
                "Normalization mismatch"
            )


        # ====================================================
        # Print transmission metrics
        # ====================================================

        print(
            f"Batch {result['batch_id']:4d} | "

            f"Samples: {len(y_batch):2d} | "

            f"Bytes: "
            f"{result['payload_bytes']:6d} | "

            f"RX: "
            f"{result['receive_time_ms']:8.3f} ms | "

            f"Norm: "
            f"{result['normalization_time_ms']:7.3f} ms | "

            f"RTT: "
            f"{result['round_trip_time_ms']:8.3f} ms | "

            f"Error: {max_error:.2e}"
        )


# ============================================================
# 6. Connect to Arduino
# ============================================================

device = ArduinoClient(
    port=PORT,
    baudrate=BAUDRATE
)

try:

    # Initialize once
    device.initialize_model(
        weights,
        mean,
        variance
    )


    # Send training batches sequentially
    test_dataset(
        device,
        X_train,
        y_train,
        TRAIN_BATCH,
        "train"
    )


    # Send evaluation batches sequentially
    test_dataset(
        device,
        X_test,
        y_test,
        EVAL_BATCH,
        "test"
    )


    print("\nCommunication test successful.")


finally:

    device.close()