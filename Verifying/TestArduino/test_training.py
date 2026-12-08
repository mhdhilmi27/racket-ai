from pathlib import Path

import numpy as np

from arduino_client import ArduinoClient


# ============================================================
# 1. Configuration
# ============================================================

PORT = None

BATCH_SIZE = 8

WINDOW_SIZE = 200

INPUT_CHANNELS = 6

NUM_ITERATIONS = 20

DATA_DIR = (
    Path(__file__).resolve().parent
    / "../TestC/test_data"
).resolve()


# ============================================================
# 2. Load raw dataset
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

assert len(y_train) >= BATCH_SIZE


# Extract one batch
X_batch = X_train[:BATCH_SIZE]

y_batch = y_train[:BATCH_SIZE]


# ============================================================
# 3. Load initialization parameters
# ============================================================

initial_weights = np.fromfile(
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


# ============================================================
# 4. Connect to Arduino
# ============================================================

device = ArduinoClient(port=PORT)

try:

    device.initialize_model(
        initial_weights,
        mean,
        variance
    )


    # ========================================================
    # 5. Verify initial model weights
    # ========================================================

    received_weights = device.get_weights()

    np.testing.assert_array_equal(
        initial_weights,
        received_weights
    )

    print("Initial weight verification: PASSED")


    # ========================================================
    # 6. Initial evaluation
    # ========================================================

    initial_result = device.evaluate_batch(
        X_batch,
        y_batch
    )

    print("\nINITIAL EVALUATION")

    print(initial_result)

    assert initial_result["optimizer_step"] == 0


    # Evaluation must not change weights
    np.testing.assert_array_equal(
        device.get_weights(),
        initial_weights
    )

    print("Evaluation weight verification: PASSED")


    # ========================================================
    # 7. Train repeatedly on one real batch
    # ========================================================

    print("\nTRAINING")

    for i in range(NUM_ITERATIONS):

        result = device.train_batch(
            X_batch,
            y_batch
        )

        assert result["optimizer_step"] == i + 1

        print(
            f"Step: "
            f"{result['optimizer_step']:3d} | "

            f"CE: "
            f"{result['ce_loss']:.6f} | "

            f"Acc: "
            f"{result['accuracy']:.4f} | "

            f"RX: "
            f"{result['receive_time_ms']:.2f} ms | "

            f"Compute: "
            f"{result['compute_time_ms']:.2f} ms | "

            f"RTT: "
            f"{result['round_trip_time_ms']:.2f} ms"
        )


    # ========================================================
    # 8. Final evaluation
    # ========================================================

    final_result = device.evaluate_batch(
        X_batch,
        y_batch
    )

    assert (
        final_result["optimizer_step"]
        == NUM_ITERATIONS
    )

    print("\nFINAL EVALUATION")

    print(final_result)


    # ========================================================
    # 9. Retrieve trained weights
    # ========================================================

    trained_weights = device.get_weights()

    weight_update = np.linalg.norm(
        trained_weights - initial_weights
    )

    print("\nSUMMARY")

    print(
        "Initial CE:",
        initial_result["ce_loss"]
    )

    print(
        "Final CE:",
        final_result["ce_loss"]
    )

    print(
        "Initial accuracy:",
        initial_result["accuracy"]
    )

    print(
        "Final accuracy:",
        final_result["accuracy"]
    )

    print(
        "Weight update norm:",
        weight_update
    )

    assert weight_update > 0

    print("\nTRAINING TEST COMPLETED")


finally:

    device.close()