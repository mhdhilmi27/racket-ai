from pathlib import Path

import numpy as np

from arduino_client import ArduinoClient


# ============================================================
# 1. Configuration
# ============================================================

PORT = None                     # Automatically detect Arduino

NUM_PARAMS = 1148
INPUT_CHANNELS = 6
WINDOW_SIZE = 200
NUM_CLASSES = 4

# Retrieve weights after initialization to verify transfer
VERIFY_WEIGHTS = True


# ============================================================
# 2. Directory configuration
# ============================================================

TEST_DIR = Path(__file__).resolve().parent

MODEL_DIR = (
    TEST_DIR
    / "results"
    / "trained_model"
)


# ============================================================
# 3. Load trained model from PC
# ============================================================

def load_model():

    # CNN parameters: (1148,)
    weights = np.fromfile(
        MODEL_DIR / "weights.bin",
        dtype="<f4"
    )

    # Normalization mean: (6,)
    mean = np.fromfile(
        MODEL_DIR / "mean.bin",
        dtype="<f4"
    )

    # Normalization variance: (6,)
    variance = np.fromfile(
        MODEL_DIR / "variance.bin",
        dtype="<f4"
    )


    # --------------------------------------------------------
    # 3.1 Validate dimensions
    # --------------------------------------------------------

    if weights.size != NUM_PARAMS:

        raise ValueError(
            f"Expected {NUM_PARAMS} weights, "
            f"received {weights.size}"
        )

    if mean.size != INPUT_CHANNELS:

        raise ValueError("Invalid mean dimensions")

    if variance.size != INPUT_CHANNELS:

        raise ValueError("Invalid variance dimensions")


    # --------------------------------------------------------
    # 3.2 Validate numerical values
    # --------------------------------------------------------

    if not np.all(np.isfinite(weights)):

        raise ValueError("Invalid model weights")

    if not np.all(np.isfinite(mean)):

        raise ValueError("Invalid normalization mean")

    if not np.all(np.isfinite(variance)):

        raise ValueError("Invalid normalization variance")

    if not np.all(variance >= 0):

        raise ValueError("Negative variance detected")


    # --------------------------------------------------------
    # 3.3 Print model information
    # --------------------------------------------------------

    print("\nMODEL INFORMATION")
    print("-" * 60)

    print("Model directory:", MODEL_DIR)

    print("Number of weights:", weights.size)

    print("First five weights:", weights[:5])

    print("Weight norm:", np.linalg.norm(weights))

    print("Mean:", mean)

    print("Variance:", variance)

    print("Model size:", weights.nbytes, "bytes")

    return weights, mean, variance


# ============================================================
# 4. Main
# ============================================================

def main():

    print("=" * 70)

    print("RESTORE TRAINED MODEL TO ARDUINO")

    print("=" * 70)


    # --------------------------------------------------------
    # 4.1 Load pretrained model
    # --------------------------------------------------------

    weights, mean, variance = load_model()


    # --------------------------------------------------------
    # 4.2 Connect to Arduino
    # --------------------------------------------------------

    device = ArduinoClient(port=PORT)

    try:

        # ----------------------------------------------------
        # 4.3 Initialize Arduino with pretrained weights
        #
        # No training is performed.
        # Adam optimizer states are reset.
        # ----------------------------------------------------

        print("\nTransferring trained model to Arduino...")

        device.initialize_model(
            weights,
            mean,
            variance
        )

        print("Model initialization: SUCCESS")


        # ----------------------------------------------------
        # 4.4 Optional weight verification
        # ----------------------------------------------------

        if VERIFY_WEIGHTS:

            print("\nVerifying model weights...")

            received_weights = device.get_weights()

            np.testing.assert_array_equal(
                weights,
                received_weights
            )

            print("Weight verification: PASSED")

            print(
                "Arduino first five weights:",
                received_weights[:5]
            )


        # ----------------------------------------------------
        # 4.5 Final summary
        # ----------------------------------------------------

        print("\n" + "=" * 70)

        print("MODEL RESTORED TO ARDUINO RAM")

        print("=" * 70)

        print("No retraining required.")

        print("Keep Arduino powered.")

        print("The model is not yet verified in flash.")

        print("Open Serial Monitor after USB is released.")

        print("Triple-click to enter live inference.")

        print("Check the flash saving diagnostics.")


    finally:

        # Release USB serial port
        device.close()

        print("\nUSB serial connection closed.")


# ============================================================
# 5. Entry point
# ============================================================

if __name__ == "__main__":

    main()