from pathlib import Path
import sys

import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from federated_learning.shared.arduino_client import (
    ArduinoClient,
    NUM_PARAMS,
    INPUT_CHANNELS,
)


# Automatically detect Arduino serial port.
PORT = None


# Directory containing the trained model.
# Modify this path to your actual model directory.
# federated_learning\training\results\run_20261212_083206_180595Z\on_device\trained_model
MODEL_DIR = Path(
    r"E:\Github\racket-ai_branch\racket-ai\federated_learning\training\results\run_20261212_083206_180595Z\on_device\trained_model"
)


# Model filenames.
WEIGHTS_FILE = "weights.bin"
MEAN_FILE = "mean.bin"
VARIANCE_FILE = "variance.bin"


# Verify weights after uploading.
VERIFY_WEIGHTS = True


# Save uploaded model into Arduino flash.
SAVE_MODEL_TO_FLASH = True


# ============================================================
# 2. Load trained model
# ============================================================

def load_trained_model():

    weights = np.fromfile(
        MODEL_DIR / WEIGHTS_FILE,
        dtype="<f4"
    )

    mean = np.fromfile(
        MODEL_DIR / MEAN_FILE,
        dtype="<f4"
    )

    variance = np.fromfile(
        MODEL_DIR / VARIANCE_FILE,
        dtype="<f4"
    )

    # Validate model dimensions.
    if weights.size != NUM_PARAMS:
        raise ValueError(
            f"Expected {NUM_PARAMS} weights, "
            f"received {weights.size}"
        )

    if mean.size != INPUT_CHANNELS:
        raise ValueError("Invalid mean dimensions")

    if variance.size != INPUT_CHANNELS:
        raise ValueError("Invalid variance dimensions")

    # Validate numerical values.
    if not np.all(np.isfinite(weights)):
        raise ValueError("Non-finite model weights")

    if not np.all(np.isfinite(mean)):
        raise ValueError("Non-finite normalization mean")

    if not np.all(np.isfinite(variance)):
        raise ValueError("Non-finite normalization variance")

    if np.any(variance < 0):
        raise ValueError("Negative normalization variance")

    print("\nMODEL INFORMATION")
    print("-" * 60)

    print("Model directory:", MODEL_DIR)
    print("Weights shape:", weights.shape)
    print("Mean shape:", mean.shape)
    print("Variance shape:", variance.shape)

    print("First weight:", weights[0])
    print("Mean:", mean)
    print("Variance:", variance)
    print("Standard deviation:", np.sqrt(variance))

    return weights, mean, variance


# ============================================================
# 3. Verify uploaded weights
# ============================================================

def verify_uploaded_weights(device, expected_weights):

    print("\nVERIFYING UPLOADED WEIGHTS")
    print("-" * 60)

    received_weights = np.asarray(
        device.get_weights(),
        dtype="<f4"
    ).reshape(-1)

    if received_weights.shape != expected_weights.shape:
        raise RuntimeError(
            "Received weight dimensions do not match"
        )

    max_error = np.max(
        np.abs(received_weights - expected_weights)
    )

    print("Received weights:", received_weights.size)
    print("Maximum absolute error:", max_error)

    if not np.array_equal(
        received_weights,
        expected_weights
    ):
        raise RuntimeError(
            "Uploaded model verification failed"
        )

    print("Weight verification successful")


# ============================================================
# 4. Main
# ============================================================

def main():

    weights, mean, variance = load_trained_model()

    device = None

    try:

        # ----------------------------------------------------
        # 4.1 Connect to Arduino
        # ----------------------------------------------------

        device = ArduinoClient(port=PORT)

        # ----------------------------------------------------
        # 4.2 Upload pretrained model
        # ----------------------------------------------------

        print("\nUPLOADING PRETRAINED MODEL")
        print("-" * 60)

        device.initialize_model(
            weights,
            mean,
            variance
        )

        print("Model initialized successfully")

        # ----------------------------------------------------
        # 4.3 Verify uploaded weights
        # ----------------------------------------------------

        if VERIFY_WEIGHTS:

            verify_uploaded_weights(
                device,
                weights
            )

        # ----------------------------------------------------
        # 4.4 Save model into flash
        # ----------------------------------------------------

        if SAVE_MODEL_TO_FLASH:

            print("\nSAVING MODEL TO FLASH")
            print("-" * 60)

            device.save_model()

            print("Model saved successfully")

        # ----------------------------------------------------
        # 4.5 Report completion
        # ----------------------------------------------------

        print("\nMODEL UPLOAD COMPLETED")
        print("-" * 60)

        print("Arduino port:", device.port)
        print("Number of parameters:", NUM_PARAMS)
        print("Flash saving:", SAVE_MODEL_TO_FLASH)

        print("\nYou can now disconnect the PC.")
        print("Triple-click to enter live inference.")

    finally:

        if device is not None:

            device.close()

            print("Serial connection closed")


if __name__ == "__main__":

    main()