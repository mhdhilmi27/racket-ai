"""Upload, verify, and save a trained model for live inference.

Run from the repository root:
    python federated_learning/inference/load_trained_model.py

Or from federated_learning/inference:
    python load_trained_model.py

Select a saved run with --run-id, --model and optionally --norm-from, or use
--model-dir and --weights-file for a custom bundle. Run with --help for options.
Without arguments, the configured MODEL_DIR and WEIGHTS_FILE defaults are used.
"""

import argparse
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
MODEL_DIR = PROJECT_ROOT / Path(
    "federated_learning/training/results/fl3_globalnorm_50_epochs/client_0"
)


# Model filenames.
WEIGHTS_FILE = "global_weights.bin"
MEAN_FILE = "mean.bin"
VARIANCE_FILE = "variance.bin"


# Verify weights after uploading.
VERIFY_WEIGHTS = True


# Save uploaded model into Arduino flash.
SAVE_MODEL_TO_FLASH = True


# ============================================================
# 2. Load trained model
# ============================================================

def load_trained_model(model_dir=None, weights_file=None, norm_dir=None):

    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    weights_file = weights_file or WEIGHTS_FILE
    norm_dir = Path(norm_dir) if norm_dir is not None else model_dir

    weights = np.fromfile(
        model_dir / weights_file,
        dtype="<f4"
    )

    mean = np.fromfile(
        norm_dir / MEAN_FILE,
        dtype="<f4"
    )

    variance = np.fromfile(
        norm_dir / VARIANCE_FILE,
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

    print("Model directory:", model_dir)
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

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run-id", help="Saved run under training/results")
    source.add_argument("--model-dir", type=Path, help="Directory with model binaries")
    parser.add_argument("--model", default="client_0", help="client_N, coordinator, or on_device")
    parser.add_argument("--norm-from", help="Normalization participant for a saved run")
    parser.add_argument("--weights-file", help="Filename for --model-dir (default: global_weights.bin)")
    parser.add_argument("--norm-dir", type=Path, help="Normalization directory for --model-dir")
    parser.add_argument("--port", default=PORT)
    args = parser.parse_args(argv)
    if args.norm_from and not args.run_id:
        parser.error("--norm-from requires --run-id")
    if args.run_id and (args.weights_file or args.norm_dir):
        parser.error("--weights-file/--norm-dir are for --model-dir, not --run-id")
    if args.model != "client_0" and not args.run_id:
        parser.error("--model requires --run-id")
    try:
        if args.run_id:
            from federated_learning.inference.run_inference import load_model
            weights, mean, variance, weight_path, norm_dir = load_model(
                args.run_id, args.model, args.norm_from
            )
            print("Model:", weight_path)
            print("Normalization:", norm_dir)
        else:
            weights, mean, variance = load_trained_model(
                args.model_dir, args.weights_file, args.norm_dir
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))

    device = None

    try:

        # ----------------------------------------------------
        # 4.1 Connect to Arduino
        # ----------------------------------------------------

        device = ArduinoClient(port=args.port)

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
