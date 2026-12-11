"""Evaluate saved trained weights on the Arduino without training."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from arduino_client import (
    ArduinoClient,
    INPUT_CHANNELS,
    MAX_BATCH_SIZE,
    NUM_CLASSES,
    NUM_PARAMS,
    WINDOW_SIZE,
)


SCRIPT_DIR = Path(__file__).resolve().parent
# Matches data_collection/process_data.py and the exported labels on main.
CLASS_NAMES = ("forehand", "backhand", "overhead", "idle")


def load_inputs(model_dir, data_dir):
    weights = np.fromfile(model_dir / "arduino_trained_weights.bin", dtype="<f4")
    mean = np.fromfile(model_dir / "mean.bin", dtype="<f4")
    variance = np.fromfile(model_dir / "variance.bin", dtype="<f4")
    raw = np.fromfile(data_dir / "X_test_raw.bin", dtype="<f4")
    labels = np.fromfile(data_dir / "y_test.bin", dtype=np.uint8)

    for name, values, size in (
        ("weights", weights, NUM_PARAMS),
        ("mean", mean, INPUT_CHANNELS),
        ("variance", variance, INPUT_CHANNELS),
    ):
        if values.size != size or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid {name}: expected {size} finite values")
    if np.any(variance < 0):
        raise ValueError("Normalization variance must be nonnegative")
    if labels.size == 0 or np.any(labels >= NUM_CLASSES):
        raise ValueError("Test labels must be nonempty and between 0 and 3")
    if raw.size != labels.size * WINDOW_SIZE * INPUT_CHANNELS:
        raise ValueError("Test inputs and labels have inconsistent dimensions")
    if not np.all(np.isfinite(raw)):
        raise ValueError("Test inputs contain nonfinite values")

    samples = raw.reshape(-1, WINDOW_SIZE, INPUT_CHANNELS)
    return weights, mean, variance, samples, labels


def evaluate(device, weights, mean, variance, samples, labels):
    started = time.perf_counter()

    # Load the trained model, not initial_weights.bin. This resets Adam's
    # step counter, allowing us to verify that evaluation never advances it.
    device.initialize_model(weights, mean, variance)
    np.testing.assert_array_equal(device.get_weights(), weights)

    metric_sums = dict.fromkeys(("ce_loss", "reg_loss", "total_loss", "accuracy"), 0.0)
    compute_time_ms = 0.0
    num_batches = 0
    predictions = []

    for start in range(0, len(labels), MAX_BATCH_SIZE):
        batch_labels = labels[start:start + MAX_BATCH_SIZE]
        result = device.predict_batch(
            samples[start:start + MAX_BATCH_SIZE], batch_labels
        )
        if result["optimizer_step"] != 0:
            raise RuntimeError("Evaluation unexpectedly advanced the optimizer")

        # Weight by sample count because the final batch can be smaller.
        for key in metric_sums:
            metric_sums[key] += result[key] * len(batch_labels)
        compute_time_ms += result["compute_time_ms"]
        num_batches += 1
        for index, prediction in enumerate(result["predictions"]):
            actual = CLASS_NAMES[prediction["actual_id"]]
            predicted = CLASS_NAMES[prediction["predicted_id"]]
            probability = prediction["probabilities"][prediction["predicted_id"]]
            record = {
                "sample": start + index + 1,
                **prediction,
                "actual_class": actual,
                "predicted_class": predicted,
                "predicted_probability_percent": probability * 100,
            }
            predictions.append(record)
            print(
                f"Sample {record['sample']:3d} | Actual: {actual:8s} | "
                f"Predicted: {predicted:8s} | Probability: {probability:.2%}"
            )
        print(
            f"Evaluated {start + len(batch_labels)}/{len(labels)} samples | "
            f"Batch accuracy: {result['accuracy']:.2%}"
        )

    np.testing.assert_array_equal(device.get_weights(), weights)
    return {
        "num_samples": len(labels),
        "num_batches": num_batches,
        **{key: value / len(labels) for key, value in metric_sums.items()},
        "compute_time_ms": compute_time_ms,
        "elapsed_seconds": time.perf_counter() - started,
        "weights_unchanged": True,
        "class_names": list(CLASS_NAMES),
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="USB serial port; automatically detected if omitted")
    parser.add_argument("--model-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument(
        "--data-dir", type=Path, default=SCRIPT_DIR.parent / "TestC" / "test_data"
    )
    parser.add_argument(
        "--output", type=Path,
        default=SCRIPT_DIR / "results" / "arduino_inference_results.json",
    )
    args = parser.parse_args()
    inputs = load_inputs(args.model_dir, args.data_dir)
    print(f"Loading trained weights from {args.model_dir}")
    print(f"Test samples: {len(inputs[-1])}")

    device = ArduinoClient(port=args.port)
    try:
        summary = evaluate(device, *inputs)
    finally:
        device.close()

    summary["model_dir"] = str(args.model_dir.resolve())
    summary["data_dir"] = str(args.data_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")

    print("\nINFERENCE COMPLETED")
    print(f"Test accuracy: {summary['accuracy']:.2%}")
    print(f"Test CE loss: {summary['ce_loss']:.6f}")
    print(f"Total elapsed time: {summary['elapsed_seconds']:.2f} seconds")
    print("Verified: model weights unchanged")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
