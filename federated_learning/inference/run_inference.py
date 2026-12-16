"""On-device inference: load a trained model onto the Arduino and test it on one player's X_test.

Example:
    python federated_learning/inference/run_inference.py --run-id run_01 --model client_0 --player ning

Run without --run-id or --player to list what is available.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.shared.arduino_client import (
    ArduinoClient,
    INPUT_CHANNELS,
    MAX_BATCH_SIZE,
    NUM_CLASSES,
    NUM_PARAMS,
    WINDOW_SIZE,
)
from federated_learning.shared.run_paths import FL_DIR, INGESTION_DIR, RESULTS_DIR, folder_name, utc_now

INFERENCE_RESULTS_DIR = FL_DIR / "inference" / "results"
DEFAULT_CLASS_NAMES = ["forehand", "backhand", "overhead", "idle"]
# Legacy runs saved the final model under a different name.
WEIGHT_FILES = ("global_weights.bin", "arduino_trained_weights.bin", "trained_model/weights.bin")


def list_dirs(path):
    return sorted(p.name for p in path.iterdir() if p.is_dir()) if path.exists() else []


def print_available():
    print("Available runs (--run-id) and models (--model):")
    for run in list_dirs(RESULTS_DIR):
        print(f"  {run}: {', '.join(list_dirs(RESULTS_DIR / run)) or '(empty)'}")
    print("Available test players (--player):")
    print("  " + (", ".join(list_dirs(INGESTION_DIR)) or "(none)"))


def read_metadata(model_dir):
    path = model_dir / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_floats(path, size):
    values = np.fromfile(path, dtype="<f4")
    if values.size != size or not np.all(np.isfinite(values)):
        raise ValueError(f"{path} must contain {size} finite float32 values")
    return values


def load_model(run_id, model, norm_from):
    run_dir = RESULTS_DIR / folder_name(run_id)
    model_dir = run_dir / folder_name(model)
    if not model_dir.is_dir():
        raise ValueError(f"Model folder not found: {model_dir}. Models in this run: {list_dirs(run_dir)}")

    weight_path = next((model_dir / f for f in WEIGHT_FILES if (model_dir / f).exists()), None)
    if weight_path is None:
        raise ValueError(f"No trained weights ({' or '.join(WEIGHT_FILES)}) in {model_dir}; did the run complete?")

    # Normalization must match the data the model was trained on.
    norm_dir = run_dir / folder_name(norm_from) if norm_from else weight_path.parent
    if not all((norm_dir / name).is_file() for name in ("mean.bin", "variance.bin")):
        hint = " The coordinator has no normalization; add --norm-from client_<id>." if model == "coordinator" and not norm_from else ""
        raise ValueError(f"No mean.bin/variance.bin in {norm_dir}.{hint}")

    weights = load_floats(weight_path, NUM_PARAMS)
    mean = load_floats(norm_dir / "mean.bin", INPUT_CHANNELS)
    variance = load_floats(norm_dir / "variance.bin", INPUT_CHANNELS)
    if np.any(variance < 0):
        raise ValueError(f"Negative variance in {norm_dir}")
    return weights, mean, variance, weight_path, norm_dir


def load_test_data(player):
    data_dir = INGESTION_DIR / folder_name(player)
    if not data_dir.is_dir():
        raise ValueError(f"Player not found: {data_dir}. Exported players: {', '.join(list_dirs(INGESTION_DIR))}")
    # Raw (unnormalized) data: the Arduino normalizes with the model's mean/variance.
    X = np.fromfile(data_dir / "X_test_raw.bin", dtype="<f4").reshape(-1, WINDOW_SIZE, INPUT_CHANNELS)
    y = np.fromfile(data_dir / "y_test.bin", dtype=np.uint8)
    if len(X) != len(y) or len(y) == 0 or not np.all(np.isfinite(X)) or np.any(y >= NUM_CLASSES):
        raise ValueError(f"Invalid test split in {data_dir}")
    return X, y, data_dir


def reserve_output_dir(run_id, model, player):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = INFERENCE_RESULTS_DIR / f"{run_id}__{model}__{player}__{stamp}"
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier report
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Test a trained model on the Arduino with one player's X_test")
    parser.add_argument("--run-id", help="Run folder under training/results/")
    parser.add_argument("--model", default="client_0", help="client_<id>, coordinator, or on_device for solo training (default: client_0)")
    parser.add_argument("--norm-from", help="Take mean/variance from this participant, e.g. client_0 (needed for coordinator)")
    parser.add_argument("--player", help="Test player folder under data/ingestion_data/")
    parser.add_argument("--port", help="Serial port, e.g. /dev/cu.usbmodem14101 (default: auto-detect)")
    parser.add_argument("--no-save", action="store_true", help="Only print; do not write inference/results/")
    args = parser.parse_args(argv)

    if not args.run_id or not args.player:
        print_available()
        print("\nGive --run-id and --player (and optionally --model) to start.")
        return 0

    try:
        weights, mean, variance, weight_path, norm_dir = load_model(args.run_id, args.model, args.norm_from)
        X, y, data_dir = load_test_data(args.player)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    metadata = read_metadata(RESULTS_DIR / folder_name(args.run_id) / folder_name(args.model))
    class_names = metadata.get("class_names") or DEFAULT_CLASS_NAMES
    trained_players = metadata.get("selected_players") or ([metadata["player"]] if metadata.get("player") else [])
    trained_on = ", ".join(trained_players) or "unknown"
    if metadata.get("status") not in (None, "completed", "legacy_import"):
        print(f"WARNING: model run status is '{metadata.get('status')}', not completed.")

    print(f"Model      : {args.run_id}/{args.model} ({weight_path.name}) | trained on: {trained_on}")
    print(f"Normalize  : {norm_dir.relative_to(RESULTS_DIR)} mean/variance")
    print(f"Test player: {args.player} | samples: {len(y)} (X_test)")
    if args.player in trained_players:
        print("NOTE: same player as training; X_test is still held out from training.")

    device = ArduinoClient(port=args.port)
    started = time.perf_counter()
    probabilities = np.zeros((len(y), NUM_CLASSES), dtype=np.float32)
    try:
        device.initialize_model(weights, mean, variance)
        for start in range(0, len(y), MAX_BATCH_SIZE):
            stop = min(start + MAX_BATCH_SIZE, len(y))
            probabilities[start:stop] = device.predict_batch(X[start:stop], y[start:stop])["probabilities"]
    finally:
        device.close()
    elapsed = time.perf_counter() - started

    predicted = probabilities.argmax(axis=1)
    width = max(len("Predicted"), *(len(c) for c in class_names))
    print(f"\n{'#':>4}  {'Actual':<{width}}  {'Predicted':<{width}}  Prob")
    for i, (actual, pred) in enumerate(zip(y, predicted), start=1):
        mark = "" if actual == pred else "  ✗"
        print(f"{i:>4}  {class_names[actual]:<{width}}  {class_names[pred]:<{width}}  {probabilities[i - 1, pred]:.2f}{mark}")

    correct = int(np.sum(predicted == y))
    accuracy = correct / len(y)
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(confusion, (y, predicted), 1)

    print(f"\nAccuracy: {correct}/{len(y)} ({accuracy:.1%}) | time: {elapsed:.1f} s")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(" " * (width + 2) + "  ".join(f"{c[:8]:>8}" for c in class_names))
    for c, row in enumerate(confusion):
        print(f"{class_names[c]:<{width}}  " + "  ".join(f"{v:>8}" for v in row))

    if args.no_save:
        return 0

    out = reserve_output_dir(args.run_id, args.model, args.player)
    with (out / "predictions.csv").open("w", encoding="utf-8") as stream:
        stream.write("sample,actual,predicted,correct," + ",".join(f"prob_{c}" for c in class_names) + "\n")
        for i in range(len(y)):
            probs = ",".join(f"{p:.6f}" for p in probabilities[i])
            stream.write(f"{i + 1},{class_names[y[i]]},{class_names[predicted[i]]},{int(y[i] == predicted[i])},{probs}\n")
    summary = {
        "run_id": args.run_id, "model": args.model, "weights": str(weight_path),
        "normalization_from": str(norm_dir), "trained_on": trained_on,
        "test_player": args.player, "test_data": str(data_dir / "X_test_raw.bin"),
        "samples": len(y), "correct": correct, "accuracy": accuracy,
        "class_names": class_names, "confusion_matrix": confusion.tolist(),
        "elapsed_time_s": elapsed, "finished_at": utc_now(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
