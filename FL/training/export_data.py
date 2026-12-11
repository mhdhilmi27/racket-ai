"""Export selected players to data/ingestion_data/<player>/ for Arduino training."""

import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Verifying" / "PythonCNN"))

from Verifying.PythonCNN.model_builder import build_model


DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXPORT_DIR = PROJECT_ROOT / "data" / "ingestion_data"

# Only these players are exported. Each gets a separate folder.
SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]

RANDOM_STATE = 42
MAX_SAMPLES = 2000
WINDOW_SIZE = 200
NUM_CHANNELS = 6
NUM_CLASSES = 4
NUM_PARAMS = 1148
EPOCHS = 100
BATCH_SIZE = 8

CONFIG = {
    "filters": [16],
    "kernel_sizes": [10],
    "strides": [4],
    "dense_units": 8,
    "pool_size": 2,
    "pooling_type": "average",
    "global_pooling": "max",
    "l2_reg": 0.001,
    "dropout_rate": 0,
    "spatial_dropout_rate": 0,
    "learning_rate": 0.001,
}


def split_player(samples, labels):
    samples = np.asarray(samples, dtype=np.float32)
    labels = np.asarray(labels).reshape(-1)
    if samples.shape != (len(labels), WINDOW_SIZE, NUM_CHANNELS):
        raise ValueError("Expected one (200, 6) window per label")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Input samples contain nonfinite values")
    if not np.all(np.isin(labels, range(NUM_CLASSES))):
        raise ValueError("Class labels must be integers between 0 and 3")
    labels = labels.astype(np.uint8)

    X_train, X_temp, y_train, y_temp = train_test_split(
        samples, labels, test_size=0.4, stratify=labels, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
    )
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def flatten_weights(model):
    tensors = model.get_weights()
    expected = [(10, 6, 16), (16,), (16, 8), (8,), (8, 4), (4,)]
    if [tensor.shape for tensor in tensors] != expected:
        raise ValueError("Model parameter layout does not match the Arduino CNN")
    weights = np.concatenate([w.flatten(order="C") for w in tensors]).astype("<f4")
    if weights.size != NUM_PARAMS or not np.all(np.isfinite(weights)):
        raise ValueError("Expected 1,148 finite model parameters")
    return weights


def export_player(player, datasets, export_root, train_python=False):
    # Reset for each player so all clients receive identical starting weights.
    np.random.seed(RANDOM_STATE)
    model = build_model(CONFIG, input_channels=NUM_CHANNELS, num_classes=NUM_CLASSES)
    model.set_weights([w.astype(np.float32) for w in model.get_weights()])
    initial_weights = flatten_weights(model)

    # Use this player's training split only; validation and test data stay held out.
    X_train = datasets["train"][0]
    mean = X_train.mean(axis=(0, 1))
    variance = X_train.var(axis=(0, 1))
    std = np.maximum(np.sqrt(variance), 1e-8)
    normalized = {
        name: ((samples - mean) / std).astype(np.float32)
        for name, (samples, _) in datasets.items()
    }
    if not all(np.all(np.isfinite(values)) for values in normalized.values()):
        raise ValueError(f"Invalid normalization for {player}")

    output = export_root / player
    output.mkdir(parents=True, exist_ok=True)
    print(f"\nExporting {player} -> {output}")
    for name, (samples, labels) in datasets.items():
        np.ascontiguousarray(samples, dtype="<f4").tofile(output / f"X_{name}_raw.bin")
        np.ascontiguousarray(normalized[name], dtype="<f4").tofile(output / f"X_{name}.bin")
        labels.astype(np.uint8).tofile(output / f"y_{name}.bin")
        print(f"  {name:5s}: {len(labels)} samples")

    for name, values in (("mean", mean), ("std", std), ("variance", variance),
                         ("initial_weights", initial_weights)):
        values.astype("<f4").tofile(output / f"{name}.bin")

    # Preserve the six-line format read by the C++ verification executable.
    dimensions = [len(datasets[name][1]) for name in ("train", "val", "test")]
    dimensions += [WINDOW_SIZE, NUM_CHANNELS, NUM_CLASSES]
    (output / "dataset_info.txt").write_text(
        "".join(f"{value}\n" for value in dimensions), encoding="utf-8"
    )

    if train_python:
        np.random.seed(RANDOM_STATE)
        history = model.fit(
            normalized["train"], datasets["train"][1],
            epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
            validation_data=(normalized["val"], datasets["val"][1]),
        )
        np.savez(output / "python_history.npz", **{
            name: np.asarray(values) for name, values in history.items()
        })
        flatten_weights(model).tofile(output / "python_trained_weights.bin")
        loss, accuracy = model.evaluate(normalized["test"], datasets["test"][1])
        print(f"  Python test loss: {loss}; accuracy: {accuracy}")
    else:
        print("  Export only: Python reference training skipped.")
        if any((output / name).exists() for name in
               ("python_history.npz", "python_trained_weights.bin")):
            print("  Existing Python reference results were not refreshed by this export.")


def export_selected(window_data, window_labels, selected_players, export_root,
                    train_python=False):
    if not selected_players or len(set(selected_players)) != len(selected_players):
        raise ValueError("SELECTED_PLAYERS must contain unique player names")
    prepared = {}
    # Validate all selections and splits before replacing any existing exports.
    for player in selected_players:
        if not player or player in (".", "..") or "/" in player or "\\" in player:
            raise ValueError(f"Invalid player folder name: {player!r}")
        if player not in window_data or player not in window_labels:
            raise ValueError(f"Player {player!r} not found. Available: {sorted(window_data)}")
        try:
            prepared[player] = split_player(window_data[player], window_labels[player])
        except ValueError as error:
            raise ValueError(f"Cannot split {player!r}: {error}") from error

    for player, datasets in prepared.items():
        export_player(player, datasets, Path(export_root), train_python)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-only", action="store_true",
        help="Export data and initial weights without Python reference training",
    )
    args = parser.parse_args()

    from data_collection.process_data import IMUDataLoader

    print("Selected players:", ", ".join(SELECTED_PLAYERS))
    loader = IMUDataLoader(data_dir=str(DATA_DIR), max_samples=MAX_SAMPLES)
    loader.load()
    window_data, window_labels = loader.extract_windows(window_size=WINDOW_SIZE)
    export_selected(window_data, window_labels, SELECTED_PLAYERS, EXPORT_DIR,
                    train_python=not args.export_only)
    print(f"\nExport completed: {EXPORT_DIR}")


if __name__ == "__main__":
    main()
