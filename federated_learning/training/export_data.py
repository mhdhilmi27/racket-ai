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

EXPORT_MODE = "federated"

DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXPORT_DIR = PROJECT_ROOT / "data" / "ingestion_data"

# Only these players are exported. Each gets a separate folder.
SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]

SELECTED_PLAYERS = [
    "alen"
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

def calculate_local_normalization(X_train):

    if len(X_train) == 0:

        raise ValueError(
            "Training dataset is empty"
        )

    mean = X_train.mean(
        axis=(0, 1),
        dtype=np.float64
    )

    variance = X_train.var(
        axis=(0, 1),
        dtype=np.float64
    )

    if not np.all(np.isfinite(mean)):

        raise ValueError(
            "Invalid local mean"
        )

    if not np.all(np.isfinite(variance)):

        raise ValueError(
            "Invalid local variance"
        )

    if not np.all(variance >= 0):

        raise ValueError(
            "Negative local variance"
        )

    return mean, variance

def calculate_global_normalization(prepared):

    local_statistics = {}

    total_samples = 0


    # --------------------------------------------------------
    # 7.1 Calculate local player statistics
    # --------------------------------------------------------

    for player, datasets in prepared.items():

        # Shape: (N_i, 200, 6)
        X_train = datasets["train"][0]

        num_samples = len(X_train)

        mean, variance = (
            calculate_local_normalization(X_train)
        )

        local_statistics[player] = {
            "num_samples": num_samples,
            "mean": mean,
            "variance": variance,
        }

        total_samples += num_samples

    if total_samples == 0:

        raise ValueError(
            "No training samples available"
        )


    # --------------------------------------------------------
    # 7.2 Aggregate global mean
    # --------------------------------------------------------

    global_mean = np.zeros(
        NUM_CHANNELS,
        dtype=np.float64
    )

    for player, statistics in local_statistics.items():

        alpha = (
            statistics["num_samples"]
            / total_samples
        )

        global_mean += (
            alpha * statistics["mean"]
        )


    # --------------------------------------------------------
    # 7.3 Aggregate global variance
    # --------------------------------------------------------

    global_variance = np.zeros(
        NUM_CHANNELS,
        dtype=np.float64
    )

    for player, statistics in local_statistics.items():

        alpha = (
            statistics["num_samples"]
            / total_samples
        )

        local_mean = statistics["mean"]

        local_variance = statistics["variance"]

        global_variance += alpha * (
            local_variance
            + (local_mean - global_mean) ** 2
        )


    # --------------------------------------------------------
    # 7.4 Validate global statistics
    # --------------------------------------------------------

    if not np.all(np.isfinite(global_mean)):

        raise ValueError(
            "Invalid global mean"
        )

    if not np.all(np.isfinite(global_variance)):

        raise ValueError(
            "Invalid global variance"
        )

    if not np.all(global_variance >= 0):

        raise ValueError(
            "Negative global variance"
        )


    # --------------------------------------------------------
    # 7.5 Print aggregation information
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("FEDERATED GLOBAL NORMALIZATION")

    print("=" * 70)

    print("Total training windows:", total_samples)

    for player, statistics in local_statistics.items():

        alpha = (
            statistics["num_samples"]
            / total_samples
        )

        print(f"\nPlayer: {player}")

        print(
            "  Training windows:",
            statistics["num_samples"]
        )

        print(
            f"  Aggregation weight: {alpha:.6f}"
        )

        print(
            "  Local mean:",
            statistics["mean"]
        )

        print(
            "  Local variance:",
            statistics["variance"]
        )

    print("\nGlobal mean:")

    print(global_mean)

    print("\nGlobal variance:")

    print(global_variance)

    print("\nGlobal standard deviation:")

    print(np.sqrt(global_variance))

    print("=" * 70)


    # --------------------------------------------------------
    # 7.6 Convert to Arduino float32 representation
    # --------------------------------------------------------

    return (
        global_mean.astype("<f4"),
        global_variance.astype("<f4")
    )

def generate_initial_weights():

    np.random.seed(RANDOM_STATE)

    model = build_model(
        CONFIG,
        input_channels=NUM_CHANNELS,
        num_classes=NUM_CLASSES
    )

    initial_tensors = [
        w.astype(np.float32).copy()
        for w in model.get_weights()
    ]

    model.set_weights(initial_tensors)

    initial_weights = flatten_weights(model)

    print("\nCOMMON MODEL INITIALIZATION")
    print("-" * 65)

    print("Number of parameters:", initial_weights.size)

    print("Initial weight[0]:", initial_weights[0])

    print("Weight buffer size:", initial_weights.nbytes)

    return initial_weights, initial_tensors

def export_player(
    player,
    datasets,
    export_root,
    initial_weights,
    initial_tensors,
    mode,
    global_normalization=None,
    train_python=False,
):


    # Reset for each player so all clients receive identical starting weights.
    np.random.seed(RANDOM_STATE)
    model = build_model(CONFIG, input_channels=NUM_CHANNELS, num_classes=NUM_CLASSES)
    model.set_weights([w.astype(np.float32) for w in model.get_weights()])
    initial_weights = flatten_weights(model)

    # Use this player's training split only; validation and test data stay held out.
    X_train = datasets["train"][0]

    if mode == "single":

        mean, variance = calculate_local_normalization(
            datasets["train"][0]
        )

        normalization_type = "local"

    elif mode == "federated":

        if global_normalization is None:

            raise ValueError(
                "Missing global normalization statistics"
            )

        mean, variance = global_normalization

        normalization_type = "global"

    else:

        raise ValueError(
            f"Unsupported export mode: {mode}"
        )
    mean = np.asarray(
        mean,
        dtype="<f4"
    ).reshape(NUM_CHANNELS)

    variance = np.asarray(
        variance,
        dtype="<f4"
    ).reshape(NUM_CHANNELS)

    if not np.all(np.isfinite(mean)):

        raise ValueError(
            f"Invalid exported mean for {player}"
        )

    if not np.all(np.isfinite(variance)):

        raise ValueError(
            f"Invalid exported variance for {player}"
        )

    if not np.all(variance >= 0):

        raise ValueError(
            f"Negative exported variance for {player}"
        )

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
    print("Export mode:", mode)

    print("Normalization:", normalization_type)

    print("Mean:", mean)

    print("Variance:", variance)

    print("=" * 65)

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


def export_selected(
    window_data,
    window_labels,
    selected_players,
    export_root,
    mode="single",
    train_python=False,
):
    if mode not in ("single", "federated"):

        raise ValueError(
            f"Invalid export mode: {mode}"
        )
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
    initial_weights, initial_tensors = (
        generate_initial_weights()
    )
    global_normalization = None

    if mode == "federated":

        global_normalization = (
            calculate_global_normalization(prepared)
        )
    else:

        print(
            "\nSingle-device mode: "
            "independent player normalization"
        )

    for player, datasets in prepared.items():

        export_player(
            player=player,

            datasets=datasets,

            export_root=Path(export_root),

            initial_weights=initial_weights,

            initial_tensors=initial_tensors,

            mode=mode,

            global_normalization=global_normalization,

            train_python=train_python,
        )
    if mode == "federated":

        reference_dir = (
            Path(export_root)
            / selected_players[0]
        )

        for filename in (
            "mean.bin",
            "variance.bin",
            "std.bin",
            "initial_weights.bin"
        ):

            reference = (
                reference_dir / filename
            ).read_bytes()

            for player in selected_players[1:]:

                candidate = (
                    Path(export_root)
                    / player
                    / filename
                ).read_bytes()

                if candidate != reference:

                    raise RuntimeError(
                        f"{filename} differs for {player}"
                    )

        print("\n" + "=" * 65)

        print("FEDERATED EXPORT VERIFICATION PASSED")

        print("All selected players have identical:")

        print("  mean.bin")

        print("  variance.bin")

        print("  std.bin")

        print("  initial_weights.bin")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", nargs="+", default=SELECTED_PLAYERS,
                        help="Player folder names, separated by spaces")
    parser.add_argument(
        "--mode",

        choices=[
            "single",
            "federated"
        ],

        default=EXPORT_MODE,

        help=(
            "single: independent player normalization; "
            "federated: aggregated global normalization"
        )
    )
    parser.add_argument(
        "--export-only", action="store_true",
        help="Export data and initial weights without Python reference training",
    )
    args = parser.parse_args(argv)
    from federated_learning.shared.run_paths import folder_name
    try:
        for player in args.players:
            folder_name(player)
        if len(set(args.players)) != len(args.players):
            raise ValueError("Player names must be unique")
    except ValueError as error:
        parser.error(str(error))

    from data_collector.process_data import IMUDataLoader

    print("\n" + "=" * 70)

    print("ARDUINO DATASET EXPORT")

    print("=" * 70)

    print(
        "Selected players:",
        ", ".join(args.players)
    )

    print("Export mode:", args.mode)

    print("Raw data directory:", DATA_DIR)

    print("Export directory:", EXPORT_DIR)

    print(
        "Python reference training:",
        not args.export_only
    )

    print("=" * 70)

    loader = IMUDataLoader(data_dir=str(DATA_DIR), max_samples=MAX_SAMPLES)
    loader.load()
    window_data, window_labels = loader.extract_windows(window_size=WINDOW_SIZE)
    export_selected(
        window_data=window_data,

        window_labels=window_labels,

        selected_players=args.players,

        export_root=EXPORT_DIR,

        mode=args.mode,

        train_python=not args.export_only,
    )
    print("\n" + "=" * 70)

    print("EXPORT COMPLETED")

    print("Mode:", args.mode)

    print("Directory:", EXPORT_DIR)

    print("=" * 70)


if __name__ == "__main__":
# python export_data.py --mode federated --export-only
    main()
