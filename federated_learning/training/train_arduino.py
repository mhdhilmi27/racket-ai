import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from federated_learning.shared.arduino_client import (
    ArduinoClient,
    MAX_BATCH_SIZE as BATCH_SIZE,
    INPUT_CHANNELS,
    NUM_CLASSES,
    NUM_PARAMS,
    WINDOW_SIZE,
)

from federated_learning.shared.run_paths import (
    reserve_run,
    utc_now,
    write_metadata,
)


DATA_DIR = PROJECT_ROOT / "data" / "ingestion_data"


# ============================================================
# 2. Experiment configuration
# ============================================================

# Select one or multiple players.
#
# All selected players' datasets will be combined
# to train one CNN on one Arduino.

SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning",
]

SELECTED_PLAYERS = [
    "alen",
]


# Automatically detect Arduino when PORT is None.
PORT = None

EPOCHS = 50

RANDOM_STATE = 42

RUN_ID = None

NORM_EPSILON = 1e-8


CLASS_NAMES = [
    "forehand",
    "backhand",
    "overhead",
    "idle",
]


# ============================================================
# 3. Training configuration
# ============================================================

SHUFFLE_DATA = True

INITIAL_VALIDATION = False

# 0:  Final validation only.
# 1:  Validation after every epoch.
# 10: Validation after every ten epochs.
VALIDATION_INTERVAL = 0

FINAL_TEST = True

EXPORT_FINAL_MODEL = True

SAVE_MODEL_TO_FLASH = True

SAVE_BATCH_HISTORY = True

PRINT_BATCH_PROGRESS = True


# ============================================================
# 4. Load one player's dataset
# ============================================================
#
# X: (N, 200, 6)
# y: (N,)
#
# Always load RAW data because normalization is
# performed on Arduino.
# ============================================================

def load_dataset(data_dir, name):

    X = np.fromfile(
        data_dir / f"X_{name}_raw.bin",
        dtype="<f4"
    ).reshape(
        -1,
        WINDOW_SIZE,
        INPUT_CHANNELS
    )

    y = np.fromfile(
        data_dir / f"y_{name}.bin",
        dtype=np.uint8
    )

    if len(X) != len(y):

        raise ValueError(
            f"{data_dir.name}/{name}: "
            "input and label counts do not match"
        )

    if len(y) == 0:

        raise ValueError(
            f"{data_dir.name}/{name}: empty dataset"
        )

    if not np.all(np.isfinite(X)):

        raise ValueError(
            f"{data_dir.name}/{name}: nonfinite input"
        )

    if not np.all(y < NUM_CLASSES):

        raise ValueError(
            f"{data_dir.name}/{name}: invalid labels"
        )

    return X, y


# ============================================================
# 5. Load and combine selected players
# ============================================================
#
# Preserve each player's original train/val/test split.
#
# Do not split the combined dataset again.
# ============================================================

def load_selected_players():

    if not SELECTED_PLAYERS:

        raise ValueError(
            "SELECTED_PLAYERS is empty"
        )

    if len(set(SELECTED_PLAYERS)) != len(SELECTED_PLAYERS):

        raise ValueError(
            "SELECTED_PLAYERS contains duplicates"
        )

    player_datasets = {}

    for player in SELECTED_PLAYERS:

        player_dir = DATA_DIR / player

        if not player_dir.is_dir():

            raise FileNotFoundError(
                f"Player directory not found: {player_dir}"
            )

        print("\nLoading player:", player)
        print("-" * 60)

        datasets = {}

        for name in ("train", "val", "test"):

            X, y = load_dataset(
                player_dir,
                name
            )

            datasets[name] = (X, y)

            print(
                f"{name:5s} | "
                f"X: {X.shape} | "
                f"y: {y.shape}"
            )

        player_datasets[player] = datasets


    # --------------------------------------------------------
    # Combine the corresponding dataset splits
    # --------------------------------------------------------

    combined = {}

    for name in ("train", "val", "test"):

        X = np.concatenate(
            [
                datasets[name][0]
                for datasets in player_datasets.values()
            ],
            axis=0
        )

        y = np.concatenate(
            [
                datasets[name][1]
                for datasets in player_datasets.values()
            ],
            axis=0
        )

        combined[name] = (
            np.ascontiguousarray(X, dtype="<f4"),
            np.ascontiguousarray(y, dtype=np.uint8)
        )

    return combined, player_datasets


# ============================================================
# 6. Calculate combined normalization statistics
# ============================================================
#
# Input:
#     X_train: (N_train, 200, 6)
#
# Output:
#     mean:     (6,)
#     variance: (6,)
#     std:      (6,)
#
# Only training data contributes to normalization.
# Validation and test data remain held out.
# ============================================================

def calculate_normalization(X_train):

    mean = X_train.mean(
        axis=(0, 1),
        dtype=np.float64
    ).astype("<f4")

    variance = X_train.var(
        axis=(0, 1),
        dtype=np.float64
    ).astype("<f4")

    if not np.all(np.isfinite(mean)):

        raise ValueError(
            "Invalid normalization mean"
        )

    if not np.all(np.isfinite(variance)):

        raise ValueError(
            "Invalid normalization variance"
        )

    if not np.all(variance >= 0):

        raise ValueError(
            "Negative normalization variance"
        )

    std = np.maximum(
        np.sqrt(variance),
        np.float32(NORM_EPSILON)
    ).astype("<f4")

    return mean, variance, std


# ============================================================
# 7. Load initial CNN weights
# ============================================================
#
# Use the initial weights exported for the first
# selected player.
#
# Shape: (1148,)
#
# Do not average randomly initialized weights from
# different player directories.
# ============================================================

def load_initial_weights():

    reference_player = SELECTED_PLAYERS[0]

    weight_path = (
        DATA_DIR
        / reference_player
        / "initial_weights.bin"
    )

    weights = np.fromfile(
        weight_path,
        dtype="<f4"
    )

    if weights.size != NUM_PARAMS:

        raise ValueError(
            f"Expected {NUM_PARAMS} parameters, "
            f"received {weights.size}"
        )

    if not np.all(np.isfinite(weights)):

        raise ValueError(
            "Initial weights contain nonfinite values"
        )

    print("\nInitial weight source:", reference_player)

    print("Number of parameters:", weights.size)

    print("Initial weight[0]:", weights[0])

    return weights


# ============================================================
# 8. Display dataset information
# ============================================================

def print_dataset_information(datasets):

    print("\n" + "=" * 70)

    print("COMBINED DATASET")

    print("=" * 70)

    print("Selected players:", SELECTED_PLAYERS)

    for name, (X, y) in datasets.items():

        print(f"\n{name.upper()}")

        print("Input shape:", X.shape)

        print("Label shape:", y.shape)

        for label, class_name in enumerate(CLASS_NAMES):

            count = np.sum(y == label)

            print(
                f"  {class_name:10s}: "
                f"{count:5d} samples"
            )


# ============================================================
# 9. Run one training or evaluation epoch
# ============================================================
#
# Training:
#     Forward propagation
#     Backward propagation
#     Gradient accumulation
#     Adam update
#
# Evaluation:
#     Forward propagation only
#
# Adam steps remain cumulative across all epochs.
# ============================================================

def run_epoch(
    device,
    X,
    y,
    expected_step,
    rng,
    training=False,
    shuffle=False,
):

    N = len(y)

    if N == 0:

        raise ValueError(
            "Cannot process an empty dataset"
        )

    indices = np.arange(N)

    if shuffle:

        rng.shuffle(indices)

    total_batches = (
        N + BATCH_SIZE - 1
    ) // BATCH_SIZE

    metric_sums = {
        "ce_loss": 0.0,
        "reg_loss": 0.0,
        "total_loss": 0.0,
        "accuracy": 0.0,
    }

    time_sums = {
        "receive_time_ms": 0.0,
        "normalization_time_ms": 0.0,
        "compute_time_ms": 0.0,
        "round_trip_time_ms": 0.0,
    }

    batch_history = []

    num_samples = 0

    num_batches = 0

    epoch_start = time.perf_counter()


    # --------------------------------------------------------
    # Process mini-batches
    # --------------------------------------------------------

    for start in range(0, N, BATCH_SIZE):

        batch_indices = indices[
            start:start + BATCH_SIZE
        ]

        # Shape: (B, 200, 6)
        X_batch = X[batch_indices]

        # Shape: (B,)
        y_batch = y[batch_indices]

        B = len(y_batch)


        # ----------------------------------------------------
        # CNN computation on Arduino
        # ----------------------------------------------------

        if training:

            result = device.train_batch(
                X_batch,
                y_batch
            )

            expected_step += 1

        else:

            result = device.evaluate_batch(
                X_batch,
                y_batch
            )


        # ----------------------------------------------------
        # Verify optimizer step
        # ----------------------------------------------------

        actual_step = result["optimizer_step"]

        if actual_step != expected_step:

            raise RuntimeError(
                "Optimizer step mismatch: "
                f"expected {expected_step}, "
                f"received {actual_step}"
            )


        # ----------------------------------------------------
        # Accumulate sample-weighted metrics
        # ----------------------------------------------------

        for key in metric_sums:

            metric_sums[key] += (
                result[key] * B
            )

        for key in time_sums:

            time_sums[key] += result[key]

        num_samples += B

        num_batches += 1


        # ----------------------------------------------------
        # Save batch-level metrics
        # ----------------------------------------------------

        record = {
            "batch_index": num_batches,
            "num_samples_processed": num_samples,
            "training": training,
        }

        record.update(result)

        batch_history.append(record)


        # ----------------------------------------------------
        # Print batch progress
        # ----------------------------------------------------

        if PRINT_BATCH_PROGRESS:

            mode = "TRAIN" if training else "EVAL"

            running_accuracy = (
                metric_sums["accuracy"]
                / num_samples
            )

            running_ce = (
                metric_sums["ce_loss"]
                / num_samples
            )

            print(
                f"[{device.port}] {mode} | "
                f"Batch {num_batches:3d}/{total_batches:3d} | "
                f"CE: {result['ce_loss']:.4f} | "
                f"Mean CE: {running_ce:.4f} | "
                f"Mean Acc: {running_accuracy:.4f} | "
                f"RTT: {result['round_trip_time_ms']:.1f} ms | "
                f"Step: {expected_step}"
            )


    # --------------------------------------------------------
    # Calculate epoch-level metrics
    # --------------------------------------------------------

    metrics = {
        key: value / num_samples
        for key, value in metric_sums.items()
    }

    for key, value in time_sums.items():

        metrics[key] = value

        metrics[f"mean_{key}"] = (
            value / num_batches
        )

    metrics["num_batches"] = num_batches

    metrics["num_samples"] = num_samples

    metrics["optimizer_step"] = expected_step

    metrics["epoch_time_s"] = (
        time.perf_counter() - epoch_start
    )

    metrics["overhead_time_ms"] = (
        time_sums["round_trip_time_ms"]
        - time_sums["compute_time_ms"]
    )

    return (
        metrics,
        expected_step,
        batch_history
    )


# ============================================================
# 10. Save batch history
# ============================================================

def save_batch_history(
    result_dir,
    records,
    epoch,
    dataset_name
):

    if not SAVE_BATCH_HISTORY or not records:

        return

    df = pd.DataFrame(records)

    df.insert(
        0,
        "dataset",
        dataset_name
    )

    df.insert(
        0,
        "epoch",
        epoch
    )

    output = (
        result_dir
        / "arduino_batch_history.csv"
    )

    df.to_csv(
        output,
        mode="a",
        header=not output.exists(),
        index=False
    )


# ============================================================
# 11. Export trained model
# ============================================================
#
# Save the final CNN weights together with the actual
# normalization parameters used during training.
# ============================================================

def export_trained_model(
    result_dir,
    weights,
    mean,
    variance,
    std,
    optimizer_step
):

    model_dir = (
        result_dir
        / "trained_model"
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    weights = np.asarray(
        weights,
        dtype="<f4"
    ).reshape(-1)

    if weights.size != NUM_PARAMS:

        raise RuntimeError(
            "Incorrect final weight count"
        )

    if not np.all(np.isfinite(weights)):

        raise RuntimeError(
            "Final model contains nonfinite weights"
        )

    weights.tofile(
        model_dir / "weights.bin"
    )

    mean.astype("<f4").tofile(
        model_dir / "mean.bin"
    )

    variance.astype("<f4").tofile(
        model_dir / "variance.bin"
    )

    std.astype("<f4").tofile(
        model_dir / "std.bin"
    )

    # Match the participant bundle used by federated training and inference.
    # Keep trained_model/ for existing deployment scripts.
    weights.tofile(result_dir / "global_weights.bin")
    mean.astype("<f4").tofile(result_dir / "mean.bin")
    variance.astype("<f4").tofile(result_dir / "variance.bin")

    np.savez(
        model_dir / "trained_model.npz",

        weights=weights,
        mean=mean,
        variance=variance,
        std=std,

        selected_players=np.asarray(
            SELECTED_PLAYERS
        ),

        epochs=EPOCHS,

        optimizer_step=optimizer_step,

        window_size=WINDOW_SIZE,
        input_channels=INPUT_CHANNELS,
        num_classes=NUM_CLASSES,
        num_params=NUM_PARAMS,

        class_names=np.asarray(
            CLASS_NAMES
        )
    )

    print("\nTrained model exported")

    print("Directory:", model_dir)

    print("Weight count:", weights.size)

    print("Final weight[0]:", weights[0])

    return model_dir


# ============================================================
# 12. Format execution duration
# ============================================================

def format_duration(seconds):

    minutes, secs = divmod(
        int(round(seconds)),
        60
    )

    hours, minutes = divmod(
        minutes,
        60
    )

    if hours:

        return (
            f"{hours}h "
            f"{minutes:02d}m "
            f"{secs:02d}s"
        )

    return f"{minutes}m {secs:02d}s"


# ============================================================
# 13. Main experiment
# ============================================================

def main():

    if EPOCHS < 1:

        raise ValueError(
            "EPOCHS must be positive"
        )

    if VALIDATION_INTERVAL < 0:

        raise ValueError(
            "VALIDATION_INTERVAL must be nonnegative"
        )


    # --------------------------------------------------------
    # 13.1 Load selected players
    # --------------------------------------------------------

    datasets, player_datasets = (
        load_selected_players()
    )

    X_train, y_train = datasets["train"]

    X_val, y_val = datasets["val"]

    X_test, y_test = datasets["test"]

    print_dataset_information(datasets)


    # --------------------------------------------------------
    # 13.2 Calculate combined normalization statistics
    # --------------------------------------------------------

    mean, variance, std = (
        calculate_normalization(X_train)
    )

    print("\nCombined normalization")

    print("-" * 70)

    print("Mean:")

    print(mean)

    print("Variance:")

    print(variance)

    print("Standard deviation:")

    print(std)


    # --------------------------------------------------------
    # 13.3 Load initial model weights
    # --------------------------------------------------------

    initial_weights = load_initial_weights()


    # --------------------------------------------------------
    # 13.4 Reserve result directory
    # --------------------------------------------------------

    run_id, result_dir = reserve_run(
        RUN_ID,
        "on_device"
    )

    result_dir = Path(result_dir)


    # --------------------------------------------------------
    # 13.5 Save experiment metadata
    # --------------------------------------------------------

    player_sample_counts = {}

    for player, splits in player_datasets.items():

        player_sample_counts[player] = {
            name: len(labels)
            for name, (_, labels) in splits.items()
        }

    metadata = {
        "run_id": run_id,

        "experiment_type": "on_device_learning",

        "status": "running",

        "selected_players": SELECTED_PLAYERS,

        "num_players": len(SELECTED_PLAYERS),

        "started_at": utc_now(),

        "data_dir": str(DATA_DIR),

        "initial_weight_source": SELECTED_PLAYERS[0],

        "normalization_type": "combined_training_data",

        "epochs": EPOCHS,

        "completed_epochs": 0,

        "seed": RANDOM_STATE,

        "port": PORT,

        "batch_size": BATCH_SIZE,

        "samples": {
            "train": len(y_train),
            "val": len(y_val),
            "test": len(y_test),
        },

        "player_samples": player_sample_counts,

        "class_names": CLASS_NAMES,

        "input_shape": [
            WINDOW_SIZE,
            INPUT_CHANNELS
        ],

        "num_parameters": NUM_PARAMS,

        "initial_validation": INITIAL_VALIDATION,

        "validation_interval": VALIDATION_INTERVAL,

        "final_test": FINAL_TEST,

        "federated_learning": False,

        "flash_save_success": False,

        "results_dir": str(result_dir),
    }

    write_metadata(
        result_dir,
        metadata
    )


    # --------------------------------------------------------
    # 13.6 Save initialization and normalization
    # --------------------------------------------------------

    initial_weights.tofile(
        result_dir / "initial_weights.bin"
    )

    mean.tofile(
        result_dir / "mean.bin"
    )

    variance.tofile(
        result_dir / "variance.bin"
    )

    std.tofile(
        result_dir / "std.bin"
    )


    # --------------------------------------------------------
    # 13.7 Experiment configuration
    # --------------------------------------------------------

    batches_per_epoch = (
        len(y_train) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    total_expected_steps = (
        batches_per_epoch * EPOCHS
    )

    print("\n" + "=" * 70)

    print("ORDINARY ON-DEVICE LEARNING")

    print("=" * 70)

    print("Run ID:", run_id)

    print("Players:", SELECTED_PLAYERS)

    print("Results:", result_dir)

    print("Training samples:", len(y_train))

    print("Validation samples:", len(y_val))

    print("Test samples:", len(y_test))

    print("Epochs:", EPOCHS)

    print("Batch size:", BATCH_SIZE)

    print("Batches per epoch:", batches_per_epoch)

    print("Expected Adam steps:", total_expected_steps)

    print("Bluetooth: Not required")

    print("Federated learning: Disabled")

    print("=" * 70)


    # --------------------------------------------------------
    # 13.8 Initialize experiment state
    # --------------------------------------------------------

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    device = None

    history = []

    expected_step = 0

    started = time.perf_counter()


    try:

        # ====================================================
        # 14. Connect to Arduino
        # ====================================================

        device = ArduinoClient(
            port=PORT
        )

        metadata["port"] = device.port


        # ====================================================
        # 15. Initialize CNN
        # ====================================================
        #
        # Initialize only once.
        #
        # No ENABLE_FL command.
        # No BLE communication.
        # ====================================================

        device.initialize_model(
            initial_weights,
            mean,
            variance
        )

        expected_step = 0


        # ====================================================
        # 16. Optional initial validation
        # ====================================================

        if INITIAL_VALIDATION:

            print("\nInitial validation")

            initial_metrics, expected_step, records = (
                run_epoch(
                    device,
                    X_val,
                    y_val,
                    expected_step,
                    rng,
                    training=False,
                    shuffle=False
                )
            )

            pd.DataFrame(
                [initial_metrics]
            ).to_csv(
                result_dir
                / "arduino_initial_results.csv",
                index=False
            )

            save_batch_history(
                result_dir,
                records,
                epoch=0,
                dataset_name="val"
            )

            print(
                f"Initial validation CE: "
                f"{initial_metrics['ce_loss']:.6f}"
            )

            print(
                f"Initial validation accuracy: "
                f"{initial_metrics['accuracy']:.4f}"
            )


        # ====================================================
        # 17. On-device training
        # ====================================================

        for epoch in range(1, EPOCHS + 1):

            print("\n" + "=" * 70)

            print(
                f"ON-DEVICE EPOCH {epoch}/{EPOCHS}"
            )

            print("=" * 70)


            # ------------------------------------------------
            # 17.1 Train on combined player data
            # ------------------------------------------------

            train_metrics, expected_step, records = (
                run_epoch(
                    device,
                    X_train,
                    y_train,
                    expected_step,
                    rng,
                    training=True,
                    shuffle=SHUFFLE_DATA
                )
            )

            save_batch_history(
                result_dir,
                records,
                epoch=epoch,
                dataset_name="train"
            )

            row = {
                "epoch": epoch,
            }

            row.update({
                f"train_{key}": value
                for key, value in train_metrics.items()
            })


            # ------------------------------------------------
            # 17.2 Optional validation
            # ------------------------------------------------

            run_validation = (
                epoch == EPOCHS
                or (
                    VALIDATION_INTERVAL > 0
                    and epoch % VALIDATION_INTERVAL == 0
                )
            )

            row["validation_performed"] = (
                run_validation
            )

            if run_validation:

                val_metrics, expected_step, records = (
                    run_epoch(
                        device,
                        X_val,
                        y_val,
                        expected_step,
                        rng,
                        training=False,
                        shuffle=False
                    )
                )

                save_batch_history(
                    result_dir,
                    records,
                    epoch=epoch,
                    dataset_name="val"
                )

                row.update({
                    f"val_{key}": value
                    for key, value in val_metrics.items()
                })

                print(
                    f"\nEpoch {epoch}/{EPOCHS} | "
                    f"Train CE={train_metrics['ce_loss']:.4f} | "
                    f"Train Acc={train_metrics['accuracy']:.4f} | "
                    f"Val CE={val_metrics['ce_loss']:.4f} | "
                    f"Val Acc={val_metrics['accuracy']:.4f} | "
                    f"Step={expected_step}"
                )

            else:

                print(
                    f"\nEpoch {epoch}/{EPOCHS} | "
                    f"Train CE={train_metrics['ce_loss']:.4f} | "
                    f"Train Reg={train_metrics['reg_loss']:.4f} | "
                    f"Train Loss={train_metrics['total_loss']:.4f} | "
                    f"Train Acc={train_metrics['accuracy']:.4f} | "
                    f"Step={expected_step}"
                )


            # ------------------------------------------------
            # 17.3 Save epoch history
            # ------------------------------------------------

            history.append(row)

            pd.DataFrame(
                history
            ).to_csv(
                result_dir / "arduino_history.csv",
                index=False
            )

            metadata["completed_epochs"] = epoch

            metadata["optimizer_step"] = (
                expected_step
            )

            write_metadata(
                result_dir,
                metadata
            )


        # ====================================================
        # 18. Verify optimizer step count
        # ====================================================

        if expected_step != total_expected_steps:

            raise RuntimeError(
                "Final optimizer step mismatch: "
                f"expected {total_expected_steps}, "
                f"received {expected_step}"
            )


        # ====================================================
        # 19. Final test evaluation
        # ====================================================

        if FINAL_TEST:

            print("\n" + "=" * 70)

            print("FINAL COMBINED TEST")

            print("=" * 70)

            test_metrics, expected_step, records = (
                run_epoch(
                    device,
                    X_test,
                    y_test,
                    expected_step,
                    rng,
                    training=False,
                    shuffle=False
                )
            )

            save_batch_history(
                result_dir,
                records,
                epoch=EPOCHS,
                dataset_name="test"
            )

            pd.DataFrame(
                [test_metrics]
            ).to_csv(
                result_dir
                / "arduino_test_results.csv",
                index=False
            )

            metadata["test_metrics"] = test_metrics

            print(
                f"Test CE: "
                f"{test_metrics['ce_loss']:.6f}"
            )

            print(
                f"Test regularization loss: "
                f"{test_metrics['reg_loss']:.6f}"
            )

            print(
                f"Test total loss: "
                f"{test_metrics['total_loss']:.6f}"
            )

            print(
                f"Test accuracy: "
                f"{test_metrics['accuracy']:.4%}"
            )


            # ------------------------------------------------
            # 19.1 Evaluate each player separately
            # ------------------------------------------------

            player_test_results = []

            for player in SELECTED_PLAYERS:

                print("\nTesting player:", player)

                X_player, y_player = (
                    player_datasets[player]["test"]
                )

                metrics, expected_step, records = (
                    run_epoch(
                        device,
                        X_player,
                        y_player,
                        expected_step,
                        rng,
                        training=False,
                        shuffle=False
                    )
                )

                player_row = {
                    "player": player,
                    **metrics
                }

                player_test_results.append(
                    player_row
                )

                print(
                    f"{player} | "
                    f"CE={metrics['ce_loss']:.4f} | "
                    f"Accuracy={metrics['accuracy']:.4%}"
                )

            pd.DataFrame(
                player_test_results
            ).to_csv(
                result_dir
                / "arduino_player_test_results.csv",
                index=False
            )

            metadata["player_test_results"] = (
                player_test_results
            )


        # ====================================================
        # 20. Export final trained model
        # ====================================================

        if EXPORT_FINAL_MODEL:

            print(
                "\nRetrieving final trained weights..."
            )

            final_weights = device.get_weights()

            model_dir = export_trained_model(
                result_dir,
                final_weights,
                mean,
                variance,
                std,
                expected_step
            )

            metadata["trained_model_dir"] = str(
                model_dir
            )


        # ====================================================
        # 21. Save model to internal flash
        # ====================================================

        if SAVE_MODEL_TO_FLASH:

            print(
                "\nSaving model to Arduino flash..."
            )

            device.save_model(
                timeout=60.0
            )

            metadata["flash_save_success"] = True


        # ====================================================
        # 22. Final experiment summary
        # ====================================================

        metadata["status"] = "completed"

        metadata["optimizer_step"] = (
            expected_step
        )

        print("\n" + "=" * 70)

        print("ON-DEVICE TRAINING COMPLETED")

        print("=" * 70)

        print("Players:", SELECTED_PLAYERS)

        print("Epochs:", EPOCHS)

        print("Total Adam updates:", expected_step)

        print(
            "Flash save successful:",
            metadata["flash_save_success"]
        )

        print("Results:", result_dir)


    except BaseException as error:

        metadata["status"] = (
            "interrupted"
            if isinstance(error, KeyboardInterrupt)
            else "failed"
        )

        metadata["error"] = str(error)

        metadata["optimizer_step"] = (
            expected_step
        )

        raise


    finally:

        # ====================================================
        # 23. Finalize experiment
        # ====================================================

        metadata["elapsed_time_s"] = (
            time.perf_counter() - started
        )

        metadata["finished_at"] = utc_now()

        try:

            write_metadata(
                result_dir,
                metadata
            )

        finally:

            if device is not None:

                device.close()

        print(
            "\nTOTAL TIME:",
            format_duration(
                metadata["elapsed_time_s"]
            )
        )

        print("Status:", metadata["status"])

        print("Results:", result_dir)


# ============================================================
# 24. Entry point
# ============================================================

def cli(argv=None):
    global SELECTED_PLAYERS, PORT, EPOCHS, RUN_ID
    parser = argparse.ArgumentParser(description="Train one Arduino over USB (no BLE).")
    parser.add_argument("--players", nargs="+", default=SELECTED_PLAYERS)
    parser.add_argument("--port", default=PORT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args(argv)
    from federated_learning.shared.run_paths import folder_name
    try:
        for player in args.players:
            folder_name(player)
        if args.run_id is not None:
            folder_name(args.run_id)
        if args.epochs < 1:
            raise ValueError("--epochs must be positive")
        if len(set(args.players)) != len(args.players):
            raise ValueError("Player names must be unique")
    except ValueError as error:
        parser.error(str(error))
    SELECTED_PLAYERS, PORT = args.players, args.port
    EPOCHS, RUN_ID = args.epochs, args.run_id
    main()


if __name__ == "__main__":
    cli()
