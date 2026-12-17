
from pathlib import Path
from datetime import datetime
import sys
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# Project paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]

sys.path.insert(0, str(ROOT_DIR))

from data_collector.process_data import IMUDataLoader
from Verifying.model_training.cnn_model import build_cnn


DATA_DIR = ROOT_DIR / "data" / "raw"
SAVE_DIR = SCRIPT_DIR / "processed"
RESULT_DIR = SCRIPT_DIR / "results" / "federated"

SAVE_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = SAVE_DIR / "federated_dataset.npz"


# ============================================================
# Experiment flags
# ============================================================

load_npz_flag = True
save_npz_flag = True

independent_training_flag = True
federated_training_flag = True

# Optional control experiment
independent_global_norm_flag = False

save_results_flag = True
save_models_flag = True
plot_flag = True


# ============================================================
# Experiment settings
# ============================================================

selected_players = [
    "alen",
    "hilmi",
    "player_YunzheChen",
    "ning"
]

WINDOW_SIZE = 200
NUM_CHANNELS = 6
NUM_CLASSES = 4
MAX_SAMPLES = 2000

CLASS_NAMES = [
    "Forehand",
    "Backhand",
    "Overhead",
    "Idle"
]

RANDOM_STATE = 42

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

BATCH_SIZE = 8

TOTAL_EPOCHS = 100

LOCAL_EPOCHS_LIST = [
    5, 10, 20
]

INDEPENDENT_EPOCHS = TOTAL_EPOCHS

EPSILON = 1e-8


# ============================================================
# CNN configuration
# ============================================================

config = {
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
    "learning_rate": 0.001
}
config = {
    "filters": [10],
    "kernel_sizes": [10],
    "strides": [4],
    "dense_units": 16,
    "pool_size": 2,
    "pooling_type": "average",
    "global_pooling": "max",
    "l2_reg": 0.001,
    "dropout_rate": 0,
    "spatial_dropout_rate": 0,
    "learning_rate": 0.001
}

# ============================================================
# Load and save datasets
# ============================================================

def load_player_datasets():

    # Load cached dataset if available
    if load_npz_flag and CACHE_PATH.exists():

        print("\nLoading cached dataset:")
        print(CACHE_PATH)

        with np.load(CACHE_PATH, allow_pickle=False) as data:

            cached_window_size = int(data["window_size"])
            cached_max_samples = int(data["max_samples"])

            if (
                cached_window_size == WINDOW_SIZE
                and cached_max_samples == MAX_SAMPLES
            ):

                players = data["players"].tolist()

                window_data = {}
                window_labels = {}

                for i, player in enumerate(players):

                    window_data[player] = data[f"X_{i}"]

                    window_labels[player] = data[f"y_{i}"]

                return window_data, window_labels

            print("Cache settings do not match.")
            print("Reloading original CSV files.")

    # Load original CSV files
    print("\nLoading original CSV files...")

    loader = IMUDataLoader(
        data_dir=DATA_DIR,
        max_samples=MAX_SAMPLES
    )

    loader.load()

    window_data, window_labels = loader.extract_windows(
        window_size=WINDOW_SIZE
    )

    # Standardize data types
    for player in window_data:

        window_data[player] = np.asarray(
            window_data[player],
            dtype=np.float32
        )

        window_labels[player] = np.asarray(
            window_labels[player],
            dtype=np.int32
        ).reshape(-1)

    # Save processed dataset
    if save_npz_flag:

        players = sorted(window_data.keys())

        save_dict = {
            "players": np.asarray(players, dtype=str),
            "window_size": WINDOW_SIZE,
            "max_samples": MAX_SAMPLES
        }

        for i, player in enumerate(players):

            save_dict[f"X_{i}"] = window_data[player]

            save_dict[f"y_{i}"] = window_labels[player]

        np.savez_compressed(
            CACHE_PATH,
            **save_dict
        )

        print("\nDataset saved to:")
        print(CACHE_PATH)

    return window_data, window_labels


# ============================================================
# Prepare individual player datasets
# ============================================================

def prepare_player_data(
    window_data,
    window_labels,
    selected_players
):

    player_data = {}

    for player in selected_players:

        if player not in window_data:

            raise ValueError(
                f"Player {player} not found in dataset."
            )

        X = np.asarray(
            window_data[player],
            dtype=np.float32
        )

        y = np.asarray(
            window_labels[player],
            dtype=np.int32
        ).reshape(-1)

        if X.ndim != 3 or X.shape[1:] != (
            WINDOW_SIZE,
            NUM_CHANNELS
        ):

            raise ValueError(
                f"Invalid input shape for {player}: {X.shape}"
            )

        if len(X) != len(y):

            raise ValueError(
                f"Input and label counts differ for {player}"
            )

        if not np.all(np.isfinite(X)):

            raise ValueError(
                f"Non-finite input values for {player}"
            )

        if not np.all(np.isin(y, np.arange(NUM_CLASSES))):

            raise ValueError(
                f"Invalid class labels for {player}"
            )

        # Split indices to make the experiment reproducible

        indices = np.arange(len(y))

        try:

            train_indices, temp_indices = train_test_split(

                indices,

                test_size=VAL_RATIO + TEST_RATIO,

                random_state=RANDOM_STATE,

                stratify=y
            )

            val_indices, test_indices = train_test_split(

                temp_indices,

                test_size=TEST_RATIO / (
                    VAL_RATIO + TEST_RATIO
                ),

                random_state=RANDOM_STATE,

                stratify=y[temp_indices]
            )

        except ValueError as exc:

            raise ValueError(
                f"Cannot perform stratified split for {player}. "
                f"Check the number of samples in each class."
            ) from exc

        X_train = X[train_indices]
        y_train = y[train_indices]

        X_val = X[val_indices]
        y_val = y[val_indices]

        X_test = X[test_indices]
        y_test = y[test_indices]

        # Local normalization parameters
        # Calculated exclusively from training data

        mean = np.mean(
            X_train,
            axis=(0, 1),
            dtype=np.float64
        )

        var = np.var(
            X_train,
            axis=(0, 1),
            dtype=np.float64
        )

        std = np.sqrt(var)

        player_data[player] = {

            "X_train": X_train,
            "y_train": y_train,

            "X_val": X_val,
            "y_val": y_val,

            "X_test": X_test,
            "y_test": y_test,

            "train_indices": train_indices,
            "val_indices": val_indices,
            "test_indices": test_indices,

            "mean": mean,
            "var": var,
            "std": std,

            "num_samples": len(y_train),

            "num_observations": (
                X_train.shape[0] * X_train.shape[1]
            )
        }

        print("\n" + "=" * 70)
        print(f"Player: {player}")
        print("=" * 70)

        print(f"Training:   {X_train.shape}")
        print(f"Validation: {X_val.shape}")
        print(f"Test:       {X_test.shape}")

        print("\nClass distribution:")

        for class_id, class_name in enumerate(CLASS_NAMES):

            n_train = np.sum(y_train == class_id)
            n_val = np.sum(y_val == class_id)
            n_test = np.sum(y_test == class_id)

            print(
                f"{class_name:10s} | "
                f"Train: {n_train:3d} | "
                f"Val: {n_val:3d} | "
                f"Test: {n_test:3d}"
            )

            if n_train == 0:

                print(
                    f"WARNING: {player} has no training "
                    f"samples for {class_name}"
                )

        print("\nLocal mean:", mean)
        print("Local std: ", std)

    return player_data


# ============================================================
# Normalization
# ============================================================

def normalize(X, mean, std):

    return (
        (X - mean) / (std + EPSILON)
    ).astype(np.float32)


def aggregate_normalization(player_data):

    total_count = sum(

        data["num_observations"]

        for data in player_data.values()
    )

    # Weighted global mean

    global_mean = np.zeros(
        NUM_CHANNELS,
        dtype=np.float64
    )

    for data in player_data.values():

        alpha = (
            data["num_observations"] / total_count
        )

        global_mean += alpha * data["mean"]

    # Weighted global variance
    # Law of total variance

    global_var = np.zeros(
        NUM_CHANNELS,
        dtype=np.float64
    )

    for data in player_data.values():

        alpha = (
            data["num_observations"] / total_count
        )

        global_var += alpha * (

            data["var"]

            + (data["mean"] - global_mean) ** 2
        )

    global_std = np.sqrt(
        np.maximum(global_var, 0)
    )

    print("\n" + "=" * 70)
    print("GLOBAL NORMALIZATION")
    print("=" * 70)

    print("Global mean:", global_mean)
    print("Global std: ", global_std)

    return global_mean, global_std


def prepare_global_normalized_data(
    player_data,
    global_mean,
    global_std
):

    normalized_data = {}

    for player, data in player_data.items():

        normalized_data[player] = {

            "X_train": normalize(
                data["X_train"],
                global_mean,
                global_std
            ),

            "y_train": data["y_train"],

            "X_val": normalize(
                data["X_val"],
                global_mean,
                global_std
            ),

            "y_val": data["y_val"],

            "X_test": normalize(
                data["X_test"],
                global_mean,
                global_std
            ),

            "y_test": data["y_test"]
        }

    return normalized_data


# ============================================================
# Model evaluation
# ============================================================

def evaluate_dataset(model, X, y):

    evaluation = model.evaluate(

        X,
        y,

        batch_size=BATCH_SIZE,

        verbose=0,

        return_dict=True
    )

    total_loss = float(evaluation["loss"])

    reg_loss = (

        float(tf.add_n(model.losses).numpy())

        if model.losses

        else 0.0
    )

    ce_loss = total_loss - reg_loss

    probabilities = model.predict(

        X,

        batch_size=BATCH_SIZE,

        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y,
        predictions
    )

    macro_f1 = f1_score(

        y,

        predictions,

        labels=np.arange(NUM_CLASSES),

        average="macro",

        zero_division=0
    )

    # Macro F1 over classes actually present in this test set
    # Useful if a player has missing classes

    present_class_f1 = f1_score(

        y,

        predictions,

        labels=np.unique(y),

        average="macro",

        zero_division=0
    )

    class_f1 = f1_score(

        y,

        predictions,

        labels=np.arange(NUM_CLASSES),

        average=None,

        zero_division=0
    )

    return {

        "accuracy": float(accuracy),

        "macro_f1": float(macro_f1),

        "present_class_f1": float(present_class_f1),

        "total_loss": total_loss,

        "ce_loss": ce_loss,

        "reg_loss": reg_loss,

        "forehand_f1": float(class_f1[0]),

        "backhand_f1": float(class_f1[1]),

        "overhead_f1": float(class_f1[2]),

        "idle_f1": float(class_f1[3])
    }


def print_metrics(metrics):

    print(

        f"Accuracy: {metrics['accuracy']:.4f} | "

        f"Macro F1: {metrics['macro_f1']:.4f} | "

        f"CE loss: {metrics['ce_loss']:.6f} | "

        f"Total loss: {metrics['total_loss']:.6f}"
    )


# ============================================================
# Independent local training
# ============================================================

def train_independent_models(
    config,
    player_data,
    initial_weights,
    global_norm=None
):

    local_models = {}

    method = (

        "Independent"

        if global_norm is None

        else "Independent_GlobalNorm"
    )

    for player, data in player_data.items():

        print("\n" + "=" * 70)
        print(f"{method}: {player}")
        print("=" * 70)

        tf.keras.utils.set_random_seed(
            RANDOM_STATE
        )

        # Select normalization parameters

        if global_norm is None:

            mean = data["mean"]
            std = data["std"]

        else:

            mean, std = global_norm

        X_train = normalize(
            data["X_train"],
            mean,
            std
        )

        X_val = normalize(
            data["X_val"],
            mean,
            std
        )

        # Identical initial weights for all models

        model = build_cnn(config)

        model.set_weights(initial_weights)

        history = model.fit(

            X_train,

            data["y_train"],

            validation_data=(
                X_val,
                data["y_val"]
            ),

            epochs=INDEPENDENT_EPOCHS,

            batch_size=BATCH_SIZE,

            shuffle=True,

            verbose=0
        )

        train_metrics = evaluate_dataset(

            model,

            X_train,

            data["y_train"]
        )

        val_metrics = evaluate_dataset(

            model,

            X_val,

            data["y_val"]
        )

        print("\nTraining performance:")
        print_metrics(train_metrics)

        print("\nValidation performance:")
        print_metrics(val_metrics)

        local_models[player] = {

            "model": model,

            "mean": mean,

            "std": std,

            "history": history.history,

            "method": method,

            "train_metrics": train_metrics,

            "val_metrics": val_metrics
        }

    return local_models


# ============================================================
# Cross-player evaluation
# ============================================================

def evaluate_independent_models(
    local_models,
    player_data
):

    results = []

    for train_player, model_data in local_models.items():

        model = model_data["model"]

        mean = model_data["mean"]

        std = model_data["std"]

        method = model_data["method"]

        print("\n" + "=" * 70)
        print(f"{method} model: {train_player}")
        print("=" * 70)

        for test_player, test_data in player_data.items():

            # Use normalization from the trained model
            # NOT from the test player

            X_test = normalize(

                test_data["X_test"],

                mean,

                std
            )

            y_test = test_data["y_test"]

            metrics = evaluate_dataset(

                model,

                X_test,

                y_test
            )

            print(f"\nTest player: {test_player}")

            print_metrics(metrics)

            results.append({

                "method": method,

                "train_player": train_player,

                "test_player": test_player,

                "total_epochs": INDEPENDENT_EPOCHS,

                "local_epochs": np.nan,

                "num_rounds": 0,

                **metrics
            })

    return pd.DataFrame(results)


# ============================================================
# FedAvg aggregation
# ============================================================

def fedavg(local_weights, sample_counts):

    total_samples = sum(sample_counts)

    if total_samples <= 0:

        raise ValueError("No client training samples.")

    aggregated_weights = [

        np.zeros_like(w)

        for w in local_weights[0]
    ]

    for weights, num_samples in zip(

        local_weights,

        sample_counts
    ):

        alpha = num_samples / total_samples

        for i, w in enumerate(weights):

            aggregated_weights[i] += alpha * w

    return aggregated_weights


# ============================================================
# Model distance and update similarity
# ============================================================

def flatten_weights(weights):

    return np.concatenate([

        w.astype(np.float64).reshape(-1)

        for w in weights
    ])


def calculate_weight_distance(
    weights_a,
    weights_b
):

    difference = (

        flatten_weights(weights_a)

        - flatten_weights(weights_b)
    )

    return float(
        np.linalg.norm(difference)
    )


def calculate_mean_update_cosine(
    local_weights,
    global_weights
):

    global_vector = flatten_weights(global_weights)

    updates = [

        flatten_weights(weights) - global_vector

        for weights in local_weights
    ]

    similarities = []

    for i in range(len(updates)):

        for j in range(i + 1, len(updates)):

            a = updates[i]
            b = updates[j]

            denominator = (

                np.linalg.norm(a)

                * np.linalg.norm(b)
            )

            if denominator > EPSILON:

                cosine = np.dot(a, b) / denominator

                similarities.append(cosine)

    if not similarities:

        return np.nan

    return float(np.mean(similarities))


# ============================================================
# Federated training
# ============================================================

def train_federated_model(
    config,
    normalized_data,
    initial_weights,
    num_rounds,
    local_epochs
):

    method = f"FedAvg_E{local_epochs}"

    global_model = build_cnn(config)

    global_model.set_weights(initial_weights)

    global_weights = global_model.get_weights()

    round_history = []
    client_history = []
    summary_history = []

    players = list(normalized_data.keys())

    sample_counts = [

        len(normalized_data[player]["y_train"])

        for player in players
    ]

    val_counts = [

        len(normalized_data[player]["y_val"])

        for player in players
    ]

    aggregation_weights = (

        np.asarray(sample_counts, dtype=np.float64)

        / sum(sample_counts)
    )

    print("\n" + "=" * 70)
    print(method)
    print("=" * 70)

    print(f"Local epochs: {local_epochs}")
    print(f"Communication rounds: {num_rounds}")

    print(
        f"Total local epochs: "
        f"{num_rounds * local_epochs}"
    )

    print("\nAggregation weights:")

    for player, alpha in zip(
        players,
        aggregation_weights
    ):

        print(f"{player:20s}: {alpha:.6f}")

    # --------------------------------------------------------
    # Evaluate initial global model (round 0)
    # --------------------------------------------------------

    def evaluate_global_round(
        round_number,
        global_distance=np.nan,
        mean_local_distance=np.nan,
        mean_update_cosine=np.nan
    ):

        cumulative_epochs = (
            round_number * local_epochs
        )

        train_metrics_list = []
        val_metrics_list = []

        for player, data in normalized_data.items():

            train_metrics = evaluate_dataset(

                global_model,

                data["X_train"],

                data["y_train"]
            )

            val_metrics = evaluate_dataset(

                global_model,

                data["X_val"],

                data["y_val"]
            )

            train_metrics_list.append(train_metrics)
            val_metrics_list.append(val_metrics)

            round_history.append({

                "method": method,

                "round": round_number,

                "local_epochs": local_epochs,

                "num_rounds": num_rounds,

                "cumulative_epochs": cumulative_epochs,

                "player": player,

                "global_weight_distance": global_distance,

                **{
                    f"train_{key}": value

                    for key, value in train_metrics.items()
                },

                **{
                    f"val_{key}": value

                    for key, value in val_metrics.items()
                }
            })

            print(f"\nGlobal model on {player}")

            print("Training:")
            print_metrics(train_metrics)

            print("Validation:")
            print_metrics(val_metrics)

        # Sample-weighted training CE

        weighted_train_ce = np.average(

            [
                metrics["ce_loss"]
                for metrics in train_metrics_list
            ],

            weights=sample_counts
        )

        weighted_val_ce = np.average(

            [
                metrics["ce_loss"]
                for metrics in val_metrics_list
            ],

            weights=val_counts
        )

        # Equal player weighting for classification metrics

        mean_train_accuracy = np.mean([

            m["accuracy"]

            for m in train_metrics_list
        ])

        mean_train_f1 = np.mean([

            m["macro_f1"]

            for m in train_metrics_list
        ])

        mean_val_accuracy = np.mean([

            m["accuracy"]

            for m in val_metrics_list
        ])

        mean_val_f1 = np.mean([

            m["macro_f1"]

            for m in val_metrics_list
        ])

        summary_history.append({

            "method": method,

            "round": round_number,

            "local_epochs": local_epochs,

            "num_rounds": num_rounds,

            "cumulative_epochs": cumulative_epochs,

            "weighted_train_ce": weighted_train_ce,

            "weighted_val_ce": weighted_val_ce,

            "mean_train_accuracy": mean_train_accuracy,

            "mean_train_f1": mean_train_f1,

            "mean_val_accuracy": mean_val_accuracy,

            "mean_val_f1": mean_val_f1,

            "mean_local_weight_distance": mean_local_distance,

            "global_weight_distance": global_distance,

            "mean_update_cosine": mean_update_cosine
        })

        print("\nROUND SUMMARY")
        print("-" * 60)

        print(
            f"Cumulative epochs:   "
            f"{cumulative_epochs}"
        )

        print(
            f"Weighted train CE:   "
            f"{weighted_train_ce:.6f}"
        )

        print(
            f"Weighted val CE:     "
            f"{weighted_val_ce:.6f}"
        )

        print(
            f"Mean val accuracy:   "
            f"{mean_val_accuracy:.4f}"
        )

        print(
            f"Mean val F1:         "
            f"{mean_val_f1:.4f}"
        )

        print(
            f"Mean local drift:    "
            f"{mean_local_distance:.6f}"
        )

        print(
            f"Global weight update:"
            f" {global_distance:.6f}"
        )

        print(
            f"Mean update cosine:  "
            f"{mean_update_cosine:.6f}"
        )

    print("\nInitial global model:")
    evaluate_global_round(0)

    # --------------------------------------------------------
    # Federated communication rounds
    # --------------------------------------------------------

    for round_id in range(num_rounds):

        print("\n" + "=" * 70)

        print(
            f"{method} | "
            f"Round {round_id + 1}/{num_rounds}"
        )

        print("=" * 70)

        local_weights = []
        local_distances = []

        # ----------------------------------------------------
        # Client-side training
        # ----------------------------------------------------

        for client_id, player in enumerate(players):

            data = normalized_data[player]

            tf.keras.utils.set_random_seed(

                RANDOM_STATE

                + round_id * len(players)

                + client_id
            )

            # Fresh local optimizer in every round

            local_model = build_cnn(config)

            # All clients start from the same global weights

            local_model.set_weights(global_weights)

            local_model.fit(

                data["X_train"],

                data["y_train"],

                epochs=local_epochs,

                batch_size=BATCH_SIZE,

                shuffle=True,

                verbose=0
            )

            weights = local_model.get_weights()

            local_weights.append(weights)

            distance = calculate_weight_distance(

                weights,

                global_weights
            )

            local_distances.append(distance)

            # Evaluate local model before aggregation

            local_train_metrics = evaluate_dataset(

                local_model,

                data["X_train"],

                data["y_train"]
            )

            local_val_metrics = evaluate_dataset(

                local_model,

                data["X_val"],

                data["y_val"]
            )

            client_history.append({

                "method": method,

                "round": round_id + 1,

                "local_epochs": local_epochs,

                "cumulative_epochs": (
                    (round_id + 1) * local_epochs
                ),

                "player": player,

                "weight_distance": distance,

                **{
                    f"train_{key}": value

                    for key, value
                    in local_train_metrics.items()
                },

                **{
                    f"val_{key}": value

                    for key, value
                    in local_val_metrics.items()
                }
            })

            print(f"\nLocal client: {player}")

            print("Training:")
            print_metrics(local_train_metrics)

            print("Validation:")
            print_metrics(local_val_metrics)

            print(f"Weight drift: {distance:.6f}")

            del local_model

        # ----------------------------------------------------
        # Compare client update directions
        # ----------------------------------------------------

        mean_update_cosine = calculate_mean_update_cosine(

            local_weights,

            global_weights
        )

        # ----------------------------------------------------
        # Server-side aggregation
        # ----------------------------------------------------

        new_global_weights = fedavg(

            local_weights,

            sample_counts
        )

        global_distance = calculate_weight_distance(

            new_global_weights,

            global_weights
        )

        global_weights = new_global_weights

        global_model.set_weights(global_weights)

        # ----------------------------------------------------
        # Evaluate global model after aggregation
        # ----------------------------------------------------

        evaluate_global_round(

            round_number=round_id + 1,

            global_distance=global_distance,

            mean_local_distance=np.mean(local_distances),

            mean_update_cosine=mean_update_cosine
        )

    return (

        global_model,

        pd.DataFrame(round_history),

        pd.DataFrame(client_history),

        pd.DataFrame(summary_history)
    )


# ============================================================
# Federated test evaluation
# ============================================================

def evaluate_federated_model(
    global_model,
    normalized_data,
    local_epochs,
    num_rounds
):

    results = []

    method = f"FedAvg_E{local_epochs}"

    print("\n" + "=" * 70)
    print(f"FINAL TEST PERFORMANCE: {method}")
    print("=" * 70)

    for player, data in normalized_data.items():

        metrics = evaluate_dataset(

            global_model,

            data["X_test"],

            data["y_test"]
        )

        print(f"\nTest player: {player}")

        print_metrics(metrics)

        results.append({

            "method": method,

            "train_player": "Global",

            "test_player": player,

            "local_epochs": local_epochs,

            "num_rounds": num_rounds,

            "total_epochs": local_epochs * num_rounds,

            **metrics
        })

    return pd.DataFrame(results)


# ============================================================
# Comparison matrix
# ============================================================

def create_comparison_matrix(
    results_df,
    metric,
    players
):

    df = results_df.copy()

    df["model_name"] = np.where(

        df["method"].str.startswith("FedAvg"),

        df["method"],

        df["method"] + ": " + df["train_player"]
    )

    matrix = df.pivot(

        index="model_name",

        columns="test_player",

        values=metric
    )

    row_order = [

        f"Independent: {player}"

        for player in players
    ]

    row_order += [

        f"Independent_GlobalNorm: {player}"

        for player in players
    ]

    row_order += [

        f"FedAvg_E{epochs}"

        for epochs in LOCAL_EPOCHS_LIST
    ]

    row_order = [

        row

        for row in row_order

        if row in matrix.index
    ]

    matrix = matrix.reindex(

        index=row_order,

        columns=players
    )

    matrix["Mean"] = matrix.mean(axis=1)

    return matrix


# ============================================================
# Compare federated gain against independent training
# ============================================================

def compare_federated_gain(
    results_df,
    players
):

    rows = []

    federated_methods = [

        f"FedAvg_E{epochs}"

        for epochs in LOCAL_EPOCHS_LIST

        if f"FedAvg_E{epochs}" in results_df["method"].values
    ]

    baseline_methods = [

        method

        for method in [
            "Independent",
            "Independent_GlobalNorm"
        ]

        if method in results_df["method"].values
    ]

    for method in federated_methods:

        for baseline in baseline_methods:

            for player in players:

                own_model = results_df[

                    (results_df["method"] == baseline)

                    & (
                        results_df["train_player"] == player
                    )

                    & (
                        results_df["test_player"] == player
                    )
                ]

                other_models = results_df[

                    (results_df["method"] == baseline)

                    & (
                        results_df["train_player"] != player
                    )

                    & (
                        results_df["test_player"] == player
                    )
                ]

                federated_model = results_df[

                    (results_df["method"] == method)

                    & (
                        results_df["test_player"] == player
                    )
                ]

                if own_model.empty or federated_model.empty:

                    continue

                own = own_model.iloc[0]

                fed = federated_model.iloc[0]

                cross_accuracy = (
                    other_models["accuracy"].mean()
                )

                cross_f1 = (
                    other_models["macro_f1"].mean()
                )

                cross_ce = (
                    other_models["ce_loss"].mean()
                )

                rows.append({

                    "method": method,

                    "baseline": baseline,

                    "player": player,

                    "local_epochs": fed["local_epochs"],

                    "num_rounds": fed["num_rounds"],

                    "local_accuracy": own["accuracy"],

                    "cross_player_accuracy": cross_accuracy,

                    "federated_accuracy": fed["accuracy"],

                    "accuracy_gain": (

                        fed["accuracy"] - own["accuracy"]
                    ),

                    "cross_accuracy_gain": (

                        fed["accuracy"] - cross_accuracy
                    ),

                    "local_f1": own["macro_f1"],

                    "cross_player_f1": cross_f1,

                    "federated_f1": fed["macro_f1"],

                    "f1_gain": (

                        fed["macro_f1"] - own["macro_f1"]
                    ),

                    "cross_f1_gain": (

                        fed["macro_f1"] - cross_f1
                    ),

                    "local_ce": own["ce_loss"],

                    "cross_player_ce": cross_ce,

                    "federated_ce": fed["ce_loss"],

                    "ce_reduction": (

                        own["ce_loss"] - fed["ce_loss"]
                    ),

                    "cross_ce_reduction": (

                        cross_ce - fed["ce_loss"]
                    )
                })

    return pd.DataFrame(rows)


# ============================================================
# Summarize federated configurations
# ============================================================

def summarize_federated_results(
    results_df,
    summary_history_df
):

    rows = []

    fed_results = results_df[

        results_df["method"].str.startswith("FedAvg")
    ]

    for method, data in fed_results.groupby("method"):

        row = {

            "method": method,

            "local_epochs": int(data["local_epochs"].iloc[0]),

            "num_rounds": int(data["num_rounds"].iloc[0]),

            "total_epochs": int(data["total_epochs"].iloc[0]),

            "mean_test_accuracy": data["accuracy"].mean(),

            "min_test_accuracy": data["accuracy"].min(),

            "max_test_accuracy": data["accuracy"].max(),

            "std_player_accuracy": data["accuracy"].std(),

            "mean_test_f1": data["macro_f1"].mean(),

            "min_test_f1": data["macro_f1"].min(),

            "mean_test_ce": data["ce_loss"].mean(),

            "mean_test_total_loss": data["total_loss"].mean(),

            "mean_forehand_f1": data["forehand_f1"].mean(),

            "mean_backhand_f1": data["backhand_f1"].mean(),

            "mean_overhead_f1": data["overhead_f1"].mean(),

            "mean_idle_f1": data["idle_f1"].mean()
        }

        if not summary_history_df.empty:

            history = summary_history_df[

                summary_history_df["method"] == method
            ].sort_values("round")

            if not history.empty:

                final_round = history.iloc[-1]

                row.update({

                    "final_train_ce": (
                        final_round["weighted_train_ce"]
                    ),

                    "final_val_ce": (
                        final_round["weighted_val_ce"]
                    ),

                    "final_val_accuracy": (
                        final_round["mean_val_accuracy"]
                    ),

                    "final_val_f1": (
                        final_round["mean_val_f1"]
                    )
                })

        rows.append(row)

    summary_df = pd.DataFrame(rows)

    if not summary_df.empty:

        summary_df = summary_df.sort_values(
            "local_epochs"
        )

    return summary_df


# ============================================================
# Plot comparison matrices
# ============================================================

def plot_comparison_matrix(
    matrix,
    metric
):

    values = matrix.to_numpy()

    fig, ax = plt.subplots(

        figsize=(
            10,
            max(4, len(matrix.index) * 0.6)
        )
    )

    bounded_metric = metric in [

        "accuracy",

        "macro_f1",

        "present_class_f1",

        "forehand_f1",

        "backhand_f1",

        "overhead_f1",

        "idle_f1"
    ]

    if bounded_metric:

        im = ax.imshow(

            values,

            cmap="viridis",

            vmin=0,

            vmax=1,

            aspect="auto"
        )

    else:

        im = ax.imshow(

            values,

            cmap="viridis_r",

            aspect="auto"
        )

    ax.set_xticks(
        np.arange(len(matrix.columns))
    )

    ax.set_xticklabels(
        matrix.columns,
        rotation=20,
        ha="right"
    )

    ax.set_yticks(
        np.arange(len(matrix.index))
    )

    ax.set_yticklabels(matrix.index)

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            if np.isnan(value):

                continue

            rgba = im.cmap(im.norm(value))

            brightness = (

                0.299 * rgba[0]

                + 0.587 * rgba[1]

                + 0.114 * rgba[2]
            )

            text_color = (

                "black"

                if brightness > 0.5

                else "white"
            )

            ax.text(

                j,
                i,

                f"{value:.4f}",

                ha="center",
                va="center",

                color=text_color
            )

    ax.set_xlabel("Test player")

    ax.set_ylabel("Trained model")

    ax.set_title(
        metric.replace("_", " ").title()
    )

    fig.colorbar(im, ax=ax)

    fig.tight_layout()

    return fig


# ============================================================
# Plot independent training history
# ============================================================

def plot_independent_history(local_models):

    figures = {}

    metrics = [
        "loss",
        "val_loss",
        "accuracy",
        "val_accuracy"
    ]

    for metric in metrics:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for player, data in local_models.items():

            history = data["history"]

            if metric not in history:

                continue

            values = history[metric]

            epochs = np.arange(
                1,
                len(values) + 1
            )

            ax.plot(

                epochs,

                values,

                label=player
            )

        ax.set_xlabel("Training epochs")

        ax.set_ylabel(metric)

        ax.set_title(
            f"Independent training: {metric}"
        )

        ax.grid(True, alpha=0.3)

        ax.legend()

        fig.tight_layout()

        figures[f"independent_{metric}"] = fig

    return figures


# ============================================================
# Compare federated convergence
# ============================================================

def plot_federated_convergence(
    summary_history_df
):

    figures = {}

    metrics = [

        "weighted_train_ce",

        "weighted_val_ce",

        "mean_train_accuracy",

        "mean_val_accuracy",

        "mean_train_f1",

        "mean_val_f1",

        "mean_local_weight_distance",

        "global_weight_distance",

        "mean_update_cosine"
    ]

    for metric in metrics:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        for local_epochs, data in (
            summary_history_df.groupby("local_epochs")
        ):

            data = data.sort_values(
                "cumulative_epochs"
            )

            ax.plot(

                data["cumulative_epochs"],

                data[metric],

                marker=".",

                label=f"E = {int(local_epochs)}"
            )

        ax.set_xlabel("Cumulative local epochs")

        ax.set_ylabel(
            metric.replace("_", " ")
        )

        ax.set_title(
            f"FedAvg convergence: "
            f"{metric.replace('_', ' ')}"
        )

        ax.grid(True, alpha=0.3)

        ax.legend()

        fig.tight_layout()

        figures[f"convergence_{metric}"] = fig

    return figures


# ============================================================
# Plot federated convergence for each player
# ============================================================

def plot_player_convergence(round_history_df):

    figures = {}

    metrics = [

        "train_ce_loss",

        "val_ce_loss",

        "val_accuracy",

        "val_macro_f1"
    ]

    for player, player_history in (
        round_history_df.groupby("player")
    ):

        for metric in metrics:

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            for local_epochs, data in (
                player_history.groupby("local_epochs")
            ):

                data = data.sort_values(
                    "cumulative_epochs"
                )

                ax.plot(

                    data["cumulative_epochs"],

                    data[metric],

                    marker=".",

                    label=f"E = {int(local_epochs)}"
                )

            ax.set_xlabel("Cumulative local epochs")

            ax.set_ylabel(metric)

            ax.set_title(
                f"{player}: {metric}"
            )

            ax.legend()

            ax.grid(True, alpha=0.3)

            fig.tight_layout()

            figures[f"{player}_{metric}"] = fig

    return figures


# ============================================================
# Plot final performance against local epochs
# ============================================================

def plot_final_federated_performance(
    results_df,
    metric
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    fed_results = results_df[

        results_df["method"].str.startswith("FedAvg")
    ]

    for player, data in fed_results.groupby("test_player"):

        data = data.sort_values("local_epochs")

        ax.plot(

            data["local_epochs"],

            data[metric],

            marker="o",

            label=player
        )

    # Average federated performance across players

    mean_results = fed_results.groupby(
        "local_epochs"
    )[metric].mean()

    ax.plot(

        mean_results.index,

        mean_results.values,

        marker="s",

        linestyle="--",

        linewidth=2,

        label="FedAvg mean"
    )

    # Independent own-player performance

    independent = results_df[

        (results_df["method"] == "Independent")

        & (
            results_df["train_player"]
            == results_df["test_player"]
        )
    ]

    if not independent.empty:

        independent_mean = independent[metric].mean()

        ax.axhline(

            independent_mean,

            linestyle=":",

            linewidth=2,

            label="Independent own-player mean"
        )

    # Independent cross-player performance

    independent_cross = results_df[

        (results_df["method"] == "Independent")

        & (
            results_df["train_player"]
            != results_df["test_player"]
        )
    ]

    if not independent_cross.empty:

        cross_mean = independent_cross[metric].mean()

        ax.axhline(

            cross_mean,

            linestyle="-.",

            linewidth=2,

            label="Independent cross-player mean"
        )

    ax.set_xscale("log")

    ax.set_xticks(LOCAL_EPOCHS_LIST)

    ax.set_xticklabels(LOCAL_EPOCHS_LIST)

    ax.set_xlabel("Local epochs per communication round")

    ax.set_ylabel(metric)

    ax.set_title(
        f"Final test performance: {metric}"
    )

    ax.grid(True, alpha=0.3)

    ax.legend()

    fig.tight_layout()

    return fig


# ============================================================
# Save models and normalization parameters
# ============================================================

def save_trained_model(
    model,
    mean,
    std,
    output_dir,
    model_name
):

    model.save(
        output_dir / f"{model_name}.keras"
    )

    np.savez(

        output_dir / f"{model_name}_normalization.npz",

        mean=mean,

        std=std,

        epsilon=EPSILON
    )


def save_independent_models(
    local_models,
    output_dir
):

    for player, data in local_models.items():

        model_name = (
            f"{data['method']}_{player}"
        )

        if save_models_flag:

            save_trained_model(

                data["model"],

                data["mean"],

                data["std"],

                output_dir,

                model_name
            )

        if save_results_flag:

            history_df = pd.DataFrame(
                data["history"]
            )

            history_df.insert(

                0,

                "epoch",

                np.arange(1, len(history_df) + 1)
            )

            history_df.to_csv(

                output_dir / f"{model_name}_history.csv",

                index=False
            )


# ============================================================
# Save dataset partitions
# ============================================================

def save_dataset_partitions(
    player_data,
    output_dir
):

    split_dict = {

        "players": np.asarray(

            list(player_data.keys()),

            dtype=str
        )
    }

    for i, (player, data) in enumerate(
        player_data.items()
    ):

        split_dict[f"train_indices_{i}"] = (
            data["train_indices"]
        )

        split_dict[f"val_indices_{i}"] = (
            data["val_indices"]
        )

        split_dict[f"test_indices_{i}"] = (
            data["test_indices"]
        )

        split_dict[f"mean_{i}"] = data["mean"]

        split_dict[f"std_{i}"] = data["std"]

    np.savez_compressed(

        output_dir / "dataset_partitions.npz",

        **split_dict
    )


# ============================================================
# Save experiment settings
# ============================================================

def save_experiment_config(output_dir):

    experiment_config = {

        "cnn_config": config,

        "selected_players": selected_players,

        "random_state": RANDOM_STATE,

        "window_size": WINDOW_SIZE,

        "num_channels": NUM_CHANNELS,

        "num_classes": NUM_CLASSES,

        "batch_size": BATCH_SIZE,

        "total_epochs": TOTAL_EPOCHS,

        "independent_epochs": INDEPENDENT_EPOCHS,

        "local_epochs_list": LOCAL_EPOCHS_LIST,

        "train_ratio": TRAIN_RATIO,

        "val_ratio": VAL_RATIO,

        "test_ratio": TEST_RATIO,

        "reset_local_optimizer_each_round": True,

        "aggregation": "sample_weighted",

        "normalization": "aggregated_mean_and_variance",

        "dataset_cache": str(CACHE_PATH)
    }

    with open(

        output_dir / "experiment_config.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            experiment_config,
            f,
            indent=4
        )


# ============================================================
# Validate experiment settings
# ============================================================

def validate_settings():

    if not selected_players:

        raise ValueError("No players selected.")

    if len(set(selected_players)) != len(selected_players):

        raise ValueError("Duplicate selected players.")

    if federated_training_flag and len(selected_players) < 2:

        raise ValueError(
            "Federated training requires at least two players."
        )

    if not np.isclose(

        TRAIN_RATIO + VAL_RATIO + TEST_RATIO,

        1.0
    ):

        raise ValueError(
            "Dataset split ratios must sum to 1."
        )

    if min(TRAIN_RATIO, VAL_RATIO, TEST_RATIO) <= 0:

        raise ValueError(
            "All dataset split ratios must be positive."
        )

    if TOTAL_EPOCHS <= 0 or BATCH_SIZE <= 0:

        raise ValueError(
            "Epochs and batch size must be positive."
        )

    if federated_training_flag:

        if not LOCAL_EPOCHS_LIST:

            raise ValueError("No local epoch settings.")

        if len(set(LOCAL_EPOCHS_LIST)) != len(LOCAL_EPOCHS_LIST):

            raise ValueError("Duplicate local epoch settings.")

        for local_epochs in LOCAL_EPOCHS_LIST:

            if local_epochs <= 0:

                raise ValueError(
                    "Local epochs must be positive."
                )

            if TOTAL_EPOCHS % local_epochs != 0:

                raise ValueError(

                    f"TOTAL_EPOCHS={TOTAL_EPOCHS} "

                    f"is not divisible by "

                    f"local_epochs={local_epochs}"
                )


# ============================================================
# Main
# ============================================================

def main():

    validate_settings()

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = RESULT_DIR / timestamp

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    window_data, window_labels = (
        load_player_datasets()
    )

    print("\nAvailable players:")

    print(list(window_data.keys()))

    print("\nSelected players:")

    print(selected_players)

    # --------------------------------------------------------
    # 2. Split each player's dataset
    # --------------------------------------------------------

    player_data = prepare_player_data(

        window_data,

        window_labels,

        selected_players
    )

    # --------------------------------------------------------
    # 3. Calculate global normalization
    # --------------------------------------------------------

    global_mean, global_std = (
        aggregate_normalization(player_data)
    )

    normalized_data = (
        prepare_global_normalized_data(

            player_data,

            global_mean,

            global_std
        )
    )

    # --------------------------------------------------------
    # 4. Generate common initial weights
    # --------------------------------------------------------

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    initial_model = build_cnn(config)

    initial_weights = initial_model.get_weights()

    print("\nCNN architecture:")

    initial_model.summary()

    del initial_model

    if save_results_flag:

        save_experiment_config(output_dir)

        save_dataset_partitions(

            player_data,

            output_dir
        )

        np.savez_compressed(

            output_dir / "initial_weights.npz",

            *initial_weights
        )

        np.savez(

            output_dir / "global_normalization.npz",

            mean=global_mean,

            std=global_std,

            epsilon=EPSILON
        )

    # --------------------------------------------------------
    # 5. Display experiment schedule
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPERIMENT SETTINGS")
    print("=" * 70)

    print(f"Batch size: {BATCH_SIZE}")

    print(
        f"Independent epochs: "
        f"{INDEPENDENT_EPOCHS}"
    )

    print("\nFederated experiments:")

    for local_epochs in LOCAL_EPOCHS_LIST:

        num_rounds = TOTAL_EPOCHS // local_epochs

        print(

            f"Local epochs: {local_epochs:3d} | "

            f"Rounds: {num_rounds:3d} | "

            f"Total epochs: {TOTAL_EPOCHS}"
        )

    all_results = []

    all_round_histories = []

    all_client_histories = []

    all_summary_histories = []

    local_models = {}

    global_norm_local_models = {}

    # --------------------------------------------------------
    # 6. Independent local training
    # --------------------------------------------------------

    if independent_training_flag:

        local_models = train_independent_models(

            config,

            player_data,

            initial_weights
        )

        local_results = evaluate_independent_models(

            local_models,

            player_data
        )

        all_results.append(local_results)

        save_independent_models(

            local_models,

            output_dir
        )

        if save_results_flag:

            local_results.to_csv(

                output_dir / "independent_results.csv",

                index=False
            )

        print("\nINDEPENDENT ACCURACY MATRIX")

        matrix = create_comparison_matrix(

            local_results,

            "accuracy",

            selected_players
        )

        print(matrix.round(4).to_string())

    # --------------------------------------------------------
    # 7. Optional independent global-normalization control
    # --------------------------------------------------------

    if independent_global_norm_flag:

        global_norm_local_models = (
            train_independent_models(

                config,

                player_data,

                initial_weights,

                global_norm=(
                    global_mean,
                    global_std
                )
            )
        )

        global_norm_local_results = (
            evaluate_independent_models(

                global_norm_local_models,

                player_data
            )
        )

        all_results.append(
            global_norm_local_results
        )

        save_independent_models(

            global_norm_local_models,

            output_dir
        )

        if save_results_flag:

            global_norm_local_results.to_csv(

                output_dir / "independent_globalnorm_results.csv",

                index=False
            )

    # --------------------------------------------------------
    # 8. Loop over federated local epoch settings
    # --------------------------------------------------------

    if federated_training_flag:

        for local_epochs in LOCAL_EPOCHS_LIST:

            num_rounds = (

                TOTAL_EPOCHS // local_epochs
            )

            method = f"FedAvg_E{local_epochs}"

            print("\n" + "#" * 70)
            print(f"STARTING EXPERIMENT: {method}")
            print("#" * 70)

            # Restart each experiment from common weights

            tf.keras.utils.set_random_seed(
                RANDOM_STATE
            )

            (

                global_model,

                round_history,

                client_history,

                summary_history

            ) = train_federated_model(

                config,

                normalized_data,

                initial_weights,

                num_rounds=num_rounds,

                local_epochs=local_epochs
            )

            # Final test evaluation

            federated_results = evaluate_federated_model(

                global_model,

                normalized_data,

                local_epochs,

                num_rounds
            )

            all_results.append(federated_results)

            all_round_histories.append(round_history)

            all_client_histories.append(client_history)

            all_summary_histories.append(summary_history)

            # Save immediately after each experiment

            if save_results_flag:

                federated_results.to_csv(

                    output_dir / f"{method}_test_results.csv",

                    index=False
                )

                round_history.to_csv(

                    output_dir / f"{method}_round_history.csv",

                    index=False
                )

                client_history.to_csv(

                    output_dir / f"{method}_client_history.csv",

                    index=False
                )

                summary_history.to_csv(

                    output_dir / f"{method}_summary_history.csv",

                    index=False
                )

                # Update combined results after each experiment

                pd.concat(

                    all_results,

                    ignore_index=True

                ).to_csv(

                    output_dir / "all_results.csv",

                    index=False
                )

            if save_models_flag:

                save_trained_model(

                    global_model,

                    global_mean,

                    global_std,

                    output_dir,

                    method
                )

            # Release the model before starting next experiment

            del global_model

            tf.keras.backend.clear_session()

    # --------------------------------------------------------
    # 9. Combine all experiment results
    # --------------------------------------------------------

    if not all_results:

        print("No training experiment enabled.")

        return

    results_df = pd.concat(

        all_results,

        ignore_index=True
    )

    round_history_df = (

        pd.concat(

            all_round_histories,

            ignore_index=True
        )

        if all_round_histories

        else pd.DataFrame()
    )

    client_history_df = (

        pd.concat(

            all_client_histories,

            ignore_index=True
        )

        if all_client_histories

        else pd.DataFrame()
    )

    summary_history_df = (

        pd.concat(

            all_summary_histories,

            ignore_index=True
        )

        if all_summary_histories

        else pd.DataFrame()
    )

    # --------------------------------------------------------
    # 10. Comparison matrices
    # --------------------------------------------------------

    comparison_metrics = [

        "accuracy",

        "macro_f1",

        "present_class_f1",

        "ce_loss",

        "total_loss",

        "reg_loss",

        "forehand_f1",

        "backhand_f1",

        "overhead_f1",

        "idle_f1"
    ]

    matrices = {}

    for metric in comparison_metrics:

        matrix = create_comparison_matrix(

            results_df,

            metric,

            selected_players
        )

        matrices[metric] = matrix

        print("\n" + "=" * 70)
        print(metric.upper())
        print("=" * 70)

        print(
            matrix.round(6).to_string()
        )

    # --------------------------------------------------------
    # 11. Compare gains against independent training
    # --------------------------------------------------------

    gain_df = compare_federated_gain(

        results_df,

        selected_players
    )

    if not gain_df.empty:

        print("\n" + "=" * 70)
        print("FEDERATED LEARNING GAIN")
        print("=" * 70)

        display_columns = [

            "method",

            "baseline",

            "player",

            "local_accuracy",

            "cross_player_accuracy",

            "federated_accuracy",

            "accuracy_gain",

            "f1_gain",

            "ce_reduction"
        ]

        print(

            gain_df[display_columns]

            .round(6)

            .to_string(index=False)
        )

        mean_gain_df = (

            gain_df.groupby(

                [
                    "method",
                    "baseline",
                    "local_epochs",
                    "num_rounds"
                ],

                as_index=False

            )[

                [
                    "accuracy_gain",

                    "cross_accuracy_gain",

                    "f1_gain",

                    "cross_f1_gain",

                    "ce_reduction",

                    "cross_ce_reduction"
                ]

            ].mean()
        )

        mean_gain_df = mean_gain_df.sort_values(

            ["baseline", "local_epochs"]
        )

        print("\nMEAN FEDERATED GAIN")

        print(

            mean_gain_df.round(6)

            .to_string(index=False)
        )

    else:

        mean_gain_df = pd.DataFrame()

    # --------------------------------------------------------
    # 12. Federated experiment summary
    # --------------------------------------------------------

    federated_summary_df = summarize_federated_results(

        results_df,

        summary_history_df
    )

    if not federated_summary_df.empty:

        print("\n" + "=" * 70)
        print("FEDERATED EXPERIMENT SUMMARY")
        print("=" * 70)

        print(

            federated_summary_df.round(6)

            .to_string(index=False)
        )

        if "final_val_f1" in federated_summary_df.columns:

            ranked_df = federated_summary_df.sort_values(

                [
                    "final_val_f1",
                    "final_val_ce"
                ],

                ascending=[
                    False,
                    True
                ]
            )

            best = ranked_df.iloc[0]

            print("\nBEST VALIDATION CONFIGURATION")

            print(f"Method: {best['method']}")

            print(
                f"Local epochs: "
                f"{int(best['local_epochs'])}"
            )

            print(
                f"Communication rounds: "
                f"{int(best['num_rounds'])}"
            )

            print(
                f"Validation F1: "
                f"{best['final_val_f1']:.6f}"
            )

            print(
                f"Validation CE: "
                f"{best['final_val_ce']:.6f}"
            )

            print(
                f"Test accuracy: "
                f"{best['mean_test_accuracy']:.6f}"
            )

            print(
                f"Test F1: "
                f"{best['mean_test_f1']:.6f}"
            )

    # --------------------------------------------------------
    # 13. Save final results
    # --------------------------------------------------------

    if save_results_flag:

        results_df.to_csv(

            output_dir / "all_results.csv",

            index=False
        )

        for metric, matrix in matrices.items():

            matrix.to_csv(

                output_dir / f"{metric}_matrix.csv"
            )

        if not gain_df.empty:

            gain_df.to_csv(

                output_dir / "federated_gain.csv",

                index=False
            )

        if not mean_gain_df.empty:

            mean_gain_df.to_csv(

                output_dir / "mean_federated_gain.csv",

                index=False
            )

        if not round_history_df.empty:

            round_history_df.to_csv(

                output_dir / "all_round_history.csv",

                index=False
            )

        if not client_history_df.empty:

            client_history_df.to_csv(

                output_dir / "all_client_history.csv",

                index=False
            )

        if not summary_history_df.empty:

            summary_history_df.to_csv(

                output_dir / "all_summary_history.csv",

                index=False
            )

        if not federated_summary_df.empty:

            federated_summary_df.to_csv(

                output_dir / "federated_summary.csv",

                index=False
            )

    # --------------------------------------------------------
    # 14. Plot results
    # --------------------------------------------------------

    if plot_flag:

        figures = {}

        # Comparison matrices

        for metric in [

            "accuracy",

            "macro_f1",

            "ce_loss",

            "forehand_f1",

            "backhand_f1",

            "overhead_f1",

            "idle_f1"
        ]:

            figures[f"{metric}_matrix"] = (

                plot_comparison_matrix(

                    matrices[metric],

                    metric
                )
            )

        # Independent training curves

        if local_models:

            figures.update(

                plot_independent_history(
                    local_models
                )
            )

        # Federated convergence curves

        if not summary_history_df.empty:

            figures.update(

                plot_federated_convergence(
                    summary_history_df
                )
            )

        # Individual player convergence

        if not round_history_df.empty:

            figures.update(

                plot_player_convergence(
                    round_history_df
                )
            )

        # Final performance versus local epochs

        if federated_training_flag:

            for metric in [

                "accuracy",

                "macro_f1",

                "ce_loss"
            ]:

                figures[f"final_{metric}_vs_epochs"] = (

                    plot_final_federated_performance(

                        results_df,

                        metric
                    )
                )

        if save_results_flag:

            figure_dir = output_dir / "figures"

            figure_dir.mkdir(

                parents=True,

                exist_ok=True
            )

            for name, fig in figures.items():

                fig.savefig(

                    figure_dir / f"{name}.png",

                    dpi=200,

                    bbox_inches="tight"
                )

        plt.show()

    print("\n" + "=" * 70)
    print("EXPERIMENT FINISHED")
    print("=" * 70)

    print("Output directory:")

    print(output_dir)


if __name__ == "__main__":

    main()
