import sys
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix


# ============================================================
# 1. Project paths
# ============================================================

CNN_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = CNN_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.process_data import IMUDataLoader
from model_builder import build_model


DATA_DIR = PROJECT_ROOT / "data" / "raw"

RESULT_DIR = PROJECT_ROOT / "results" / "PythonCNN_Federated"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Configuration
# ============================================================

RANDOM_STATE = 42

MAX_SAMPLES = 2000
WINDOW_SIZE = 200

SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]

NUM_CLASSES = 4

CLASS_NAMES = [
    "forehand",
    "backhand",
    "overhead",
    "idle"
]

# Federated learning parameters
NUM_ROUNDS = 10
LOCAL_EPOCHS = 10
BATCH_SIZE = 8

PLOT_HISTORY = True
SAVE_MODEL = True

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

np.random.seed(RANDOM_STATE)


# ============================================================
# 3. Load IMU data
# ============================================================

loader = IMUDataLoader(
    data_dir=str(DATA_DIR),
    max_samples=MAX_SAMPLES
)

loader.load()

window_data, window_labels = loader.extract_windows(
    window_size=WINDOW_SIZE
)

print("\nAvailable players:")
print(list(window_data.keys()))


# ============================================================
# 4. Prepare independent client datasets
# ============================================================

clients = {}

for player in SELECTED_PLAYERS:

    if player not in window_data:
        raise ValueError(f"Player {player} not found")

    X = np.asarray(
        window_data[player],
        dtype=np.float32
    )

    y = np.asarray(
        window_labels[player],
        dtype=np.int64
    ).reshape(-1)

    assert X.ndim == 3
    assert len(X) == len(y)
    assert X.shape[1:] == (WINDOW_SIZE, 6)
    assert np.all(np.isfinite(X))
    assert np.all((y >= 0) & (y < NUM_CLASSES))

    # --------------------------------------------------------
    # Independent train / validation / test split
    # --------------------------------------------------------

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        stratify=y,
        random_state=RANDOM_STATE
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # Local normalization statistics
    # Only use local training data
    # --------------------------------------------------------

    local_mean = np.mean(
        X_train,
        axis=(0, 1),
        keepdims=True,
        dtype=np.float64
    )

    local_var = np.var(
        X_train,
        axis=(0, 1),
        keepdims=True,
        dtype=np.float64
    )

    clients[player] = {
        "X_train": X_train,
        "y_train": y_train,

        "X_val": X_val,
        "y_val": y_val,

        "X_test": X_test,
        "y_test": y_test,

        "mean": local_mean,
        "var": local_var,

        "num_train": len(X_train),

        # Number of temporal observations per channel
        "num_observations": (
            X_train.shape[0] * X_train.shape[1]
        )
    }

    print(f"\nClient: {player}")
    print("-" * 50)

    print("Training:   ", X_train.shape)
    print("Validation: ", X_val.shape)
    print("Test:       ", X_test.shape)

    print("Training class distribution:")

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name:10s}: "
            f"{np.sum(y_train == i)}"
        )


# ============================================================
# 5. Federated Z-normalization
# ============================================================

def aggregate_normalization(clients):

    total_observations = sum(
        data["num_observations"]
        for data in clients.values()
    )

    global_mean = np.zeros_like(
        next(iter(clients.values()))["mean"]
    )

    global_var = np.zeros_like(global_mean)

    # --------------------------------------------------------
    # Weighted global mean
    # --------------------------------------------------------

    for data in clients.values():

        weight = (
            data["num_observations"]
            / total_observations
        )

        global_mean += weight * data["mean"]

    # --------------------------------------------------------
    # Weighted global variance
    # --------------------------------------------------------

    for data in clients.values():

        weight = (
            data["num_observations"]
            / total_observations
        )

        global_var += weight * (
            data["var"]
            + (data["mean"] - global_mean) ** 2
        )

    global_std = np.sqrt(
        np.maximum(global_var, 1e-16)
    )

    return (
        global_mean.astype(np.float32),
        global_std.astype(np.float32)
    )


global_mean, global_std = aggregate_normalization(
    clients
)

print("\nGlobal normalization parameters")
print("-" * 50)

print("Mean:", global_mean.flatten())
print("Std: ", global_std.flatten())


# ============================================================
# 6. Normalize all client datasets
# ============================================================

for player, data in clients.items():

    for key in ["X_train", "X_val", "X_test"]:

        data[key] = (
            (data[key] - global_mean) / global_std
        ).astype(np.float32)


# ============================================================
# 7. Federated averaging
# ============================================================

def federated_average(client_weights, sample_counts):

    """
    client_weights:
        List of client parameter lists.

        Example:
        [
            [W1_A, b1_A, W2_A, b2_A, ...],
            [W1_B, b1_B, W2_B, b2_B, ...]
        ]

    sample_counts:
        Number of training samples per client.

    Returns:
        Aggregated global parameter list.
    """

    total_samples = sum(sample_counts)

    if total_samples <= 0:
        raise ValueError("No training samples")

    num_tensors = len(client_weights[0])

    global_weights = []

    for tensor_id in range(num_tensors):

        # Accumulate in float64 to reduce numerical error
        averaged = np.zeros_like(
            client_weights[0][tensor_id],
            dtype=np.float64
        )

        for weights, n in zip(
            client_weights,
            sample_counts
        ):

            coefficient = n / total_samples

            averaged += (
                coefficient * weights[tensor_id]
            )

        # Convert back to original parameter dtype
        averaged = averaged.astype(
            client_weights[0][tensor_id].dtype
        )

        global_weights.append(averaged)

    return global_weights


# ============================================================
# 8. Model update analysis
# ============================================================

def flatten_weights(weights):

    """
    Convert all parameter tensors into one vector.
    """

    return np.concatenate([
        w.reshape(-1)
        for w in weights
    ]).astype(np.float64)


def calculate_update(old_weights, new_weights):

    """
    Delta theta = theta_new - theta_old
    """

    return (
        flatten_weights(new_weights)
        - flatten_weights(old_weights)
    )


def calculate_update_norm(old_weights, new_weights):

    update = calculate_update(
        old_weights,
        new_weights
    )

    return float(np.linalg.norm(update))


def calculate_cosine_similarity(a, b):

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    denominator = norm_a * norm_b

    if denominator < 1e-12:
        return np.nan

    return float(
        np.dot(a, b) / denominator
    )


def mean_update_cosine(updates):

    """
    Mean pairwise cosine similarity
    between client model updates.
    """

    similarities = []

    for i in range(len(updates)):

        for j in range(i + 1, len(updates)):

            cosine = calculate_cosine_similarity(
                updates[i],
                updates[j]
            )

            if np.isfinite(cosine):
                similarities.append(cosine)

    if not similarities:
        return 0.0

    return float(np.mean(similarities))


# ============================================================
# 9. Evaluate model on one dataset
# ============================================================

def evaluate_dataset(model, X, y):

    # Existing evaluate() returns pure CE loss
    ce_loss, accuracy = model.evaluate(X, y)

    reg_loss = model.regularization_loss()

    probabilities = model.predict(X)

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        labels=np.arange(NUM_CLASSES),
        zero_division=0
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    return {
        "num_samples": len(y),
        "ce_loss": float(ce_loss),
        "reg_loss": float(reg_loss),
        "total_loss": float(ce_loss + reg_loss),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm,
        "predictions": predictions
    }


# ============================================================
# 10. Evaluate global model across clients
# ============================================================

def evaluate_global_model(
    model,
    clients,
    split="val"
):

    client_results = {}

    all_labels = []
    all_predictions = []

    total_samples = 0

    weighted_ce = 0.0
    weighted_accuracy = 0.0

    total_cm = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    for player, data in clients.items():

        X = data[f"X_{split}"]
        y = data[f"y_{split}"]

        result = evaluate_dataset(
            model,
            X,
            y
        )

        client_results[player] = result

        n = len(y)

        total_samples += n

        weighted_ce += result["ce_loss"] * n

        weighted_accuracy += (
            result["accuracy"] * n
        )

        total_cm += result["confusion_matrix"]

        all_labels.append(y)

        all_predictions.append(
            result["predictions"]
        )

    weighted_ce /= total_samples

    weighted_accuracy /= total_samples

    # Mean client performance:
    # Each player has equal importance
    mean_accuracy = np.mean([
        result["accuracy"]
        for result in client_results.values()
    ])

    mean_macro_f1 = np.mean([
        result["macro_f1"]
        for result in client_results.values()
    ])

    # Overall macro F1:
    # Calculate from all predictions together
    pooled_macro_f1 = f1_score(
        np.concatenate(all_labels),
        np.concatenate(all_predictions),
        average="macro",
        labels=np.arange(NUM_CLASSES),
        zero_division=0
    )

    reg_loss = model.regularization_loss()

    return {
        "weighted_ce": float(weighted_ce),

        "reg_loss": float(reg_loss),

        "total_loss": float(
            weighted_ce + reg_loss
        ),

        "weighted_accuracy": float(
            weighted_accuracy
        ),

        "mean_accuracy": float(mean_accuracy),

        "mean_macro_f1": float(mean_macro_f1),

        "pooled_macro_f1": float(
            pooled_macro_f1
        ),

        "confusion_matrix": total_cm,

        "client_results": client_results
    }


# ============================================================
# 11. Initialize global model
# ============================================================

np.random.seed(RANDOM_STATE)

global_model = build_model(
    config,
    input_channels=6,
    num_classes=NUM_CLASSES
)

global_weights = global_model.get_weights()

num_params = sum(
    w.size
    for w in global_weights
)

print("\nGlobal model")
print("=" * 60)

print("Trainable parameters:", num_params)

print("Number of clients:", len(clients))

print("Communication rounds:", NUM_ROUNDS)

print("Local epochs:", LOCAL_EPOCHS)

print("Batch size:", BATCH_SIZE)


# ============================================================
# 12. Federated training history
# ============================================================

history = {
    "round": [],
    "cumulative_epochs": [],

    "train_ce": [],
    "val_ce": [],

    "train_total_loss": [],
    "val_total_loss": [],

    "reg_loss": [],

    "train_accuracy": [],
    "val_accuracy": [],

    "mean_val_accuracy": [],
    "mean_val_f1": [],
    "pooled_val_f1": [],

    "mean_local_drift": [],
    "global_weight_update": [],
    "mean_update_cosine": []
}

# Store individual client performance
client_history = {
    player: {
        "local_train_ce": [],
        "local_val_ce": [],
        "local_val_accuracy": [],
        "local_drift": [],

        "global_val_ce": [],
        "global_val_accuracy": [],
        "global_val_f1": []
    }
    for player in SELECTED_PLAYERS
}


# ============================================================
# 13. Federated training loop
# ============================================================

for round_id in range(NUM_ROUNDS):

    print("\n" + "=" * 70)

    print(
        f"FEDERATED ROUND "
        f"{round_id + 1}/{NUM_ROUNDS}"
    )

    print("=" * 70)

    local_weights_list = []
    sample_counts = []

    local_drifts = []
    local_updates = []

    # --------------------------------------------------------
    # Preserve the global weights before this round
    # --------------------------------------------------------

    previous_global_weights = [
        w.copy()
        for w in global_weights
    ]

    # --------------------------------------------------------
    # Local training on each client
    # --------------------------------------------------------

    for client_id, (player, data) in enumerate(
        clients.items()
    ):

        print(f"\nTraining client: {player}")
        print("-" * 60)

        # Reproducible client/round-specific random seed
        seed = (
            RANDOM_STATE
            + round_id * len(clients)
            + client_id
        )

        np.random.seed(seed)

        # ----------------------------------------------------
        # Create local CNN
        # A new model also resets Adam states
        # ----------------------------------------------------

        local_model = build_model(
            config,
            input_channels=6,
            num_classes=NUM_CLASSES
        )

        # Every client starts with identical global parameters
        local_model.set_weights(
            previous_global_weights
        )

        # ----------------------------------------------------
        # Local training
        # ----------------------------------------------------

        local_history = local_model.fit(
            data["X_train"],
            data["y_train"],

            epochs=LOCAL_EPOCHS,
            batch_size=BATCH_SIZE,

            shuffle=True,

            validation_data=(
                data["X_val"],
                data["y_val"]
            )
        )

        # ----------------------------------------------------
        # Evaluate locally trained model
        # ----------------------------------------------------

        local_train = evaluate_dataset(
            local_model,
            data["X_train"],
            data["y_train"]
        )

        local_val = evaluate_dataset(
            local_model,
            data["X_val"],
            data["y_val"]
        )

        # ----------------------------------------------------
        # Collect locally trained parameters
        # ----------------------------------------------------

        trained_weights = local_model.get_weights()

        local_weights_list.append(
            trained_weights
        )

        sample_counts.append(
            data["num_train"]
        )

        # ----------------------------------------------------
        # Calculate client model drift
        # ----------------------------------------------------

        update = calculate_update(
            previous_global_weights,
            trained_weights
        )

        local_drift = float(
            np.linalg.norm(update)
        )

        local_updates.append(update)
        local_drifts.append(local_drift)

        # ----------------------------------------------------
        # Record local performance
        # ----------------------------------------------------

        ch = client_history[player]

        ch["local_train_ce"].append(
            local_train["ce_loss"]
        )

        ch["local_val_ce"].append(
            local_val["ce_loss"]
        )

        ch["local_val_accuracy"].append(
            local_val["accuracy"]
        )

        ch["local_drift"].append(
            local_drift
        )

        print(f"\nClient {player} summary:")

        print(
            f"Train CE:     "
            f"{local_train['ce_loss']:.6f}"
        )

        print(
            f"Val CE:       "
            f"{local_val['ce_loss']:.6f}"
        )

        print(
            f"Val accuracy: "
            f"{local_val['accuracy']:.4f}"
        )

        print(
            f"Local drift:  "
            f"{local_drift:.6f}"
        )

    # ========================================================
    # Server: Federated averaging
    # ========================================================

    global_weights = federated_average(
        local_weights_list,
        sample_counts
    )

    global_model.set_weights(
        global_weights
    )

    # --------------------------------------------------------
    # Model update analysis
    # --------------------------------------------------------

    global_update_norm = calculate_update_norm(
        previous_global_weights,
        global_weights
    )

    mean_local_drift = float(
        np.mean(local_drifts)
    )

    update_cosine = mean_update_cosine(
        local_updates
    )

    # ========================================================
    # Evaluate aggregated GLOBAL model
    # ========================================================

    global_train = evaluate_global_model(
        global_model,
        clients,
        split="train"
    )

    global_val = evaluate_global_model(
        global_model,
        clients,
        split="val"
    )

    # --------------------------------------------------------
    # Record global performance
    # --------------------------------------------------------

    history["round"].append(
        round_id + 1
    )

    history["cumulative_epochs"].append(
        (round_id + 1) * LOCAL_EPOCHS
    )

    history["train_ce"].append(
        global_train["weighted_ce"]
    )

    history["val_ce"].append(
        global_val["weighted_ce"]
    )

    history["train_total_loss"].append(
        global_train["total_loss"]
    )

    history["val_total_loss"].append(
        global_val["total_loss"]
    )

    history["reg_loss"].append(
        global_val["reg_loss"]
    )

    history["train_accuracy"].append(
        global_train["weighted_accuracy"]
    )

    history["val_accuracy"].append(
        global_val["weighted_accuracy"]
    )

    history["mean_val_accuracy"].append(
        global_val["mean_accuracy"]
    )

    history["mean_val_f1"].append(
        global_val["mean_macro_f1"]
    )

    history["pooled_val_f1"].append(
        global_val["pooled_macro_f1"]
    )

    history["mean_local_drift"].append(
        mean_local_drift
    )

    history["global_weight_update"].append(
        global_update_norm
    )

    history["mean_update_cosine"].append(
        update_cosine
    )

    # --------------------------------------------------------
    # Global model performance on individual clients
    # --------------------------------------------------------

    for player in SELECTED_PLAYERS:

        result = global_val["client_results"][player]

        ch = client_history[player]

        ch["global_val_ce"].append(
            result["ce_loss"]
        )

        ch["global_val_accuracy"].append(
            result["accuracy"]
        )

        ch["global_val_f1"].append(
            result["macro_f1"]
        )

    # --------------------------------------------------------
    # Round summary
    # --------------------------------------------------------

    print("\nROUND SUMMARY")
    print("-" * 60)

    print(
        f"Cumulative epochs:    "
        f"{(round_id + 1) * LOCAL_EPOCHS}"
    )

    print(
        f"Weighted train CE:    "
        f"{global_train['weighted_ce']:.6f}"
    )

    print(
        f"Weighted val CE:      "
        f"{global_val['weighted_ce']:.6f}"
    )

    print(
        f"Regularization loss:  "
        f"{global_val['reg_loss']:.6f}"
    )

    print(
        f"Weighted val accuracy:"
        f" {global_val['weighted_accuracy']:.4f}"
    )

    print(
        f"Mean val accuracy:    "
        f"{global_val['mean_accuracy']:.4f}"
    )

    print(
        f"Mean val F1:          "
        f"{global_val['mean_macro_f1']:.4f}"
    )

    print(
        f"Pooled val F1:        "
        f"{global_val['pooled_macro_f1']:.4f}"
    )

    print(
        f"Mean local drift:     "
        f"{mean_local_drift:.6f}"
    )

    print(
        f"Global weight update: "
        f"{global_update_norm:.6f}"
    )

    print(
        f"Mean update cosine:   "
        f"{update_cosine:.6f}"
    )


# ============================================================
# 14. Final test evaluation
# ============================================================

# Test datasets have not been used during training
# or communication-round selection.

test_results = evaluate_global_model(
    global_model,
    clients,
    split="test"
)

print("\nFINAL GLOBAL TEST RESULTS")
print("=" * 70)

print(
    f"CE loss:       "
    f"{test_results['weighted_ce']:.6f}"
)

print(
    f"Reg loss:      "
    f"{test_results['reg_loss']:.6f}"
)

print(
    f"Total loss:    "
    f"{test_results['total_loss']:.6f}"
)

print(
    f"Weighted acc:  "
    f"{test_results['weighted_accuracy']:.4f}"
)

print(
    f"Mean accuracy: "
    f"{test_results['mean_accuracy']:.4f}"
)

print(
    f"Mean F1:       "
    f"{test_results['mean_macro_f1']:.4f}"
)

print(
    f"Pooled F1:     "
    f"{test_results['pooled_macro_f1']:.4f}"
)

print("\nGlobal confusion matrix:")

print(test_results["confusion_matrix"])


# ============================================================
# 15. Individual client test results
# ============================================================

print("\nINDIVIDUAL CLIENT TEST RESULTS")
print("=" * 70)

for player, result in test_results[
    "client_results"
].items():

    print(f"\nClient: {player}")

    print(
        f"CE loss:  {result['ce_loss']:.6f}"
    )

    print(
        f"Accuracy: {result['accuracy']:.4f}"
    )

    print(
        f"Macro F1: {result['macro_f1']:.4f}"
    )

    print("Confusion matrix:")

    print(result["confusion_matrix"])


# ============================================================
# 16. Save model and training history
# ============================================================

if SAVE_MODEL:

    # Save global model architecture
    experiment_config = {
        **config,

        "selected_players": SELECTED_PLAYERS,

        "num_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "batch_size": BATCH_SIZE,

        "window_size": WINDOW_SIZE,
        "input_channels": 6,
        "num_classes": NUM_CLASSES,

        "class_names": CLASS_NAMES,
        "random_state": RANDOM_STATE,

        "reset_adam_each_round": True
    }

    with open(
        RESULT_DIR / "federated_config.json",
        "w"
    ) as f:

        json.dump(
            experiment_config,
            f,
            indent=4
        )

    # Save aggregated global weights
    # and shared normalization parameters

    np.savez(
        RESULT_DIR / "federated_model.npz",

        mean=global_mean.flatten(),
        std=global_std.flatten(),

        **{
            f"weight_{i}": w
            for i, w in enumerate(global_weights)
        }
    )

    # Global training history
    np.savez(
        RESULT_DIR / "federated_history.npz",

        **{
            key: np.asarray(value)
            for key, value in history.items()
        }
    )

    # Client-specific training history
    with open(
        RESULT_DIR / "client_history.json",
        "w"
    ) as f:

        json.dump(
            client_history,
            f,
            indent=4
        )

    # Save final test results
    def convert_to_json(obj):

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, np.generic):
            return obj.item()

        raise TypeError(
            f"Unsupported type: {type(obj)}"
        )

    with open(
        RESULT_DIR / "test_results.json",
        "w"
    ) as f:

        json.dump(
            test_results,
            f,
            indent=4,
            default=convert_to_json
        )

    print("\nResults saved to:")

    print(RESULT_DIR)


# ============================================================
# 17. Plot federated training history
# ============================================================

if PLOT_HISTORY:

    rounds = history["round"]

    plots = [
        (
            "Cross-Entropy Loss",
            "CE Loss",
            {
                "Training": history["train_ce"],
                "Validation": history["val_ce"]
            },
            "ce_loss.png"
        ),

        (
            "Total Loss",
            "Total Loss",
            {
                "Training": history["train_total_loss"],
                "Validation": history["val_total_loss"]
            },
            "total_loss.png"
        ),

        (
            "Global Model Accuracy",
            "Accuracy",
            {
                "Training": history["train_accuracy"],
                "Validation": history["val_accuracy"]
            },
            "accuracy.png"
        ),

        (
            "Model Update Norm",
            "L2 Norm",
            {
                "Mean local drift":
                    history["mean_local_drift"],

                "Global update":
                    history["global_weight_update"]
            },
            "model_update.png"
        ),

        (
            "Client Update Cosine Similarity",
            "Cosine Similarity",
            {
                "Mean pairwise cosine":
                    history["mean_update_cosine"]
            },
            "update_cosine.png"
        )
    ]

    for title, ylabel, curves, filename in plots:

        plt.figure(figsize=(10, 5))

        for label, values in curves.items():

            plt.plot(
                rounds,
                values,
                label=label
            )

        plt.title(title)

        plt.xlabel("Communication Round")
        plt.ylabel(ylabel)

        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / filename,
            dpi=300
        )

    # --------------------------------------------------------
    # Global model accuracy on each client
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    for player in SELECTED_PLAYERS:

        plt.plot(
            rounds,
            client_history[player][
                "global_val_accuracy"
            ],
            label=player
        )

    plt.title(
        "Global Model Validation Accuracy per Client"
    )

    plt.xlabel("Communication Round")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "client_accuracy.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Global model macro F1 on each client
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    for player in SELECTED_PLAYERS:

        plt.plot(
            rounds,
            client_history[player]["global_val_f1"],
            label=player
        )

    plt.title(
        "Global Model Validation Macro F1 per Client"
    )

    plt.xlabel("Communication Round")
    plt.ylabel("Macro F1")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "client_f1.png",
        dpi=300
    )

    plt.show()