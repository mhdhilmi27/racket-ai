import numpy as np
import matplotlib.pyplot as plt
import json
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

# Existing IMU data loader
from data_collection.process_data import IMUDataLoader

# Custom CNN model builder
from model_builder import build_model
# ============================================================
# Project paths
# ============================================================

# Directory containing train.py
CNN_DIR = Path(__file__).resolve().parent

# Root directory of RacketAI
PROJECT_ROOT = CNN_DIR.parent.parent

# Add project root to Python import path
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# 1. Configuration
# ============================================================

RANDOM_STATE = 42

DATA_DIR = PROJECT_ROOT / "data" / "raw"
MAX_SAMPLES = 2000
WINDOW_SIZE = 200

SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]

EPOCHS = 100
BATCH_SIZE = 8

NUM_CLASSES = 4

CLASS_NAMES = [
    "forehand",
    "backhand",
    "overhead",
    "idle"
]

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
# 2. Load IMU data
# ============================================================

loader = IMUDataLoader(
    data_dir=DATA_DIR,
    max_samples=MAX_SAMPLES
)

loader.load()

window_data, window_labels = loader.extract_windows(
    window_size=WINDOW_SIZE
)

print("\nAvailable players:")
print(list(window_data.keys()))

print("\nSelected players:")

for player in SELECTED_PLAYERS:

    if player not in window_data:
        raise ValueError(f"Player {player} not found")

    print(
        f"{player:20s}: "
        f"{len(window_data[player])} samples"
    )


# ============================================================
# 3. Combine selected players
# ============================================================

X = np.concatenate(
    [window_data[player] for player in SELECTED_PLAYERS],
    axis=0
)

y = np.concatenate(
    [window_labels[player] for player in SELECTED_PLAYERS],
    axis=0
)

X = X.astype(np.float32)
y = y.astype(np.int64).reshape(-1)

# X: (N, WINDOW_SIZE, C)
# y: (N,)

assert X.ndim == 3
assert len(X) == len(y)
assert X.shape[1] == WINDOW_SIZE
assert np.all(np.isfinite(X))
assert np.all((y >= 0) & (y < NUM_CLASSES))

print("\nCombined dataset:")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClass distribution:")

for i, name in enumerate(CLASS_NAMES):

    count = np.sum(y == i)

    print(f"{name:10s}: {count}")


# ============================================================
# 4. Split dataset
#    Training:   60%
#    Validation: 20%
#    Test:       20%
# ============================================================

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

print("\nDataset split:")

print("Training:   ", X_train.shape)
print("Validation: ", X_val.shape)
print("Test:       ", X_test.shape)


# ============================================================
# 5. Channel-wise Z-normalization
# ============================================================

# Calculate normalization parameters using training data only.
#
# X_train: (N_train, T, C)
# mean:    (1, 1, C)
# std:     (1, 1, C)
#
# axis=0: sample dimension
# axis=1: temporal dimension

mean = np.mean(
    X_train,
    axis=(0, 1),
    keepdims=True
)

std = np.std(
    X_train,
    axis=(0, 1),
    keepdims=True
)

# Avoid division by zero
std = np.maximum(std, 1e-8)

# Apply identical normalization parameters
# to training, validation and test datasets.

X_train = ((X_train - mean) / std).astype(np.float32)

X_val = ((X_val - mean) / std).astype(np.float32)

X_test = ((X_test - mean) / std).astype(np.float32)

print("\nNormalization parameters:")

print("Mean:", mean.flatten())
print("Std: ", std.flatten())

print("\nTraining data after normalization:")

print(
    "Mean:",
    np.mean(X_train, axis=(0, 1))
)

print(
    "Std: ",
    np.std(X_train, axis=(0, 1))
)


# ============================================================
# 6. Construct custom CNN
# ============================================================

model = build_model(
    config,
    input_channels=X_train.shape[-1],
    num_classes=NUM_CLASSES
)

print("\nModel configuration:")
print(json.dumps(config, indent=4))


# ============================================================
# 7. Model summary and sanity check
# ============================================================

print("\nModel summary")
print("=" * 75)

# Use one batch to verify tensor dimensions
x = X_train[:BATCH_SIZE]

total_params = 0

print(
    f"{'Layer':25s}"
    f"{'Output shape':25s}"
    f"{'Parameters':>12s}"
)

print("-" * 75)

print(
    f"{'Input':25s}"
    f"{str(x.shape):25s}"
    f"{0:12d}"
)

for layer in model.layers:

    # Forward propagation through current layer
    x = layer.forward(x)

    # Count trainable parameters
    num_params = sum(
        param.size
        for param in layer.params.values()
    )

    total_params += num_params

    print(
        f"{layer.__class__.__name__:25s}"
        f"{str(x.shape):25s}"
        f"{num_params:12d}"
    )

print("-" * 75)

print("Total trainable parameters:", total_params)

# Assuming all trainable parameters use float32
print(
    "Float32 parameter memory:",
    f"{total_params * 4 / 1024:.2f} KiB"
)

# Parameters + gradients + Adam first and second moments
print(
    "Estimated Adam parameter-related memory:",
    f"{total_params * 16 / 1024:.2f} KiB"
)

# Verify output shape
assert x.shape == (
    min(BATCH_SIZE, len(X_train)),
    NUM_CLASSES
)

# Verify Softmax probabilities
assert np.allclose(
    np.sum(x, axis=1),
    1.0,
    atol=1e-6
)

# Verify numerical stability
assert np.all(np.isfinite(x))

print("\nModel sanity check passed.")

print(
    "Initial CE loss:",
    model.loss.forward(
        x,
        y_train[:BATCH_SIZE]
    )
)

print(
    "Initial regularization loss:",
    model.regularization_loss()
)


# ============================================================
# 8. Train model
# ============================================================

print("\nStart training")
print("=" * 75)

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    validation_data=(X_val, y_val)
)


# ============================================================
# 9. Evaluation function
# ============================================================

def evaluate_model(model, X, y, dataset_name):

    # Forward propagation and evaluation
    ce_loss, accuracy = model.evaluate(X, y)

    # Regularization loss
    reg_loss = model.regularization_loss()

    total_loss = ce_loss + reg_loss

    # Predicted probabilities: (N, NUM_CLASSES)
    probabilities = model.predict(X)

    # Predicted labels: (N,)
    predictions = np.argmax(
        probabilities,
        axis=1
    )

    # Macro F1
    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        labels=np.arange(NUM_CLASSES),
        zero_division=0
    )

    # Per-class F1
    per_class_f1 = f1_score(
        y,
        predictions,
        average=None,
        labels=np.arange(NUM_CLASSES),
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(
        y,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    # Print evaluation results
    print(f"\n{dataset_name} results")
    print("=" * 50)

    print(f"Total loss: {total_loss:.6f}")
    print(f"CE loss:    {ce_loss:.6f}")
    print(f"Reg loss:   {reg_loss:.6f}")
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"Macro F1:   {macro_f1:.4f}")

    print("\nPer-class F1:")

    for name, score in zip(
        CLASS_NAMES,
        per_class_f1
    ):

        print(f"{name:10s}: {score:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    return {
        "total_loss": total_loss,
        "ce_loss": ce_loss,
        "reg_loss": reg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
        "predictions": predictions
    }


# ============================================================
# 10. Training, validation and test evaluation
# ============================================================

train_results = evaluate_model(
    model,
    X_train,
    y_train,
    "Training"
)

val_results = evaluate_model(
    model,
    X_val,
    y_val,
    "Validation"
)

test_results = evaluate_model(
    model,
    X_test,
    y_test,
    "Test"
)


# ============================================================
# 11. Plot training history
# ============================================================

if PLOT_HISTORY:

    epoch_axis = np.arange(
        1,
        len(history["ce_loss"]) + 1
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    # --------------------------------------------------------
    # Total loss
    # --------------------------------------------------------

    axes[0, 0].plot(
        epoch_axis,
        history["total_loss"],
        label="Training"
    )

    axes[0, 0].plot(
        epoch_axis,
        history["val_total_loss"],
        label="Validation"
    )

    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # --------------------------------------------------------
    # Cross-entropy loss
    # --------------------------------------------------------

    axes[0, 1].plot(
        epoch_axis,
        history["ce_loss"],
        label="Training"
    )

    axes[0, 1].plot(
        epoch_axis,
        history["val_ce_loss"],
        label="Validation"
    )

    axes[0, 1].set_title("Cross-Entropy Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("CE Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # --------------------------------------------------------
    # Regularization loss
    # --------------------------------------------------------

    axes[1, 0].plot(
        epoch_axis,
        history["reg_loss"],
        label="Training"
    )

    axes[1, 0].plot(
        epoch_axis,
        history["val_reg_loss"],
        label="Validation"
    )

    axes[1, 0].set_title("Regularization Loss")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Reg Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    axes[1, 1].plot(
        epoch_axis,
        history["accuracy"],
        label="Training"
    )

    axes[1, 1].plot(
        epoch_axis,
        history["val_accuracy"],
        label="Validation"
    )

    axes[1, 1].set_title("Accuracy")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()

    plt.savefig(
        "training_history.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 12. Plot test confusion matrix
# ============================================================

if PLOT_HISTORY:

    cm = test_results["confusion_matrix"]

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        cm,
        cmap="Blues"
    )

    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(NUM_CLASSES))
    ax.set_yticks(np.arange(NUM_CLASSES))

    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Test Confusion Matrix")

    threshold = cm.max() / 2

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    plt.tight_layout()

    plt.savefig(
        "confusion_matrix.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 13. Save trained model and experiment results
# ============================================================

if SAVE_MODEL:

    # --------------------------------------------------------
    # Save model configuration
    # --------------------------------------------------------

    model_config = {
        **config,
        "input_channels": int(X_train.shape[-1]),
        "window_size": WINDOW_SIZE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "selected_players": SELECTED_PLAYERS,
        "random_state": RANDOM_STATE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE
    }

    with open("cnn_config.json", "w") as f:

        json.dump(
            model_config,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Save weights and normalization parameters
    # --------------------------------------------------------

    weights = model.get_weights()

    np.savez(
        "cnn_model.npz",

        mean=mean.flatten(),
        std=std.flatten(),

        **{
            f"weight_{i}": w
            for i, w in enumerate(weights)
        }
    )

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    np.savez(
        "training_history.npz",

        **{
            key: np.asarray(value)
            for key, value in history.items()
        }
    )

    # --------------------------------------------------------
    # Save evaluation results
    # --------------------------------------------------------

    results = {
        "train": train_results,
        "validation": val_results,
        "test": test_results
    }

    # Convert NumPy objects to JSON-compatible objects

    for dataset_name, metrics in results.items():

        results[dataset_name] = {

            key: (
                value.tolist()
                if isinstance(value, np.ndarray)
                else float(value)
            )

            for key, value in metrics.items()

            if key != "predictions"
        }

    with open("evaluation_results.json", "w") as f:

        json.dump(
            results,
            f,
            indent=4
        )

    print("\nSaved files:")

    print("cnn_config.json")
    print("cnn_model.npz")
    print("training_history.npz")
    print("evaluation_results.json")