import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


# ============================================================
# 1. Project paths
# ============================================================

# Verifying/TestC/
TEST_DIR = Path(__file__).resolve().parent

# Verifying/
VERIFYING_DIR = TEST_DIR.parent

# racket-ai/
PROJECT_ROOT = VERIFYING_DIR.parent

# Verifying/PythonCNN/
PYTHON_CNN_DIR = VERIFYING_DIR / "PythonCNN"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PYTHON_CNN_DIR))

from data_collection.process_data import IMUDataLoader
from Verifying.PythonCNN.model_builder import build_model


# Raw IMU dataset
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# All exported data and results
EXPORT_DIR = TEST_DIR / "test_data"

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Data directory:", DATA_DIR)
print("Export directory:", EXPORT_DIR)


# ============================================================
# 2. Configuration
# ============================================================

RANDOM_STATE = 42

MAX_SAMPLES = 2000

WINDOW_SIZE = 200
NUM_CHANNELS = 6
NUM_CLASSES = 4

EPOCHS = 100
BATCH_SIZE = 8

# Export initial weights without necessarily training Python
parser = argparse.ArgumentParser(description="Export CNN verification datasets")
parser.add_argument(
    "--export-only", action="store_true",
    help="Export datasets and initial weights without training the Python model",
)
TRAIN_PYTHON_REFERENCE = not parser.parse_args().export_only

SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]

SELECTED_PLAYERS = [
    "player_YunzheChen"
]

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
# 3. Load IMU dataset
# ============================================================

loader = IMUDataLoader(
    data_dir=str(DATA_DIR),
    max_samples=MAX_SAMPLES
)

loader.load()

window_data, window_labels = loader.extract_windows(
    window_size=WINDOW_SIZE
)


# Combine samples from selected players
X = np.concatenate([
    window_data[player]
    for player in SELECTED_PLAYERS
], axis=0).astype(np.float32)


# Combine corresponding labels
y = np.concatenate([
    window_labels[player]
    for player in SELECTED_PLAYERS
], axis=0).reshape(-1).astype(np.int64)


# Validate dataset
assert X.shape[1:] == (WINDOW_SIZE, NUM_CHANNELS)

assert len(X) == len(y)

assert np.all(np.isfinite(X))

assert np.all((y >= 0) & (y < NUM_CLASSES))


print("\nDataset information")
print("-" * 60)

print("Dataset shape:", X.shape)
print("Label shape:", y.shape)

print("Class distribution:")

for label in range(NUM_CLASSES):

    print(
        f"Class {label}: "
        f"{np.sum(y == label)} samples"
    )


# ============================================================
# 4. Dataset splitting
#
# Training:   60%
# Validation: 20%
# Test:       20%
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


# ============================================================
# 5. Z-normalization
#
# Calculate normalization parameters using training data only.
#
# X_train: (N_train, 200, 6)
# mean:    (1, 1, 6)
# std:     (1, 1, 6)
# ============================================================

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


# Apply identical normalization to all datasets
# Retain the original samples for normalization on the Arduino.
raw_datasets = {
    "train": X_train,
    "val": X_val,
    "test": X_test,
}
variance = np.var(X_train, axis=(0, 1), keepdims=True)

X_train = ((X_train - mean) / std).astype(np.float32)

X_val = ((X_val - mean) / std).astype(np.float32)

X_test = ((X_test - mean) / std).astype(np.float32)


print("\nNormalization parameters")
print("-" * 60)

print("Mean:", mean.flatten())
print("Std: ", std.flatten())


# ============================================================
# 6. Export datasets
#
# X: float32, little-endian, C-order
# y: uint8
#
# Compatible with C++ contiguous arrays.
# ============================================================

datasets = {
    "train": (X_train, y_train),
    "val": (X_val, y_val),
    "test": (X_test, y_test)
}


print("\nExporting datasets")
print("-" * 60)


for name, (X_data, y_data) in datasets.items():

    # Ensure contiguous row-major memory layout
    X_data = np.ascontiguousarray(
        X_data,
        dtype="<f4"
    )

    y_data = np.ascontiguousarray(
        y_data,
        dtype=np.uint8
    )

    # Validate normalized data
    assert np.all(np.isfinite(X_data))

    # Export input samples
    X_data.tofile(
        EXPORT_DIR / f"X_{name}.bin"
    )

    # Export labels
    y_data.tofile(
        EXPORT_DIR / f"y_{name}.bin"
    )

    print(
        f"{name:6s}: "
        f"X={X_data.shape}, "
        f"y={y_data.shape}"
    )
    np.ascontiguousarray(
        raw_datasets[name],
        dtype="<f4"
    ).tofile(
        EXPORT_DIR / f"X_{name}_raw.bin"
    )


# Export variance measured before normalization.
variance.flatten().astype("<f4").tofile(
    EXPORT_DIR / "variance.bin"
)

# ============================================================
# 7. Export dataset information
#
# Read by main.cpp in exactly this order:
#
# N_train
# N_val
# N_test
# WINDOW_SIZE
# NUM_CHANNELS
# NUM_CLASSES
# ============================================================

with open(
    EXPORT_DIR / "dataset_info.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(f"{len(X_train)}\n")
    f.write(f"{len(X_val)}\n")
    f.write(f"{len(X_test)}\n")
    f.write(f"{WINDOW_SIZE}\n")
    f.write(f"{NUM_CHANNELS}\n")
    f.write(f"{NUM_CLASSES}\n")


# ============================================================
# 8. Export normalization parameters
#
# mean: (6,)
# std:  (6,)
#
# These parameters can also be transferred to Arduino later.
# ============================================================

mean.flatten().astype("<f4").tofile(
    EXPORT_DIR / "mean.bin"
)

std.flatten().astype("<f4").tofile(
    EXPORT_DIR / "std.bin"
)


# ============================================================
# 9. Construct Python CNN
# ============================================================

np.random.seed(RANDOM_STATE)

model = build_model(
    config,
    input_channels=NUM_CHANNELS,
    num_classes=NUM_CLASSES
)


# ============================================================
# 10. Export initial model weights
#
# Parameter arrangement must match model_config.h:
#
# Conv1D W
# Conv1D b
# Dense 1 W
# Dense 1 b
# Dense 2 W
# Dense 2 b
# ============================================================

weight_tensors = model.get_weights()


expected_shapes = [
    (10, 6, 16),  # Conv1D weights
    (16,),        # Conv1D biases

    (16, 8),      # Hidden dense weights
    (8,),         # Hidden dense biases

    (8, 4),       # Output dense weights
    (4,)          # Output dense biases
]


parameter_names = [
    "Conv1D W",
    "Conv1D b",
    "Dense 1 W",
    "Dense 1 b",
    "Dense 2 W",
    "Dense 2 b"
]


assert len(weight_tensors) == len(expected_shapes)


print("\nModel parameter arrangement")
print("-" * 60)

offset = 0


for name, w, shape in zip(
    parameter_names,
    weight_tensors,
    expected_shapes
):

    if w.shape != shape:

        raise ValueError(
            f"{name}: unexpected weight shape "
            f"{w.shape}, expected {shape}"
        )

    print(
        f"{name:12s} | "
        f"Shape: {str(w.shape):14s} | "
        f"Offset: {offset:4d} | "
        f"Size: {w.size:4d}"
    )

    offset += w.size


# Convert initial weights to float32
weight_tensors = [
    w.astype(np.float32)
    for w in weight_tensors
]


# Python and C++ start from the same parameter values
model.set_weights(weight_tensors)


# Flatten all parameters into a single array
initial_weights = np.concatenate([
    w.flatten(order="C")
    for w in weight_tensors
]).astype("<f4")


# Verify parameter count
EXPECTED_NUM_PARAMS = sum(
    int(np.prod(shape))
    for shape in expected_shapes
)

assert initial_weights.size == EXPECTED_NUM_PARAMS
assert initial_weights.size == 1148
assert np.all(np.isfinite(initial_weights))


# Export initial model
initial_weights.tofile(
    EXPORT_DIR / "initial_weights.bin"
)


print("-" * 60)

print(
    "Total parameters:",
    initial_weights.size
)

print(
    "Model size:",
    initial_weights.nbytes,
    "bytes"
)


# ============================================================
# 11. Optional Python reference training
# ============================================================

if TRAIN_PYTHON_REFERENCE:

    print("\nStart Python reference training")
    print("=" * 60)


    # Reset NumPy random state before training
    np.random.seed(RANDOM_STATE)


    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        validation_data=(X_val, y_val)
    )


    # ========================================================
    # 11.1 Export Python training history
    # ========================================================

    np.savez(
        EXPORT_DIR / "python_history.npz",

        **{
            key: np.asarray(value)
            for key, value in history.items()
        }
    )


    # ========================================================
    # 11.2 Export trained Python model
    # ========================================================

    final_weights = np.concatenate([
        w.flatten(order="C")
        for w in model.get_weights()
    ]).astype("<f4")


    assert final_weights.size == EXPECTED_NUM_PARAMS

    assert np.all(np.isfinite(final_weights))


    final_weights.tofile(
        EXPORT_DIR / "python_trained_weights.bin"
    )


    # ========================================================
    # 11.3 Evaluate Python model on test dataset
    # ========================================================

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test
    )


    print("\nPython test results")
    print("-" * 60)

    print("Python test loss:", test_loss)
    print("Python test accuracy:", test_accuracy)


else:

    print("\nPython reference training disabled.")

    print("Only datasets and initial weights exported.")


# ============================================================
# 12. Export summary
# ============================================================

print("\nExport completed successfully")
print("=" * 60)

print("Export directory:", EXPORT_DIR)

print("\nGenerated files:")

for file in sorted(EXPORT_DIR.iterdir()):

    if file.is_file():

        print(
            f"{file.name:35s} "
            f"{file.stat().st_size / 1024:10.2f} KiB"
        )

print("\nReady for C++ training verification.")
