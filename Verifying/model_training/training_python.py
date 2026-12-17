from pathlib import Path
from datetime import datetime
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from data_collector.process_data import IMUDataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from Verifying.model_training.cnn_model import (
    generate_param_grid,
    build_cnn,
    grid_search,
    evaluate_top_models,
    plot_test_confusion_matrix
)

# ========================================
# CONFIGURATION
# ========================================

load_npz_flag = False
grid_search_flag = True
cross_player_test_flag = True

EPOCHS = 100
BATCH_SIZE = 8
RANDOM_STATE = 42

DATA_DIR = ROOT_DIR / "data" / "raw"
SAVE_DIR = SCRIPT_DIR / "processed"

SAVE_DIR.mkdir(parents=True, exist_ok=True)
# alen hilmi player_YunzheChen
selected_players = [

    "player_YunzheChen",
    "alen",
    'hilmi'
]

config = {
    "filters": [10, 16],
    "kernel_sizes": [15, 6],
    "strides": [2, 2],

    "dense_units": 16,

    "pool_size": 2,
    "pooling_type": "none",
    "global_pooling": "average",

    "l2_reg": 0.0001,
    "dropout_rate": 0,
    "spatial_dropout_rate": 0,

    "learning_rate": 0.001
}

# ========================================
# RESULT PATH
# ========================================
RANDOM_SEEDS = [
    42,
    123,
    456,
    789,
    2026
]
RESULT_DIR = SCRIPT_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

training_timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

training_mode = (
    "grid_search" if grid_search_flag
    else "single_model"
)

test_mode = (
    "cross_player" if cross_player_test_flag
    else "random_split"
)

CSV_PATH = RESULT_DIR / (
    f"{training_mode}_{test_mode}_{training_timestamp}.csv"
)
# ========================================
# LOAD DATA
# ========================================

if not load_npz_flag:

    loader = IMUDataLoader(
        data_dir=DATA_DIR,
        max_samples=2000
    )

    loader.load()

    window_data, window_labels = loader.extract_windows(
        window_size=200
    )

    # ========================================
    # SELECT TRAINING AND TEST PLAYERS
    # ========================================

    all_players = list(window_data.keys())

    missing_players = [
        p for p in selected_players
        if p not in all_players
    ]

    if missing_players:
        raise ValueError(
            f"Selected players not found: {missing_players}"
        )

    test_players = [
        p for p in all_players
        if p not in selected_players
    ]

    print("All players:", all_players)

    # ========================================
    # COMBINE SELECTED PLAYERS
    # ========================================

    X = np.concatenate(
        [window_data[p] for p in selected_players],
        axis=0
    )

    y = np.concatenate(
        [window_labels[p] for p in selected_players],
        axis=0
    )

    # ========================================
    # COMBINE UNSEEN PLAYERS
    # ========================================

    if test_players:

        X_unseen = np.concatenate(
            [window_data[p] for p in test_players],
            axis=0
        )

        y_unseen = np.concatenate(
            [window_labels[p] for p in test_players],
            axis=0
        )

    else:

        X_unseen = np.empty(
            (0, 200, 6),
            dtype=np.float32
        )

        y_unseen = np.empty(
            (0,),
            dtype=np.int32
        )

    # ========================================
    # SAVE PROCESSED DATA
    # ========================================

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    SAVE_PATH = SAVE_DIR / f"imu_dataset_{timestamp}.npz"

    np.savez_compressed(
        SAVE_PATH,
        X=X,
        y=y,
        X_unseen=X_unseen,
        y_unseen=y_unseen,
        selected_players=np.array(selected_players),
        test_players=np.array(test_players),
        timestamp=timestamp
    )

    print(f"Dataset saved to: {SAVE_PATH}")

else:

    # ========================================
    # LOAD LATEST PROCESSED DATA
    # ========================================

    npz_files = sorted(
        SAVE_DIR.glob("imu_dataset_*.npz")
    )

    if not npz_files:
        raise FileNotFoundError(
            "No processed dataset found"
        )

    SAVE_PATH = npz_files[-1]

    with np.load(SAVE_PATH) as dataset:

        X = dataset["X"]
        y = dataset["y"]

        X_unseen = dataset["X_unseen"]
        y_unseen = dataset["y_unseen"]

        selected_players = (
            dataset["selected_players"].tolist()
        )

        test_players = (
            dataset["test_players"].tolist()
        )

        timestamp = dataset["timestamp"].item()

    print(f"Dataset loaded from: {SAVE_PATH}")

# ========================================
# DATASET SUMMARY
# ========================================

print("Selected players:", selected_players)
print("Unseen players:", test_players)

print("X shape:", X.shape)
print("y shape:", y.shape)

print("X_unseen shape:", X_unseen.shape)
print("y_unseen shape:", y_unseen.shape)

# ========================================
# TRAIN / VALIDATION / TEST SPLIT
# ========================================

if cross_player_test_flag:

    print("Test mode: Cross-player testing")

    if len(X_unseen) == 0:
        raise ValueError(
            "No unseen-player samples available"
        )

    # 80% training, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # All remaining players become test data
    X_test = X_unseen
    y_test = y_unseen

else:

    print("Test mode: Random splitting")

    # 60% training, 40% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 20% validation, 20% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

# ========================================
# Z-SCORE NORMALIZATION
# ========================================

EPSILON = 1e-8

# Calculate statistics from training data only
mean = np.mean(X_train, axis=(0, 1))
std = np.std(X_train, axis=(0, 1))

inv_std = 1.0 / (std + EPSILON)

# Apply normalization
X_train = ((X_train - mean) * inv_std).astype(np.float32)
X_val = ((X_val - mean) * inv_std).astype(np.float32)
X_test = ((X_test - mean) * inv_std).astype(np.float32)

print("Mean:", mean)
print("Std:", std)

# ========================================
# VERIFY NORMALIZATION
# ========================================

print("Normalized mean:", X_train.mean(axis=(0, 1)))
print("Normalized std:", X_train.std(axis=(0, 1)))

# ========================================
# SELECT TRAINING MODE
# ========================================

if grid_search_flag:

    configs = generate_param_grid()
    print("Mode: Grid search")

else:

    configs = [config]
    print("Mode: Single model training")

print("Number of configurations:", len(configs))
print("Number of random seeds:", len(RANDOM_SEEDS))
print("Total runs:", len(configs) * len(RANDOM_SEEDS))


results_df, summary_df, top_models = grid_search(
    configs,

    X_train,
    y_train,

    X_val,
    y_val,

    X_test,
    y_test,

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    top_k=10 if grid_search_flag else 1,

    random_seeds=RANDOM_SEEDS,

    csv_path=CSV_PATH
)

# ========================================
# DISPLAY VALIDATION RESULTS
# ========================================

# ========================================
# DISPLAY FINAL RESULTS
# ========================================
columns = [
    "rank",
    "config_id",

    "filters",
    "kernel_sizes",
    "strides",
    "pooling_type",
    "global_pooling",
    "dense_units",
    "l2_reg",

    "parameters",
    "macs",
    "training_memory_kib",

    "train_ce_loss_mean",
    "val_ce_loss_mean",
    "val_ce_loss_std",
    "val_ce_loss_max",

    "test_ce_loss_mean",

    "val_f1_mean",
    "val_f1_std",

    "test_f1_mean",
    "test_f1_std"
]

print("\nFINAL CONFIGURATION SUMMARY")

print(
    summary_df[columns]
    .head(10)
    .round(6)
    .to_string(index=False)
)

# ========================================
# TEST SET EVALUATION
# ========================================

test_results_df = evaluate_top_models(
    top_models,
    X_test,
    y_test
)

columns = [
    "rank",
    "config_id",
    "parameters",
    "macs",
    "val_accuracy",
    "test_accuracy",
    "val_f1",
    "test_f1",
    "f1_gap"
]

print("\nFINAL TEST RESULTS")

print(
    test_results_df[columns]
    .round(4)
    .to_string(index=False)
)
for candidate in top_models:

    plot_test_confusion_matrix(
        candidate,
        X_test,
        y_test
    )

plt.show()
