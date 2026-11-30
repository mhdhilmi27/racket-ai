from pathlib import Path

from data_collection.process_data import IMUDataLoader
from sklearn.model_selection import train_test_split
import numpy as np
from datetime import datetime
from model_training.cnn_model import (
    generate_param_grid,
    build_cnn,
    grid_search,
    evaluate_top_models
)
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.metrics import accuracy_score, f1_score

# ========================================
# CONFIGURATION
# ========================================
load_npz_flag = True
grid_search_flag = False
EPOCHS = 100
BATCH_SIZE = 8
RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
SAVE_DIR = ROOT_DIR / "data" / "processed"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
config = {

    "filters": [8, 8],
    "kernel_sizes": [15, 6],
    "strides": [2, 2],

    "dense_units": 8,

    "pool_size": 2,
    "pooling_type": "max",
    "global_pooling": "average",

    "l2_reg": 0.0001,
    "dropout_rate": 0.1,
    "spatial_dropout_rate": 0.1,

    "learning_rate": 0.001
}



if not load_npz_flag:




    # ========================================
    # LOAD DATA
    # ========================================

    loader = IMUDataLoader(
        data_dir=DATA_DIR,
        max_samples=2000
    )

    loader.load()

    window_data, window_labels = loader.extract_windows(
        window_size=200
    )

    # ========================================
    # COMBINE DATA FROM ALL PLAYERS
    # ========================================
    print(list(window_data.keys()))

    selected_players = [
        "hilmi",
        "player_YunzheChen"
    ]

    # ========================================
    # COMBINE DATA FROM SELECTED PLAYERS
    # ========================================

    X = np.concatenate(
        [window_data[player_id] for player_id in selected_players],
        axis=0
    )

    y = np.concatenate(
        [window_labels[player_id] for player_id in selected_players],
        axis=0
    )

    print("Selected players:", selected_players)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    # ========================================
    # SAVE PROCESSED DATA
    # ========================================



    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    SAVE_PATH = SAVE_DIR / f"imu_dataset_{timestamp}.npz"

    np.savez_compressed(
        SAVE_PATH,
        X=X,
        y=y,
        selected_players=np.array(selected_players),
        timestamp=timestamp
    )

    print(f"Dataset saved to: {SAVE_PATH}")
else:

    # Find all saved datasets
    npz_files = sorted(
        SAVE_DIR.glob("imu_dataset_*.npz")
    )

    if not npz_files:
        raise FileNotFoundError("No saved datasets found")

    # Select the latest dataset
    SAVE_PATH = npz_files[-1]

    with np.load(SAVE_PATH) as dataset:

        X = dataset["X"]
        y = dataset["y"]
        selected_players = dataset["selected_players"].tolist()
        timestamp = dataset["timestamp"].item()

    print(f"Dataset loaded from: {SAVE_PATH}")
    print("Timestamp:", timestamp)
    print("Selected players:", selected_players)
    print("X shape:", X.shape)
    print("y shape:", y.shape)




# ========================================
# TRAIN / VALIDATION / TEST SPLIT
# ========================================

RANDOM_STATE = 42

# 60% training, 40% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=RANDOM_STATE,
    stratify=y
)

# Split temporary data into validation and test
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

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

print("Mean:", mean)
print("Std:", std)

# ========================================
# VERIFY NORMALIZATION
# ========================================

print("Normalized mean:", X_train.mean(axis=(0, 1)))
print("Normalized std:", X_train.std(axis=(0, 1)))



# ========================================
# MODEL TRAINING
# ========================================

# ========================================
# SELECT TRAINING MODE
# ========================================

if grid_search_flag:

    configs = generate_param_grid()
    print("Mode: Grid search")
else:

    configs = [config]
    print("Mode: Single model training")
print(f"Number of configurations: {len(configs)}")

# ========================================
# MODEL TRAINING
# ========================================

results_df, top_models = grid_search(
    configs,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    top_k=10 if grid_search_flag else 1
)

# ========================================
# DISPLAY RESULTS
# ========================================

columns = [
    "config_id",
    "filters",
    "kernel_sizes",
    "strides",
    "global_pooling",
    "dense_units",
    "parameters",
    "macs",
    "training_memory_kib",
    "val_accuracy",
    "val_f1"
]

print(
    results_df[columns]
    .head(10)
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