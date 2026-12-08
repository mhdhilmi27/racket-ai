from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Directory configuration
# ============================================================

TEST_DIR = Path(__file__).resolve().parent

PC_RESULT_DIR = (
    TEST_DIR.parent / "TestC" / "test_data"
)

ARDUINO_RESULT_DIR = TEST_DIR / "results"


# ============================================================
# 2. Load experimental results
# ============================================================

python_history = np.load(
    PC_RESULT_DIR / "python_history.npz"
)

cpp_history = pd.read_csv(
    PC_RESULT_DIR / "cpp_history.csv"
)

arduino_history = pd.read_csv(
    ARDUINO_RESULT_DIR / "arduino_history.csv"
)


# Print available metric names
print("Python metrics:")
print(python_history.files)

print("\nC++ metrics:")
print(cpp_history.columns.tolist())

print("\nArduino metrics:")
print(arduino_history.columns.tolist())


# ============================================================
# 3. Resolve metric names
#
# Support different naming conventions used by
# Python, C++ and Arduino.
# ============================================================

def get_metric(history, candidates):

    if isinstance(history, pd.DataFrame):
        available = history.columns
    else:
        available = history.files

    for name in candidates:

        if name in available:

            return np.asarray(
                history[name]
            ).reshape(-1)

    return None


# ============================================================
# 4. Metric configuration
# ============================================================

metrics = [
    (
        "Training Cross-Entropy Loss",
        [
            "train_ce_loss",
            "train_ce",
            "ce_loss"
        ]
    ),

    (
        "Training Regularization Loss",
        [
            "train_reg_loss",
            "train_reg",
            "reg_loss"
        ]
    ),

    (
        "Training Total Loss",
        [
            "train_total_loss",
            "train_loss",
            "total_loss",
            "loss"
        ]
    ),

    (
        "Training Accuracy",
        [
            "train_accuracy",
            "train_acc",
            "accuracy",
            "acc"
        ]
    ),

    (
        "Validation Cross-Entropy Loss",
        [
            "val_ce_loss",
            "val_ce"
        ]
    ),

    (
        "Validation Accuracy",
        [
            "val_accuracy",
            "val_acc"
        ]
    )
]


# ============================================================
# 5. Plot convergence curves
# ============================================================

histories = [
    ("Python", python_history),
    ("PC C++", cpp_history),
    ("Arduino", arduino_history)
]

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 10)
)

axes = axes.flatten()


for ax, (title, candidates) in zip(
    axes,
    metrics
):

    for model_name, history in histories:

        values = get_metric(
            history,
            candidates
        )

        if values is None:

            print(
                f"WARNING: {model_name} "
                f"missing {title}"
            )

            continue

        epochs = get_metric(
            history,
            ["epoch", "epochs"]
        )

        if epochs is None or len(epochs) != len(values):

            epochs = np.arange(
                1,
                len(values) + 1
            )

        ax.plot(
            epochs,
            values,
            label=model_name,
            linewidth=1.8
        )

    ax.set_title(title)

    ax.set_xlabel("Epoch")

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend()


fig.suptitle(
    "CNN Training Convergence: "
    "Python vs PC C++ vs Arduino",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    ARDUINO_RESULT_DIR
    / "convergence_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 6. Compare Arduino training and communication latency
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

epochs = arduino_history["epoch"]


# Average batch computation time
axes[0].plot(
    epochs,
    arduino_history["train_mean_compute_time_ms"],
    label="Training"
)

axes[0].plot(
    epochs,
    arduino_history["val_mean_compute_time_ms"],
    label="Validation"
)

axes[0].set_title(
    "Arduino CNN Computation Latency"
)

axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Time per batch (ms)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()


# Communication and computation comparison
axes[1].plot(
    epochs,
    arduino_history["train_mean_receive_time_ms"],
    label="Payload reception"
)

axes[1].plot(
    epochs,
    arduino_history["train_mean_compute_time_ms"],
    label="CNN computation"
)

axes[1].plot(
    epochs,
    arduino_history["train_mean_round_trip_time_ms"],
    label="Round-trip time"
)

axes[1].set_title(
    "Arduino Batch Processing Time"
)

axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Time per batch (ms)")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()

plt.savefig(
    ARDUINO_RESULT_DIR
    / "latency_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. Print final performance comparison
# ============================================================

summary = []

for model_name, history in histories:

    row = {
        "implementation": model_name
    }

    for title, candidates in metrics:

        values = get_metric(
            history,
            candidates
        )

        if values is not None:

            row[title] = float(
                values[-1]
            )

    summary.append(row)


summary_df = pd.DataFrame(summary)

print("\nFINAL PERFORMANCE COMPARISON")

print(
    summary_df.to_string(
        index=False
    )
)

summary_df.to_csv(
    ARDUINO_RESULT_DIR
    / "convergence_summary.csv",
    index=False
)