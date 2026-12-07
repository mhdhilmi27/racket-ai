from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths
# ============================================================

TEST_DIR = Path(__file__).resolve().parent

DATA_DIR = TEST_DIR / "test_data"


# ============================================================
# 2. Load training histories
# ============================================================

with np.load(DATA_DIR / "python_history.npz") as data:

    python_history = {
        key: data[key]
        for key in data.files
    }

cpp_history = pd.read_csv(
    DATA_DIR / "cpp_history.csv"
)

python_epochs = np.arange(
    1,
    len(python_history["ce_loss"]) + 1
)

cpp_epochs = cpp_history["epoch"]


# ============================================================
# 3. Compare training curves
# ============================================================

metrics = [
    ("ce_loss", "Training CE Loss"),
    ("reg_loss", "Regularization Loss"),
    ("total_loss", "Total Training Loss"),
    ("accuracy", "Training Accuracy"),
    ("val_ce_loss", "Validation CE Loss"),
    ("val_accuracy", "Validation Accuracy")
]

fig, axes = plt.subplots(
    3,
    2,
    figsize=(14, 14)
)

for ax, (metric, title) in zip(
    axes.flatten(),
    metrics
):

    ax.plot(
        python_epochs,
        python_history[metric],
        label="Python CNN"
    )

    ax.plot(
        cpp_epochs,
        cpp_history[metric],
        label="C++ CNN",
        linestyle="--"
    )

    ax.set_xlabel("Epoch")
    ax.set_title(title)

    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    DATA_DIR / "comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 4. Compare final performance
# ============================================================

print("\nFINAL PERFORMANCE COMPARISON")

print("=" * 70)

print(
    f"{'Metric':25s}"
    f"{'Python':>12s}"
    f"{'C++':>12s}"
    f"{'Difference':>15s}"
)

print("-" * 70)

for metric, _ in metrics:

    python_value = float(
        python_history[metric][-1]
    )

    cpp_value = float(
        cpp_history[metric].iloc[-1]
    )

    difference = cpp_value - python_value

    print(
        f"{metric:25s}"
        f"{python_value:12.6f}"
        f"{cpp_value:12.6f}"
        f"{difference:15.6f}"
    )