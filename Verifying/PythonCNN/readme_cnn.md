Below is a `README.md` for your `Verifying/PythonCNN/` directory. It covers both centralized and federated training using your custom NumPy CNN framework.

# PythonCNN — CNN Training Framework from Scratch

## 1. Overview

PythonCNN is a lightweight Convolutional Neural Network (CNN) framework implemented from scratch using NumPy, without relying on TensorFlow, Keras or PyTorch for neural network operations.

The framework is developed for badminton stroke recognition using six-channel IMU data. It also serves as a verification platform before implementing CNN inference and training in C/C++ on the Arduino Nano 33 BLE Sense.

The framework supports:

- Manual forward propagation and backpropagation.
- Configurable CNN architectures.
- Centralized training.
- Federated learning using Federated Averaging (FedAvg).
- SGD and Adam optimizers.
- L2 regularization.
- Channel-wise Z-normalization.
- Model parameter export for embedded deployment.
- Training performance and client model update analysis.

## 2. Project Structure

```
RacketAI/
├── data/
│   ├── raw/
│   └── processed/
├── data_collection/
│   └── process_data.py
├── model_training/
├── notebooks/
├── results/
│   ├── PythonCNN/
│   └── PythonCNN_Federated/
└── Verifying/
    └── PythonCNN/
        ├── layers/
        │   ├── base.py
        │   ├── dense.py
        │   ├── convolution.py
        │   ├── activation.py
        │   └── pooling.py
        ├── losses/
        │   └── cross_entropy.py
        ├── models/
        │   └── sequential.py
        ├── optimizers/
        │   ├── sgd.py
        │   └── adam.py
        ├── model_builder.py
        ├── train.py
        ├── train_federated.py
        └── README.md
```

### Framework Modules

| Module                    | Description                                 |
| ------------------------- | ------------------------------------------- |
| `layers/base.py`          | Common layer interface and regularization   |
| `layers/dense.py`         | Fully connected layer                       |
| `layers/convolution.py`   | 1D convolution layer                        |
| `layers/activation.py`    | ReLU and Softmax activation functions       |
| `layers/pooling.py`       | Max, average and global pooling             |
| `losses/cross_entropy.py` | Cross-entropy loss and its gradient         |
| `models/sequential.py`    | Model construction, training and evaluation |
| `optimizers/sgd.py`       | Stochastic gradient descent                 |
| `optimizers/adam.py`      | Adam optimizer                              |
| `model_builder.py`        | Configuration-driven CNN construction       |
| `train.py`                | Centralized training                        |
| `train_federated.py`      | Federated training                          |

## 3. Environment Setup

### 3.1 Python Environment

Python 3.10 or later is recommended.

From the root directory of the RacketAI project, create a virtual environment if one does not already exist:

```
python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```
source .venv/bin/activate
```

### 3.2 Install Dependencies

```
python -m pip install numpy pandas scikit-learn matplotlib
```

If the existing IMU data loader requires additional dependencies, install them as well.

| Package      | Purpose                                                     |
| ------------ | ----------------------------------------------------------- |
| NumPy        | CNN operations, gradient calculations and model aggregation |
| Pandas       | IMU CSV data processing, if required by the loader          |
| Scikit-learn | Dataset splitting and evaluation metrics                    |
| Matplotlib   | Training curves and confusion matrix visualization          |

TensorFlow is not required for the custom CNN training framework.

## 4. Dataset Preparation

The framework reuses the existing `IMUDataLoader` implemented in:

```
data_collection/process_data.py
```

Raw IMU recordings should be stored in:

```
data/raw/
```

The expected CSV format is:

```
timestamp_ms,ax,ay,az,gx,gy,gz,label
```

The six input channels consist of:

- Three-axis acceleration: `ax`, `ay`, `az`.
- Three-axis angular velocity: `gx`, `gy`, `gz`.

### Classification Labels

| Label | Stroke class |
| ----- | ------------ |
| 0     | Forehand     |
| 1     | Backhand     |
| 2     | Overhead     |
| 3     | Idle         |

### Window Extraction

The default configuration is:

```
MAX_SAMPLES = 2000
WINDOW_SIZE = 200
```

At a sampling frequency of 100 Hz, each extracted window represents approximately two seconds of IMU data.

The resulting dataset dimensions are:

```
X: (N, 200, 6)
y: (N,)
```

Where:

- `N` is the number of extracted samples.
- `200` is the number of temporal samples per window.
- `6` is the number of IMU channels.

The existing data loader handles recording loading and window extraction.

## 5. CNN Configuration

Both centralized and federated training use the same configuration-driven model builder.

The CNN architecture can be modified through the following dictionary:

```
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
```

### Configuration Parameters

| Parameter              | Description                                      |
| ---------------------- | ------------------------------------------------ |
| `filters`              | Number of filters in each convolution layer      |
| `kernel_sizes`         | Kernel size of each convolution layer            |
| `strides`              | Stride of each convolution layer                 |
| `dense_units`          | Number of hidden dense neurons                   |
| `pool_size`            | Local pooling window size                        |
| `pooling_type`         | Local pooling method: `max`, `average` or `none` |
| `global_pooling`       | Global pooling method: `max` or `average`        |
| `l2_reg`               | L2 regularization coefficient                    |
| `dropout_rate`         | Dense dropout probability                        |
| `spatial_dropout_rate` | Spatial dropout probability                      |
| `learning_rate`        | Adam learning rate                               |

The lengths of `filters`, `kernel_sizes` and `strides` must be identical.

Dropout and spatial dropout are currently disabled and should remain zero until their training and inference behavior is fully integrated.

### Default CNN Architecture

```
Input (200 × 6)
        |
Conv1D (16 filters, kernel=10, stride=4)
        |
ReLU
        |
AveragePooling1D (pool_size=2)
        |
GlobalMaxPooling1D
        |
Dense (8)
        |
ReLU
        |
Dense (4)
        |
Softmax
```

### Model Complexity

Assuming valid convolution padding:

| Layer              | Output shape  | Parameters |
| ------------------ | ------------- | ---------- |
| Input              | `(B, 200, 6)` | 0          |
| Conv1D             | `(B, 48, 16)` | 976        |
| ReLU               | `(B, 48, 16)` | 0          |
| AveragePooling1D   | `(B, 24, 16)` | 0          |
| GlobalMaxPooling1D | `(B, 16)`     | 0          |
| Dense              | `(B, 8)`      | 136        |
| ReLU               | `(B, 8)`      | 0          |
| Dense              | `(B, 4)`      | 36         |
| Softmax            | `(B, 4)`      | 0          |
| **Total**          | <br>          | **1,148**  |

- Inference MACs: 46,240 per sample.
- Float32 parameter memory: 4,592 bytes (4.48 KiB).
- Estimated parameter-related training memory with Adam: 18,368 bytes (17.94 KiB).

The memory estimates exclude intermediate activations, gradients, pooling indices, input buffers and temporary working memory.

## 6. Centralized Training

### 6.1 Select Players

Modify `SELECTED_PLAYERS` in `train.py`:

```
SELECTED_PLAYERS = [
    "hilmi",
    "player_YunzheChen",
    "alen",
    "ning"
]
```

All selected players' recordings are combined into a centralized dataset.

### 6.2 Configure Training Parameters

```
RANDOM_STATE = 42

EPOCHS = 100
BATCH_SIZE = 8

PLOT_HISTORY = True
SAVE_MODEL = True
```

### 6.3 Run Centralized Training

From the project root:

```
python Verifying/PythonCNN/train.py
```

Alternatively, navigate to the PythonCNN directory:

```
cd Verifying/PythonCNN
python train.py
```

The script uses absolute project paths derived from its location, provided that the project-path setup has been added to `train.py`.

### 6.4 Training Procedure

1. Load raw IMU recordings.
2. Extract fixed-length IMU windows.
3. Combine the selected players' datasets.
4. Perform stratified dataset splitting.
5. Calculate channel-wise normalization parameters.
6. Construct the CNN from the configuration dictionary.
7. Perform forward propagation.
8. Calculate cross-entropy and regularization losses.
9. Perform backpropagation.
10. Update model parameters using Adam.
11. Evaluate training, validation and test performance.
12. Save trained model parameters and experimental results.

The default dataset split is:

| Dataset    | Percentage |
| ---------- | ---------- |
| Training   | 60%        |
| Validation | 20%        |
| Test       | 20%        |

Normalization statistics are calculated exclusively from the training dataset and applied to all three datasets.

### 6.5 Centralized Training Output

Results are saved in:

```
results/PythonCNN/
```

| File                      | Description                                 |
| ------------------------- | ------------------------------------------- |
| `cnn_config.json`         | CNN architecture and training configuration |
| `cnn_model.npz`           | Model weights and normalization parameters  |
| `training_history.npz`    | Epoch-wise training history                 |
| `evaluation_results.json` | Final evaluation metrics                    |
| `training_history.png`    | Training and validation curves              |
| `confusion_matrix.png`    | Test confusion matrix                       |

## 7. Federated Learning

### 7.1 Overview

Federated learning trains multiple local CNN models using independent player datasets.

Each player represents an individual federated client. A central server maintains the global model and aggregates locally trained model parameters.

Unlike centralized training, the clients' raw training datasets are not combined for model optimization.

The current implementation simulates all clients and the server on a single computer.

### 7.2 Configure Federated Training

Modify the following parameters in `train_federated.py`:

```
NUM_ROUNDS = 30
LOCAL_EPOCHS = 3
BATCH_SIZE = 8
```

| Parameter      | Description                                   |
| -------------- | --------------------------------------------- |
| `NUM_ROUNDS`   | Number of global aggregation rounds           |
| `LOCAL_EPOCHS` | Local training epochs per communication round |
| `BATCH_SIZE`   | Number of samples per local training batch    |

The cumulative training epochs per client are:

```
Cumulative epochs = NUM_ROUNDS × LOCAL_EPOCHS
```

For the default configuration, each client performs 90 local epochs in total.

### 7.3 Run Federated Training

From the project root:

```
python Verifying/PythonCNN/train_federated.py
```

Alternatively:

```
cd Verifying/PythonCNN
python train_federated.py
```

### 7.4 Federated Training Procedure

```
Initialize global CNN
        |
Broadcast global model parameters
        |
  +-----+-----+-----+-----+
  |           |           |
Client A   Client B   Other clients
  |           |           |
Local CNN  Local CNN  Local CNN
Training   Training   Training
  |           |           |
  +-----------+-----------+
              |
     Weighted Federated Averaging
              |
      Update global model
              |
      Evaluate global model
              |
      Next communication round
```

For every communication round:

1. Each client receives the same global model parameters.
2. Each client independently trains its local CNN.
3. The server collects the updated local model parameters.
4. The server performs weighted federated averaging.
5. The global model is updated.
6. Global model performance is evaluated on each client's validation dataset.
7. Model drift and update similarity are recorded.

Adam optimizer states are reset for every client at the beginning of each communication round.

### 7.5 Federated Averaging

The global model parameters are calculated as:

```
W_global = Σ (N_i / N_total) × W_i
```

Where:

- `W_i` is the locally trained model parameter tensor.
- `N_i` is the number of training samples on client `i`.
- `N_total` is the total number of training samples across all clients.

Both weights and biases are aggregated.

### 7.6 Federated Normalization

Each client calculates its own channel-wise mean and variance using its local training dataset.

The global normalization parameters are obtained from the aggregated local statistics:

```
global_mean = Σ α_i × local_mean_i

global_var = Σ α_i × (
    local_var_i
    + (local_mean_i - global_mean)²
)

global_std = sqrt(global_var)
```

The aggregation coefficient `α_i` is proportional to the number of temporal observations on client `i`.

All clients use the same global normalization parameters:

```
X_normalized = (X - global_mean) / global_std
```

This allows clients to operate in a consistent normalized feature space.

### 7.7 Federated Training Output

Results are saved in:

```
results/PythonCNN_Federated/
```

| File                    | Description                                 |
| ----------------------- | ------------------------------------------- |
| `federated_config.json` | CNN and federated training configuration    |
| `federated_model.npz`   | Global weights and normalization parameters |
| `federated_history.npz` | Round-wise global training history          |
| `client_history.json`   | Individual client performance               |
| `test_results.json`     | Final global and per-client test results    |
| `ce_loss.png`           | Cross-entropy learning curves               |
| `total_loss.png`        | Total loss learning curves                  |
| `accuracy.png`          | Global model accuracy                       |
| `model_update.png`      | Local and global parameter update norms     |
| `update_cosine.png`     | Client update cosine similarity             |
| `client_accuracy.png`   | Validation accuracy per client              |
| `client_f1.png`         | Validation macro F1 per client              |

## 8. Evaluation Metrics

### Classification Metrics

The framework records:

- Cross-entropy loss.
- L2 regularization loss.
- Total loss.
- Classification accuracy.
- Macro F1 score.
- Confusion matrix.
- Per-class F1 score for centralized training.
- Individual client performance for federated training.

The total loss is defined as:

```
Total loss = CE loss + Regularization loss
```

The L2 regularization term is:

```
Regularization loss = λ × Σ W²
```

### Federated Learning Metrics

Additional metrics are recorded during federated training.

| Metric               | Description                                                         |
| -------------------- | ------------------------------------------------------------------- |
| Weighted accuracy    | Accuracy weighted by client dataset size                            |
| Mean accuracy        | Average accuracy across clients                                     |
| Mean macro F1        | Average client-level macro F1                                       |
| Pooled macro F1      | Macro F1 calculated from combined predictions                       |
| Mean local drift     | Average parameter distance between local and previous global models |
| Global weight update | Parameter distance between consecutive global models                |
| Mean update cosine   | Mean pairwise cosine similarity between client updates              |

These metrics help analyze client heterogeneity, convergence behavior and the effect of local training epochs.

## 9. Federated Learning Experiments

To investigate the influence of local training epochs, keep the total cumulative training epochs constant while varying the aggregation frequency.

| Experiment | Local epochs | Communication rounds | Cumulative epochs |
| ---------- | ------------ | -------------------- | ----------------- |
| A          | 1            | 100                  | 100               |
| B          | 2            | 50                   | 100               |
| C          | 4            | 25                   | 100               |
| D          | 5            | 20                   | 100               |
| E          | 10           | 10                   | 100               |
| F          | 20           | 5                    | 100               |

For each experiment, compare:

- Validation cross-entropy loss.
- Global model accuracy.
- Macro F1.
- Individual client performance.
- Local model drift.
- Global parameter update.
- Client update cosine similarity.
- Communication requirements.

Keep the random seed, dataset splits, CNN architecture, batch size and learning rate unchanged when comparing different configurations.

Archive the result directory between experiments to avoid overwriting previous results.

## 10. Loading a Trained Model

The saved model can be reconstructed without retraining.

```
import json
import numpy as np

from pathlib import Path
from model_builder import build_model

CNN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CNN_DIR.parent.parent

RESULT_DIR = PROJECT_ROOT / "results" / "PythonCNN"

with open(RESULT_DIR / "cnn_config.json", "r") as f:
    config = json.load(f)

model = build_model(
    config,
    input_channels=config["input_channels"],
    num_classes=config["num_classes"]
)

with np.load(RESULT_DIR / "cnn_model.npz") as saved:

    weights = [
        saved[f"weight_{i}"]
        for i in range(len(model.get_weights()))
    ]

    mean = saved["mean"]
    std = saved["std"]

model.set_weights(weights)
```

For a federated model, change the directory and filenames to:

```
RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "PythonCNN_Federated"
)

CONFIG_FILE = "federated_config.json"
MODEL_FILE = "federated_model.npz"
```

Use the corresponding filenames when loading the configuration and model archive.

### Inference

```
# X_new: (N, 200, 6)

X_new = (
    (X_new - mean) / std
).astype(np.float32)

probabilities = model.predict(X_new)

predictions = np.argmax(
    probabilities,
    axis=1
)
```

The saved model contains the trained weights and normalization parameters but does not contain Adam optimizer states.

## 11. Centralized vs. Federated Training

| Property              | Centralized            | Federated                           |
| --------------------- | ---------------------- | ----------------------------------- |
| Training script       | `train.py`             | `train_federated.py`                |
| CNN implementation    | NumPy                  | NumPy                               |
| CNN architecture      | Configurable           | Configurable                        |
| Dataset organization  | Combined dataset       | Independent client datasets         |
| Normalization         | Centralized statistics | Aggregated client statistics        |
| Optimizer             | Adam                   | Local Adam                          |
| Parameter update      | Every mini-batch       | Local training and global averaging |
| Communication rounds  | Not applicable         | Configurable                        |
| Client drift analysis | No                     | Yes                                 |

For a strict comparison between centralized and federated learning, both approaches should use identical per-player training, validation and test splits.

The current centralized script splits the combined dataset, whereas the federated script splits each player's dataset independently. Therefore, their default dataset splits are not necessarily identical.

## 12. Troubleshooting

### ModuleNotFoundError: data_collection

Check that the project root is added to the Python import path before importing `IMUDataLoader`.

```
import sys
from pathlib import Path

CNN_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = CNN_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
```

### Data Directory Not Found

Ensure the raw dataset exists at:

```
RacketAI/data/raw/
```

Use an absolute path:

```
DATA_DIR = PROJECT_ROOT / "data" / "raw"
```

### Player Not Found

Check the available player names printed by `IMUDataLoader` and update `SELECTED_PLAYERS` accordingly.

Player names are case-sensitive.

### Stratified Splitting Error

A player may have insufficient recordings for one or more stroke classes.

Check the class distribution and collect additional recordings if necessary.

### Unexpected Argument: validation_data

Ensure that `Sequential.fit()` supports:

```
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_data=(X_val, y_val)
)
```

### Unexpected Argument: l2_reg

Ensure that the `Dense`, `Conv1D` and base `Layer` implementations support the L2 regularization interface.

### Training Loss Becomes NaN

Check the following:

- Input data contains no NaN or infinite values.
- Normalization standard deviations are not zero.
- Learning rate is appropriate.
- Softmax uses numerically stable exponential calculations.
- Cross-entropy avoids taking the logarithm of zero.
- Forward and backward propagation dimensions are consistent.

## 13. Current Limitations

- Federated learning is simulated on a single computer.
- Actual Bluetooth communication is not implemented.
- On-device CNN training is not implemented yet.
- Dropout and spatial dropout are not fully integrated.
- The framework supports sequential CNN architectures rather than arbitrary computational graphs.
- Adam states are reset in each federated communication round.
- The default evaluation measures performance on participating players, not unseen-player generalization.
- Exact numerical equivalence with TensorFlow requires matching initialization, dataset splits, batch order, optimizer settings and numerical precision.

## 14. Future Development

- Numerical gradient checking for all trainable layers.
- Forward and backward propagation verification against TensorFlow.
- Hyperparameter grid search.
- Cross-player generalization testing.
- Persistent local optimizer states in federated learning.
- Continual learning and player-specific personalization.
- C/C++ implementation of CNN operations.
- Embedded memory and computational complexity optimization.
- Bluetooth-based model parameter exchange.
- On-device training on Arduino Nano 33 BLE Sense.

## 15. Quick Start

Activate the existing virtual environment, install dependencies and run the training scripts from the project root.

**Install dependencies:**

```
python -m pip install numpy pandas scikit-learn matplotlib
```

**Centralized training:**

```
python Verifying/PythonCNN/train.py
```

**Federated training:**

```
python Verifying/PythonCNN/train_federated.py
```

**View results:**

```
results/PythonCNN/
results/PythonCNN_Federated/
```

The primary objective of this framework is to verify CNN mathematical operations and federated learning algorithms independently of high-level deep learning frameworks before deploying them on resource-constrained embedded devices.

Save this as:

```
RacketAI/Verifying/PythonCNN/README.md
```

The documentation assumes you have applied the project-path modifications to `train.py` and the previously discussed regularization and validation updates to `Sequential`. The commands and module interfaces are based on our implementation above; they have not been tested against your local repository.