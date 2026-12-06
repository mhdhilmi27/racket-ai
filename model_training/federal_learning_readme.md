# Federated Learning for IMU-Based Badminton Stroke Recognition

## 1. Introduction

This experiment investigates the effectiveness of Federated Learning (FL) for IMU-based badminton stroke recognition using TensorFlow/Keras.

The primary objective is to determine whether multiple players can collaboratively train a shared CNN model through Federated Averaging (FedAvg), without combining their raw training datasets for centralized model optimization.

Since different players may have different stroke patterns, movement characteristics, recording conditions and class distributions, a CNN trained exclusively on one player's data may generalize poorly to other players.

Federated learning is investigated as a potential solution to this problem.

The experiment also provides a reference implementation for future verification of the custom NumPy CNN framework and embedded federated learning on Arduino.

## 2. Experiment Objectives

The main objectives of this experiment are:

- Evaluate the classification performance of independently trained player-specific CNN models.
- Investigate the cross-player generalization capability of individual models.
- Determine whether federated learning improves classification performance compared with independent training.
- Investigate the influence of local training epochs and communication frequency.
- Analyze federated model convergence.
- Investigate the differences between client model update directions.
- Evaluate the effect of client-specific and shared normalization parameters.
- Establish a reference for future embedded federated learning implementations.

## 3. Experiment Methods

Three training methods are supported.

### 3.1 Independent Local Training

Each player trains an independent CNN using only their own training dataset.

Each model uses normalization parameters calculated from its own training data.

All independently trained models start from identical initial weights.

After training, each model is evaluated on the test datasets of all selected players.

```text
Player A dataset → Model A
Player B dataset → Model B
Player C dataset → Model C
Player D dataset → Model D
```

Cross-player evaluation:

```text
             Test datasets
             A    B    C    D

Model A      ✓    ✓    ✓    ✓
Model B      ✓    ✓    ✓    ✓
Model C      ✓    ✓    ✓    ✓
Model D      ✓    ✓    ✓    ✓
```

This experiment establishes two baseline measurements:

- **Own-player performance:** The model is trained and tested on different samples from the same player.
- **Cross-player performance:** The model is trained on one player and tested on another player.

During cross-player evaluation, normalization parameters from the trained model are used instead of those from the test player.

### 3.2 Independent Training with Global Normalization

This optional control experiment uses the same independent training procedure, but all players share globally aggregated normalization parameters.

Each model is still trained exclusively on its corresponding player's training dataset.

This experiment helps distinguish improvements caused by shared normalization from improvements caused by federated model aggregation.

Enable this experiment using:

```python
independent_global_norm_flag = True
```

### 3.3 Federated Learning

Each player represents an individual federated client.

A central server maintains a global CNN model and distributes its parameters to all participating clients.

Each client independently trains a local CNN using its own dataset. The locally trained parameters are subsequently aggregated into a new global model.

```text
                 Global CNN
                     |
             Distribute weights
                     |
       +------+------+------+------+
       |             |             |
    Client A      Client B      Other clients
       |             |             |
    Local CNN     Local CNN     Local CNN
    Training      Training      Training
       |             |             |
       +-------------+-------------+
                     |
                  FedAvg
                     |
             Updated global CNN
                     |
              Next training round
```

All clients participate in every communication round.

A fresh local optimizer is initialized at the beginning of each round.

## 4. Dataset

The experiment uses the existing `IMUDataLoader`:

```python
from data_collection.process_data import IMUDataLoader
```

Raw IMU recordings are loaded from:

```text
data/raw/
```

### 4.1 Input Dimensions

The default dataset configuration is:

```python
WINDOW_SIZE = 200
NUM_CHANNELS = 6
NUM_CLASSES = 4
MAX_SAMPLES = 2000
```

Each extracted IMU sample has the following dimensions:

```text
(200, 6)
```

The six channels represent:

| Channel | Description |
|---|---|
| ax | X-axis acceleration |
| ay | Y-axis acceleration |
| az | Z-axis acceleration |
| gx | X-axis angular velocity |
| gy | Y-axis angular velocity |
| gz | Z-axis angular velocity |

### 4.2 Classification Classes

| Label | Class |
|---:|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

### 4.3 Player Selection

The participating players can be configured using:

```python
selected_players = [
    "alen",
    "hilmi",
    "player_YunzheChen",
    "ning"
]
```

Each selected player is treated as an independent client.

### 4.4 Dataset Partitioning

Each player's dataset is independently divided into training, validation and test datasets.

| Dataset | Ratio |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Test | 20% |

Stratified sampling is used to preserve the class distribution as much as possible.

```python
RANDOM_STATE = 42

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2
```

The same dataset partitions are reused across independent and federated training experiments.

Training indices, validation indices, test indices and local normalization parameters are saved to support reproducibility.

## 5. Dataset Caching

To avoid repeatedly loading raw CSV files and extracting IMU windows, the processed dataset can be cached in:

```text
data/processed/federated_dataset.npz
```

The following flags control caching:

```python
load_npz_flag = True
save_npz_flag = True
```

| Flag | Description |
|---|---|
| `load_npz_flag` | Load an existing cached dataset |
| `save_npz_flag` | Save extracted windows to the cache |

The cached dataset contains player names, extracted IMU windows, class labels, window size and maximum sample settings.

The script checks whether the cached window size and maximum sample settings match the current configuration.

If new raw recordings are added, disable cache loading to regenerate the dataset:

```python
load_npz_flag = False
save_npz_flag = True
```

## 6. CNN Architecture

The CNN is constructed using the existing TensorFlow model builder:

```python
from model_training.cnn_model import build_cnn
```

The currently effective CNN configuration is:

```python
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
```

The configuration controls the convolutional layers, pooling operations, dense layer, regularization and learning rate.

An alternative configuration is:

```python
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

Only one configuration should be active at a time.

The script currently contains both configuration assignments. Python uses the second assignment, which overwrites the first one.

The CNN architecture is printed using:

```python
initial_model.summary()
```

## 7. Data Normalization

### 7.1 Local Z-Normalization

Each player calculates its channel-wise mean and variance using only its local training dataset.

The normalization operation is:

```text
X_normalized = (X - mean) / (std + epsilon)
```

The same normalization parameters are applied to the corresponding training, validation and test datasets.

The numerical stability constant is:

```python
EPSILON = 1e-8
```

Validation and test datasets are not used to calculate normalization parameters.

### 7.2 Federated Global Normalization

For federated training, all clients use a common set of normalization parameters.

Instead of combining raw IMU recordings, the server aggregates the statistical information calculated independently by each client.

The aggregation weight is:

```text
alpha_i = observations_i / total_observations
```

The global mean is:

```text
global_mean = Σ alpha_i × local_mean_i
```

Using the law of total variance, the global variance is:

```text
global_var = Σ alpha_i × [
    local_var_i
    + (local_mean_i - global_mean)²
]
```

The global standard deviation is:

```text
global_std = sqrt(global_var)
```

The aggregated variance accounts for both:

- Variation within individual client datasets.
- Differences between individual client means.

All federated clients subsequently normalize their data using the same global mean and standard deviation.

This ensures that all local CNN models operate within a common normalized feature space.

## 8. Federated Averaging

During each communication round, all clients receive the same global model parameters.

Each client performs local training for a predefined number of epochs.

The server aggregates the resulting local model parameters using sample-weighted averaging.

```text
global_weights = Σ (N_i / N_total) × local_weights_i
```

Where:

- `N_i` is the number of training samples on client `i`.
- `N_total` is the total number of training samples across all clients.
- `local_weights_i` contains the trained parameters of client `i`.

The aggregation applies to all model parameter tensors, including convolutional kernels, dense weights and biases.

The implementation is:

```python
def fedavg(local_weights, sample_counts):

    total_samples = sum(sample_counts)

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
```

## 9. Federated Learning Experiment Design

### 9.1 Training Budget

The total number of local training epochs per client is fixed across all experiments.

```python
BATCH_SIZE = 8

TOTAL_EPOCHS = 100

LOCAL_EPOCHS_LIST = [
    5, 10, 20
]

INDEPENDENT_EPOCHS = TOTAL_EPOCHS
```

The number of communication rounds is automatically calculated as:

```python
num_rounds = TOTAL_EPOCHS // local_epochs
```

### 9.2 Experiment Schedule

| Method | Local epochs per round | Communication rounds | Total epochs per client |
|---|---:|---:|---:|
| Independent | 100 | 0 | 100 |
| FedAvg_E5 | 5 | 20 | 100 |
| FedAvg_E10 | 10 | 10 | 100 |
| FedAvg_E20 | 20 | 5 | 100 |

Keeping the cumulative local epochs constant allows the influence of aggregation frequency to be investigated under the same per-client epoch budget.

A smaller number of local epochs results in more frequent communication and model aggregation.

A larger number of local epochs reduces communication requirements but may increase the divergence between local models.

### 9.3 Common Initial Weights

All independent models and federated configurations start from the same initial model parameters.

```python
tf.keras.utils.set_random_seed(RANDOM_STATE)

initial_model = build_cnn(config)

initial_weights = initial_model.get_weights()
```

This reduces the influence of different random initializations when comparing training methods.

Each federated experiment is restarted from these common initial weights.

## 10. Model Evaluation

### 10.1 Classification Metrics

The following metrics are calculated for each evaluated model:

| Metric | Description |
|---|---|
| Accuracy | Overall classification accuracy |
| Macro F1 | Mean F1 score across all four classes |
| Present-class F1 | Mean F1 across classes present in the evaluation dataset |
| Forehand F1 | F1 score for forehand strokes |
| Backhand F1 | F1 score for backhand strokes |
| Overhead F1 | F1 score for overhead strokes |
| Idle F1 | F1 score for idle samples |
| CE loss | Pure cross-entropy loss |
| Regularization loss | Model regularization penalty |
| Total loss | Cross-entropy plus regularization loss |

The present-class F1 metric is useful when individual players do not have recordings for every classification category.

### 10.2 Loss Decomposition

TensorFlow's model evaluation reports the total loss, including regularization.

The script separates the cross-entropy and regularization components:

```python
total_loss = float(evaluation["loss"])

reg_loss = (
    float(tf.add_n(model.losses).numpy())
    if model.losses
    else 0.0
)

ce_loss = total_loss - reg_loss
```

This allows classification convergence to be analyzed separately from the weight regularization penalty.

### 10.3 Global Model Evaluation

The global CNN is evaluated before federated training begins, at communication round zero.

After every aggregation round, the updated global CNN is evaluated on the training and validation datasets of all participating clients.

The following summary metrics are recorded:

- Sample-weighted training cross-entropy loss.
- Sample-weighted validation cross-entropy loss.
- Mean training accuracy across players.
- Mean validation accuracy across players.
- Mean training macro F1 across players.
- Mean validation macro F1 across players.

Cross-entropy losses are weighted by the corresponding dataset sizes, while classification metrics give equal importance to every player.

## 11. Client Model Update Analysis

In addition to classification performance, the experiment investigates how local CNN models evolve during federated training.

### 11.1 Local Model Drift

Local model drift is the Euclidean distance between a locally trained model and the global model before aggregation.

```text
local_drift_i = ||local_weights_i - global_weights||₂
```

The mean local drift is calculated across all participating clients.

A large local drift indicates that a client has significantly modified the received global parameters during local training.

### 11.2 Global Model Update

The global model update is the Euclidean distance between consecutive global models.

```text
global_update = ||global_weights_new - global_weights_old||₂
```

This metric describes how much the global model changes after each communication round.

### 11.3 Client Update Cosine Similarity

The update vector of client `i` is:

```text
delta_i = local_weights_i - global_weights
```

The cosine similarity between two client updates is:

```text
cosine(i, j) =
    dot(delta_i, delta_j)
    / (norm(delta_i) × norm(delta_j))
```

The mean pairwise cosine similarity is recorded for every communication round.

| Cosine similarity | Interpretation |
|---|---|
| Close to +1 | Client updates have similar directions |
| Close to 0 | Client updates are approximately orthogonal |
| Negative | Client updates partially oppose each other |
| Close to -1 | Client updates have opposite directions |

These metrics help investigate client heterogeneity and the influence of local training epochs on federated convergence.

A small global update combined with large local drift may indicate that different client updates are partially cancelling each other during aggregation.

## 12. Federated Learning Gain

The federated model is compared against independently trained models using three performance references:

1. Own-player independent model performance.
2. Mean cross-player independent model performance.
3. Federated global model performance.

### Accuracy Gain

```text
accuracy_gain =
    federated_accuracy - own_player_accuracy
```

```text
cross_accuracy_gain =
    federated_accuracy - mean_cross_player_accuracy
```

### F1 Gain

```text
f1_gain =
    federated_f1 - own_player_f1
```

### Cross-Entropy Reduction

```text
ce_reduction =
    own_player_ce - federated_ce
```

Positive gains indicate an improvement over the corresponding baseline.

This comparison makes it possible to investigate whether federated learning improves cross-player robustness and whether such improvements come at the cost of player-specific classification performance.

## 13. Experiment Configuration Flags

The experiment can be controlled through the flags defined at the beginning of the script.

```python
load_npz_flag = True
save_npz_flag = True

independent_training_flag = True
federated_training_flag = True

independent_global_norm_flag = False

save_results_flag = True
save_models_flag = True
plot_flag = True
```

| Flag | Function |
|---|---|
| `load_npz_flag` | Load cached IMU windows |
| `save_npz_flag` | Save processed dataset |
| `independent_training_flag` | Run independent local training |
| `federated_training_flag` | Run FedAvg experiments |
| `independent_global_norm_flag` | Run the independent global-normalization control experiment |
| `save_results_flag` | Save experiment settings, metrics, histories and figures |
| `save_models_flag` | Save trained Keras models |
| `plot_flag` | Generate result visualizations |

### Run Independent Training Only

```python
independent_training_flag = True
federated_training_flag = False
independent_global_norm_flag = False
```

### Run Federated Learning Only

```python
independent_training_flag = False
federated_training_flag = True
independent_global_norm_flag = False
```

### Run All Comparison Experiments

```python
independent_training_flag = True
federated_training_flag = True
independent_global_norm_flag = True
```

## 14. How to Run

### 14.1 Install Dependencies

Activate the existing project virtual environment and install the required packages:

```bash
python -m pip install numpy pandas tensorflow scikit-learn matplotlib
```

### 14.2 Project Structure

The script expects to be placed one directory below the project root.

For example, save it as `federated_learning.py` inside `model_training/`:

```text
RacketAI/
├── data/
│   ├── raw/
│   └── processed/
├── data_collection/
│   └── process_data.py
├── model_training/
│   ├── cnn_model.py
│   └── federated_learning.py
└── results/
    └── federated/
```

The project root is automatically determined using:

```python
ROOT_DIR = Path(__file__).resolve().parents[1]
```

### 14.3 Run the Experiment

From the project root:

```bash
python model_training/federated_learning.py
```

Use the actual script filename if it differs from this example.

Before execution, configure the selected players, CNN architecture, experiment flags and local epoch settings.

The script automatically creates the required processed-data and result directories.

## 15. Experiment Outputs

Every experiment execution creates a timestamped output directory:

```text
results/federated/YYYYMMDD_HHMMSS/
```

This prevents normal successive experiment executions from overwriting previous results.

### 15.1 Reproducibility Files

| File | Description |
|---|---|
| `experiment_config.json` | Complete saved experiment configuration |
| `dataset_partitions.npz` | Per-player dataset indices and normalization statistics |
| `initial_weights.npz` | Common initial CNN parameters |
| `global_normalization.npz` | Aggregated normalization parameters |

### 15.2 Performance Results

| File | Description |
|---|---|
| `independent_results.csv` | Independent model evaluation results |
| `independent_globalnorm_results.csv` | Optional global-normalization control results |
| `all_results.csv` | Combined evaluation results |
| `accuracy_matrix.csv` | Cross-player accuracy comparison |
| `macro_f1_matrix.csv` | Cross-player macro F1 comparison |
| `present_class_f1_matrix.csv` | Present-class F1 comparison |
| `ce_loss_matrix.csv` | Cross-entropy loss comparison |
| `total_loss_matrix.csv` | Total loss comparison |
| `reg_loss_matrix.csv` | Regularization loss comparison |
| `forehand_f1_matrix.csv` | Forehand classification performance |
| `backhand_f1_matrix.csv` | Backhand classification performance |
| `overhead_f1_matrix.csv` | Overhead classification performance |
| `idle_f1_matrix.csv` | Idle classification performance |
| `federated_gain.csv` | Per-player federated learning gains |
| `mean_federated_gain.csv` | Mean federated learning gains |
| `federated_summary.csv` | Summary of federated configurations |

Files are generated according to the enabled experiment and saving flags.

### 15.3 Federated Training Histories

Each federated configuration generates separate history files.

For example:

```text
FedAvg_E5_test_results.csv
FedAvg_E5_round_history.csv
FedAvg_E5_client_history.csv
FedAvg_E5_summary_history.csv
```

The combined histories are saved as:

```text
all_round_history.csv
all_client_history.csv
all_summary_history.csv
```

These files distinguish between:

- Local model performance before aggregation.
- Global model performance after aggregation.
- Per-player classification performance.
- Overall federated convergence.
- Model parameter distances and update similarity.

### 15.4 Saved Models

Independent models are saved separately for each player.

```text
Independent_alen.keras
Independent_alen_normalization.npz

Independent_hilmi.keras
Independent_hilmi_normalization.npz
```

Federated global models are saved for each local epoch configuration:

```text
FedAvg_E5.keras
FedAvg_E5_normalization.npz

FedAvg_E10.keras
FedAvg_E10_normalization.npz

FedAvg_E20.keras
FedAvg_E20_normalization.npz
```

Each normalization archive contains the corresponding mean, standard deviation and epsilon.

## 16. Visualization

All generated figures are saved in:

```text
results/federated/YYYYMMDD_HHMMSS/figures/
```

The experiment produces several categories of visualizations.

### 16.1 Cross-Player Comparison Matrices

Heatmaps compare independently trained models and federated models across all selected players.

The rows represent trained models, while the columns represent test players.

The final column reports the mean performance across players.

### 16.2 Independent Training Curves

Training and validation loss and accuracy curves are generated for independently trained models.

### 16.3 Federated Convergence

Federated convergence is plotted against cumulative local training epochs rather than communication rounds.

This allows different local epoch configurations to be compared using the same training budget.

The convergence figures include:

- Weighted training cross-entropy loss.
- Weighted validation cross-entropy loss.
- Mean training and validation accuracy.
- Mean training and validation macro F1.
- Mean local weight distance.
- Global weight distance.
- Mean client update cosine similarity.

### 16.4 Individual Player Convergence

The convergence behavior of the global model is visualized separately for each player.

This helps identify whether the federated model benefits all clients equally or whether certain clients experience lower classification performance.

### 16.5 Final Performance versus Local Epochs

Final classification accuracy, macro F1 and cross-entropy loss are plotted against the number of local epochs per communication round.

Independent own-player and cross-player performance are included as reference baselines when available.

## 17. Selection of Federated Configuration

The script summarizes the final performance of every federated configuration.

The best configuration is selected primarily using the final mean validation macro F1 score.

If two configurations have the same validation F1, the configuration with lower validation cross-entropy loss is preferred.

```python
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
```

Test performance is reported separately and is not used as the configuration-ranking criterion.

## 18. Experimental Considerations

The experiment is designed to provide a controlled comparison between independent training and federated learning.

The following conditions are maintained across training methods:

- Identical CNN architecture.
- Identical initial model weights.
- Identical per-player dataset partitions.
- Identical batch size.
- Identical configured learning rate.
- Identical cumulative local epoch budget.

However, independent training uses a continuous optimizer state, while federated training resets the local optimizer at every communication round.

Consequently, changing the local epoch setting also changes the optimizer reset frequency.

The optional independent global-normalization experiment is recommended when investigating whether performance improvements originate from federated model aggregation or shared normalization.

## 19. Current Limitations

- Federated clients and the server are simulated on a single computer.
- Actual Bluetooth communication is not implemented.
- All selected clients participate in every communication round.
- Local optimizer states are reset after each round.
- Only a single configured CNN architecture is evaluated per execution.
- No differential privacy or secure aggregation mechanism is implemented.
- Federated test evaluation uses held-out samples from participating players rather than entirely unseen players.
- Equal cumulative epochs do not necessarily imply identical numbers of optimizer updates across clients.
- Cached data must be regenerated when the underlying raw dataset changes.

The experiment verifies the federated learning algorithm and its classification performance rather than providing a complete distributed deployment system.

## 20. Future Development

The TensorFlow implementation provides a reference for subsequent development:

- Verification against the custom NumPy CNN framework.
- Manual forward and backward propagation.
- Comparison of TensorFlow and custom CNN gradients.
- C/C++ implementation of CNN operations.
- Embedded local training and inference.
- Bluetooth-based model parameter exchange.
- Server-side federated averaging.
- Continual learning for new players.
- Player-specific model personalization.
- Evaluation on resource-constrained embedded devices.

The long-term objective is to implement collaborative badminton stroke recognition in which individual embedded devices can perform local model training and exchange trained model parameters with a central aggregation server.