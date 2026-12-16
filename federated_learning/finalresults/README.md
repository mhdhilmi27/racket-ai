# Final results: 1-player training vs 2- and 3-player federated learning

This folder collects the final runs used for the report. Every run uses
**z-score normalization computed from its own training data**:

- **1-player (1p)**: the mean/variance of that player's training split.
- **Federated (2p / 3p)**: the global mean/variance, aggregated (sample-weighted)
  across the participating players' training splits (`export_data.py --mode federated`).
  Every client uses the same values.

Older runs that used per-player normalization in FL (`fl3_50_epochs`,
`alen_hilmi_50_epochs`) are left out on purpose.

These are copies. The originals remain in `training/results/` and `inference/results/`.
They were renamed here for clarity. `metadata.json` and `summary.json` inside each
folder are unchanged, so they still show the original run ID and paths (see the table below).

## Common setup

| Item | Value |
|---|---|
| Hardware | Arduino Nano 33 BLE Sense (one board per participant) |
| Model | 1D CNN, 1,148 parameters, identical initial weights (seed 42) |
| Optimizer | Adam, lr 0.001, L2 0.001, batch size 8 |
| Epochs | 50 |
| FL | FedAvg over BLE after **every** local epoch (50 rounds), weighted by training samples |
| 1p training | `training/train_arduino.py` over USB, no BLE |
| Test players | Each player's X_test. `player_YunzheChen` (51 windows) is never used in any training, so it is the **common unseen test player** for all models. alen, hilmi and ning are unseen for the models they did not train. |

## Folder map

| Folder | Players | Original run ID | Boards / ports |
|---|---|---|---|
| `training/1p_alen` | alen | `single_alen_50_epochs` | COM4 |
| `training/1p_hilmi` | hilmi | `single_hilmi_50_epochs` | COM5 |
| `training/1p_ning` | ning | `single_ning_50_epochs` | COM6 |
| `training/2p_fl_alen_hilmi` | client_0 alen, client_1 hilmi | `fl2_globalnorm_50_epochs` | RacketFL_01, RacketFL_02 |
| `training/2p_fl_alen_ning` | client_0 alen, client_1 ning | `fl2_alen_ning_globalnorm_50_epochs` | RacketFL_01, RacketFL_03 |
| `training/2p_fl_hilmi_ning` | client_0 hilmi, client_1 ning | `fl2_hilmi_ning_globalnorm_50_epochs` | RacketFL_02, RacketFL_03 |
| `training/3p_fl_alen_hilmi_ning` | client_0 alen, client_1 hilmi, client_2 ning | `fl3_globalnorm_50_epochs` | RacketFL_01, 02, 03 |

`inference/<model>__test_<player>/` holds `predictions.csv` (per-window prediction
and class probabilities) and `summary.json` (accuracy and confusion matrix). It tests
the model in `training/<model>` on that player's X_test. Every model is tested on every
player it was **not** trained on: YunzheChen for all models, plus the other
training players for the 1p and 2p models.

Files inside a training folder:

- 1p (`on_device/`): `arduino_trained_weights.bin` = final weights (same as
  `trained_model/weights.bin`), `mean.bin`, `variance.bin`, `arduino_history.csv`
  (per epoch), `arduino_batch_history.csv` (per batch, including timing),
  `arduino_test_results.csv`.
- FL: `coordinator/global_weights.bin` = final global model,
  `coordinator/global_weights_round_XXXX.npy` = model after each round,
  `coordinator/aggregation_history.csv` = samples and BLE sync time per round,
  `client_N/` = that player's history, test results and `mean.bin`/`variance.bin`.

## Results overview

1. **Common unseen test player (YunzheChen)**: all 7 models are tested on the same
   data, so this is the fairest single comparison of 1p vs 2p FL vs 3p FL.
2. **All unseen players (cross-player)**: each 1p and 2p model is also tested on the
   training players it did not see. This shows the FL gain is not specific to YunzheChen.
3. **Participants' own held-out test splits**: how well each model serves the players it was trained on.

## 1. Common unseen test player: YunzheChen (51 test windows)

| Model | Training players | Accuracy | Forehand /14 | Backhand /11 | Overhead /13 | Idle /13 |
|---|---|---|---|---|---|---|
| 1p | alen | 27/51 = 52.9% | 14 | 1 | 4 | 8 |
| 1p | hilmi | 34/51 = 66.7% | 10 | 0 | 12 | 12 |
| 1p | ning | 30/51 = 58.8% | 14 | 2 | 2 | 12 |
| **1p mean ± SD** | | **59.5% ± 6.9** | | | | |
| 2p FL | alen + hilmi | 43/51 = 84.3% | 14 | 5 | 12 | 12 |
| 2p FL | alen + ning | 44/51 = 86.3% | 14 | 10 | 8 | 12 |
| 2p FL | hilmi + ning | 37/51 = 72.5% | 13 | 3 | 10 | 11 |
| **2p FL mean ± SD** | | **81.0% ± 7.4** | | | | |
| **3p FL** | alen + hilmi + ning | **42/51 = 82.4%** | 14 | 7 | 10 | 11 |

Class columns show correct predictions per class. SD is the sample standard deviation across models.

## 2. All unseen players: cross-player results (model × test player)

Rows are models and columns are test players (X_test of each player).
**Bold** = unseen player (not used in training; from `inference/`).
*(seen)* = a training participant's own held-out 20% test split, measured at the end
of training (see section 3).

| Model | alen (34) | hilmi (40) | ning (40) | YunzheChen (51) | Mean over unseen players |
|---|---|---|---|---|---|
| 1p alen | 100% *(seen)* | **40.0%** (16) | **52.5%** (21) | **52.9%** (27) | 48.5% |
| 1p hilmi | **73.5%** (25) | 97.5% *(seen)* | **60.0%** (24) | **66.7%** (34) | 66.7% |
| 1p ning | **79.4%** (27) | **37.5%** (15) | 100% *(seen)* | **58.8%** (30) | 58.6% |
| 2p FL alen + hilmi | 100% *(seen)* | 100% *(seen)* | **82.5%** (33) | **84.3%** (43) | 83.4% |
| 2p FL alen + ning | 100% *(seen)* | **55.0%** (22) | 100% *(seen)* | **86.3%** (44) | 70.6% |
| 2p FL hilmi + ning | **91.2%** (31) | 100% *(seen)* | 100% *(seen)* | **72.5%** (37) | 81.9% |
| 3p FL alen + hilmi + ning | 100% *(seen)* | 100% *(seen)* | 97.5% *(seen)* | **82.4%** (42) | 82.4% |


**FL model vs. its own participants trained alone, on the same unseen player:**

| Unseen test player | 1p models of the two participants | 2p FL model of the same two participants |
|---|---|---|
| ning | alen 52.5%, hilmi 60.0% | alen + hilmi **82.5%** |
| hilmi | alen 40.0%, ning 37.5% | alen + ning **55.0%** |
| alen | hilmi 73.5%, ning 79.4% | hilmi + ning **91.2%** |
| YunzheChen | alen 52.9%, hilmi 66.7% | alen + hilmi **84.3%** |
| YunzheChen | alen 52.9%, ning 58.8% | alen + ning **86.3%** |
| YunzheChen | hilmi 66.7%, ning 58.8% | hilmi + ning **72.5%** |

In all six cases the FL model beats both participants' single-player models.

## 3. Participants' own held-out test splits

Measured at the end of training on each participant's 20% test split (never used for training).

| Model | Test accuracy per participant | Training time |
|---|---|---|
| 1p alen | alen 100% (34/34) | 35 min |
| 1p hilmi | hilmi 97.5% (39/40) | 41 min |
| 1p ning | ning 100% (40/40) | 43 min |
| 2p FL alen + hilmi | alen 100%, hilmi 100% | 71 min |
| 2p FL alen + ning | alen 100%, ning 100% | 72 min |
| 2p FL hilmi + ning | hilmi 100%, ning 100% | 78 min |
| 3p FL alen + hilmi + ning | alen 100%, hilmi 100%, ning 97.5% | 79 min |

## Reproducing the inference

`run_inference.py` reads models from `training/results/<run-id>/`, so use the original run ID:

```bash
python federated_learning/inference/run_inference.py --run-id single_alen_50_epochs --model on_device --player player_YunzheChen
python federated_learning/inference/run_inference.py --run-id fl2_alen_ning_globalnorm_50_epochs --model coordinator --norm-from client_0 --player player_YunzheChen
python federated_learning/inference/run_inference.py --run-id fl2_alen_ning_globalnorm_50_epochs --model coordinator --norm-from client_0 --player hilmi
```