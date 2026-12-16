# Federated and solo model inference

## Live sensor output

`live_inference.py` displays only the readable `Stroke: ...` lines from the model
already running on the Arduino. It hides `LIVE,...`, `STROKE,...`, and startup
diagnostics without changing the firmware or uploading a model.

Close Serial Monitor, `screen`, and other programs using the serial port, then run:

```bash
python federated_learning/inference/live_inference.py
python federated_learning/inference/live_inference.py --port /dev/cu.usbmodem1101
```

The first command auto-detects one Arduino; use `--port` when multiple boards are
connected. Enter live inference using the Shield button (purple LED: triple-click
to white). The terminal stays quiet until a readable prediction arrives, including
idle predictions. Press **Ctrl+C** to exit and release the port.

## Recorded test data

`run_inference.py` tests a trained model **on the Arduino** with one player's held-out
`X_test`. Flash `Embed/ArduinoCNN` first (it needs the `PREDICT` command), then:

```bash
python federated_learning/inference/run_inference.py                      # list runs, models, players
python federated_learning/inference/run_inference.py --run-id run_01 --model client_0 --player ning
python federated_learning/inference/run_inference.py --run-id run_01 --model coordinator --norm-from client_0 --player ning
python federated_learning/inference/run_inference.py --run-id <solo_run_id> --model on_device --player alen
```

The PC sends the model's weights, mean and variance, then the player's raw `X_test`; the
Arduino normalizes, predicts and returns each sample's class probabilities. The terminal
shows actual vs predicted with probability, accuracy and a confusion matrix. Each run is
saved (never overwritten) to `results/<run_id>__<model>__<player>__<UTC time>/` as
`predictions.csv` and `summary.json`; use `--no-save` to only print.

Completed models are in `../training/results/<run_id>/`. Each `client_<id>/` folder includes
`global_weights.bin`, that player's `mean.bin` and `variance.bin`, and `metadata.json`
with class order and input dimensions. Use a completed bundle's normalization when
loading its weights. `coordinator/` contains the averaged weights without a shared
normalization profile.

Solo training (`training/train_arduino.py`) writes the same `global_weights.bin`,
`mean.bin`, and `variance.bin` bundle under `on_device/`. Select it with
`--model on_device`; no `--norm-from` or file renaming is needed. The existing
`on_device/trained_model/` deployment bundle is also preserved. Older solo runs
are supported directly through `trained_model/weights.bin` and the normalization
files beside it, so retraining is unnecessary.

Use the run ID printed by the training script. A solo run has no coordinator;
an interrupted federated run may have a coordinator folder but no final weights.
Keep the Arduino in on-device learning mode (purple LED) and close Serial Monitor
before running inference.

The historical model is `../training/results/legacy_before_reorganization/client_0/arduino_trained_weights.bin`
(with `mean.bin` and `variance.bin` next to it); its original player and run date are unknown.
