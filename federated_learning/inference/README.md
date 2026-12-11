# Federated model inference

`run_inference.py` tests a trained model **on the Arduino** with one player's held-out
`X_test`. Flash `Embed/ArduinoCNN` first (it needs the `PREDICT` command), then:

```bash
python federated_learning/inference/run_inference.py                      # list runs, models, players
python federated_learning/inference/run_inference.py --run-id run_01 --model client_0 --player ning
python federated_learning/inference/run_inference.py --run-id run_01 --model coordinator --norm-from client_0 --player ning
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

The historical model is `../training/results/legacy_before_reorganization/client_0/arduino_trained_weights.bin`
(with `mean.bin` and `variance.bin` next to it); its original player and run date are unknown.
