# Federated model inference

This directory is reserved for the future inference workflow. No inference script
has been implemented here yet. Save future prediction reports under `results/`.

Completed models are in `../models/<run_id>/`. Each `client_<id>/` bundle includes
`global_weights.bin`, that player's `mean.bin` and `variance.bin`, and `metadata.json`
with class order and input dimensions. Use a completed bundle's normalization when
loading its weights. `coordinator/` contains the averaged weights without a shared
normalization profile.

Historical models are in `../models/legacy_before_reorganization/client_0/`;
their original player and run date are unknown.
