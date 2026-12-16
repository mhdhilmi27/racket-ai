"""Saved-model compatibility checks; no Arduino connection required."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from federated_learning.inference import run_inference as inference
from federated_learning.training import train_arduino as training


class ModelLoadingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results = Path(directory.name)
        patcher = patch.object(inference, "RESULTS_DIR", self.results)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.weights = np.linspace(-1, 1, inference.NUM_PARAMS, dtype="<f4")
        self.mean = np.arange(inference.INPUT_CHANNELS, dtype="<f4")
        self.variance = self.mean + 1

    def write_normalization(self, directory):
        self.mean.tofile(directory / "mean.bin")
        self.variance.tofile(directory / "variance.bin")

    def assert_bundle(self, loaded):
        for actual, expected in zip(loaded[:3], (self.weights, self.mean, self.variance)):
            np.testing.assert_array_equal(actual, expected)

    def test_solo_export_loads_through_shared_format(self):
        participant = self.results / "solo" / "on_device"
        with redirect_stdout(StringIO()):
            training.export_trained_model(
                participant, self.weights, self.mean, self.variance,
                np.sqrt(self.variance), optimizer_step=1,
            )
        loaded = inference.load_model("solo", "on_device", None)
        self.assert_bundle(loaded)
        self.assertEqual(loaded[3], participant / "global_weights.bin")
        self.assertEqual(
            loaded[3].read_bytes(),
            (participant / "trained_model" / "weights.bin").read_bytes(),
        )

    def test_old_solo_uses_normalization_beside_weights(self):
        participant = self.results / "old_solo" / "on_device"
        bundle = participant / "trained_model"
        bundle.mkdir(parents=True)
        self.weights.tofile(bundle / "weights.bin")
        self.write_normalization(bundle)
        # A conflicting parent profile must not replace the deployment bundle's profile.
        np.zeros_like(self.mean).tofile(participant / "mean.bin")
        np.zeros_like(self.variance).tofile(participant / "variance.bin")
        loaded = inference.load_model("old_solo", "on_device", None)
        self.assert_bundle(loaded)
        self.assertEqual(loaded[4], bundle)

    def test_federated_client_and_coordinator_remain_supported(self):
        client = self.results / "fl" / "client_0"
        coordinator = self.results / "fl" / "coordinator"
        client.mkdir(parents=True)
        coordinator.mkdir()
        self.write_normalization(client)
        for folder in (client, coordinator):
            self.weights.tofile(folder / "global_weights.bin")
        self.assert_bundle(inference.load_model("fl", "client_0", None))
        self.assert_bundle(inference.load_model("fl", "coordinator", "client_0"))
        with self.assertRaisesRegex(ValueError, "add --norm-from"):
            inference.load_model("fl", "coordinator", None)

    def test_incomplete_run_never_loads_initial_weights(self):
        participant = self.results / "incomplete" / "on_device"
        participant.mkdir(parents=True)
        self.weights.tofile(participant / "initial_weights.bin")
        self.write_normalization(participant)
        with self.assertRaisesRegex(ValueError, "No trained weights"):
            inference.load_model("incomplete", "on_device", None)

    def test_missing_variance_is_reported_as_invalid_bundle(self):
        participant = self.results / "missing_norm" / "client_0"
        participant.mkdir(parents=True)
        self.weights.tofile(participant / "global_weights.bin")
        self.mean.tofile(participant / "mean.bin")
        with self.assertRaisesRegex(ValueError, "No mean.bin/variance.bin"):
            inference.load_model("missing_norm", "client_0", None)


if __name__ == "__main__":
    unittest.main()
