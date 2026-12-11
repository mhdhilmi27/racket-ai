"""Protocol regression tests; no Arduino connection required."""

import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arduino_client import ArduinoClient, PREDICT_BATCH
from evaluate_arduino import evaluate


class PredictionTests(unittest.TestCase):
    def test_prediction_packet_and_records(self):
        client = ArduinoClient.__new__(ArduinoClient)
        client.batch_id = 0
        client.send_packet = Mock(return_value=123)
        client.receive_response = Mock(side_effect=[
            "BATCH_OK,1,2,123,100,20,30,0.2,0.1,0.3,0.5,0",
            "PREDICTION,1,0,0,0,0.7,0.1,0.1,0.1",
            "PREDICTION,1,1,1,2,0.1,0.2,0.6,0.1",
        ])
        result = client.predict_batch(np.zeros((2, 200, 6)), np.array([0, 1]))
        self.assertEqual(client.send_packet.call_args.kwargs["command"], PREDICT_BATCH)
        self.assertEqual(result["predictions"][1]["predicted_id"], 2)
        self.assertEqual(result["predictions"][1]["probabilities"][2], 0.6)
        self.assertEqual(client.receive_response.call_count, 3)

    def test_rejects_mismatched_or_invalid_predictions(self):
        for line in (
            "PREDICTION,2,0,0,0,0.7,0.1,0.1,0.1",  # Wrong batch
            "PREDICTION,1,1,0,0,0.7,0.1,0.1,0.1",  # Wrong sample
            "PREDICTION,1,0,1,0,0.7,0.1,0.1,0.1",  # Wrong actual label
            "PREDICTION,1,0,0,1,0.7,0.1,0.1,0.1",  # Wrong argmax
            "PREDICTION,1,0,0,0,nan,0.1,0.1,0.1",
            "PREDICTION,1,0,0,0,0.7,0.7,0.1,0.1",  # Sum is not one
        ):
            with self.subTest(line=line):
                client = ArduinoClient.__new__(ArduinoClient)
                client.batch_id = 1
                client.receive_response = Mock(return_value=line)
                with self.assertRaises(RuntimeError):
                    client.read_predictions([0])

    def test_evaluation_displays_classes_and_weights_uneven_batches(self):
        weights = np.zeros(1148, dtype=np.float32)
        device = Mock()
        device.get_weights.return_value = weights.copy()

        def predict(samples, labels):
            correct = len(labels) == 8
            return dict(
                optimizer_step=0, compute_time_ms=1,
                ce_loss=0.1, reg_loss=0.2, total_loss=0.3,
                accuracy=float(correct), predictions=[
                    dict(actual_id=0, predicted_id=0 if correct else 1,
                         probabilities=[0.7, 0.1, 0.1, 0.1] if correct
                         else [0.1, 0.7, 0.1, 0.1]) for _ in labels
                ],
            )

        device.predict_batch.side_effect = predict
        with contextlib.redirect_stdout(io.StringIO()) as output:
            summary = evaluate(device, weights, np.zeros(6), np.ones(6),
                               np.zeros((11, 200, 6)), np.zeros(11, dtype=np.uint8))
        self.assertAlmostEqual(summary["accuracy"], 8 / 11)
        self.assertEqual(len(summary["predictions"]), 11)
        self.assertEqual(summary["predictions"][-1]["sample"], 11)
        self.assertEqual(summary["predictions"][-1]["predicted_class"], "backhand")
        self.assertIn("Probability: 70.00%", output.getvalue())
        device.train_batch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
