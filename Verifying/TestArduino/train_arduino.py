from pathlib import Path
import time

import numpy as np
import pandas as pd

from arduino_client import ArduinoClient


# ============================================================
# 1. Experiment configuration
# ============================================================

PORT = None                     # Automatically detect Arduino

BATCH_SIZE = 8

EPOCHS = 100                      # Start with one epoch

RANDOM_STATE = 42

WINDOW_SIZE = 200
INPUT_CHANNELS = 6
NUM_CLASSES = 4
NUM_PARAMS = 1148

SHUFFLE_DATA = True

INITIAL_VALIDATION = True

SAVE_CHECKPOINT = True

PRINT_BATCH_PROGRESS = True


# ============================================================
# 2. Directory configuration
# ============================================================

TEST_DIR = Path(__file__).resolve().parent

DATA_DIR = TEST_DIR.parent / "TestC" / "test_data"

RESULT_DIR = TEST_DIR / "results"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

rng = np.random.default_rng(RANDOM_STATE)


# ============================================================
# 3. Load dataset
# ============================================================

def load_dataset(name):

    # Raw IMU data: (N, 200, 6)
    X = np.fromfile(
        DATA_DIR / f"X_{name}_raw.bin",
        dtype="<f4"
    ).reshape(
        -1,
        WINDOW_SIZE,
        INPUT_CHANNELS
    )

    # Labels: (N,)
    y = np.fromfile(
        DATA_DIR / f"y_{name}.bin",
        dtype=np.uint8
    )

    # Validate dataset
    assert len(X) == len(y)

    assert len(y) > 0

    assert np.all(np.isfinite(X))

    assert np.all(y < NUM_CLASSES)

    print(
        f"{name:5s} | "
        f"X: {X.shape} | "
        f"y: {y.shape}"
    )

    return X, y


# ============================================================
# 4. Load model initialization parameters
# ============================================================

def load_initialization():

    # Initial model parameters: (1148,)
    weights = np.fromfile(
        DATA_DIR / "initial_weights.bin",
        dtype="<f4"
    )

    # Channel-wise mean: (6,)
    mean = np.fromfile(
        DATA_DIR / "mean.bin",
        dtype="<f4"
    )

    # Channel-wise variance: (6,)
    variance = np.fromfile(
        DATA_DIR / "variance.bin",
        dtype="<f4"
    )

    assert weights.size == NUM_PARAMS

    assert mean.size == INPUT_CHANNELS

    assert variance.size == INPUT_CHANNELS

    assert np.all(np.isfinite(weights))

    assert np.all(np.isfinite(mean))

    assert np.all(np.isfinite(variance))

    assert np.all(variance >= 0)

    return weights, mean, variance


# ============================================================
# 5. Execute one epoch on Arduino
# ============================================================

def run_epoch(
    device,
    X,
    y,
    expected_step,
    training=False,
    shuffle=False
):

    N = len(y)

    indices = np.arange(N)

    if shuffle:
        rng.shuffle(indices)

    total_batches = (
        N + BATCH_SIZE - 1
    ) // BATCH_SIZE


    # --------------------------------------------------------
    # 5.1 Metric accumulators
    # --------------------------------------------------------

    metric_sums = {
        "ce_loss": 0.0,
        "reg_loss": 0.0,
        "total_loss": 0.0,
        "accuracy": 0.0
    }

    time_sums = {
        "receive_time_ms": 0.0,
        "normalization_time_ms": 0.0,
        "compute_time_ms": 0.0,
        "round_trip_time_ms": 0.0
    }

    batch_history = []

    num_samples = 0

    num_batches = 0

    epoch_start = time.perf_counter()


    # --------------------------------------------------------
    # 5.2 Sequential batch processing
    # --------------------------------------------------------

    for start in range(0, N, BATCH_SIZE):

        batch_indices = indices[
            start:start + BATCH_SIZE
        ]

        # Raw IMU data: (B, 200, 6)
        X_batch = X[batch_indices]

        # Labels: (B,)
        y_batch = y[batch_indices]

        # Actual batch size
        # The final batch may contain fewer than 8 samples
        B = len(y_batch)


        # ----------------------------------------------------
        # 5.3 Execute CNN on Arduino
        # ----------------------------------------------------

        if training:

            result = device.train_batch(
                X_batch,
                y_batch
            )

            expected_step += 1

        else:

            result = device.evaluate_batch(
                X_batch,
                y_batch
            )


        # ----------------------------------------------------
        # 5.4 Verify optimizer state
        #
        # Training: one Adam update per batch
        # Evaluation: no Adam update
        # ----------------------------------------------------

        actual_step = result["optimizer_step"]

        if actual_step != expected_step:

            raise RuntimeError(
                "Optimizer step mismatch: "
                f"expected {expected_step}, "
                f"received {actual_step}"
            )


        # ----------------------------------------------------
        # 5.5 Accumulate sample-weighted metrics
        # ----------------------------------------------------

        for key in metric_sums:

            value = result[key]

            if not np.isfinite(value):

                raise RuntimeError(
                    f"Nonfinite metric: {key}"
                )

            metric_sums[key] += value * B


        # ----------------------------------------------------
        # 5.6 Accumulate timing measurements
        # ----------------------------------------------------

        for key in time_sums:

            time_sums[key] += result[key]


        num_samples += B

        num_batches += 1


        # ----------------------------------------------------
        # 5.7 Record individual batch results
        # ----------------------------------------------------

        batch_record = {
            "batch_index": num_batches,
            "num_samples_processed": num_samples,
            "training": training
        }

        batch_record.update(result)

        batch_history.append(batch_record)


        # ----------------------------------------------------
        # 5.8 Print batch progress
        # ----------------------------------------------------

        if PRINT_BATCH_PROGRESS:

            mode = "TRAIN" if training else "EVAL"

            running_ce = (
                metric_sums["ce_loss"]
                / num_samples
            )

            running_acc = (
                metric_sums["accuracy"]
                / num_samples
            )

            print(
                f"{mode} | "

                f"Batch: "
                f"{num_batches:4d}/{total_batches:4d} | "

                f"Samples: "
                f"{num_samples:5d}/{N:5d} | "

                f"CE: "
                f"{result['ce_loss']:.6f} | "

                f"Mean CE: "
                f"{running_ce:.6f} | "

                f"Mean Acc: "
                f"{running_acc:.4f} | "

                f"RX: "
                f"{result['receive_time_ms']:.2f} ms | "

                f"Compute: "
                f"{result['compute_time_ms']:.2f} ms | "

                f"RTT: "
                f"{result['round_trip_time_ms']:.2f} ms | "

                f"Step: {expected_step}"
            )


    # --------------------------------------------------------
    # 5.9 Calculate epoch-level metrics
    # --------------------------------------------------------

    metrics = {
        key: value / num_samples

        for key, value in metric_sums.items()
    }


    # Total and average batch processing times
    for key, value in time_sums.items():

        metrics[key] = value

        metrics[f"mean_{key}"] = (
            value / num_batches
        )


    metrics["num_batches"] = num_batches

    metrics["num_samples"] = num_samples

    metrics["optimizer_step"] = expected_step

    metrics["epoch_time_s"] = (
        time.perf_counter() - epoch_start
    )


    # Communication and other non-CNN overhead
    metrics["overhead_time_ms"] = (
        time_sums["round_trip_time_ms"]
        - time_sums["compute_time_ms"]
    )


    return metrics, expected_step, batch_history


# ============================================================
# 6. Print epoch summary
# ============================================================

def print_summary(name, metrics):

    print(f"\n{name.upper()} SUMMARY")

    print("-" * 60)

    print(
        f"Samples:               "
        f"{metrics['num_samples']}"
    )

    print(
        f"Batches:               "
        f"{metrics['num_batches']}"
    )

    print(
        f"CE loss:               "
        f"{metrics['ce_loss']:.6f}"
    )

    print(
        f"Regularization loss:   "
        f"{metrics['reg_loss']:.6f}"
    )

    print(
        f"Total loss:            "
        f"{metrics['total_loss']:.6f}"
    )

    print(
        f"Accuracy:              "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Optimizer step:        "
        f"{metrics['optimizer_step']}"
    )

    print(
        f"Mean RX time:          "
        f"{metrics['mean_receive_time_ms']:.3f} ms"
    )

    print(
        f"Mean normalization:    "
        f"{metrics['mean_normalization_time_ms']:.3f} ms"
    )

    print(
        f"Mean computation time: "
        f"{metrics['mean_compute_time_ms']:.3f} ms"
    )

    print(
        f"Mean round-trip time:  "
        f"{metrics['mean_round_trip_time_ms']:.3f} ms"
    )

    print(
        f"Total computation:     "
        f"{metrics['compute_time_ms'] / 1000:.3f} s"
    )

    print(
        f"Total elapsed time:    "
        f"{metrics['epoch_time_s']:.3f} s"
    )


# ============================================================
# 7. Save batch history
# ============================================================

def save_batch_history(
    records,
    epoch,
    dataset_name
):

    df = pd.DataFrame(records)

    df.insert(0, "dataset", dataset_name)

    df.insert(0, "epoch", epoch)

    output_file = (
        RESULT_DIR
        / "arduino_batch_history.csv"
    )

    df.to_csv(
        output_file,
        mode="a",
        header=not output_file.exists(),
        index=False
    )


# ============================================================
# 8. Main experiment
# ============================================================

def main():

    print("=" * 70)

    print("ARDUINO CNN TRAINING EXPERIMENT")

    print("=" * 70)


    # --------------------------------------------------------
    # 8.1 Load datasets
    # --------------------------------------------------------

    X_train, y_train = load_dataset("train")

    X_val, y_val = load_dataset("val")

    X_test, y_test = load_dataset("test")


    # --------------------------------------------------------
    # 8.2 Load initialization parameters
    # --------------------------------------------------------

    initial_weights, mean, variance = (
        load_initialization()
    )

    print("\nNormalization parameters")

    print("Mean:", mean)

    print("Variance:", variance)


    # --------------------------------------------------------
    # 8.3 Experiment configuration
    # --------------------------------------------------------

    print("\nEXPERIMENT CONFIGURATION")

    print("Epochs:", EPOCHS)

    print("Batch size:", BATCH_SIZE)

    print("Shuffle:", SHUFFLE_DATA)

    print("Number of parameters:", NUM_PARAMS)

    print("Training samples:", len(y_train))

    print("Validation samples:", len(y_val))

    print("Test samples:", len(y_test))


    # Remove previous batch history
    batch_history_file = (
        RESULT_DIR / "arduino_batch_history.csv"
    )

    if batch_history_file.exists():

        batch_history_file.unlink()


    # --------------------------------------------------------
    # 8.4 Connect to Arduino
    # --------------------------------------------------------

    device = ArduinoClient(port=PORT)

    history = []

    expected_step = 0

    experiment_start = time.perf_counter()


    try:

        # ----------------------------------------------------
        # 8.5 Initialize model on Arduino
        #
        # Send weights, mean and variance once.
        # Adam states are reset on Arduino.
        # ----------------------------------------------------

        device.initialize_model(
            initial_weights,
            mean,
            variance
        )


        # Verify initial model parameters
        received_weights = device.get_weights()

        np.testing.assert_array_equal(
            initial_weights,
            received_weights
        )

        print("Initial weight verification: PASSED")


        # ----------------------------------------------------
        # 8.6 Initial validation
        # ----------------------------------------------------

        if INITIAL_VALIDATION:

            print("\nINITIAL VALIDATION")

            initial_val, expected_step, records = run_epoch(
                device,
                X_val,
                y_val,
                expected_step,
                training=False,
                shuffle=False
            )

            assert expected_step == 0

            print_summary(
                "Initial validation",
                initial_val
            )

            pd.DataFrame(
                [initial_val]
            ).to_csv(
                RESULT_DIR / "arduino_initial_results.csv",
                index=False
            )

            save_batch_history(
                records,
                epoch=0,
                dataset_name="val"
            )


        # ====================================================
        # 9. Multi-epoch training
        # ====================================================

        for epoch in range(1, EPOCHS + 1):

            print("\n" + "=" * 70)

            print(f"EPOCH {epoch}/{EPOCHS}")

            print("=" * 70)


            # ------------------------------------------------
            # 9.1 Training
            # ------------------------------------------------

            train_metrics, expected_step, train_records = (
                run_epoch(
                    device,
                    X_train,
                    y_train,
                    expected_step,
                    training=True,
                    shuffle=SHUFFLE_DATA
                )
            )

            save_batch_history(
                train_records,
                epoch=epoch,
                dataset_name="train"
            )


            # ------------------------------------------------
            # 9.2 Validation
            #
            # No parameter or optimizer updates
            # ------------------------------------------------

            val_metrics, expected_step, val_records = (
                run_epoch(
                    device,
                    X_val,
                    y_val,
                    expected_step,
                    training=False,
                    shuffle=False
                )
            )

            save_batch_history(
                val_records,
                epoch=epoch,
                dataset_name="val"
            )


            # ------------------------------------------------
            # 9.3 Print epoch summaries
            # ------------------------------------------------

            print_summary(
                "Training",
                train_metrics
            )

            print_summary(
                "Validation",
                val_metrics
            )


            # ------------------------------------------------
            # 9.4 Record epoch history
            # ------------------------------------------------

            row = {
                "epoch": epoch
            }

            for key, value in train_metrics.items():

                row[f"train_{key}"] = value

            for key, value in val_metrics.items():

                row[f"val_{key}"] = value

            history.append(row)


            # Save after every epoch
            pd.DataFrame(history).to_csv(
                RESULT_DIR / "arduino_history.csv",
                index=False
            )


            # ------------------------------------------------
            # 9.5 Retrieve and save model checkpoint
            # ------------------------------------------------

            if SAVE_CHECKPOINT:

                weights = device.get_weights()

                weights.astype("<f4").tofile(
                    RESULT_DIR
                    / "arduino_checkpoint.bin"
                )

                weight_update = np.linalg.norm(
                    weights - initial_weights
                )

                print(
                    "\nWeight update norm:",
                    weight_update
                )

                print("Checkpoint saved.")


        # ====================================================
        # 10. Final test evaluation
        # ====================================================

        print("\n" + "=" * 70)

        print("FINAL TEST EVALUATION")

        print("=" * 70)


        # Retrieve model before evaluation
        weights_before_test = device.get_weights()


        test_metrics, expected_step, test_records = (
            run_epoch(
                device,
                X_test,
                y_test,
                expected_step,
                training=False,
                shuffle=False
            )
        )


        save_batch_history(
            test_records,
            epoch=EPOCHS,
            dataset_name="test"
        )


        print_summary(
            "Test",
            test_metrics
        )


        # Save test results
        pd.DataFrame(
            [test_metrics]
        ).to_csv(
            RESULT_DIR / "arduino_test_results.csv",
            index=False
        )


        # ====================================================
        # 11. Retrieve final trained model
        # ====================================================

        final_weights = device.get_weights()


        # Verify that test evaluation did not modify weights
        np.testing.assert_array_equal(
            weights_before_test,
            final_weights
        )

        print(
            "\nTest evaluation weight verification: PASSED"
        )


        # Save trained parameters
        final_weights.astype("<f4").tofile(
            RESULT_DIR / "arduino_trained_weights.bin"
        )


        # Save normalization statistics with trained model
        mean.astype("<f4").tofile(
            RESULT_DIR / "mean.bin"
        )

        variance.astype("<f4").tofile(
            RESULT_DIR / "variance.bin"
        )


        # ====================================================
        # 12. Final experiment summary
        # ====================================================

        total_time = (
            time.perf_counter()
            - experiment_start
        )

        weight_update = np.linalg.norm(
            final_weights - initial_weights
        )

        total_expected_updates = (
            EPOCHS
            * ((len(y_train) + BATCH_SIZE - 1)
               // BATCH_SIZE)
        )

        assert expected_step == total_expected_updates


        print("\n" + "=" * 70)

        print("TRAINING COMPLETED")

        print("=" * 70)

        print(
            "Final test CE:",
            test_metrics["ce_loss"]
        )

        print(
            "Final test accuracy:",
            test_metrics["accuracy"]
        )

        print(
            "Weight update norm:",
            weight_update
        )

        print(
            "Total optimizer updates:",
            expected_step
        )

        hours, remainder = divmod(round(total_time), 3600)
        minutes, seconds = divmod(remainder, 60)

        print(
            f"Total elapsed time: "
            f"{hours:02d}h {minutes:02d}m {seconds:02d}s"
        )

        print(
            "Results saved to:",
            RESULT_DIR
        )


    finally:

        # Always release USB serial port
        device.close()


# ============================================================
# 13. Entry point
# ============================================================

if __name__ == "__main__":

    main()
