import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.shared.arduino_client import (
    ArduinoClient,
    MAX_BATCH_SIZE as BATCH_SIZE,
    INPUT_CHANNELS,
    NUM_CLASSES,
    NUM_PARAMS,
    WINDOW_SIZE,
)


from federated_learning.shared.run_paths import dataset_hashes, reserve_run, resolve_data_dir, utc_now, write_metadata


def load_dataset(data_dir: Path, name: str):
    X = np.fromfile(data_dir / f"X_{name}_raw.bin", dtype="<f4").reshape(
        -1, WINDOW_SIZE, INPUT_CHANNELS
    )
    y = np.fromfile(data_dir / f"y_{name}.bin", dtype=np.uint8)

    assert len(X) == len(y) and len(y) > 0
    assert np.all(np.isfinite(X))
    assert np.all(y < NUM_CLASSES)
    print(f"{name:5s} | X: {X.shape} | y: {y.shape}")
    return X, y


def load_initialization(data_dir: Path):
    weights = np.fromfile(data_dir / "initial_weights.bin", dtype="<f4")
    mean = np.fromfile(data_dir / "mean.bin", dtype="<f4")
    variance = np.fromfile(data_dir / "variance.bin", dtype="<f4")

    assert weights.size == NUM_PARAMS
    assert mean.size == INPUT_CHANNELS
    assert variance.size == INPUT_CHANNELS
    assert np.all(np.isfinite(weights))
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(variance)) and np.all(variance >= 0)
    return weights, mean, variance


def partition_client_data(X: np.ndarray, y: np.ndarray, client_id: int, num_clients: int):
    """Stratified slice so each Arduino gets a balanced, disjoint shard of X_train_raw."""
    if num_clients <= 1:
        return X, y

    selected = []
    for cls in range(NUM_CLASSES):
        cls_idx = np.where(y == cls)[0]
        selected.append(cls_idx[client_id::num_clients])

    idx = np.sort(np.concatenate(selected))
    return X[idx], y[idx]


def run_epoch(
    device: ArduinoClient,
    X: np.ndarray,
    y: np.ndarray,
    expected_step: int,
    rng: np.random.Generator,
    training: bool = False,
    shuffle: bool = False,
    print_progress: bool = True,
):
    N = len(y)
    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)

    total_batches = (N + BATCH_SIZE - 1) // BATCH_SIZE
    metric_sums = {"ce_loss": 0.0, "reg_loss": 0.0, "total_loss": 0.0, "accuracy": 0.0}
    time_sums = {
        "receive_time_ms": 0.0,
        "normalization_time_ms": 0.0,
        "compute_time_ms": 0.0,
        "round_trip_time_ms": 0.0,
    }

    batch_history = []
    num_samples = 0
    num_batches = 0
    epoch_start = time.perf_counter()

    for start in range(0, N, BATCH_SIZE):
        batch_indices = indices[start : start + BATCH_SIZE]
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]
        B = len(y_batch)

        if training:
            result = device.train_batch(X_batch, y_batch)
            expected_step += 1
        else:
            result = device.evaluate_batch(X_batch, y_batch)

        actual_step = result["optimizer_step"]
        if actual_step != expected_step:
            raise RuntimeError(
                f"Optimizer step mismatch: expected {expected_step}, received {actual_step}"
            )

        for key in metric_sums:
            metric_sums[key] += result[key] * B
        for key in time_sums:
            time_sums[key] += result[key]

        num_samples += B
        num_batches += 1

        record = {
            "batch_index": num_batches,
            "num_samples_processed": num_samples,
            "training": training,
        }
        record.update(result)
        batch_history.append(record)

        if print_progress:
            mode = "TRAIN" if training else "EVAL"
            print(
                f"[{device.port}] {mode} | "
                f"Batch {num_batches:3d}/{total_batches:3d} | "
                f"CE: {result['ce_loss']:.4f} | "
                f"Mean Acc: {metric_sums['accuracy'] / num_samples:.4f} | "
                f"RTT: {result['round_trip_time_ms']:.1f} ms | "
                f"Step: {expected_step}"
            )

    metrics = {key: val / num_samples for key, val in metric_sums.items()}
    for key, val in time_sums.items():
        metrics[key] = val
        metrics[f"mean_{key}"] = val / num_batches

    metrics["num_batches"] = num_batches
    metrics["num_samples"] = num_samples
    metrics["optimizer_step"] = expected_step
    metrics["epoch_time_s"] = time.perf_counter() - epoch_start
    metrics["overhead_time_ms"] = (
        time_sums["round_trip_time_ms"] - time_sums["compute_time_ms"]
    )
    return metrics, expected_step, batch_history


def format_duration(seconds: float) -> str:
    """196.9 -> '3m 17s'; 3725 -> '1h 02m 05s'."""
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s" if hours else f"{minutes}m {secs:02d}s"


def save_batch_history(result_dir: Path, records, epoch: int, dataset_name: str):
    df = pd.DataFrame(records)
    df.insert(0, "dataset", dataset_name)
    df.insert(0, "epoch", epoch)
    out = result_dir / "arduino_batch_history.csv"
    df.to_csv(out, mode="a", header=not out.exists(), index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Per-Board Serial Feeder for BLE FedAvg")
    parser.add_argument("--port", default=None, help="Serial port (e.g. COM5)")
    parser.add_argument("--client-id", type=int, default=0, help="Unique client output ID (0, 1, ...)")
    parser.add_argument("--num-clients", type=int, default=1, help="Optional dataset shard count; default 1 uses the full selected player's training split")
    parser.add_argument("--epochs", type=int, default=10, help="Number of FL global rounds/epochs")
    dataset = parser.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--player", help="Player folder under data/ingestion_data, e.g. hilmi")
    dataset.add_argument("--data-dir", type=Path, help="Explicit dataset folder (alternative to --player)")
    parser.add_argument("--run-id", help="Use the SAME experiment name for coordinator and all clients; default: unique UTC timestamp")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-batch progress lines")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.client_id < 0 or args.num_clients < 1:
        parser.error("--epochs and --num-clients must be positive; --client-id must be nonnegative")
    if args.num_clients > 1 and args.client_id >= args.num_clients:
        parser.error("When sharding, --client-id must be less than --num-clients")
    try:
        data_dir = resolve_data_dir(args.player, args.data_dir)
        X_train_all, y_train_all = load_dataset(data_dir, "train")
        X_val, y_val = load_dataset(data_dir, "val")
        X_test, y_test = load_dataset(data_dir, "test")
        initial_weights, mean, variance = load_initialization(data_dir)
    except (ValueError, OSError, AssertionError) as error:
        parser.error(f"Invalid dataset: {error}")

    X_train, y_train = partition_client_data(
        X_train_all, y_train_all, args.client_id, args.num_clients
    )
    if len(y_train) == 0:
        parser.error("Selected client shard contains no training samples")
    try:
        run_id, result_dir = reserve_run(args.run_id, f"client_{args.client_id}")
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    metadata = {
        "run_id": run_id, "status": "running", "player": args.player, "started_at": utc_now(),
        "data_dir": str(data_dir), "dataset_sha256": dataset_hashes(data_dir),
        "client_id": args.client_id, "num_shards": args.num_clients,
        "epochs": args.epochs, "completed_epochs": 0, "seed": args.seed,
        "port": args.port, "batch_size": BATCH_SIZE,
        "samples": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "class_names": ["forehand", "backhand", "overhead", "idle"],
        "input_shape": [WINDOW_SIZE, INPUT_CHANNELS], "num_parameters": NUM_PARAMS,
        "weight_dtype": "little-endian float32", "results_dir": str(result_dir),
    }
    write_metadata(result_dir, metadata)
    # Keep the exact initialization and normalization even if training is interrupted.
    initial_weights.astype("<f4").tofile(result_dir / "initial_weights.bin")
    mean.astype("<f4").tofile(result_dir / "mean.bin")
    variance.astype("<f4").tofile(result_dir / "variance.bin")
    print(f"Run: {run_id}\nDataset: {data_dir}\nResults: {result_dir}", flush=True)
    print(
        f"\n[Client {args.client_id}] "
        f"Local train samples: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}"
    )

    # Distinct shuffle seed per client so boards see different mini-batch orders
    rng = np.random.default_rng(args.seed + args.client_id)
    device = None
    history = []
    expected_step = 0
    started = time.perf_counter()

    try:
        device = ArduinoClient(port=args.port)
        metadata["port"] = device.port
        device.initialize_model(initial_weights, mean, variance)

        # Initialize Bluetooth and enable federated learning.
        device.enable_fl()

        # Initial validation before Round 1
        init_val, expected_step, init_records = run_epoch(
            device, X_val, y_val, expected_step, rng,
            training=False, shuffle=False, print_progress=not args.quiet
        )
        pd.DataFrame([init_val]).to_csv(result_dir / "arduino_initial_results.csv", index=False)
        save_batch_history(result_dir, init_records, epoch=0, dataset_name="val")

        for epoch in range(1, args.epochs + 1):
            print(f"\n{'=' * 65}\n[Client {args.client_id}] FL EPOCH {epoch}/{args.epochs}\n{'=' * 65}")

            # 1. Local on-device training over USB Serial
            train_metrics, expected_step, train_records = run_epoch(
                device, X_train, y_train, expected_step, rng,
                training=True, shuffle=True, print_progress=not args.quiet
            )
            save_batch_history(result_dir, train_records, epoch=epoch, dataset_name="train")

            # 2. Trigger END_EPOCH (0x05) & wait for BLE FedAvg global weights
            global_w0 = device.sync_epoch_ble(samples_trained=train_metrics["num_samples"])

            # CppCNN resets its Adam step counter when initialize_training(true, ...) reloads global weights
            expected_step = 0

            # 3. Validate the aggregated global model on Arduino
            val_metrics, expected_step, val_records = run_epoch(
                device, X_val, y_val, expected_step, rng,
                training=False, shuffle=False, print_progress=not args.quiet
            )
            save_batch_history(result_dir, val_records, epoch=epoch, dataset_name="val")

            print(
                f"[Client {args.client_id} | Epoch {epoch}] "
                f"Local Train Acc={train_metrics['accuracy']:.4f} | "
                f"Global Val CE={val_metrics['ce_loss']:.4f}, Val Acc={val_metrics['accuracy']:.4f} | "
                f"Global w[0]={global_w0:.6f}"
            )

            row = {"epoch": epoch, "global_w0": global_w0}
            row.update({f"train_{k}": v for k, v in train_metrics.items()})
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            history.append(row)
            pd.DataFrame(history).to_csv(result_dir / "arduino_history.csv", index=False)
            metadata["completed_epochs"] = epoch
            write_metadata(result_dir, metadata)

        # Final test evaluation on the final global model
        test_metrics, expected_step, test_records = run_epoch(
            device, X_test, y_test, expected_step, rng,
            training=False, shuffle=False, print_progress=not args.quiet
        )
        save_batch_history(result_dir, test_records, epoch=args.epochs, dataset_name="test")
        pd.DataFrame([test_metrics]).to_csv(result_dir / "arduino_test_results.csv", index=False)

        final_weights = device.get_weights()
        final_weights.astype("<f4").tofile(result_dir / "global_weights.bin")
        metadata["status"] = "completed"
        metadata["test_metrics"] = test_metrics
        # Disable federated learning after synchronization.
        device.disable_fl()

        print(
            f"\n[Client {args.client_id}] COMPLETED | "
            f"Final Global Test CE={test_metrics['ce_loss']:.4f}, "
            f"Test Acc={test_metrics['accuracy']:.4f}"
        )
    except BaseException as error:
        metadata["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        metadata["error"] = str(error)
        raise
    finally:
        metadata["elapsed_time_s"] = time.perf_counter() - started
        metadata["finished_at"] = utc_now()
        write_metadata(result_dir, metadata)
        if device is not None:
            device.close()
        print(
            f"\n[Client {args.client_id}] TOTAL TIME: {format_duration(metadata['elapsed_time_s'])} "
            f"({metadata['elapsed_time_s']:.1f} s, {metadata['status']}) | Results: {result_dir}"
        )


if __name__ == "__main__":
    main()
