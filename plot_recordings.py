import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = ROOT_DIR / "data" / "raw"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "plots"
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
REQUIRED_COLUMNS = ("timestamp_ms", *CHANNELS)


def read_recording(
    csv_path: Path,
) -> tuple[list[float], dict[str, list[float]]]:
    timestamps: list[float] = []
    values: dict[str, list[float]] = {channel: [] for channel in CHANNELS}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path}: missing CSV header")

        missing_columns = set(REQUIRED_COLUMNS) - set(reader.fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{csv_path}: missing required columns: {missing}")

        for row_number, row in enumerate(reader, start=2):
            if not row or all(not value for value in row.values() if value is not None):
                continue

            try:
                timestamps.append(float(row["timestamp_ms"]))
                for channel in CHANNELS:
                    values[channel].append(float(row[channel]))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{csv_path}:{row_number}: expected numeric IMU values"
                ) from error

    if not timestamps:
        raise ValueError(f"{csv_path}: recording contains no samples")

    elapsed_seconds = [
        (timestamp - timestamps[0]) / 1000 for timestamp in timestamps
    ]
    return elapsed_seconds, values


def plot_recording(csv_path: Path, output_path: Path) -> None:
    times, values = read_recording(csv_path)

    figure, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for channel in CHANNELS[:3]:
        axes[0].plot(times, values[channel], label=channel)
    for channel in CHANNELS[3:]:
        axes[1].plot(times, values[channel], label=channel)

    axes[0].set_ylabel("Acceleration (g)")
    axes[1].set_ylabel("Angular velocity (deg/s)")
    axes[1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(True)
        axis.legend()

    figure.suptitle(f"{csv_path.parent.name} - {csv_path.name}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Save one accelerometer/gyroscope plot for each recording CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Folder containing recording CSVs (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder for generated PNGs (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"input folder does not exist: {args.input_dir}")

    csv_files = sorted(args.input_dir.rglob("*.csv"))
    if not csv_files:
        parser.error(f"no CSV recordings found in: {args.input_dir}")

    for csv_path in csv_files:
        relative_path = csv_path.relative_to(args.input_dir).with_suffix(".png")
        output_path = args.output_dir / relative_path
        plot_recording(csv_path, output_path)
        print(f"Saved {output_path}")

    print(f"Plotted {len(csv_files)} recordings.")


if __name__ == "__main__":
    main()
