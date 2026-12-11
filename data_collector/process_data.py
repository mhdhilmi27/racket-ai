
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_recording(recording, sampling_rate=100):

    t = np.arange(len(recording)) / sampling_rate

    fig, axes = plt.subplots(3, 1, figsize=(12, 8),
                             sharex=True)

    # Accelerometer
    axes[0].plot(t, recording[:, 0], label="ax")
    axes[0].plot(t, recording[:, 1], label="ay")
    axes[0].plot(t, recording[:, 2], label="az")
    axes[0].set_ylabel("Acceleration (g)")
    axes[0].legend()
    axes[0].grid()

    # Gyroscope
    axes[1].plot(t, recording[:, 3], label="gx")
    axes[1].plot(t, recording[:, 4], label="gy")
    axes[1].plot(t, recording[:, 5], label="gz")
    axes[1].set_ylabel("Angular velocity (deg/s)")
    axes[1].legend()
    axes[1].grid()

    # Sum of absolute angular velocities
    energy = np.sum(np.abs(recording[:, 3:6]), axis=1)

    n_max_peak = np.argmax(energy)

    axes[2].plot(t, energy, label="|gx| + |gy| + |gz|")
    axes[2].set_ylabel("Angular velocity sum")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    axes[2].grid()

    # Mark maximum peak
    for ax in axes:
        ax.axvline(
            t[n_max_peak],
            linestyle="--",
            color="red",
            alpha=0.6
        )

    plt.tight_layout()
    plt.show()

class IMUDataLoader:

    CLASSES = [
        "forehand",
        "backhand",
        "overhead",
        "idle"
    ]

    AXIS_COLUMNS = [
        "ax", "ay", "az",
        "gx", "gy", "gz"
    ]

    NUM_CLASSES = 4
    NUM_AXES = 6

    # ========================================
    # INITIALIZATION
    # ========================================

    def __init__(
        self,
        data_dir="data/raw",
        max_samples=2000
    ):

        self.data_dir = Path(data_dir)
        self.max_samples = max_samples

        self.raw_data = {}
        self.data = {}
        self.labels = {}
        self.lengths = {}

    # ========================================
    # EXTRACT PLAYER ID
    # ========================================

    @staticmethod
    def extract_player_id(filepath):

        # Filename format:
        # player01_20261129_205646_123456.csv

        return filepath.stem.rsplit("_", 3)[0]

    # ========================================
    # READ SINGLE CSV FILE
    # ========================================

    def read_csv(self, filepath, label):

        df = pd.read_csv(filepath)

        required_columns = self.AXIS_COLUMNS + ["label"]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Verify class label
        if not (df["label"] == label).all():

            raise ValueError(
                f"Incorrect label, expected {label}"
            )

        # Extract six IMU channels
        data = df[self.AXIS_COLUMNS].to_numpy(
            dtype=np.float32
        )

        # Verify data
        if len(data) == 0:
            raise ValueError("Empty recording")

        if not np.isfinite(data).all():
            raise ValueError("Invalid IMU values")

        return data

    # ========================================
    # LOAD ALL RAW CSV FILES
    # ========================================

    def load_raw_data(self):

        raw_data = defaultdict(
            lambda: defaultdict(list)
        )

        if not self.data_dir.is_dir():

            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}"
            )

        for label, class_name in enumerate(self.CLASSES):

            class_dir = self.data_dir / class_name

            if not class_dir.exists():

                print(f"WARNING: Missing folder {class_dir}")
                continue

            # Recursively find all CSV files
            csv_files = sorted(class_dir.rglob("*.csv"))

            print(
                f"{class_name}: "
                f"{len(csv_files)} CSV files found"
            )

            for filepath in csv_files:

                try:

                    player_id = self.extract_player_id(
                        filepath
                    )

                    recording = self.read_csv(
                        filepath,
                        label
                    )

                    raw_data[player_id][label].append(
                        recording
                    )

                except Exception as error:

                    print(f"ERROR: {filepath}")
                    print(f"Reason: {error}")

        self.raw_data = {
            player_id: dict(class_data)
            for player_id, class_data in raw_data.items()
        }

        return self.raw_data

    # ========================================
    # BUILD FIXED-SIZE DATASET
    # ========================================

    def build_dataset(self):

        self.data = {}
        self.labels = {}
        self.lengths = {}

        for player_id, class_data in self.raw_data.items():

            # Total number of recordings across all classes
            num_recordings = sum(
                len(recordings)
                for recordings in class_data.values()
            )

            # Shape: (N, 2000, 6)
            player_data = np.full(
                (
                    num_recordings,
                    self.max_samples,
                    self.NUM_AXES
                ),
                np.nan,
                dtype=np.float32
            )

            # Shape: (N,)
            player_labels = np.zeros(
                num_recordings,
                dtype=np.int32
            )

            # Shape: (N,)
            player_lengths = np.zeros(
                num_recordings,
                dtype=np.int32
            )

            sample_idx = 0

            for label in range(self.NUM_CLASSES):

                recordings = class_data.get(label, [])

                for recording in recordings:

                    # Warn about truncation
                    if len(recording) > self.max_samples:

                        print(
                            f"WARNING: {player_id}, "
                            f"class {label}, "
                            f"recording {sample_idx}: "
                            f"{len(recording)} samples "
                            f"truncated to {self.max_samples}"
                        )

                    length = min(
                        len(recording),
                        self.max_samples
                    )

                    # Store six-axis IMU data
                    player_data[
                        sample_idx,
                        :length,
                        :
                    ] = recording[:length]

                    # Store class label
                    player_labels[sample_idx] = label

                    # Store valid recording length
                    player_lengths[sample_idx] = length

                    sample_idx += 1

            self.data[player_id] = player_data

            self.labels[player_id] = player_labels

            self.lengths[player_id] = player_lengths

        return self.data,  self.labels

    # ========================================
    # LOAD COMPLETE DATASET
    # ========================================

    def load(self):

        self.load_raw_data()

        return self.build_dataset()

    # ========================================
    # GET PLAYER IDS
    # ========================================

    def get_player_ids(self):

        return list(self.data.keys())

    # ========================================
    # GET PLAYER DATA AND LABELS
    # ========================================

    def get_player(self, player_id):

        return (
            self.data[player_id],
            self.labels[player_id]
        )

    # ========================================
    # GET CLASS DATA
    # ========================================

    def get_class(self, player_id, label):

        mask = self.labels[player_id] == label

        return self.data[player_id][mask]

    # ========================================
    # GET INDIVIDUAL RECORDING
    # WITHOUT NAN PADDING
    # ========================================

    def get_recording(self, player_id, sample_idx):

        length = self.lengths[player_id][sample_idx]

        recording = self.data[player_id][
            sample_idx,
            :length,
            :
        ]

        label = self.labels[player_id][sample_idx]

        return recording, label

    # ========================================
    # DATASET SUMMARY
    # ========================================

    def summary(self):

        print("=" * 50)
        print("RacketAI Dataset Summary")
        print("=" * 50)

        print(f"Number of players: {len(self.data)}")

        for player_id, player_data in self.data.items():

            player_labels = self.labels[player_id]
            player_lengths = self.lengths[player_id]

            print(f"\nPlayer: {player_id}")

            print(f"Data shape: {player_data.shape}")
            print(f"Label shape: {player_labels.shape}")
            print(f"Total recordings: {len(player_data)}")

            for label, class_name in enumerate(self.CLASSES):

                mask = player_labels == label

                num_recordings = np.count_nonzero(mask)

                lengths = player_lengths[mask]

                print(
                    f"  {class_name:10s}: "
                    f"{num_recordings:4d} recordings"
                )

                if num_recordings > 0:

                    print(
                        f"    Min length: "
                        f"{lengths.min()}"
                    )

                    print(
                        f"    Max length: "
                        f"{lengths.max()}"
                    )

                    print(
                        f"    Avg length: "
                        f"{lengths.mean():.2f}"
                    )

            print(
                f"Memory: "
                f"{player_data.nbytes / 1024**2:.2f} MiB"
            )

    # ========================================
    # SAVE DATASET
    # ========================================

    def save(self, filepath):

        filepath = Path(filepath).with_suffix(".npz")

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save IMU data
        np.savez_compressed(
            filepath,
            **self.data
        )

        # Save labels
        labels_filepath = filepath.with_name(
            filepath.stem + "_labels.npz"
        )

        np.savez_compressed(
            labels_filepath,
            **self.labels
        )

        # Save recording lengths
        lengths_filepath = filepath.with_name(
            filepath.stem + "_lengths.npz"
        )

        np.savez_compressed(
            lengths_filepath,
            **self.lengths
        )

        print(f"Dataset saved to: {filepath}")

    # ========================================
    # LOAD SAVED DATASET
    # ========================================

    def load_saved(self, filepath):

        filepath = Path(filepath).with_suffix(".npz")

        labels_filepath = filepath.with_name(
            filepath.stem + "_labels.npz"
        )

        lengths_filepath = filepath.with_name(
            filepath.stem + "_lengths.npz"
        )

        # Load IMU data
        with np.load(filepath) as loaded:

            self.data = {
                player_id: loaded[player_id]
                for player_id in loaded.files
            }

        # Load labels
        with np.load(labels_filepath) as loaded:

            self.labels = {
                player_id: loaded[player_id]
                for player_id in loaded.files
            }

        # Load recording lengths
        with np.load(lengths_filepath) as loaded:

            self.lengths = {
                player_id: loaded[player_id]
                for player_id in loaded.files
            }

        self.raw_data = {}

        return self.data

    def extract_windows(self, window_size=200, peak_threshold=20):

        window_data = {}
        window_labels = {}

        half_window = window_size // 2

        for player_id, player_data in self.data.items():

            X = []
            y = []

            padded_count = 0

            for sample_idx in range(len(player_data)):

                # Get recording without NaN padding
                recording, label = self.get_recording(
                    player_id,
                    sample_idx
                )

                length = len(recording)

                # Skip empty recordings
                if length == 0:
                    continue

                # Find desired window start
                if label == 3:

                    # Idle: take the first 200 samples
                    start = 0

                else:

                    # Sum absolute angular velocities
                    angular_velocity = np.max(
                        np.abs(recording[:, 3:6]),
                        axis=1
                    )

                    # Find maximum peak location and value
                    n_max_peak = np.argmax(angular_velocity)
                    if n_max_peak < peak_threshold:
                        print(
                            f"WARNING: {player_id}, "
                            f"sample {sample_idx}, "
                            f"class {self.CLASSES[label]}, "
                            f"peak {n_max_peak:.2f} < {peak_threshold}"
                        )

                        continue
                    start = n_max_peak - half_window

                if length >= window_size:

                    # Shift window within valid boundaries
                    start = np.clip(
                        start,
                        0,
                        length - window_size
                    )

                    end = start + window_size

                    window = recording[start:end, :]

                else:

                    # Edge padding for short recordings
                    total_pad = window_size - length

                    pad_left = int(np.clip(
                        -start,
                        0,
                        total_pad
                    ))

                    pad_right = total_pad - pad_left

                    window = np.pad(
                        recording,
                        (
                            (pad_left, pad_right),
                            (0, 0)
                        ),
                        mode="edge"
                    )

                    padded_count += 1

                X.append(window)
                y.append(label)

            window_data[player_id] = np.asarray(
                X, dtype=np.float32
            ).reshape(-1, window_size, self.NUM_AXES)

            window_labels[player_id] = np.asarray(
                y, dtype=np.int32
            )

            print(
                f"{player_id}: "
                f"{player_data.shape} -> "
                f"{window_data[player_id].shape}, "
                f"padded: {padded_count}"
            )

        return window_data, window_labels
# ========================================
# MAIN
# ========================================

    def plot_samples(
        self,
        window_data,
        window_labels,
        player_id,
        label,
        num_samples=3,
        sampling_rate=100
    ):

        X = window_data[player_id]
        y = window_labels[player_id]

        # Find recordings belonging to the selected class
        indices = np.where(y == label)[0]

        if len(indices) == 0:
            print("No samples found")
            return

        num_samples = min(num_samples, len(indices))

        # Randomly select recordings
        indices = np.random.choice(
            indices,
            size=num_samples,
            replace=False
        )

        fig, axes = plt.subplots(
            num_samples,
            2,
            figsize=(14, 3 * num_samples),
            squeeze=False
        )

        for i, idx in enumerate(indices):

            sample = X[idx]

            # Time axis centered at the peak for strokes
            t = np.arange(len(sample)) / sampling_rate

            if label != 3:
                t -= len(sample) // 2 / sampling_rate

            # Accelerometer
            axes[i, 0].plot(t, sample[:, 0], label="ax")
            axes[i, 0].plot(t, sample[:, 1], label="ay")
            axes[i, 0].plot(t, sample[:, 2], label="az")

            axes[i, 0].set_title(
                f"Sample {idx}: Accelerometer"
            )

            axes[i, 0].set_ylabel("Acceleration (g)")
            axes[i, 0].set_xlabel("Time (s)")
            axes[i, 0].legend()
            axes[i, 0].grid(alpha=0.3)

            # Gyroscope
            axes[i, 1].plot(t, sample[:, 3], label="gx")
            axes[i, 1].plot(t, sample[:, 4], label="gy")
            axes[i, 1].plot(t, sample[:, 5], label="gz")

            axes[i, 1].set_title(
                f"Sample {idx}: Gyroscope"
            )

            axes[i, 1].set_ylabel("Angular velocity (deg/s)")
            axes[i, 1].set_xlabel("Time (s)")
            axes[i, 1].legend()
            axes[i, 1].grid(alpha=0.3)

            # Mark peak-centered position
            if label != 3:

                for ax in axes[i]:

                    ax.axvline(
                        x=0,
                        color="black",
                        linestyle="--",
                        alpha=0.5
                    )

        fig.suptitle(
            f"{player_id} - {self.CLASSES[label]}",
            fontsize=16
        )

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":

    ROOT_DIR = Path(__file__).resolve().parents[1]

    DATA_DIR = ROOT_DIR / "data" / "raw"

    loader = IMUDataLoader(
        data_dir=DATA_DIR,
        max_samples=2000
    )

    data, label = loader.load()

    loader.summary()
    window_data, window_labels = loader.extract_windows(
        window_size=200
    )
    for label in range(4):
        loader.plot_samples(
            window_data,
            window_labels,
            player_id='player_YunzheChen',
            label=label,
            num_samples=6
        )
    window_data, window_labels


    # Optional: save dataset
    # loader.save(ROOT_DIR / "data" / "processed" / "imu_data.npz")
