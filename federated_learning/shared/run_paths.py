"""Repository paths and experiment output reservation, independent of working directory."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FL_DIR = PROJECT_ROOT / "federated_learning"
INGESTION_DIR = PROJECT_ROOT / "data" / "ingestion_data"
RESULTS_DIR = FL_DIR / "training" / "results"
MODELS_DIR = FL_DIR / "models"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def folder_name(value):
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError(f"Expected a single folder name, got {value!r}")
    return value


def resolve_data_dir(player=None, data_dir=None):
    if (player is None) == (data_dir is None):
        raise ValueError("Select --player NAME or --data-dir PATH")
    path = INGESTION_DIR / folder_name(player) if player is not None else Path(data_dir)
    if not path.is_dir():
        available = sorted(p.name for p in INGESTION_DIR.iterdir() if p.is_dir()) if INGESTION_DIR.exists() else []
        raise ValueError(f"Dataset folder does not exist: {path}. Exported players: {', '.join(available) or '(none)'}")
    return path.resolve()


def reserve_run(run_id, participant):
    """Different participants may share a run, but existing outputs are never reused."""
    run_id = folder_name(run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%fZ"))
    participant = folder_name(participant)
    result_dir = RESULTS_DIR / run_id / participant
    model_dir = MODELS_DIR / run_id / participant
    if result_dir.exists() or model_dir.exists():
        raise ValueError(f"Outputs already exist for {run_id}/{participant}; choose a new --run-id. Existing files are preserved.")
    result_dir.mkdir(parents=True, exist_ok=False)
    model_dir.mkdir(parents=True, exist_ok=False)
    return run_id, result_dir, model_dir


def write_metadata(directory, metadata):
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def dataset_hashes(data_dir):
    names = [f"y_{split}.bin" for split in ("train", "val", "test")]
    names += [f"X_{split}_raw.bin" for split in ("train", "val", "test")]
    names += ["initial_weights.bin", "mean.bin", "variance.bin"]
    return {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in names}
