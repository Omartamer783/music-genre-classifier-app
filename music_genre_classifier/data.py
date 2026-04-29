"""Dataset discovery, loading, and splitting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .config import AudioConfig, SUPPORTED_AUDIO_EXTENSIONS
from .features import FeatureType, extract_segments_from_file


@dataclass(frozen=True)
class AudioRecord:
    """One audio file and its genre label."""

    path: Path
    genre: str
    label: int


def discover_audio_files(dataset_dir: str | Path) -> tuple[list[AudioRecord], dict[str, int]]:
    """Discover audio files in a genre-per-folder dataset.

    Returns a list of records and a mapping from genre name to integer label.
    """
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    genre_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if not genre_dirs:
        raise ValueError(f"No genre folders found inside: {dataset_dir}")

    genre_to_label = {genre_dir.name: index for index, genre_dir in enumerate(genre_dirs)}
    records: list[AudioRecord] = []

    for genre_dir in genre_dirs:
        label = genre_to_label[genre_dir.name]
        for audio_path in sorted(genre_dir.iterdir()):
            if audio_path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                records.append(AudioRecord(path=audio_path, genre=genre_dir.name, label=label))

    if not records:
        raise ValueError(f"No supported audio files found inside: {dataset_dir}")

    return records, genre_to_label


def summarize_dataset(dataset_dir: str | Path) -> dict:
    """Return counts by genre for a dataset folder."""
    records, mapping = discover_audio_files(dataset_dir)
    counts = Counter(record.genre for record in records)
    return {
        "num_files": len(records),
        "num_classes": len(mapping),
        "genres": sorted(mapping.keys()),
        "counts_by_genre": dict(sorted(counts.items())),
    }


def build_feature_dataset(
    dataset_dir: str | Path,
    config: AudioConfig,
    feature_type: FeatureType = "mfcc",
    max_files_per_genre: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Convert all audio files in a dataset into segment-level features.

    Each full track contributes ``config.num_segments`` training examples.
    """
    records, genre_to_label = discover_audio_files(dataset_dir)

    if max_files_per_genre is not None:
        kept_records: list[AudioRecord] = []
        seen: Counter[str] = Counter()
        for record in records:
            if seen[record.genre] < max_files_per_genre:
                kept_records.append(record)
                seen[record.genre] += 1
        records = kept_records

    feature_batches: list[np.ndarray] = []
    labels: list[int] = []

    for record in records:
        try:
            segments = extract_segments_from_file(record.path, config, feature_type=feature_type)
            feature_batches.append(segments)
            labels.extend([record.label] * len(segments))
        except Exception as exc:
            print(f"[warning] Skipping {record.path}: {exc}")

    if not feature_batches:
        raise RuntimeError("No features were extracted. Check audio files and dataset path.")

    X = np.concatenate(feature_batches, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    return X, y, genre_to_label


def split_train_validation_test(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.25,
    validation_size: float = 0.20,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create train, validation, and test splits.

    ``validation_size`` is applied to the temporary training set after removing
    the test set.
    """
    X_train_temp, X_test, y_train_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_temp,
        y_train_temp,
        test_size=validation_size,
        stratify=y_train_temp,
        random_state=random_state,
    )

    return X_train, X_validation, X_test, y_train, y_validation, y_test
