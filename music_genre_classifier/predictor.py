"""Prediction utilities for saved genre-classification models."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .config import AudioConfig
from .features import FeatureType, extract_segments_from_file


@dataclass(frozen=True)
class GenrePrediction:
    """Prediction result for one audio file."""

    label: str
    confidence: float
    probabilities: dict[str, float]


def _import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for prediction. Install it with: pip install tensorflow"
        ) from exc
    return tf


def load_label_mapping(model_dir: str | Path) -> dict[str, int]:
    model_dir = Path(model_dir)
    mapping_path = model_dir / "label_mapping.json"
    return json.loads(mapping_path.read_text(encoding="utf-8"))


def load_prediction_artifacts(model_dir: str | Path):
    """Load model, audio configuration, and label mapping."""
    tf = _import_tensorflow()
    model_dir = Path(model_dir)

    model = tf.keras.models.load_model(model_dir / "model.keras")
    config = AudioConfig.load(model_dir / "audio_config.json")
    label_mapping = load_label_mapping(model_dir)

    return model, config, label_mapping


def predict_genre(
    audio_path: str | Path,
    model_dir: str | Path,
    feature_type: FeatureType = "mfcc",
) -> GenrePrediction:
    """Predict the genre of an audio file.

    The model predicts each segment independently, then the probabilities are
    averaged to produce one song-level prediction.
    """
    model, config, label_mapping = load_prediction_artifacts(model_dir)
    index_to_label = {index: label for label, index in label_mapping.items()}

    segments = extract_segments_from_file(audio_path, config, feature_type=feature_type)

    probabilities_by_segment = model.predict(segments, verbose=0)
    mean_probabilities = probabilities_by_segment.mean(axis=0)

    probabilities = {
        index_to_label[index]: float(probability)
        for index, probability in enumerate(mean_probabilities)
    }

    best_index = int(np.argmax(mean_probabilities))
    best_label = index_to_label[best_index]

    return GenrePrediction(
        label=best_label,
        confidence=float(mean_probabilities[best_index]),
        probabilities=dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True)),
    )


def top_k_predictions(prediction: GenrePrediction, k: int = 3) -> list[tuple[str, float]]:
    """Return the top-k labels and probabilities."""
    return list(prediction.probabilities.items())[:k]
