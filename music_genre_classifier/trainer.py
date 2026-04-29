"""Training pipeline for the music genre classifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AudioConfig
from .data import build_feature_dataset, split_train_validation_test
from .evaluation import evaluate_predictions, save_metrics
from .models import build_model


def _import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for training. Install it with: pip install tensorflow"
        ) from exc
    return tf


def save_label_mapping(label_mapping: dict[str, int], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")


def train_model(
    dataset_dir: str | Path,
    output_dir: str | Path,
    feature_type: str = "mfcc",
    model_kind: str = "regularized_cnn",
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    max_files_per_genre: int | None = None,
    random_state: int = 42,
) -> dict:
    """Train a model and save all artifacts.

    Returns the final metrics dictionary.
    """
    tf = _import_tensorflow()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = AudioConfig()

    X, y, label_mapping = build_feature_dataset(
        dataset_dir=dataset_dir,
        config=config,
        feature_type=feature_type,
        max_files_per_genre=max_files_per_genre,
    )

    X_train, X_validation, X_test, y_train, y_validation, y_test = split_train_validation_test(
        X,
        y,
        random_state=random_state,
    )

    input_shape = tuple(X_train.shape[1:])
    num_classes = len(label_mapping)

    model = build_model(model_kind=model_kind, input_shape=input_shape, num_classes=num_classes)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    probabilities = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    metrics = evaluate_predictions(y_test, y_pred, label_mapping)
    metrics["feature_type"] = feature_type
    metrics["model_kind"] = model_kind
    metrics["input_shape"] = list(input_shape)
    metrics["num_train_examples"] = int(len(X_train))
    metrics["num_validation_examples"] = int(len(X_validation))
    metrics["num_test_examples"] = int(len(X_test))

    model.save(output_dir / "model.keras")
    config.save(output_dir / "audio_config.json")
    save_label_mapping(label_mapping, output_dir / "label_mapping.json")
    save_metrics(metrics, output_dir / "metrics.json")

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(output_dir / "history.csv", index=False)

    return metrics
