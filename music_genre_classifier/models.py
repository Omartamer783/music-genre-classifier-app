"""Keras model definitions for music genre classification."""

from __future__ import annotations


def _tensorflow_imports():
    """Import TensorFlow lazily so preprocessing tests can run without TensorFlow."""
    try:
        from tensorflow.keras import layers, models, regularizers
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for model training. Install it with: pip install tensorflow"
        ) from exc
    return layers, models, regularizers


def create_baseline_cnn(input_shape: tuple[int, int, int], num_classes: int):
    """Create a baseline CNN similar to the original notebook architecture."""
    layers, models, _ = _tensorflow_imports()

    model = models.Sequential(name="baseline_cnn")
    model.add(layers.Input(shape=input_shape))

    model.add(layers.Conv2D(32, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same"))
    model.add(layers.BatchNormalization())

    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same"))
    model.add(layers.BatchNormalization())

    model.add(layers.Conv2D(128, (2, 2), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2), strides=(2, 2), padding="same"))
    model.add(layers.BatchNormalization())

    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


def create_regularized_cnn(input_shape: tuple[int, int, int], num_classes: int):
    """Create a regularized CNN with L2 penalties and global average pooling."""
    layers, models, regularizers = _tensorflow_imports()

    model = models.Sequential(name="regularized_cnn")
    model.add(layers.Input(shape=input_shape))

    model.add(
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            kernel_regularizer=regularizers.l2(0.001),
        )
    )
    model.add(layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same"))
    model.add(layers.BatchNormalization())

    model.add(
        layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            kernel_regularizer=regularizers.l2(0.001),
        )
    )
    model.add(layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same"))
    model.add(layers.BatchNormalization())

    model.add(
        layers.Conv2D(
            128,
            (2, 2),
            activation="relu",
            kernel_regularizer=regularizers.l2(0.001),
        )
    )
    model.add(layers.MaxPooling2D((2, 2), strides=(2, 2), padding="same"))
    model.add(layers.BatchNormalization())

    model.add(layers.GlobalAveragePooling2D())
    model.add(
        layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizers.l2(0.001),
        )
    )
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


def create_crnn(input_shape: tuple[int, int, int], num_classes: int):
    """Create a CNN + LSTM model for temporal audio classification."""
    layers, models, _ = _tensorflow_imports()

    time_steps = input_shape[0]

    model = models.Sequential(name="crnn")
    model.add(layers.Input(shape=input_shape))

    model.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D((1, 2)))
    model.add(layers.BatchNormalization())

    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D((1, 2)))
    model.add(layers.BatchNormalization())

    model.add(layers.Conv2D(256, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D((1, 2)))
    model.add(layers.BatchNormalization())

    model.add(layers.Reshape((time_steps, -1)))
    model.add(layers.LSTM(64, return_sequences=False))
    model.add(layers.Dropout(0.3))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


MODEL_BUILDERS = {
    "baseline_cnn": create_baseline_cnn,
    "regularized_cnn": create_regularized_cnn,
    "crnn": create_crnn,
}


def build_model(model_kind: str, input_shape: tuple[int, int, int], num_classes: int):
    """Build a model by name."""
    if model_kind not in MODEL_BUILDERS:
        valid = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unknown model kind '{model_kind}'. Valid options: {valid}")

    return MODEL_BUILDERS[model_kind](input_shape=input_shape, num_classes=num_classes)
