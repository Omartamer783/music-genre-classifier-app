"""Audio loading and feature extraction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from .config import AudioConfig

FeatureType = Literal["mfcc", "melspec"]


def _import_librosa():
    """Import librosa lazily so lightweight commands and tests start quickly."""
    try:
        import librosa
    except ImportError as exc:
        raise ImportError("librosa is required for audio feature extraction. Install it with: pip install librosa") from exc
    return librosa


def load_audio_file(audio_path: str | Path, config: AudioConfig) -> np.ndarray:
    """Load an audio file using the configured sample rate.

    The returned signal is mono and has dtype float32/float64 depending on librosa.
    """
    librosa = _import_librosa()
    signal, _ = librosa.load(str(audio_path), sr=config.sample_rate, mono=True)
    return signal


def fix_num_frames(feature: np.ndarray, expected_frames: int) -> np.ndarray:
    """Pad or trim a feature matrix to a fixed number of time frames.

    Parameters
    ----------
    feature:
        Matrix shaped as ``(frames, feature_dim)``.
    expected_frames:
        Target number of time frames.

    Returns
    -------
    np.ndarray
        Matrix with exactly ``expected_frames`` rows.
    """
    if feature.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {feature.shape}")

    current_frames = feature.shape[0]

    if current_frames == expected_frames:
        return feature

    if current_frames > expected_frames:
        return feature[:expected_frames, :]

    pad_rows = expected_frames - current_frames
    return np.pad(feature, pad_width=((0, pad_rows), (0, 0)), mode="constant")


def extract_mfcc_from_signal(
    signal: np.ndarray,
    config: AudioConfig,
) -> np.ndarray:
    """Extract MFCC features from one signal segment.

    Output shape is ``(expected_frames, num_mfcc)``.
    """
    librosa = _import_librosa()
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=config.sample_rate,
        n_mfcc=config.num_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    mfcc = mfcc.T
    return fix_num_frames(mfcc, config.expected_frames)


def extract_melspec_from_signal(
    signal: np.ndarray,
    config: AudioConfig,
) -> np.ndarray:
    """Extract log-Mel-spectrogram features from one signal segment.

    Output shape is ``(expected_frames, n_mels)``.
    """
    librosa = _import_librosa()
    melspec = librosa.feature.melspectrogram(
        y=signal,
        sr=config.sample_rate,
        n_mels=config.n_mels,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    melspec_db = librosa.power_to_db(melspec, ref=np.max)
    melspec_db = melspec_db.T
    return fix_num_frames(melspec_db, config.expected_frames)


def split_signal_into_segments(signal: np.ndarray, config: AudioConfig) -> list[np.ndarray]:
    """Split an audio signal into fixed-length segments.

    If a file is shorter than the configured 30 seconds, it is padded with zeros.
    If it is longer, only the first configured track duration is used.
    """
    target_length = config.samples_per_track

    if len(signal) < target_length:
        signal = np.pad(signal, (0, target_length - len(signal)), mode="constant")
    elif len(signal) > target_length:
        signal = signal[:target_length]

    segments = []
    for index in range(config.num_segments):
        start = index * config.samples_per_segment
        end = start + config.samples_per_segment
        segments.append(signal[start:end])
    return segments


def extract_segments_from_signal(
    signal: np.ndarray,
    config: AudioConfig,
    feature_type: FeatureType = "mfcc",
) -> np.ndarray:
    """Extract features for all segments of a signal.

    Returns
    -------
    np.ndarray
        Array shaped as ``(num_segments, frames, feature_dim, 1)``.
    """
    segments = split_signal_into_segments(signal, config)

    if feature_type == "mfcc":
        features = [extract_mfcc_from_signal(segment, config) for segment in segments]
    elif feature_type == "melspec":
        features = [extract_melspec_from_signal(segment, config) for segment in segments]
    else:
        raise ValueError(f"Unsupported feature_type: {feature_type}")

    features_array = np.asarray(features, dtype=np.float32)
    return features_array[..., np.newaxis]


def extract_segments_from_file(
    audio_path: str | Path,
    config: AudioConfig,
    feature_type: FeatureType = "mfcc",
) -> np.ndarray:
    """Load one audio file and extract segment-level features."""
    signal = load_audio_file(audio_path, config)
    return extract_segments_from_signal(signal, config, feature_type=feature_type)


def infer_feature_type_from_shape(input_shape: tuple[int, int, int]) -> str:
    """Infer the feature type from a model input shape."""
    _, feature_dim, channels = input_shape
    if channels != 1:
        raise ValueError(f"Expected 1 channel, got {channels}")

    if feature_dim == 13:
        return "mfcc"
    if feature_dim == 128:
        return "melspec"
    return "unknown"
