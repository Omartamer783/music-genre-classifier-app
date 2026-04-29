import numpy as np

from music_genre_classifier.config import AudioConfig
from music_genre_classifier.features import (
    fix_num_frames,
    infer_feature_type_from_shape,
    split_signal_into_segments,
)


def test_fix_num_frames_trims_long_matrix():
    feature = np.ones((20, 13))
    fixed = fix_num_frames(feature, expected_frames=10)
    assert fixed.shape == (10, 13)


def test_fix_num_frames_pads_short_matrix():
    feature = np.ones((5, 13))
    fixed = fix_num_frames(feature, expected_frames=10)
    assert fixed.shape == (10, 13)
    assert np.allclose(fixed[:5], 1)
    assert np.allclose(fixed[5:], 0)


def test_split_signal_into_configured_number_of_segments():
    config = AudioConfig(sample_rate=100, track_duration=10, num_segments=5, hop_length=10)
    signal = np.arange(config.samples_per_track)
    segments = split_signal_into_segments(signal, config)
    assert len(segments) == 5
    assert all(len(segment) == config.samples_per_segment for segment in segments)


def test_split_signal_pads_short_audio():
    config = AudioConfig(sample_rate=100, track_duration=10, num_segments=5, hop_length=10)
    signal = np.arange(300)
    segments = split_signal_into_segments(signal, config)
    assert len(segments) == 5
    assert all(len(segment) == 200 for segment in segments)


def test_infer_feature_type_from_shape():
    assert infer_feature_type_from_shape((130, 13, 1)) == "mfcc"
    assert infer_feature_type_from_shape((130, 128, 1)) == "melspec"
