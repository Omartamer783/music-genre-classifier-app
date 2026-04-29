from pathlib import Path
import wave

import numpy as np

from music_genre_classifier.data import discover_audio_files, summarize_dataset


def _write_tiny_wav(path: Path, sample_rate: int = 8000):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (np.zeros(sample_rate, dtype=np.int16)).tobytes()
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples)


def test_discover_audio_files_reads_genre_folders(tmp_path):
    _write_tiny_wav(tmp_path / "rock" / "rock_001.wav")
    _write_tiny_wav(tmp_path / "jazz" / "jazz_001.wav")

    records, mapping = discover_audio_files(tmp_path)

    assert len(records) == 2
    assert set(mapping.keys()) == {"jazz", "rock"}


def test_summarize_dataset_counts_files(tmp_path):
    _write_tiny_wav(tmp_path / "rock" / "rock_001.wav")
    _write_tiny_wav(tmp_path / "rock" / "rock_002.wav")
    _write_tiny_wav(tmp_path / "jazz" / "jazz_001.wav")

    summary = summarize_dataset(tmp_path)

    assert summary["num_files"] == 3
    assert summary["counts_by_genre"]["rock"] == 2
    assert summary["counts_by_genre"]["jazz"] == 1
