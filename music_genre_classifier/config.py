"""Configuration objects for audio preprocessing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class AudioConfig:
    """Signal-processing configuration used across training and inference."""

    sample_rate: int = 22050
    track_duration: int = 30
    num_segments: int = 10
    n_fft: int = 2048
    hop_length: int = 512
    num_mfcc: int = 13
    n_mels: int = 128

    @property
    def samples_per_track(self) -> int:
        return self.sample_rate * self.track_duration

    @property
    def samples_per_segment(self) -> int:
        return int(self.samples_per_track / self.num_segments)

    @property
    def expected_frames(self) -> int:
        return math.ceil(self.samples_per_segment / self.hop_length)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "AudioConfig":
        return cls(**values)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AudioConfig":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".au", ".mp3", ".flac", ".ogg", ".m4a"}
SUPPORTED_FEATURE_TYPES = {"mfcc", "melspec"}
