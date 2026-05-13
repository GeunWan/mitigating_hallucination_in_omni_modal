"""Unified sample abstraction so inference/metrics code is task-agnostic."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import numpy as np


@dataclass
class UnifiedSample:
    sample_id: str
    task: str                         # "asr" | "s2tt" | "ser" | "vsc"
    audio_array: np.ndarray           # float32, mono
    sampling_rate: int                # Hz (expected 16000 after load)
    ground_truth: Any                 # str for asr/s2tt, label str for ser/vsc
    negative_audio: Optional[np.ndarray] = None
    negative_sr: Optional[int] = None
    raw: dict = field(default_factory=dict)  # extra fields (speaker, sentence, ...)


class BaseBenchmark:
    """Common interface for all task benchmarks.

    Subclasses implement __len__, __getitem__, and iter_samples.
    The target set is what we evaluate on; the shot pool is what few-shot examples
    are drawn from.
    """

    task: str

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> UnifiedSample:
        raise NotImplementedError

    def iter_samples(self) -> Iterator[UnifiedSample]:
        for i in range(len(self)):
            yield self[i]


def decode_audio_bytes(audio_info: dict) -> tuple[np.ndarray, int]:
    """Decode HF Audio(decode=False) entry → (float32 mono array, sr)."""
    import soundfile as sf

    if audio_info.get("bytes"):
        arr, sr = sf.read(io.BytesIO(audio_info["bytes"]))
    else:
        arr, sr = sf.read(audio_info["path"])
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, sr


def resample_if_needed(arr: np.ndarray, sr: int, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    if sr == target_sr:
        return arr, sr
    import librosa

    arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
    return arr, target_sr


def read_wav(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    import soundfile as sf

    arr, sr = sf.read(path)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return resample_if_needed(arr, sr, target_sr)
