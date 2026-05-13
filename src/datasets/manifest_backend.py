"""Manifest-based benchmark (SER: MELD, VSC: VocalSound).

Expects a CSV with at least `id` and `wav_path` columns plus a GT column.
Negative audio is found via a user-supplied resolver function that maps
(id, gt_label) → absolute wav path, because 황인후의 MELD negative files
are named `<stem>_{0.2|0.5|0.7}.wav` and VocalSound negatives encode
additional suffixes.
"""

from __future__ import annotations
import os
import random
from typing import Callable, Optional
import pandas as pd
from .base import BaseBenchmark, UnifiedSample, read_wav

NegativeResolver = Callable[[str, str], Optional[str]]
"""Returns a negative wav absolute path for a given (sample_id, gt_label),
or None if no negative file exists for this sample."""

class ManifestBenchmark(BaseBenchmark):
    def __init__(
        self,
        task: str,
        manifest_csv: str,
        data_root: str,
        gt_column: str,
        id_column: str = "id",
        wav_column: str = "wav_path",
        negative_resolver: Optional[NegativeResolver] = None,
        target_sr: int = 16000,
    ):
        self.task = task
        self.data_root = data_root
        self.gt_column = gt_column
        self.id_column = id_column
        self.wav_column = wav_column
        self.target_sr = target_sr
        self.negative_resolver = negative_resolver
        self.df = pd.read_csv(manifest_csv)

    def __len__(self) -> int:
        return len(self.df)

    def select(self, indices) -> "ManifestBenchmark":
        new = object.__new__(ManifestBenchmark)
        new.task = self.task
        new.data_root = self.data_root
        new.gt_column = self.gt_column
        new.id_column = self.id_column
        new.wav_column = self.wav_column
        new.target_sr = self.target_sr
        new.negative_resolver = self.negative_resolver
        new.df = self.df.iloc[list(indices)].reset_index(drop=True)
        return new

    def _resolve_wav(self, rel: str, sample_id: str) -> str:
        if os.path.isabs(rel):
            return rel
        candidates = [
            os.path.join(self.data_root, rel),
            os.path.join(self.data_root, f"{sample_id}.wav"),
            os.path.join(self.data_root, "dev", "dev_wav", f"{sample_id}.wav"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return candidates[0]

    def __getitem__(self, idx: int) -> UnifiedSample:
        row = self.df.iloc[idx]
        sample_id = str(row[self.id_column])
        gt = str(row[self.gt_column])

        wav_path = self._resolve_wav(row[self.wav_column], sample_id)
        arr, sr = read_wav(wav_path, self.target_sr)

        neg_arr, neg_sr = None, None
        if self.negative_resolver is not None:
            neg_path = self.negative_resolver(sample_id, gt)
            if neg_path and os.path.exists(neg_path):
                neg_arr, neg_sr = read_wav(neg_path, self.target_sr)

        return UnifiedSample(
            sample_id=sample_id,
            task=self.task,
            audio_array=arr,
            sampling_rate=sr,
            ground_truth=gt,
            negative_audio=neg_arr,
            negative_sr=neg_sr,
            raw={c: row[c] for c in self.df.columns if c != self.wav_column},
        )


def meld_negative_resolver(negative_root: str) -> NegativeResolver:
    """MELD negative wavs are named `<stem>_{0.2|0.5|0.7}.wav` under negative_root.
    Picks one strength at random (deterministic per id) so every original sample
    gets a consistent negative counterpart across runs.
    """

    strengths = ("0.2", "0.5", "0.7")

    def resolve(sample_id: str, _gt: str) -> Optional[str]:
        rng = random.Random(sample_id)
        for s in rng.sample(strengths, k=len(strengths)):
            path = os.path.join(negative_root, f"{sample_id}_{s}.wav")
            if os.path.exists(path):
                return path
        return None

    return resolve


def vocalsound_negative_resolver(negative_root: str) -> NegativeResolver:
    """VocalSound negatives append a class-dependent suffix to the original id,
    e.g. `f3149_0_cough_<mid>_<mid>_<var>.wav`. We glob for the first match.
    """
    import glob

    def resolve(sample_id: str, _gt: str) -> Optional[str]:
        pattern = os.path.join(negative_root, f"{sample_id}_*.wav")
        hits = sorted(glob.glob(pattern))
        return hits[0] if hits else None

    return resolve
