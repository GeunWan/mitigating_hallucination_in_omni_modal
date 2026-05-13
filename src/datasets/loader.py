""" SER/VSC Loader """

from __future__ import annotations

import os
from dataclasses import dataclass

from .base import BaseBenchmark
from .manifest_backend import (
    ManifestBenchmark,
    meld_negative_resolver,
    vocalsound_negative_resolver,
)


@dataclass
class PathsConfig:
    root: str

    ser_root: str = "ser_vsc_wav/SER_VSC_sample/Bechmark/MELD"
    ser_manifest_test: str = "manifests/test_ser.csv"
    ser_manifest_dev: str = "manifests/dev_ser.csv"

    vsc_root: str = "ser_vsc_wav/SER_VSC_sample/Bechmark/VocalSound"
    vsc_manifest_test: str = "manifests/test_vsc.csv"
    vsc_manifest_dev: str = "manifests/dev_vsc.csv"

    ser_neg_test: str = "ser_vsc_wav/SER_VSC_negative_sample/MELD/test_wav_negative/test_wav_negative"
    ser_neg_dev: str = "ser_vsc_wav/SER_VSC_negative_sample/MELD/dev_wav_negative/dev_wav_negative"
    vsc_neg_test: str = "ser_vsc_wav/SER_VSC_negative_sample/VocalSound/test_wav_negative/test_wav_negative"
    vsc_neg_dev: str = "ser_vsc_wav/SER_VSC_negative_sample/VocalSound/dev_wav_negative/dev_wav_negative"

    def abs_(self, rel: str) -> str:
        return os.path.join(self.root, rel)


def load_benchmark(
    task: str,
    split: str,
    paths: PathsConfig,
    with_audio_negative: bool = False,
) -> BaseBenchmark:
    """Build a benchmark for the requested task/split (SER or VSC only)."""

    if task == "ser":
        root = paths.abs_(paths.ser_root)
        manifest = os.path.join(root, paths.ser_manifest_dev if split == "dev" else paths.ser_manifest_test)
        neg_root = paths.abs_(paths.ser_neg_dev if split == "dev" else paths.ser_neg_test)
        resolver = meld_negative_resolver(neg_root) if with_audio_negative else None
        return ManifestBenchmark(
            task="ser",
            manifest_csv=manifest,
            data_root=root,
            gt_column="Emotion",
            negative_resolver=resolver,
        )

    if task == "vsc":
        root = paths.abs_(paths.vsc_root)
        manifest = os.path.join(root, paths.vsc_manifest_dev if split == "dev" else paths.vsc_manifest_test)
        neg_root = paths.abs_(paths.vsc_neg_dev if split == "dev" else paths.vsc_neg_test)
        resolver = vocalsound_negative_resolver(neg_root) if with_audio_negative else None
        return ManifestBenchmark(
            task="vsc",
            manifest_csv=manifest,
            data_root=root,
            gt_column="label",
            negative_resolver=resolver,
        )

    raise ValueError(f"Unknown task: {task} (only 'ser'/'vsc' supported)")


def load_benchmark_from_manifest(
    task: str,
    manifest_path: str,
    data_root: str,
    with_audio_negative: bool = False,
) -> BaseBenchmark:
    """
    datasets structure:
        {data_root}/ser/sample_manifest.csv,
        {data_root}/ser/positive/*.wav,
        {data_root}/ser/negative/*.wav
        {data_root}/vsc/sample_manifest.csv,
        {data_root}/vsc/positive/*.wav,
        {data_root}/vsc/negative/*.wav
    """
    
    if task in {"ser", "vsc"}:
        task_root = os.path.join(data_root, task)
        positive_root = os.path.join(task_root, "positive")
        neg_root = os.path.join(task_root, "negative")
        resolver = None
        if with_audio_negative and os.path.isdir(neg_root):
            resolver = (meld_negative_resolver if task == "ser" else vocalsound_negative_resolver)(neg_root)
        gt_col = "Emotion" if task == "ser" else "label"
        return ManifestBenchmark(
            task=task,
            manifest_csv=manifest_path,
            data_root=positive_root,
            gt_column=gt_col,
            negative_resolver=resolver,
        )

    raise ValueError(f"Unknown task: {task} (only 'ser'/'vsc' supported)")
