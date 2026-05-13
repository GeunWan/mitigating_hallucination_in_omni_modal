"""Copy the sampled SER/VSC data into a compact upload bundle.

Reads the manifests produced by `build_manifest.py` and copies only the
sampled positive wavs + their 황인후 negative counterparts.

Bundle layout (matches what `load_benchmark_from_manifest` expects):

    bundle/
      ser/
        sample_manifest.csv
        positive/test/test_wav/dia0_utt0.wav ...
        negative/dia0_utt0_0.5.wav ...
      vsc/
        sample_manifest.csv
        positive/test/test_wav/f2750_0_cough.wav ...
        negative/f2750_0_cough_<...>.wav ...
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.datasets.loader import PathsConfig
from src.datasets.manifest_backend import (
    ManifestBenchmark,
    meld_negative_resolver,
    vocalsound_negative_resolver,
)


def _copy(src: str, dst: str) -> int:
    if not os.path.exists(src):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return os.path.getsize(src)


def pack_ser_vsc(task: str, paths: PathsConfig, manifest_csv: str, bundle_root: str) -> None:
    df = pd.read_csv(manifest_csv)

    pos_root_src = paths.abs_(paths.ser_root if task == "ser" else paths.vsc_root)
    neg_root_src = paths.abs_(paths.ser_neg_test if task == "ser" else paths.vsc_neg_test)

    # Use the real loader to resolve wav paths (handles the VSC audio_16k fallback).
    bench = ManifestBenchmark(
        task=task,
        manifest_csv=manifest_csv,
        data_root=pos_root_src,
        gt_column="Emotion" if task == "ser" else "label",
    )
    resolver = (meld_negative_resolver if task == "ser" else vocalsound_negative_resolver)(neg_root_src)

    out_root = os.path.join(bundle_root, task)
    out_pos = os.path.join(out_root, "positive")
    out_neg = os.path.join(out_root, "negative")

    n_pos = n_neg = bytes_total = 0
    for _, row in df.iterrows():
        sid = str(row["id"])
        gt = str(row["Emotion" if task == "ser" else "label"])

        pos_src = bench._resolve_wav(row["wav_path"], sid)
        # Preserve relative layout (positive/test/test_wav/<file>) so the CSV wav_path still resolves.
        rel = os.path.relpath(pos_src, pos_root_src)
        b1 = _copy(pos_src, os.path.join(out_pos, rel))

        neg_src = resolver(sid, gt)
        b2 = 0
        if neg_src and os.path.exists(neg_src):
            b2 = _copy(neg_src, os.path.join(out_neg, os.path.basename(neg_src)))

        if b1: n_pos += 1
        if b2: n_neg += 1
        bytes_total += b1 + b2

    shutil.copy2(manifest_csv, os.path.join(out_root, "sample_manifest.csv"))
    print(f"[{task}] pos={n_pos} neg={n_neg} wavs, ~{bytes_total // (1024*1024)} MB → {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--out", default="bundle")
    args = ap.parse_args()

    paths = PathsConfig(root=args.data_root)
    os.makedirs(args.out, exist_ok=True)

    for task in ("ser", "vsc"):
        m = os.path.join(args.manifests, f"{task}_sample_manifest.csv")
        if os.path.exists(m):
            pack_ser_vsc(task, paths, m, args.out)


if __name__ == "__main__":
    main()
