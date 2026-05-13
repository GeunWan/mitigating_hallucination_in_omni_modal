"""
Audio Negative Generator — Temporal Shuffling
==============================================
Input/Output Path:
    Input path : datasets/ser/positive/
    Output path : datasets/ser/negative/

File name rules:
    dia2_utt2.wav  →  dia2_utt2_0.2.wav
    (suffix = --chunk-sec value)

Script e.g.
    python src/audio/generate_temporal_shuffling.py \
      --chunk-sec 0.2 --seed 42
"""

from __future__ import annotations

import argparse
import random
import warnings
from pathlib import Path
from typing import Optional
import numpy as np
import soundfile as sf
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

def temporal_shuffle(
    audio: np.ndarray,
    sr: int,
    chunk_sec: float = 0.2,
    seed: Optional[int] = None,
) -> np.ndarray:

    if len(audio) == 0:
        return audio.copy()

    chunk_size = int(sr * chunk_sec)
    if chunk_size <= 0:
        raise ValueError(f"chunk_sec={chunk_sec} is too small. sr={sr}")

    chunks = [audio[i : i + chunk_size] for i in range(0, len(audio), chunk_size)]

    if len(chunks) <= 1:
        return audio.copy()

    rng = random.Random(seed)
    rng.shuffle(chunks)

    return np.concatenate(chunks).astype(audio.dtype)

def build_dst_path(
    src_path: Path,
    input_dir: Path,
    output_dir: Path,
    chunk_sec: float,
) -> Path:
    rel = src_path.relative_to(input_dir)
    stem = src_path.stem
    suffix_str = f"{chunk_sec:g}"
    new_name = f"{stem}_{suffix_str}.wav"
    return output_dir / rel.parent / new_name


def process_file(
    src_path: Path,
    dst_path: Path,
    chunk_sec: float,
    seed: Optional[int],
    overwrite: bool,
) -> str:

    if dst_path.exists() and not overwrite:
        return "skipped"

    try:
        audio, sr = sf.read(str(src_path), dtype="float32", always_2d=False)

        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        neg_audio = temporal_shuffle(audio, sr, chunk_sec=chunk_sec, seed=seed)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_path), neg_audio, sr, subtype="PCM_16")
        return "success"

    except Exception as e:
        print(f"\n[ERROR] {src_path.name}: {e}")
        return "failed"


def collect_wav_files(input_dir: Path, recursive: bool) -> list[Path]:
    pattern = "**/*.wav" if recursive else "*.wav"
    files = sorted(input_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Could not find .wav files in '{input_dir}'.")
    return files

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Temporal Shuffle Negative Audio Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--input-dir", type=Path,
        default=Path("datasets/ser/positive/"),
        help="Directory containing the original .wav files",
    )
    ap.add_argument(
        "--output-dir", type=Path,
        default=Path("datasets/ser/negative/"),
        help="Directory to save the negative audio files",
    )
    ap.add_argument(
        "--chunk-sec", type=float, default=0.2,
        help="Chunk length for shuffling (in seconds). Used as filename suffix. e.g., 0.2 -> dia2_utt2_0.2.wav",
    )
    ap.add_argument(
        "--seed", type=int, default=42,
        help="Random seed. If -1, uses a filename-based seed for each file.",
    )
    ap.add_argument(
        "--recursive", action="store_true",
        help="Recursively search subdirectories of input-dir",
    )
    ap.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing output files",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    input_dir: Path = args.input_dir.resolve()
    output_dir: Path = args.output_dir.resolve()
    seed: Optional[int] = None if args.seed == -1 else args.seed

    wav_files = collect_wav_files(input_dir, args.recursive)
    print(f"Found {len(wav_files)} file(s) in total\n")

    counts = {"success": 0, "skipped": 0, "failed": 0}

    for src_path in tqdm(wav_files, desc="Generating negatives", unit="file"):
        dst_path = build_dst_path(src_path, input_dir, output_dir, args.chunk_sec)
        file_seed = seed if seed is not None else (hash(src_path.name) & 0xFFFFFFFF)
        result = process_file(src_path, dst_path, args.chunk_sec, file_seed, args.overwrite)
        counts[result] += 1

    print("\n[Complete]")
    print(f"  Success  : {counts['success']}")
    print(f"  Skipped  : {counts['skipped']} (already exists, use --overwrite to replace)")
    print(f"  Failed   : {counts['failed']}")
    print(f"  Saved to : {output_dir}")

if __name__ == "__main__":
    main()