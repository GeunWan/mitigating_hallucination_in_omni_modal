"""Build self-contained sample manifests for SER/VSC.

Outputs:
    manifests/ser_sample_manifest.csv    # full CSV row (Utterance, Emotion, wav_path, ...)
    manifests/vsc_sample_manifest.csv    # full CSV row

Commit these to git so every teammate gets the same seed=42 samples.

Usage:
    python -m src.cli.build_manifest --data-root data --out manifests/ \
        --n-per-class 30 --seed 42
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.datasets.loader import PathsConfig, load_benchmark
from src.datasets.sampler import stratified_indices


def _build_ser_vsc(task: str, n_per_class: int, paths: PathsConfig, seed: int, out_dir: str) -> None:
    bench = load_benchmark(task, split="test", paths=paths)
    df = bench.df
    gt_col = bench.gt_column
    idx = stratified_indices(df[gt_col].tolist(), n_per_class=n_per_class, seed=seed)
    subset = df.iloc[idx].reset_index(drop=True)
    out_path = os.path.join(out_dir, f"{task}_sample_manifest.csv")
    subset.to_csv(out_path, index=False)
    print(f"[{task}] wrote {len(subset)} rows → {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="manifests")
    ap.add_argument("--n-per-class", type=int, default=30,
                    help="SER: 30 × 7 classes = 210 samples. VSC: 30 × 6 = 180.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", nargs="+", default=["ser", "vsc"])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = PathsConfig(root=args.data_root)

    for task in args.tasks:
        if task not in {"ser", "vsc"}:
            print(f"[{task}] SKIP (only ser/vsc supported)")
            continue
        try:
            _build_ser_vsc(task, args.n_per_class, paths, args.seed, args.out)
        except FileNotFoundError as e:
            print(f"[{task}] SKIP ({e})")


if __name__ == "__main__":
    main()
