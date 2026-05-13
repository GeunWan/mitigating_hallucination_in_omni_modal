"""
Single unified inference entrypoint for all tasks & strategies.

Script e.g.
    python -m src.cli.run_inference \
        --task ser --strategy temporal_shuffling \
        --data-root /workspace/datasets --manifest-mode \
        --out results --k-shots 0 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Optional

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.config import STRATEGY_MAP, TASKS, is_audio_level_strategy
from src.datasets.loader import PathsConfig, load_benchmark, load_benchmark_from_manifest
from src.datasets.sampler import stratified_indices, uniform_indices
from src.model.qwen_omni import QwenOmniRunner
from src.prompt.negative_designer import GenerativeNegativeDesigner


def _select_target_indices(bench, n_samples: int, seed: int) -> list[int]:
    if bench.task in {"ser", "vsc"}:
        labels = bench.df[bench.gt_column].tolist()
        n_classes = len(set(labels))
        per_class = max(1, n_samples // n_classes)
        return stratified_indices(labels, n_per_class=per_class, seed=seed)[:n_samples]
    return uniform_indices(len(bench), n_pick=min(n_samples, len(bench)), seed=seed)


def _sanitize(messages):
    out = []
    for msg in messages:
        clean_content = []
        for part in msg["content"]:
            if part.get("type") == "audio":
                clean_content.append({"type": "audio", "sampling_rate": int(part.get("sampling_rate") or 0)})
            else:
                clean_content.append(part)
        out.append({"role": msg["role"], "content": clean_content})
    return out


def _shot_wav_paths(shot_pool, indices: list[int]) -> list[str]:
    if not indices or shot_pool is None:
        return []
    df = getattr(shot_pool, "df", None)
    if df is None or "wav_path" not in df.columns:
        return []
    return [str(df.iloc[i]["wav_path"]) for i in indices]


def _load_target_and_shots(task, strategy, paths, audio_level, bundle_root, manifest_mode):
    if manifest_mode:
        manifest = os.path.join(bundle_root, task, "sample_manifest.csv")
        target = load_benchmark_from_manifest(
            task=task,
            manifest_path=manifest,
            data_root=bundle_root,
            with_audio_negative=audio_level,
        )
        shot_pool = target if strategy != "zero_shot" and not audio_level else None
        return target, shot_pool, len(target)

    target = load_benchmark(task, "test", paths, with_audio_negative=audio_level)
    shot_pool = load_benchmark(task, "dev", paths) if strategy != "zero_shot" and not audio_level else None
    return target, shot_pool, len(target)


def run_one(
    task: str,
    strategy: str,
    paths: PathsConfig,
    runner: QwenOmniRunner,
    out_dir: str,
    n_samples: int,
    k_shots: int,
    seed: int,
    manifest_mode: bool = False,
    bundle_root: Optional[str] = None,
    alpha: float = 0.0,
    collapse_label: Optional[str] = None,
) -> str:
    audio_level = is_audio_level_strategy(task, strategy)
    cfg = TASKS[task]

    target, shot_pool, _ = _load_target_and_shots(
        task, strategy, paths, audio_level, bundle_root, manifest_mode
    )

    if not manifest_mode:
        target_idx = _select_target_indices(target, n_samples, seed)
        target = target.select(target_idx)

    designer = None
    if not audio_level:
        designer = GenerativeNegativeDesigner(
            task=task,
            strategy=strategy,
            k_shots=0 if strategy == "zero_shot" else k_shots,
            shot_pool=shot_pool,
            seed=seed,
            collapse_label=collapse_label,
        )

    if alpha > 0.0:
        save_dir = os.path.join(out_dir, f"{task}_results", strategy)
    else:
        save_dir = os.path.join(out_dir, f"{task}_results")
    os.makedirs(save_dir, exist_ok=True)
    alpha_str = f"_alpha_{alpha}" if alpha > 0.0 else ""
    save_path = os.path.join(save_dir, f"results_{task}_{strategy}{alpha_str}.jsonl")
    open(save_path, "w").close()

    if shot_pool is not None:
        base_indices = list(range(len(shot_pool)))
    else:
        base_indices = []

    designer_pos = None
    if alpha > 0.0 and not audio_level and shot_pool is not None:
        designer_pos = GenerativeNegativeDesigner(
            task=task, strategy="positive",
            k_shots=k_shots,
            shot_pool=shot_pool, seed=seed,
        )

    shot_pool_is_target = (shot_pool is target)

    for idx, sample in enumerate(tqdm(target.iter_samples(), total=len(target), desc=f"{task}/{strategy}")):
        try:
            if shot_pool_is_target:
                available_indices = [i for i in base_indices if i != idx]
            else:
                available_indices = base_indices

            if audio_level:
                if sample.negative_audio is None:
                    continue
                messages_neg = QwenOmniRunner.simple_messages(sample.negative_audio, sample.negative_sr, cfg.instruction)
            else:
                messages_neg = designer.build_messages(
                    target_audio=sample.audio_array,
                    target_sr=sample.sampling_rate,
                    available_indices=available_indices,
                )

            messages_pos = None
            if alpha > 0.0:
                if audio_level:
                    messages_pos = QwenOmniRunner.simple_messages(sample.audio_array, sample.sampling_rate, cfg.instruction)
                else:
                    messages_pos = designer_pos.build_messages(
                        target_audio=sample.audio_array, target_sr=sample.sampling_rate,
                        available_indices=available_indices,
                    )

                pred = runner.generate_cd(
                    messages_pos, messages_neg, task=task, alpha=alpha,
                )
            else:
                pred = runner.generate(messages_neg, task=task, max_new_tokens=256 if not audio_level else 128)

            record = {
                "sample_index": idx,
                "sample_id": sample.sample_id,
                "task": task,
                "strategy": strategy,
                "ground_truth": str(sample.ground_truth),
                "model_prediction": pred,
                "is_audio_level": audio_level,
                "n_shots": 0 if audio_level else designer.k_shots,
                "alpha": alpha,
                "collapse_label": collapse_label,
            }
            if alpha > 0.0 and messages_pos is not None:
                record["prompt_pos"] = _sanitize(messages_pos)
                record["prompt_neg"] = _sanitize(messages_neg)
            else:
                record["prompt"] = _sanitize(messages_neg)

            if not audio_level and designer is not None:
                record["shot_wav_paths_neg"] = _shot_wav_paths(shot_pool, designer.last_shot_indices)
                if designer_pos is not None:
                    record["shot_wav_paths_pos"] = _shot_wav_paths(shot_pool, designer_pos.last_shot_indices)

            with open(save_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        except Exception as e:
            print(f"[{task}/{strategy}] sample {idx} error: {e}")
            traceback.print_exc()
            continue

    print(f"[{task}/{strategy}] done → {save_path}")
    return save_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--strategy", required=True,
                    help="one of STRATEGY_MAP[task] or 'all'")
    ap.add_argument("--data-root", default="data",
                    help="In manifest mode, pass the bundle root (e.g. /workspace/bundle).")
    ap.add_argument("--manifest-mode", action="store_true",
                    help="Load from per-task sample_manifest under data-root (no Arrow needed).")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--k-shots", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-name", default=QwenOmniRunner.DEFAULT_MODEL)
    ap.add_argument("--alpha", type=float, default=0.0, 
                    help="Weight for Contrastive Decoding. CD mode is activated when alpha > 0.")
    ap.add_argument("--collapse-label", default=None,
                    help="Target label to use in 'auto_collapse' strategy. Defaults to 'sneeze' (VSC) or 'neutral' (SER) if not specified.")
    args = ap.parse_args()

    paths = PathsConfig(root=args.data_root)
    runner = QwenOmniRunner(model_name=args.model_name)
    bundle_root = args.data_root if args.manifest_mode else None

    strategies = STRATEGY_MAP[args.task] if args.strategy == "all" else (args.strategy,)
    for s in strategies:
        run_one(
            args.task, s, paths, runner, args.out,
            args.n_samples, args.k_shots, args.seed,
            manifest_mode=args.manifest_mode,
            bundle_root=bundle_root,
            alpha=args.alpha,
            collapse_label=args.collapse_label,
        )


if __name__ == "__main__":
    main()