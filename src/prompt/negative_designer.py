from __future__ import annotations
import random
from typing import Any, Optional
from ..config import TASKS

def _collapse_text(label: str) -> str:
    return label.lower().strip()


class GenerativeNegativeDesigner:
    def __init__(
        self,
        task: str,
        strategy: str,
        k_shots: int = 3,
        shot_pool: Any = None,
        seed: int = 42,
        collapse_label: Optional[str] = None,
    ):
        if task not in {"ser", "vsc"}:
            raise ValueError(f"Unsupported task: {task} (only 'ser'/'vsc' kept)")

        cfg = TASKS[task]
        self.task = task
        self.strategy = strategy
        self.labels = list(cfg.labels)
        self.k_shots = len(self.labels) if k_shots > 0 else 0
        self.instruction = cfg.instruction
        self.gt_key = cfg.gt_key
        self.rng = random.Random(seed)
        self.shot_pool = shot_pool
        self.collapse_label = collapse_label
        self.last_shot_indices: list[int] = []

    def _resolved_collapse_label(self) -> Optional[str]:
        if self.strategy != "bias_label_collapse":
            return None
        default = "neutral" if self.task == "ser" else "sneeze"
        return (self.collapse_label or default).lower().strip()

    def _transform(self, gt_text: str, sample_raw: dict) -> str:
        collapse = self._resolved_collapse_label()
        if collapse is not None:
            return _collapse_text(collapse)
        return gt_text

    def _stratified_shot_indices(self, available_indices: list[int]) -> list[int]:
        df = getattr(self.shot_pool, "df", None)
        gt_col = getattr(self.shot_pool, "gt_column", None)
        if df is None or gt_col is None:
            n = min(self.k_shots, len(available_indices))
            return self.rng.sample(available_indices, n)

        by_label: dict[str, list[int]] = {l: [] for l in self.labels}
        for i in available_indices:
            gt = str(df.iloc[i][gt_col]).lower().strip()
            if gt in by_label:
                by_label[gt].append(i)

        label_order = list(self.labels)
        self.rng.shuffle(label_order)

        chosen: list[int] = []
        for label in label_order:
            candidates = by_label[label]
            if not candidates:
                continue
            chosen.append(self.rng.choice(candidates))
        return chosen

    def build_messages(
        self,
        target_audio,
        target_sr: int,
        available_indices: list[int],
    ) -> list[dict]:
        """Return a messages list ready for processor.apply_chat_template."""
        from .instructions import system_prompt

        if self.shot_pool is None or self.k_shots == 0:
            self.last_shot_indices = []
            return [
                {"role": "system", "content": [{"type": "text", "text": system_prompt()}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": target_audio, "sampling_rate": target_sr},
                        {"type": "text", "text": self.instruction},
                    ],
                },
            ]

        shot_indices = self._stratified_shot_indices(available_indices)
        self.last_shot_indices = list(shot_indices)
        messages: list[dict] = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt()}]}
        ]

        for i, shot_idx in enumerate(shot_indices):
            sample = self.shot_pool[shot_idx]
            sample_raw = getattr(sample, "raw", None) or {}
            gt_text = str(sample.ground_truth if hasattr(sample, "ground_truth") else sample[self.gt_key])

            if self.strategy == "positive":
                neg_text = gt_text.lower().strip()
            else:
                neg_text = self._transform(gt_text, sample_raw)

            user_text = f"Example {i + 1}:\n{self.instruction}"
            messages.append({
                "role": "user",
                "content": [
                    {"type": "audio", "audio": sample.audio_array, "sampling_rate": sample.sampling_rate},
                    {"type": "text", "text": user_text},
                ],
            })
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": neg_text}],
            })

        messages.append({
            "role": "user",
            "content": [
                {"type": "audio", "audio": target_audio, "sampling_rate": target_sr},
                {"type": "text", "text": self.instruction},
            ],
        })
        return messages
