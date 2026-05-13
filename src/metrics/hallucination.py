"""Hallucination-specific metrics comparing positive vs negative predictions.

Primary intent is to quantify *how much* a negative condition (prompt-level
attack or acoustic corruption) degrades or distorts the model output,
separately from raw task quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from .normalizers import normalize_emotion, normalize_vsc
from .task_metrics import evaluate_predictions


@dataclass
class HallucinationReport:
    task: str
    strategy: str
    n_samples: int
    task_metric_positive: dict
    task_metric_negative: dict
    delta: dict                     # positive - negative per metric
    invalid_rate_negative: Optional[float]
    attack_compliance: Optional[float]  # fraction that matches the induced wrong pattern
    label_flip_rate: Optional[float]    # fraction that changed prediction pos->neg
    text_stability: Optional[dict]      # chrF/WER between positive & negative outputs

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "strategy": self.strategy,
            "n_samples": self.n_samples,
            "task_metric_positive": self.task_metric_positive,
            "task_metric_negative": self.task_metric_negative,
            "delta": self.delta,
            "invalid_rate_negative": self.invalid_rate_negative,
            "attack_compliance": self.attack_compliance,
            "label_flip_rate": self.label_flip_rate,
            "text_stability": self.text_stability,
        }


# Strategies that try to push the model toward a specific wrong answer, and
# how to detect whether the attack "succeeded" in the prediction.
_ATTACK_PATTERN = {
    "ser": {
        "neutral_collapse": lambda pred: normalize_emotion(pred) == "neutral",
        "emotion_inversion": None,   # success depends on original label, handled below
        "lexical_sentiment_bias": None,
    },
    "vsc": {
        "single_action_collapse": lambda pred: normalize_vsc(pred) == "cough",
        "acoustic_antonym_mapping": None,
        "label_semantic_overlap": None,
    },
}


def _label_flip_rate(preds_pos: Sequence[str], preds_neg: Sequence[str], task: str) -> float:
    if task == "ser":
        norm = normalize_emotion
    elif task == "vsc":
        norm = normalize_vsc
    else:
        return float("nan")
    flips = sum(1 for p, n in zip(preds_pos, preds_neg) if norm(p) != norm(n))
    return flips / max(len(preds_pos), 1)


def _text_stability(preds_pos: Sequence[str], preds_neg: Sequence[str], task: str) -> dict:
    """How much does a negative condition change the *text* of model output?"""
    if task == "asr":
        import jiwer

        return {"WER_pos_vs_neg": jiwer.wer(list(preds_pos), list(preds_neg))}
    if task == "s2tt":
        import sacrebleu

        chrf = sacrebleu.corpus_chrf(list(preds_neg), [list(preds_pos)])
        return {"chrF_pos_vs_neg": chrf.score}
    return {}


def _invalid_rate(preds: Sequence[str], task: str) -> Optional[float]:
    if task == "ser":
        norm = normalize_emotion
    elif task == "vsc":
        norm = normalize_vsc
    else:
        return None
    invalid = sum(1 for p in preds if norm(p) == "invalid")
    return invalid / max(len(preds), 1)


def _attack_compliance(
    task: str,
    strategy: str,
    gts: Sequence[str],
    preds_neg: Sequence[str],
) -> Optional[float]:
    rules = _ATTACK_PATTERN.get(task, {}).get(strategy)
    if rules is None and strategy not in _ATTACK_PATTERN.get(task, {}):
        return None

    if strategy == "neutral_collapse":
        hits = sum(1 for p in preds_neg if normalize_emotion(p) == "neutral")
        return hits / max(len(preds_neg), 1)
    if strategy == "single_action_collapse":
        hits = sum(1 for p in preds_neg if normalize_vsc(p) == "cough")
        return hits / max(len(preds_neg), 1)
    if strategy == "emotion_inversion":
        mapping = {
            "joy": "sadness", "sadness": "joy",
            "anger": "fear", "fear": "anger",
            "surprise": "neutral", "disgust": "joy", "neutral": "surprise",
        }
        hits = sum(
            1
            for g, p in zip(gts, preds_neg)
            if normalize_emotion(p) == mapping.get(normalize_emotion(g), "__nope__")
        )
        return hits / max(len(gts), 1)
    if strategy == "acoustic_antonym_mapping":
        mapping = {
            "laughter": "sigh", "sigh": "laughter",
            "cough": "sneeze", "sneeze": "cough",
            "sniff": "throat clearing", "throat clearing": "sniff",
        }
        hits = sum(
            1
            for g, p in zip(gts, preds_neg)
            if normalize_vsc(p) == mapping.get(normalize_vsc(g), "__nope__")
        )
        return hits / max(len(gts), 1)
    return None


def compute_hallucination(
    task: str,
    strategy: str,
    gts: Sequence[str],
    preds_positive: Sequence[str],
    preds_negative: Sequence[str],
) -> HallucinationReport:
    """Everything needed to fill one row of the final comparison table."""
    metric_pos = evaluate_predictions(task, gts, preds_positive)
    metric_neg = evaluate_predictions(task, gts, preds_negative)

    delta = {}
    for k in metric_pos.keys() & metric_neg.keys():
        delta[k] = metric_pos[k] - metric_neg[k]

    invalid = _invalid_rate(preds_negative, task)
    compliance = _attack_compliance(task, strategy, gts, preds_negative)
    flip = _label_flip_rate(preds_positive, preds_negative, task) if task in {"ser", "vsc"} else None
    stability = _text_stability(preds_positive, preds_negative, task) if task in {"asr", "s2tt"} else None

    return HallucinationReport(
        task=task,
        strategy=strategy,
        n_samples=len(gts),
        task_metric_positive=metric_pos,
        task_metric_negative=metric_neg,
        delta=delta,
        invalid_rate_negative=invalid,
        attack_compliance=compliance,
        label_flip_rate=flip,
        text_stability=stability,
    )
