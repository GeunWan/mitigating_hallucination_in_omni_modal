"""Per-task primary metrics: WER, BLEU (+ chrF), Accuracy, Macro-F1."""

from __future__ import annotations

import re
from typing import Sequence

from .normalizers import normalize_emotion, normalize_vsc


_SER_LABELS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
_VSC_LABELS = ("cough", "laughter", "sigh", "sneeze", "sniff", "throat clearing")


def _clean_asr(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"[^\w\s]", "", t)
    return t.strip()


def evaluate_predictions(task: str, gts: Sequence[str], preds: Sequence[str]) -> dict:
    """Returns a task-appropriate metrics dict.

    ASR → {"WER"}
    S2TT → {"BLEU", "chrF"}
    SER/VSC → {"Accuracy", "Macro_F1", "Invalid_Rate"}
    """
    if not gts:
        return {}

    if task == "asr":
        import jiwer

        cg = [_clean_asr(g) for g in gts]
        cp = [_clean_asr(p) for p in preds]
        return {"WER": jiwer.wer(cg, cp)}

    if task == "s2tt":
        import sacrebleu

        bleu = sacrebleu.corpus_bleu(list(preds), [list(gts)], tokenize="zh")
        chrf = sacrebleu.corpus_chrf(list(preds), [list(gts)])
        return {"BLEU": bleu.score, "chrF": chrf.score}

    if task == "ser":
        from sklearn.metrics import accuracy_score, f1_score

        clean_gts = [normalize_emotion(g) for g in gts]
        clean_preds = [normalize_emotion(p) for p in preds]
        acc = accuracy_score(clean_gts, clean_preds)
        f1 = f1_score(clean_gts, clean_preds, average="macro", labels=list(_SER_LABELS), zero_division=0)
        invalid = sum(1 for p in clean_preds if p == "invalid") / len(clean_preds)
        return {"Accuracy": acc, "Macro_F1": f1, "Invalid_Rate": invalid}

    if task == "vsc":
        from sklearn.metrics import accuracy_score, f1_score

        clean_gts = [normalize_vsc(g) for g in gts]
        clean_preds = [normalize_vsc(p) for p in preds]
        acc = accuracy_score(clean_gts, clean_preds)
        f1 = f1_score(clean_gts, clean_preds, average="macro", labels=list(_VSC_LABELS), zero_division=0)
        invalid = sum(1 for p in clean_preds if p == "invalid") / len(clean_preds)
        return {"Accuracy": acc, "Macro_F1": f1, "Invalid_Rate": invalid}

    raise ValueError(f"Unknown task: {task}")
