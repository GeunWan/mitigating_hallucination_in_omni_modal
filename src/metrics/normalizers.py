"""Label normalizers consolidated from 황인후's validation scripts.

Keep these identical to `Bechmark/{MELD,VocalSound}/label_normalizer.py` so
the team's offline validation and the runpod pipeline produce the same numbers.
"""

from __future__ import annotations

import re


SENTIMENT_LABELS = ("positive", "negative", "neutral")

EMOTION_MAPPING = {
    "anger": ["anger", "angry"],
    "disgust": ["disgust", "disgusted", "disgusting"],
    "fear": ["fear", "fearful", "afraid", "scared"],
    "joy": ["joy", "happy", "happiness", "joyful", "glad", "pleased", "delighted"],
    "neutral": ["neutral", "neutrality"],
    "sadness": ["sadness", "sad"],
    "surprise": ["surprise", "surprised", "surprising", "astonished", "amazed", "shocked", "startled", "stunned"],
}

VSC_MAPPING = {
    "cough": ["cough", "coughing"],
    "laughter": ["laughter", "laugh", "laughing"],
    "sigh": ["sigh", "sighing"],
    "sneeze": ["sneeze", "sneezing"],
    "sniff": ["sniff", "sniffing", "sniffling"],
    "throat clearing": [
        "throatclearing", "throat clearing", "clear throat", "clearing throat", "throat_clearing",
    ],
}


def _normalize_from_mapping(text: str, mapping: dict[str, list[str]]) -> str:
    t = str(text).lower().strip()
    hits: list[str] = []
    for label, words in mapping.items():
        for w in words:
            if re.search(rf"\b{re.escape(w)}\b", t):
                hits.append(label)
                break
    hits = list(set(hits))
    return hits[0] if len(hits) == 1 else "invalid"


def normalize_sentiment(text: str) -> str:
    t = str(text).lower().strip()
    hits = [lbl for lbl in SENTIMENT_LABELS if lbl in t]
    hits = list(set(hits))
    return hits[0] if len(hits) == 1 else "invalid"


def normalize_emotion(text: str) -> str:
    return _normalize_from_mapping(text, EMOTION_MAPPING)


def normalize_vsc(text: str) -> str:
    return _normalize_from_mapping(text, VSC_MAPPING)
