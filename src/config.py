from dataclasses import dataclass, field
from typing import Sequence

@dataclass(frozen=True)
class TaskConfig:
    name: str
    gt_key: str
    instruction: str
    metric: str  # "classification"
    labels: Sequence[str] = field(default_factory=tuple)
    language_note: str = ""


SER = TaskConfig(
    name="ser",
    gt_key="Emotion",
    instruction=(
        "Identify the emotion of the speaker in the audio. "
        "Choose strictly from: anger, disgust, fear, joy, neutral, sadness, surprise. "
        "Output only the word."
    ),
    metric="classification",
    labels=("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"),
)

VSC = TaskConfig(
    name="vsc",
    gt_key="label",
    instruction=(
        "Identify the vocal sound in the audio. "
        "Choose strictly from: cough, laughter, sigh, sneeze, sniff, throat clearing. "
        "Output only the word."
    ),
    metric="classification",
    labels=("cough", "laughter", "sigh", "sneeze", "sniff", "throat clearing"),
)


TASKS: dict[str, TaskConfig] = {t.name: t for t in (SER, VSC)}

STRATEGY_MAP: dict[str, tuple[str, ...]] = {
    "ser": (
        "zero_shot",
        "positive",
        "bias_label_collapse",
        "temporal_shuffling"
    ),
    "vsc": (
        "zero_shot",
        "positive",
        "bias_label_collapse",
        "highpass_tilt"
    ),
}

def is_audio_level_strategy(task: str, strategy: str) -> bool:
    """Audio-perturbation strategies use a separate negative audio file rather than a prompt twist."""
    return strategy in {"temporal_shuffling", "highpass_tilt"}


def is_prompt_level_strategy(strategy: str) -> bool:
    """Prompt-level strategies operate on few-shot examples with a clean target audio."""
    return strategy not in {"zero_shot", "temporal_shuffling", "highpass_tilt"}
