# Mitigating Hallucinations in Audio Tasks of Omni-modal LLMs via Contrastive Decoding

> **Inference-level hallucination mitigation for Omni-modal LLMs using Contrastive Decoding**  
> Seohwan Kim, Jaejun Kim, Geunwan Oh, Inhoo Hwang, Kyuhong Shim  
> Sungkyunkwan University

---

## Overview

This repository contains the official implementation of our paper:

**"Mitigating Hallucinations in Audio Tasks of Omni-modal LLMs via Contrastive Decoding in Inference Level"**

We propose an inference-time method to reduce hallucinations in Omni-modal Large Language Models (LLMs) without any fine-tuning or retraining. Our approach targets a key source of hallucination — the model's tendency to rely on training distribution biases rather than the actual input content — and mitigates it via **Contrastive Decoding** with carefully designed **Negative Inputs**.

![Architecture](architecture.png)

---

## Method

### Core Idea

Hallucinations in multimodal LLMs often arise because the model over-relies on learned distribution biases instead of the actual input signal. We exploit this by constructing a **Negative Input** that deliberately amplifies the model's internal bias, then subtract that bias via Contrastive Decoding:

$$\text{logits}_{\text{final}} = (1 + \alpha) \cdot \text{logits}_{\text{pos}} - \alpha \cdot \text{logits}_{\text{neg}}$$

where $\alpha \geq 0$ controls the contrastive strength.

### Negative Input Strategies

We design Negative Inputs along two modality axes:

#### Text Modality — Bias Label Collapse
Few-shot prompt labels are replaced wholesale with the single most-predicted (biased) label from a zero-shot baseline run. This amplifies the model's label preference bias in-context.

#### Audio Modality — Task-specific Signal Corruption
- **SER (Speech Emotion Recognition)**: *Temporal Shuffling* — the audio is split into chunks and randomly reordered, destroying temporal structure while preserving spectral content.
- **VSC (Vocal Sound Classification)**: *High-Pass Spectral Tilt* — low-frequency components are attenuated, distorting the spectral balance that the model relies on for classification.

### Asymmetric Positive/Negative Pairing

| Modality | Positive Input | Negative Input |
|---|---|---|
| Text | Few-shot with correct labels | Few-shot with bias label (Bias Label Collapse) |
| Audio | Zero-shot (original audio) | Corrupted audio (Temporal Shuffling / High-Pass Tilt) |

This asymmetric design ensures that only the modality-specific bias component is extracted and subtracted.

---

## Datasets

We evaluate on two audio classification tasks:

| Task | Dataset | Classes | Eval Samples |
|---|---|---|---|
| Speech Emotion Recognition (SER) | [MELD](https://affective-meld.github.io/) | 7 | 210 (30/class) |
| Vocal Sound Classification (VSC) | [VocalSound](https://github.com/YuanGongND/vocalsound) | 6 | 180 (30/class) |

**Pre-processed evaluation data** (audio samples + metadata used in our experiments) is available via Google Drive:

👉 **[Download Dataset](https://drive.google.com/file/d/1Aj3cqnG_L0l98HfU_Cl6uB7Yf2BUHyiz/view?usp=drive_link)**

---

## Model

All experiments are conducted on **[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)**, an open-source Omni-modal LLM that accepts audio and text as simultaneous inputs.

---

## Results

### Accuracy (%)

| Modality | Task | Baseline (Zero-shot) | Best CD Acc | Optimal α | Gain |
|---|---|---|---|---|---|
| Text | SER | 36.19 | 43.81 | 0.5 | +7.62pp |
| Text | VSC | 84.44 | 91.11 | 0.7 | +6.67pp |
| Audio | SER | 36.19 | 43.33 | 1.9 | +7.14pp |
| Audio | VSC | 84.44 | 88.89 | 1.8 | +4.45pp |

### Bias Label Rate (%)

| Modality | Task | Optimal α | Zero-shot Bias% | CD Bias% | Reduction |
|---|---|---|---|---|---|
| Text | SER | 0.5 | 54.29 | 15.24 | −39.05pp |
| Text | VSC | 0.7 | 26.11 | 16.67 | −9.44pp |
| Audio | SER | 1.9 | 54.29 | 43.33 | −10.96pp |
| Audio | VSC | 1.8 | 26.11 | 21.67 | −4.44pp |

Both modality corruption strategies consistently improved accuracy and reduced bias label concentration across all four experimental settings.

---

## Installation

```bash
git clone https://github.com/GeunWan/mitigating_hallucination_in_omni_modal.git
cd mitigating_hallucination_in_omni_modal
pip install -r requirements.txt
```

> **Requirements**: Python 3.9+, PyTorch, Transformers, and the Qwen2.5-Omni dependencies. See `requirements.txt` for the full list.

---

## Usage

## Repository Structure

```
mitigating_hallucination_in_omni_modal/
├── datasets/                   # Dataset directory (populate from Drive link)
├── manifests/          # Dataset manifests for experiments
├── results/            # Experimental results in JSONL format
├── src/
│   ├── audio/          # Scripts for generating corrupted (negative) audio signals
│   ├── model/          # Qwen-Omni model integration and logit extraction
│   ├── prompt/         # Negative prompt design and instruction sets
│   ├── evaluate/       # Evaluation scripts for baseline and CD methods
│   └── metrics/        # Task-specific metrics (SER, VSC, Hallucination rates)
├── scripts/            # Bash scripts to run inference and evaluation tasks
├── requirements.txt
└── README.md
```

### 1. Prepare the Dataset

Download the pre-processed evaluation data from the [Google Drive link](https://drive.google.com/file/d/1Aj3cqnG_L0l98HfU_Cl6uB7Yf2BUHyiz/view?usp=drive_link)

```
datasets/
├── ser/          # SER task samples
│   ├── negative
│   ├── positive
│   └── sample_manifest.csv
└── vsc/    # VSC task samples
    ├── negative
    ├── positive
    └── sample_manifest.csv
```

### 2. Run Zero-shot Baseline

```bash
python -m src.cli.run_inference --task ser --strategy zero_shot --k-shots 0 --seed 42
python -m src.cli.run_inference --task vsc --strategy zero_shot --k-shots 0 --seed 42
```

### 3. Run Negative Inputs

```bash
# Text modality: Bias Label Collapse (requires k-shots)
python -m src.cli.run_inference --task ser --strategy bias_label_collapse --k-shots 7 --seed 42
python -m src.cli.run_inference --task vsc --strategy bias_label_collapse --k-shots 6 --seed 42

# Audio modality: Temporal Shuffling (SER) / High-Pass Spectral Tilt (VSC)
python -m src.cli.run_inference --task ser --strategy temporal_shuffling --k-shots 0 --seed 42
python -m src.cli.run_inference --task vsc --strategy highpass_tilt --k-shots 0 --seed 42
```

### 4. Run Contrastive Decoding

```bash
# Text modality contrastive decoding
python -m src.cli.run_inference --task ser --strategy bias_label_collapse --k-shots 7 --alpha 0.5 --seed 42
python -m src.cli.run_inference --task vsc --strategy bias_label_collapse --k-shots 6 --alpha 0.7 --seed 42

# Audio modality contrastive decoding
python -m src.cli.run_inference --task ser --strategy temporal_shuffling --k-shots 0 --alpha 1.9 --seed 42
python -m src.cli.run_inference --task vsc --strategy highpass_tilt --k-shots 0 --alpha 1.8 --seed 42
```
### 5. Evaluate results
```bash
# Evaluate baseline
python src/evaluate/evaluate_baseline.py --dir results/ser_results --type ser
python src/evaluate/evaluate_baseline.py --dir results/vsc_results --type vsc

# Evaluate contrastive decoding
python src/evaluate/evaluate_ser_cd.py --strategy temporal_shuffling
python src/evaluate/evaluate_vsc_cd.py --strategy bias_label_collapse
```

### Tips
Using Automation Scripts > For automated execution and evaluation, you can also use the shell scripts provided in the scripts/ directory.

```bash
# Runs inference for baseline and single negative strategies.
bash scripts/run_task.sh 

# Sweeps through various alpha values for contrastive decoding.
bash scripts/run_cd.sh 

# Calculates accuracy and bias metrics from the generated results.
bash scripts/run_evaluate.sh 
```

---

## License

This project is for research purposes. Please refer to the respective dataset licenses for MELD and VocalSound.
