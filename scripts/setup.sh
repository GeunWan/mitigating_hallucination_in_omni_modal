#!/usr/bin/env bash
# Minimal runpod SSH bootstrap. Run once per pod.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# 1) Python packages from requirements.txt
pip install --upgrade pip
pip uninstall -y torch torchvision torchaudio
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r "$REPO_ROOT/requirements.txt"

# 2) spaCy models (not in requirements.txt because they're downloaded via spacy CLI)
python -m spacy download en_core_web_sm
python -m spacy download zh_core_web_sm

# 3) NLTK corpus (needed by ASR homophone strategy)
python -c "import nltk; nltk.download('cmudict', quiet=True)"

# 4) apt packages
apt-get update && apt-get install -y unzip

echo "runpod env ready"
