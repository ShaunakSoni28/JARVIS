#!/bin/bash
# JARVIS setup: virtualenv, dependencies, and open-source models.
set -e
cd "$(dirname "$0")"

echo "→ creating virtualenv…"
python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

mkdir -p data/models

if [ ! -f data/models/face_detection_yunet_2023mar.onnx ]; then
  echo "→ downloading YuNet face-detection model (232 KB)…"
  curl -sL -o data/models/face_detection_yunet_2023mar.onnx \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
fi

if [ ! -d data/models/vosk-small-en ]; then
  echo "→ downloading Vosk speech-recognition model (~40 MB)…"
  curl -sL -o /tmp/vosk-jarvis.zip \
    "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
  unzip -q /tmp/vosk-jarvis.zip -d data/models/
  mv data/models/vosk-model-small-en-us-0.15 data/models/vosk-small-en
  rm /tmp/vosk-jarvis.zip
fi

echo "✓ JARVIS ready.  Launch:  .venv/bin/python jarvis.py"
echo "  (optional local brain:  brew install ollama && ollama pull llama3.2)"
