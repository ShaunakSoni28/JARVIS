#!/usr/bin/env bash
# Build step for a web host (Render: Build Command = bash web/build.sh)
set -e
cd "$(dirname "$0")/.."
pip install -r web/requirements.txt
mkdir -p data/models
if [ ! -f data/models/face_detection_yunet_2023mar.onnx ]; then
  curl -fsSL -o data/models/face_detection_yunet_2023mar.onnx \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    || echo "Face model download failed; image analysis will run without face detection."
fi
