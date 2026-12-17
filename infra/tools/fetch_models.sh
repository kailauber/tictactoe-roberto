#!/usr/bin/env bash
# Download the face + emotion models used by mac/person.py.
# They are NOT committed (34 MB); fetch once per machine.
set -e
DIR="${1:-$HOME/hri_models}"
mkdir -p "$DIR"

echo "-> YuNet face detector (~228 KB)"
curl -4 -fL -o "$DIR/yunet.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

echo "-> FER+ emotion classifier (~34 MB)"
curl -4 -fL -o "$DIR/emotion.onnx" \
  "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"

echo "-> MediaPipe gesture recognizer (~8 MB): thumbs, open palm, hand landmarks"
curl -4 -fL -o "$DIR/gesture_recognizer.task" \
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"

ls -lh "$DIR"
echo "done. The web runner's person reader (mac/person.py) reads them from $DIR."
