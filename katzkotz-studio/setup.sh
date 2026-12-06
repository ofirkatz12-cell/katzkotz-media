#!/usr/bin/env bash
# One-time setup of the katzkotz editing system (safe to re-run).
set -e
cd "$(dirname "$0")"
apt-get install -y -q libegl1 libgles2 libgl1 >/dev/null 2>&1 || (apt-get update -q >/dev/null && apt-get install -y -q libegl1 libgles2 libgl1 >/dev/null)
pip install -q opencv-python-headless mediapipe numpy pillow librosa soundfile faster-whisper fonttools
python3 -c "import torch" 2>/dev/null || pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -q demucs
mkdir -p models
[ -s models/selfie_multiclass.tflite ] || curl -sSL -o models/selfie_multiclass.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
[ -s models/face_detector.tflite ] || curl -sSL -o models/face_detector.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
python3 -c "import demucs.pretrained as p; p.get_model('htdemucs')" >/dev/null 2>&1 || true
python3 -c "from faster_whisper import WhisperModel; WhisperModel('ivrit-ai/whisper-large-v3-turbo-ct2', device='cpu', compute_type='int8')" >/dev/null 2>&1 || true
echo "katzkotz-studio ready"
