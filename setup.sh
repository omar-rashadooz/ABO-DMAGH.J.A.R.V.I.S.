#!/usr/bin/env bash
# One-time setup: downloads whisper.cpp, the Whisper model, Piper and a voice (~160 MB).
set -e
cd "$(dirname "$0")"

[ -d whisper.cpp ] || git clone --depth 1 https://github.com/ggml-org/whisper.cpp
( cd whisper.cpp \
  && sh ./models/download-ggml-model.sh base.en-q5_1 \
  && cmake -B build \
  && cmake --build build -j4 --config Release )

if [ ! -d piper ]; then
  wget -q --show-progress https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz
  tar -xzf piper_linux_x86_64.tar.gz
  rm piper_linux_x86_64.tar.gz
fi

mkdir -p voices && cd voices
BASE=https://huggingface.co/rhasspy/piper-voices
[ -f en_GB-alan-medium.onnx ] || \
  wget -q --show-progress $BASE/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx
# This Piper build needs the OLD voice config (the newest one makes it crash).
[ -f en_GB-alan-medium.onnx.json ] || \
  wget -q --show-progress -O en_GB-alan-medium.onnx.json \
  $BASE/resolve/v1.0.0/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json

echo "Done. Now install a Qwen3 model in Ollama (see README), then run ./build.sh"
