#!/usr/bin/env bash
# Builds the console version (abo) and the HUD version (abo_ui).
set -e
cd "$(dirname "$0")"
FLAGS="-O2 -std=c++17 -Iwhisper.cpp/include -Iwhisper.cpp/ggml/include -Iwhisper.cpp/examples \
  -Lwhisper.cpp/build/bin -lwhisper -lasound -lcurl -pthread \
  -Wl,-rpath,$PWD/whisper.cpp/build/bin"
g++ abo.cpp -o abo $FLAGS
g++ abo_ui.cpp -o abo_ui $FLAGS $(pkg-config --cflags --libs raylib)
echo "Built: ./abo (console) and ./abo_ui (HUD)"
