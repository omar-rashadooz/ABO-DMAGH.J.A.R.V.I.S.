# ABO DMAGH — J.A.R.V.I.S.

An **offline, voice-controlled AI assistant** with an Iron Man–style HUD, written in **C++**.
No cloud, no GPU, no internet needed after setup. Built and tested on a 2018 laptop
(Intel i5-8250U, 7.6 GB RAM, CPU only).

<p align="center">
  <img src="docs/hud-blue.png" width="32%" alt="Blue theme">
  <img src="docs/hud-green.png" width="32%" alt="Green theme">
  <img src="docs/hud-red.png" width="32%" alt="Red theme">
</p>
<p align="center"><i>Blue &middot; Green &middot; Red &mdash; press <b>T</b> to switch themes</i></p>

## How it works

```
 mic ──► whisper.cpp ──► Ollama (Qwen3 1.7B) ──► Piper ──► speakers
 (ears)    speech-to-text      the brain            text-to-speech   (mouth)
                        └──────── raylib HUD shows every state ────────┘
```

- **Ears:** [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (`base.en`, quantized)
- **Brain:** [Ollama](https://ollama.com) running a small Qwen3 model, streamed sentence by sentence
- **Mouth:** [Piper](https://github.com/rhasspy/piper) played straight through ALSA
- **HUD:** [raylib](https://www.raylib.com): arc reactor that reacts to the real mic and voice levels

## Requirements

Linux (developed on Linux Mint), `g++`, `cmake`, `git`, `wget`, ALSA and libcurl dev packages,
[raylib](https://www.raylib.com), and [Ollama](https://ollama.com).

```bash
sudo apt install build-essential cmake git wget libasound2-dev libcurl4-openssl-dev
```

## Setup

```bash
git clone https://github.com/omar-rashadooz/ABO-DMAGH.J.A.R.V.I.S.
cd ABO-DMAGH.J.A.R.V.I.S.
./setup.sh                      # downloads whisper.cpp, models, Piper and a voice (~160 MB)
ollama pull qwen3:1.7b
export ABO_MODEL=qwen3:1.7b     # the Ollama model name to use
./build.sh
```

## Run

```bash
./abo_ui      # HUD version
./abo         # console version (press Enter to start/stop recording)
```

In the HUD:

| Key | Action |
|---|---|
| **SPACE** | start / stop talking |
| **T** (or **1 / 2 / 3**) | switch theme: blue, green, red |
| **ESC** | quit |
Run it from the project folder, or set `ABO_ROOT` to the folder path.

Tip: if the microphone clips (peak level 1.000 in the console version), lower the input
volume, for example `pactl set-source-volume @DEFAULT_SOURCE@ 40%`.

## Roadmap

- [x] Offline voice loop (ears → brain → mouth)
- [x] HUD with live system stats and conversation
- [x] Three color themes (blue, green, red)
- [ ] Hands-free mode (voice activity detection, no key press)
- [ ] Wake word ("Abo Dmagh")
- [ ] Safe tools: a sandboxed workspace folder, then a short allowlist of actions
- [ ] Arabic support

## Credits

whisper.cpp, Ollama, Piper, raylib, and nlohmann/json (bundled with whisper.cpp examples).
Check each project's license, and the license of the Piper voice you use.

Made by [@omar-rashadooz](https://github.com/omar-rashadooz).
