# LeLamp research

A talking, moving desk lamp built on [LeLamp](https://github.com/humancomputerlab/LeLamp) (hardware) and
[lelamp_runtime](https://github.com/humancomputerlab/lelamp_runtime) (software), running on a Raspberry Pi 4.

- Voice: local VAD → cloud SenseVoice ASR (local sherpa-onnx fallback) → OpenAI-compatible LLM with tool calls → edge-tts
- Motion: 5 × ST3215 servos, quintic trajectory planner, idle float
- Vision: USB camera on the head, YOLO object search and following, MediaPipe hands on demand
- Gesture: MGC3130 gesture board on Pi I2C, runs in parallel with voice
- 8×5 WS2812B pixel face, 3D digital-twin web panel on port 8090

**Start here: [HANDOVER.md](HANDOVER.md)** (in Chinese) covers wiring, deployment, configuration, where each feature lives,
how to verify changes, and known issues.

Secrets are not in this repo. Copy `.env.example` to `~/lelamp_runtime/.env` on the Pi and fill it in.
