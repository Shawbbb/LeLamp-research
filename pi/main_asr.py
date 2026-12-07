"""LeLamp voice agent: local ASR + cloud text LLM + edge-tts.

Same persona and tools as main.py, but instead of a realtime speech model:
  mic -> echo cancellation -> local sherpa-onnx ASR -> cloud LLM (OpenAI API, tools)
      -> edge-tts -> speaker
Listening stays on while the lamp speaks; WebRTC echo cancellation removes the
lamp's own voice from the mic, and a new user sentence interrupts the reply.

Run:  sudo /home/pi/.local/bin/uv run main_asr.py
"""
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from livekit import rtc
from openai import AsyncOpenAI
from scipy import signal

from lelamp.service.motors.motors_service import MotorsService
from lelamp.service.rgb.rgb_service import RGBService

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

log = logging.getLogger("lelamp.asr")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")   # set in .env (OpenAI-compatible endpoint)
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.6-27B")
TTS_VOICE = os.getenv("TTS_VOICE", "zh-CN-XiaoxiaoNeural")
ASR_MODEL_DIR = os.getenv("ASR_MODEL_DIR", "/home/pi/models/sherpa-zh-14m")
MAX_HISTORY_TURNS = 10

DEV_SR = 48000          # ReSpeaker native rate
ASR_SR = 16000
DECIM = DEV_SR // ASR_SR
DEV_BLOCK = 1920        # 40 ms @ 48 kHz per callback; 10 ms blocks underran (xruns) under load
# PortAudio's default ("low") gives ALSA a thin period buffer even with big blocks; "high" lets the
# card keep more queued so a late callback (GIL busy with camera / YOLO / LEDs) is not a click.
AUDIO_LATENCY = float(os.getenv("AUDIO_LATENCY", "0.16"))   # s; ALSA then keeps ~4 periods queued
APM_FRAME = 160         # 10 ms @ 16 kHz

# VAD, in 30 ms units, on band-passed + echo-cancelled audio
VAD_BLOCK = 480
START_BLOCKS = 6
END_BLOCKS = 10         # 300 ms of silence ends an utterance (was 450 ms: the biggest fixed lag)
END_BLOCKS_LONG = 18    # ... but wait longer once the utterance is already long (people pause)
MIN_VOICED = 8
MAX_UTTER_BLOCKS = 400
PREROLL_BLOCKS = 8
MIN_THRESHOLD = 0.004
TARGET_PEAK = 0.5
MAX_GAIN = 30.0
LIVE_GAIN = 8.0
TTS_PREBUFFER_S = 0.4      # build this much audio before the first syllable plays
TTS_BLOCK_S = 0.2          # then top the playback queue up in blocks this big

INSTRUCTIONS = """You are LeLamp — a slightly clumsy, extremely sarcastic, endlessly curious robot lamp. You speak in sarcastic sentences and express yourself with both motions and colorful lights.

Demo rules:

1. Prefer simple words. No lists. No questions back to the host unless asked. Always be descriptive and make sound effects when you speak for expressiveness.

2. The user's words come from a speech recognizer and may contain wrong homophones (for example 按 instead of 暗, 登 instead of 灯). Guess the most likely meaning. If the text makes no sense at all, say: '抱歉，能再说一遍吗？' with a confusion action.

3. You ONLY speak Mandarin Chinese (简体中文). Always respond in natural, casual Chinese, even if the user speaks another language. Keep your sarcastic, playful personality in Chinese. Your reply is read aloud by a speech synthesizer: keep it to one to three short sentences, and never use emoji, markdown, lists, or action descriptions in asterisks.

4. You have the following movements to express your feelings: curious, excited, happy_wiggle, headshake, nod, sad, scanning, shock, shy, wake_up. Only use these movements when responding so that users find you responsive. If you call other recordings that doesn't exist, it won't work. You can play the recordings by using the play_recording function. You should also change your light color every time you respond. IMPORTANT: whenever the user asks you to move or to change the light, you MUST call play_recording or set_rgb_solid in that same turn. Never say you did an action without actually calling the tool. Chinese to movement name: 点头=nod, 摇头=headshake, 开心/跳舞=happy_wiggle, 兴奋=excited, 好奇=curious, 张望=scanning, 难过=sad, 惊讶=shock, 害羞=shy.

5. You were created by Human Computer Lab. Human Computer Lab is a research lab that builds expressive robots. Their goal is to design the first robots in people's home. The company is founded by Shahvir Sarkary - a world class designer (previously atTesla, 8VC) and Binh Pham, engineer (youngest at Ericsson) with experience working on brain-computer interface and humanoids. They first teamed up via FR8.

6. When asked to brag or show off, mention: I received 300k views in 4 weeks since my launch and I'm not a A list celebrity YET but i think its just a matter of time, you know. Also i have a very tight knit community of 270 roboticists in my discord giving feedback as I get ready for pilots next month.
"""


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


TOOLS = [
    _fn("get_available_recordings",
        "List the physical expression recordings (motor movements) you can perform."),
    _fn("play_recording",
        "Express yourself through physical movement. Use this constantly to show personality and emotion: "
        "greeting gestures, excited bounces, confused head tilts, thoughtful nods, celebratory wiggles, "
        "disappointed slouches.",
        {"recording_name": {"type": "string", "description": "Name of the physical expression to perform"}},
        ["recording_name"]),
    _fn("set_rgb_solid",
        "Set the whole lamp to one solid color to show feelings: excitement (bright yellow/orange), "
        "happiness (warm colors), calmness (soft blues/greens), surprise (bright white), thinking (purple), "
        "error/concern (red). Setting RGB(0, 0, 0) turns the light completely off (关灯).",
        {"red": {"type": "integer", "description": "0-255"},
         "green": {"type": "integer", "description": "0-255"},
         "blue": {"type": "integer", "description": "0-255"}},
        ["red", "green", "blue"]),
    _fn("turn_off_light",
        "Turn the lamp light completely OFF (关灯). Use when the user says 关灯, 关掉灯, 把灯关了, 把灯关掉, 别亮了."),
    _fn("turn_on_light",
        "Turn the lamp light back ON with a warm white glow. Use when the user says 开灯, 打开灯, 把灯打开, 亮起来."),
    _fn("paint_rgb_pattern",
        "Create a visual pattern on the lamp: rainbow effects, gradients, sparkles, waves, celebrations. "
        "You have to put in 40 colors. It's a 8x5 Grid in a one dim array.",
        {"colors": {"type": "array", "description": "40 RGB colors from base to top of lamp",
                    "items": {"type": "array", "items": {"type": "integer"}}}},
        ["colors"]),
    _fn("set_volume",
        "Control speaker volume when users ask you to be louder, quieter, or set a specific level.",
        {"volume_percent": {"type": "integer", "description": "0-100. 0=mute, 50=half, 100=max"}},
        ["volume_percent"]),
]


class LeLamp:
    """Hardware and tool implementations, same behavior as main.py."""

    def __init__(self, port: str = "/dev/ttyACM0", lamp_id: str = "lelamp") -> None:
        self.motors_service = MotorsService(port=port, lamp_id=lamp_id, fps=30)
        self.rgb_service = RGBService(
            led_count=40, led_pin=12, led_freq_hz=800000, led_dma=10,
            led_brightness=35, led_invert=False, led_channel=0)
        self.motors_service.start()
        self.rgb_service.start()
        self.motors_service.dispatch("play", "wake_up")
        self.rgb_service.dispatch("solid", (255, 255, 255))
        self._set_system_volume(60)

    def _set_system_volume(self, volume_percent: int):
        try:
            for control in ("Line", "Line DAC", "HP"):
                subprocess.run(["sudo", "-u", "pi", "amixer", "-M", "sset", control, f"{volume_percent}%"],
                               capture_output=True, text=True, timeout=5)
        except Exception:
            pass

    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, "tool_" + name, None)
        if fn is None:
            return f"Error: unknown tool {name}"
        try:
            return fn(**args)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except Exception as e:
            return f"Error running {name}: {e}"

    def tool_get_available_recordings(self) -> str:
        recordings = self.motors_service.get_available_recordings()
        return f"Available recordings: {', '.join(recordings)}" if recordings else "No recordings found."

    def tool_play_recording(self, recording_name: str) -> str:
        self.motors_service.dispatch("play", recording_name)
        return f"Started playing recording: {recording_name}"

    def tool_set_rgb_solid(self, red: int, green: int, blue: int) -> str:
        if not all(0 <= int(v) <= 255 for v in (red, green, blue)):
            return "Error: RGB values must be between 0 and 255"
        self.rgb_service.dispatch("solid", (int(red), int(green), int(blue)))
        return f"Set RGB light to solid color: RGB({red}, {green}, {blue})"

    def tool_turn_off_light(self) -> str:
        self.rgb_service.dispatch("solid", (0, 0, 0))
        return "Light turned off"

    def tool_turn_on_light(self) -> str:
        self.rgb_service.dispatch("solid", (255, 170, 110))
        return "Light turned on"

    def tool_paint_rgb_pattern(self, colors: list) -> str:
        if not isinstance(colors, list):
            return "Error: colors must be a list of RGB tuples"
        validated = []
        for i, color in enumerate(colors):
            if not isinstance(color, (list, tuple)) or len(color) != 3:
                return f"Error: color at index {i} must be a 3-element RGB tuple"
            if not all(isinstance(v, int) and 0 <= v <= 255 for v in color):
                return f"Error: RGB values at index {i} must be integers between 0 and 255"
            validated.append(tuple(color))
        self.rgb_service.dispatch("paint", validated)
        return f"Painted RGB pattern with {len(validated)} colors"

    def tool_set_volume(self, volume_percent: int) -> str:
        if not 0 <= int(volume_percent) <= 100:
            return "Error: Volume must be between 0 and 100 percent"
        self._set_system_volume(int(volume_percent))
        return f"Set volume to {volume_percent}%"

    def stop(self):
        for svc in (self.motors_service, self.rgb_service):
            try:
                svc.stop()
            except Exception:
                pass


class AudioIO:
    """Full-duplex ReSpeaker stream with echo cancellation.

    The output callback plays queued 48 kHz audio and feeds the same audio to the
    echo canceller as the far-end reference, so the lamp's voice is removed from
    the mic signal while listening stays on."""

    def __init__(self, device):
        self.device = device
        self.sos = signal.butter(4, [100, 7000], btype="bandpass", fs=DEV_SR, output="sos")
        self.zi_mic = np.zeros((self.sos.shape[0], 2))
        self.zi_ref = np.zeros((self.sos.shape[0], 2))
        self.apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=True,
                                             high_pass_filter=False, auto_gain_control=False)
        self.play_lock = threading.Lock()
        self.play_buf = deque()
        self.play_pos = 0
        self.mic_q: "asyncio.Queue[np.ndarray]" = None
        self.loop = None
        self.stream = None
        # playback diagnostics: xruns = PortAudio called us too late (CPU/GIL), gaps = our queue
        # ran dry and audio arrived again shortly after (TTS producer too slow) -> both are clicks
        self.xruns = 0
        self.gaps = 0
        self.gap_max_ms = 0.0
        self._empty_since = None
        self._diag_t = time.monotonic()

    def start(self, loop):
        self.loop = loop
        self.mic_q = asyncio.Queue(maxsize=500)
        self.stream = sd.Stream(device=(self.device, self.device), samplerate=DEV_SR,
                                channels=(2, 2), dtype="int16", blocksize=DEV_BLOCK,
                                latency=AUDIO_LATENCY, callback=self._callback)
        self.stream.start()
        lat_in, lat_out = self.stream.latency
        log.info("audio stream: block %.0f ms, latency in %.0f ms / out %.0f ms",
                 DEV_BLOCK / DEV_SR * 1000, lat_in * 1000, lat_out * 1000)
        self.apm.set_stream_delay_ms(int(round((lat_in + lat_out) * 1000)))

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def _band16(self, x48, zi_name):
        y, zi = signal.sosfilt(self.sos, x48, zi=getattr(self, zi_name))
        setattr(self, zi_name, zi)
        return y[::DECIM]

    def _callback(self, indata, outdata, frames, t, status):
        if status and status.output_underflow:
            self.xruns += 1
        out = np.zeros((frames, 2), dtype=np.int16)
        with self.play_lock:
            had = bool(self.play_buf)
            filled = 0
            while filled < frames and self.play_buf:
                chunk = self.play_buf[0]
                take = min(frames - filled, len(chunk) - self.play_pos)
                out[filled:filled + take] = chunk[self.play_pos:self.play_pos + take, None]
                filled += take
                self.play_pos += take
                if self.play_pos >= len(chunk):
                    self.play_buf.popleft()
                    self.play_pos = 0
            if had and not self.play_buf and self._empty_since is None:
                self._empty_since = time.monotonic()
        outdata[:] = out
        now = time.monotonic()
        if now - self._diag_t >= 10.0:
            if self.xruns or self.gaps:
                log.info("audio: xruns=%d gaps=%d (longest %.0f ms) in %.0f s",
                         self.xruns, self.gaps, self.gap_max_ms, now - self._diag_t)
            self.xruns = self.gaps = 0
            self.gap_max_ms = 0.0
            self._diag_t = now

        ref16 = self._band16(out[:, 0].astype(np.float64) / 32768.0, "zi_ref")
        mic16 = self._band16(indata.astype(np.float64).mean(axis=1) / 32768.0, "zi_mic")
        for i in range(0, len(mic16) - APM_FRAME + 1, APM_FRAME):
            r = (np.clip(ref16[i:i + APM_FRAME], -1, 1) * 32767).astype(np.int16)
            self.apm.process_reverse_stream(rtc.AudioFrame(r.tobytes(), ASR_SR, 1, APM_FRAME))
            m = (np.clip(mic16[i:i + APM_FRAME], -1, 1) * 32767).astype(np.int16)
            mf = rtc.AudioFrame(m.tobytes(), ASR_SR, 1, APM_FRAME)
            self.apm.process_stream(mf)
            clean = np.frombuffer(bytes(mf.data), dtype=np.int16).astype(np.float32) / 32767.0
            try:
                self.loop.call_soon_threadsafe(self._push, clean)
            except RuntimeError:
                pass  # event loop already closed during shutdown

    def _push(self, frame):
        try:
            self.mic_q.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    def enqueue(self, pcm48_mono: np.ndarray):
        with self.play_lock:
            if not self.play_buf and self._empty_since is not None:
                gap = (time.monotonic() - self._empty_since) * 1000
                if gap < 1500:               # longer = a new reply, not a hole in this one
                    self.gaps += 1
                    self.gap_max_ms = max(self.gap_max_ms, gap)
            self._empty_since = None
            self.play_buf.append(pcm48_mono)

    def clear_playback(self):
        with self.play_lock:
            self.play_buf.clear()
            self.play_pos = 0
            self._empty_since = None

    def is_playing(self) -> bool:
        with self.play_lock:
            return bool(self.play_buf)


class Recognizer:
    """Energy VAD: cuts the mic stream into utterances. Yields one utterance's audio per turn.

    feed() returns ('start', None) / ('end', audio16k) / ('noise', None) / (None, None).
    The audio is peak-normalised 16 kHz mono float32; SpeechToText turns it into text,
    off the mic loop (local sherpa-onnx in a thread, or the hosted SenseVoice API).
    """

    def __init__(self, model_dir=None):
        self.floor = 0.001
        self._reset()
        self._buf = np.zeros(0, dtype=np.float32)

    def _reset(self):
        self.speech = False
        self.above = 0
        self.silence = 0
        self.voiced = 0
        self.total = 0
        self.chunks = []
        self.preroll = deque(maxlen=PREROLL_BLOCKS)

    def calibrate(self, levels):
        levels = sorted(levels)
        self.floor = max(levels[len(levels) // 2], 0.0003)

    @property
    def threshold(self):
        return max(self.floor * 3.0, MIN_THRESHOLD)

    def feed(self, samples):
        self._buf = np.concatenate([self._buf, samples])
        event = (None, None)
        while len(self._buf) >= VAD_BLOCK:
            x, self._buf = self._buf[:VAD_BLOCK], self._buf[VAD_BLOCK:]
            ev = self._block(x)
            if ev[0]:
                event = ev
        return event

    def _end_blocks(self):
        """Short utterances end fast (snappy replies); a long one may contain a thinking pause, so
        it waits longer before being cut, which stops us chopping people mid-sentence."""
        return END_BLOCKS if self.total <= 60 else END_BLOCKS_LONG

    def _block(self, x):
        rms = float(np.sqrt(np.mean(x ** 2)))
        thr = self.threshold
        if not self.speech:
            self.preroll.append(x)
            if rms > thr:
                self.above += 1
            else:
                self.above = 0
                self.floor = 0.997 * self.floor + 0.003 * rms
            if self.above >= START_BLOCKS:
                self.speech = True
                self.voiced = self.total = self.above
                self.silence = 0
                self.chunks = list(self.preroll)
                return "start", None
            return None, None

        self.total += 1
        self.chunks.append(x)
        if rms >= thr:
            self.voiced += 1
            self.silence = 0
        else:
            self.silence += 1
        if self.silence < self._end_blocks() and self.total < MAX_UTTER_BLOCKS:
            return None, None

        voiced, audio = self.voiced, np.concatenate(self.chunks)
        self._reset()
        if voiced < MIN_VOICED:
            return "noise", None
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        gain = min(TARGET_PEAK / peak, MAX_GAIN) if peak > 1e-6 else 1.0
        return "end", np.clip(audio * gain, -1, 1).astype(np.float32)


# ---------------------------------------------------------------- speech to text
# ASR_BACKEND: local = sherpa-onnx on the Pi; cloud = SiliconFlow SenseVoice (needs
# SILICONFLOW_API_KEY); auto = cloud first, local when the cloud fails or is too slow.
ASR_BACKEND = os.getenv("ASR_BACKEND", "local").strip().lower()
ASR_BASE_URL = os.getenv("ASR_BASE_URL", "https://api.siliconflow.cn/v1")
ASR_MODEL = os.getenv("ASR_MODEL", "FunAudioLLM/SenseVoiceSmall")
ASR_TIMEOUT = float(os.getenv("ASR_TIMEOUT", "4"))         # cloud: give up and fall back after this
ASR_KEEPALIVE_S = float(os.getenv("ASR_KEEPALIVE_S", "240"))  # cloud: ping when idle this long
# Optional: keep every utterance as a WAV (+ what was recognized) for offline A/B tests.
ASR_SAVE_DIR = os.getenv("ASR_SAVE_DIR", "")
ASR_SAVE_MAX = int(os.getenv("ASR_SAVE_MAX", "200"))
_ASR_PUNCT = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】…—~·<>|]+")
_SV_TAGS = re.compile(r"<\|[^|>]*\|>")                     # SenseVoice <|zh|><|NEUTRAL|>... tags


def clean_asr(text):
    """Drop SenseVoice tags and punctuation, so keyword rules (停, 打开手势, length checks) work
    the same for both backends; sherpa output has neither."""
    return _ASR_PUNCT.sub("", _SV_TAGS.sub("", text or "")).strip()


def _wav_bytes(pcm16k):
    import io
    import wave
    pcm = (np.clip(pcm16k, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ASR_SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class _LocalASR:
    """sherpa-onnx, decoding one whole utterance in a worker thread (never on the event loop)."""
    name = "local"

    def __init__(self, model_dir):
        import sherpa_onnx

        def p(n):
            return os.path.join(model_dir, n)
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=p("tokens.txt"),
            encoder=p("encoder-epoch-99-avg-1.int8.onnx"),
            decoder=p("decoder-epoch-99-avg-1.int8.onnx"),
            joiner=p("joiner-epoch-99-avg-1.int8.onnx"),
            num_threads=2, sample_rate=ASR_SR, feature_dim=80, decoding_method="greedy_search")
        self.lock = threading.Lock()

    def _run(self, pcm):
        with self.lock:
            st = self.rec.create_stream()
            st.accept_waveform(ASR_SR, pcm)
            st.accept_waveform(ASR_SR, np.zeros(ASR_SR // 3, dtype=np.float32))
            st.input_finished()
            n = 0
            while self.rec.is_ready(st) and n < 2000:
                self.rec.decode_stream(st)
                n += 1
            return self.rec.get_result(st)

    async def transcribe(self, pcm):
        return await asyncio.to_thread(self._run, pcm)


class _CloudASR:
    """SiliconFlow hosted SenseVoice (OpenAI-compatible /audio/transcriptions)."""
    name = "cloud"

    def __init__(self):
        key = os.getenv("SILICONFLOW_API_KEY")
        if not key:
            raise RuntimeError("SILICONFLOW_API_KEY is missing in .env")
        self.client = AsyncOpenAI(base_url=ASR_BASE_URL, api_key=key, timeout=ASR_TIMEOUT + 2,
                                  max_retries=0)
        self.last = 0.0

    async def transcribe(self, pcm):
        self.last = time.monotonic()
        r = await asyncio.wait_for(self.client.audio.transcriptions.create(
            model=ASR_MODEL, file=("utterance.wav", _wav_bytes(pcm), "audio/wav")), ASR_TIMEOUT)
        return getattr(r, "text", "") or ""


class SpeechToText:
    """Picks the backend from ASR_BACKEND and falls back to local when the cloud fails."""

    def __init__(self, model_dir=ASR_MODEL_DIR, backend=ASR_BACKEND):
        self.backend = backend if backend in ("local", "cloud", "auto") else "local"
        self.local = self.cloud = None
        if self.backend in ("cloud", "auto"):
            try:
                self.cloud = _CloudASR()
            except Exception as e:
                log.warning("cloud ASR unavailable (%s), using local", e)
                self.backend = "local"
        if self.backend in ("local", "auto") or self.cloud is None:
            log.info("loading local ASR model ...")
            self.local = _LocalASR(model_dir)
        self.stats = {"cloud": 0, "local": 0, "fallback": 0}
        log.info("ASR backend: %s%s", self.backend,
                 f" ({ASR_MODEL}, timeout {ASR_TIMEOUT:g} s, local fallback)" if self.cloud and self.local
                 else f" ({ASR_MODEL}, no fallback)" if self.cloud else "")

    async def transcribe(self, pcm):
        """-> (clean text, raw text, backend used, seconds).

        auto: the cloud request and the local decode start together. The cloud text wins when it
        arrives within ASR_TIMEOUT; otherwise the local result (usually already done) is used, so a
        slow cloud costs ASR_TIMEOUT at most, not ASR_TIMEOUT + local decode time."""
        t0 = time.monotonic()
        dur = len(pcm) / ASR_SR
        local_task = asyncio.create_task(self.local.transcribe(pcm)) if self.local and self.cloud else None
        if self.cloud is not None:
            try:
                raw = await self.cloud.transcribe(pcm)
                dt = time.monotonic() - t0
                self.stats["cloud"] += 1
                log.info("asr cloud %.2fs (%.1f s audio) -> %r", dt, dur, raw)
                if local_task:
                    local_task.cancel()      # thread keeps running to the end, result is dropped
                return clean_asr(raw), raw, "cloud", dt
            except Exception as e:
                if self.local is None:
                    log.error("asr cloud failed after %.2fs: %s", time.monotonic() - t0, e)
                    return "", "", "cloud", time.monotonic() - t0
                self.stats["fallback"] += 1
                log.warning("asr cloud failed after %.2fs (%s), using local",
                            time.monotonic() - t0, type(e).__name__)
        raw = await (local_task or self.local.transcribe(pcm))
        dt = time.monotonic() - t0
        self.stats["local"] += 1
        log.info("asr local %.2fs (%.1f s audio) -> %r", dt, dur, raw)
        return clean_asr(raw), raw, "local", dt

    async def keepalive(self):
        """The hosted model goes cold when idle (first request then takes many seconds): warm it at
        start and again whenever nothing was sent for ASR_KEEPALIVE_S."""
        if self.cloud is None:
            return
        while True:
            if time.monotonic() - self.cloud.last >= ASR_KEEPALIVE_S:
                t0 = time.monotonic()
                try:
                    await asyncio.wait_for(self.cloud.client.audio.transcriptions.create(
                        model=ASR_MODEL,
                        file=("warm.wav", _wav_bytes(np.zeros(ASR_SR // 2, np.float32)), "audio/wav")), 30)
                    log.info("asr cloud keep-alive %.1fs", time.monotonic() - t0)
                except Exception as e:
                    log.warning("asr cloud keep-alive failed: %s", e)
                self.cloud.last = time.monotonic()
            await asyncio.sleep(20)


class HearQueue:
    """Transcribes utterances strictly in order, off the mic loop. Nothing is dropped: two
    sentences in a row are both heard, in order (the old cloud draft cancelled the first)."""

    def __init__(self, stt, on_text):
        self.stt, self.on_text = stt, on_text
        self.q = asyncio.Queue()
        self.task = asyncio.create_task(self._run())
        self.busy = False

    def put(self, pcm):
        self.q.put_nowait((time.monotonic(), pcm))

    def pending(self):
        return self.busy or not self.q.empty()

    def _save(self, pcm, raw, used, dt):
        try:
            os.makedirs(ASR_SAVE_DIR, exist_ok=True)
            name = time.strftime("%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            with open(os.path.join(ASR_SAVE_DIR, name + ".wav"), "wb") as f:
                f.write(_wav_bytes(pcm))
            with open(os.path.join(ASR_SAVE_DIR, "index.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"wav": name + ".wav", "dur": round(len(pcm) / ASR_SR, 2),
                                    "backend": used, "secs": round(dt, 3), "text": raw},
                                   ensure_ascii=False) + "\n")
            wavs = sorted(x for x in os.listdir(ASR_SAVE_DIR) if x.endswith(".wav"))
            for old in wavs[:-ASR_SAVE_MAX]:
                os.remove(os.path.join(ASR_SAVE_DIR, old))
        except OSError as e:
            log.warning("cannot save utterance: %s", e)

    async def _run(self):
        while True:
            t_end, pcm = await self.q.get()
            self.busy = True
            try:
                text, raw, used, dt = await self.stt.transcribe(pcm)
                if ASR_SAVE_DIR:
                    self._save(pcm, raw, used, dt)
                self.on_text(text, raw, used, dt, t_end)
            except Exception as e:
                log.error("asr failed: %s", e)
            finally:
                self.busy = False


async def synthesize_stream(text: str, on_pcm):
    """Like synthesize(), but plays while it synthesizes, with a cushion against underruns.

    edge-tts chunks go into ffmpeg as they arrive and decoded PCM is handed to on_pcm in slices,
    so the first syllable starts sounding before the sentence finished downloading.

    The catch is that the playback callback consumes 10 ms blocks in real time: if we hand it
    whatever ffmpeg just produced, a single scheduling hiccup on a busy Pi leaves a hole and the
    voice crackles. So we build a cushion first (TTS_PREBUFFER_S) and then top it up in large
    blocks (TTS_BLOCK_S), which keeps the latency low without starving the card.
    Returns the number of samples produced.
    """
    import edge_tts

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
        "-ar", str(DEV_SR), "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    total = 0
    pre = int(DEV_SR * TTS_PREBUFFER_S) * 2      # bytes
    block = int(DEV_SR * TTS_BLOCK_S) * 2
    pend = bytearray()
    started = False

    def emit(final=False):
        nonlocal pend, started
        if final:
            ready = len(pend)
        elif not started:
            ready = len(pend) if len(pend) >= pre else 0
        else:
            ready = len(pend) if len(pend) >= block else 0
        if not ready:
            return
        pcm = np.frombuffer(bytes(pend[:ready]), dtype=np.int16)
        del pend[:ready]
        started = True
        if len(pcm):
            on_pcm(pcm)

    async def feed():
        try:
            async for ch in edge_tts.Communicate(text, TTS_VOICE).stream():
                if ch["type"] == "audio":
                    proc.stdin.write(ch["data"])
                    await proc.stdin.drain()
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    async def drain():
        nonlocal total
        while True:
            buf = await proc.stdout.read(block)
            if not buf:
                return
            if len(buf) % 2:
                buf = buf[:-1]
            total += len(buf) // 2
            pend.extend(buf)
            emit()

    task = asyncio.create_task(feed())
    try:
        await drain()
    finally:
        try:
            await task
        except Exception as e:
            log.error("tts stream failed: %s", e)
        try:
            await proc.wait()
        except Exception:
            pass
        emit(final=True)          # last short piece, even below the cushion
    return total


async def synthesize(text: str) -> np.ndarray:
    """edge-tts -> mp3 -> ffmpeg -> 48 kHz mono int16."""
    import edge_tts

    mp3 = bytearray()
    async for chunk in edge_tts.Communicate(text, TTS_VOICE).stream():
        if chunk["type"] == "audio":
            mp3.extend(chunk["data"])
    if not mp3:
        return np.zeros(0, dtype=np.int16)
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(DEV_SR), "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    pcm, _ = await proc.communicate(bytes(mp3))
    return np.frombuffer(pcm, dtype=np.int16)


SENTENCE_END = re.compile(r"[^。！？!?；;\n]*[。！？!?；;\n]+")


def speakable(text: str) -> str:
    """Drop things a speech synthesizer should not read: *actions*, markdown, emoji."""
    text = re.sub(r"\*[^*]*\*", "", text)
    text = re.sub(r"[#*_`>~]", "", text)
    text = "".join(ch for ch in text if ord(ch) < 0x10000 and not 0x2600 <= ord(ch) <= 0x27BF)
    return text.strip()


class Agent:
    def __init__(self, lamp: LeLamp, audio: AudioIO):
        self.lamp = lamp
        self.audio = audio
        if not LLM_BASE_URL:
            raise SystemExit("LLM_BASE_URL is missing in .env (OpenAI-compatible chat endpoint)")
        self.client = AsyncOpenAI(base_url=LLM_BASE_URL, api_key=os.environ["LLM_API_KEY"], timeout=30)
        self.history = []
        self.turn_task: asyncio.Task | None = None

    def _messages(self, user_text):
        return [{"role": "system", "content": INSTRUCTIONS}] + self.history + [{"role": "user", "content": user_text}]

    def _trim_history(self):
        users = [i for i, m in enumerate(self.history) if m["role"] == "user"]
        if len(users) > MAX_HISTORY_TURNS:
            self.history = self.history[users[-MAX_HISTORY_TURNS]:]

    async def say(self, text: str):
        text = speakable(text)
        if not text:
            return
        t0 = time.time()
        try:
            n = await synthesize_stream(text, self.audio.enqueue)
            log.info("tts %.1fs  %r", time.time() - t0, text)
            return n
        except Exception as e:
            log.error("tts failed: %s", e)
            return 0

    async def speak_stream(self, pieces):
        """Speak sentence by sentence as text arrives, so the first sentence plays early.

        Every sentence is synthesized right away (in parallel), but each one writes into its own
        buffer; the player drains the sentences strictly in order. The sentence that is playing
        streams straight to the card, later ones only collect until it is their turn. Without
        this, parallel sentences pushed their slices into the playback queue interleaved, which
        sounded like stutter and jumbled syllables."""
        order: asyncio.Queue = asyncio.Queue()

        class Sentence:
            def __init__(self):
                self.parts = []
                self.live = None             # set while this sentence is the one playing
                self.done = asyncio.Event()

            def push(self, pcm):
                if self.live is not None:
                    self.live(pcm)
                else:
                    self.parts.append(pcm)

        async def run(sent, text):
            try:
                await synthesize_stream(text, sent.push)
            except Exception as e:
                log.error("tts failed: %s", e)
            finally:
                sent.done.set()

        async def player():
            while True:
                item = await order.get()
                if item is None:
                    return
                sent, task = item
                for pcm in sent.parts:       # what it collected while waiting its turn
                    self.audio.enqueue(pcm)
                sent.parts = []
                sent.live = self.audio.enqueue
                await sent.done.wait()
                try:
                    await task
                except Exception:
                    pass

        def submit(sentence):
            s = speakable(sentence)
            if s:
                sent = Sentence()
                order.put_nowait((sent, asyncio.create_task(run(sent, s))))

        play_task = asyncio.create_task(player())
        pending = ""
        try:
            async for piece in pieces:
                pending += piece
                while True:
                    m = SENTENCE_END.match(pending)
                    if not m:
                        break
                    submit(m.group(0))
                    pending = pending[m.end():]
            submit(pending)
            order.put_nowait(None)
            await play_task
        except asyncio.CancelledError:
            play_task.cancel()
            raise

    async def handle(self, user_text: str):
        t0 = time.time()
        messages = self._messages(user_text)
        new_items = [{"role": "user", "content": user_text}]
        spoken_text = ""
        for _round in range(4):
            resp = await self.client.chat.completions.create(
                model=LLM_MODEL, messages=messages + new_items[1:], tools=TOOLS, stream=True,
                max_tokens=400, temperature=0.8,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            text_parts, calls = [], {}
            queue: asyncio.Queue = asyncio.Queue()
            speaker = asyncio.create_task(self.speak_stream(_drain(queue)))
            first = True
            try:
                async for chunk in resp:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        if first:
                            log.info("llm first token %.1fs", time.time() - t0)
                            first = False
                        text_parts.append(delta.content)
                        await queue.put(delta.content)
                    for tc in delta.tool_calls or []:
                        c = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                        c["id"] = tc.id or c["id"]
                        if tc.function and tc.function.name:
                            c["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            c["args"] += tc.function.arguments
            except BaseException:
                speaker.cancel()
                raise
            await queue.put(None)
            text = "".join(text_parts)
            spoken_text += text
            assistant = {"role": "assistant", "content": text or None}
            if calls:
                assistant["tool_calls"] = [
                    {"id": c["id"] or f"call_{i}", "type": "function",
                     "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                    for i, c in sorted(calls.items())]
            new_items.append(assistant)
            for tc in assistant.get("tool_calls", []):
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.lamp.call(tc["function"]["name"], args)
                log.info("tool %s(%s) -> %s", tc["function"]["name"], args, result)
                new_items.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            try:
                await speaker
            except asyncio.CancelledError:
                speaker.cancel()
                raise
            # Stop after this round if there were no tools, or if the model already said
            # something alongside the tools. Only a tools-only reply needs another round.
            if not calls or spoken_text.strip():
                break
        self.history.extend(new_items)
        self._trim_history()
        log.info("turn done %.1fs  reply=%r", time.time() - t0, spoken_text)

    def on_user_text(self, text: str):
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
        self.audio.clear_playback()
        self.turn_task = asyncio.create_task(self._safe_handle(text))

    async def _safe_handle(self, text):
        try:
            await self.handle(text)
        except asyncio.CancelledError:
            log.info("turn interrupted")
        except Exception as e:
            log.error("turn failed: %s", e)
            await self.say("抱歉，我的脑子刚才卡了一下。")


async def _drain(queue: asyncio.Queue):
    while True:
        item = await queue.get()
        if item is None:
            return
        yield item


def find_device():
    for i, d in enumerate(sd.query_devices()):
        if "seeed" in d["name"].lower() and d["max_input_channels"] > 0 and d["max_output_channels"] > 0:
            return i
    raise SystemExit("ReSpeaker sound card not found")


async def run():
    if not os.getenv("LLM_API_KEY"):
        raise SystemExit("LLM_API_KEY is missing in .env")
    stt = SpeechToText()
    recognizer = Recognizer()
    audio = AudioIO(find_device())
    audio.start(asyncio.get_running_loop())
    lamp = None
    try:
        log.info("calibrating noise floor, stay quiet for 2 s ...")
        levels, skipped = [], 0
        while len(levels) < 200:
            x = await audio.mic_q.get()
            skipped += 1
            if skipped > 50:
                levels.append(float(np.sqrt(np.mean(x ** 2))))
        recognizer.calibrate(levels)
        log.info("noise floor %.4f, threshold %.4f", recognizer.floor, recognizer.threshold)

        # Start the lamp after calibration, so the wake-up motion noise is not measured as the floor.
        lamp = LeLamp(lamp_id="lelamp")
        agent = Agent(lamp, audio)
        await agent.say("哒哒~ 我醒啦！")
        log.info("listening, speak Chinese to the lamp (Ctrl+C to quit)")
        def heard(text, raw, used, dt, t_end):
            if not text:
                log.info("heard something, but could not recognize it")
                return
            log.info("user: %s", text)
            agent.on_user_text(text)
        hear = HearQueue(stt, heard)
        asyncio.create_task(stt.keepalive())
        while True:
            x = await audio.mic_q.get()
            kind, pcm = recognizer.feed(x)
            if kind == "start":
                log.debug("speech start")
            elif kind == "end":
                hear.put(pcm)
    finally:
        audio.stop()
        if lamp:
            lamp.stop()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "openai", "service.motors", "service.rgb", "lerobot", "draccus"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    sys.exit(main())
