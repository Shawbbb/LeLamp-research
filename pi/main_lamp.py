"""LeLamp with standby + double-tap wake + LLM-planned coordinate motion.

States
  standby: parked at REST, torque off, light dim. Speech is ignored. Two taps on the lamp
           head (servo position tick confirmed by a short mic transient) wake it up.
  awake:   head rises slowly, greets, then listens. The LLM moves the lamp with motion
           tools (look_at / nod / shake / tilt / bob / droop / home) from sim/motion.py.
           A new user sentence interrupts speech and brakes any motion smoothly.
           After IDLE_SLEEP_S without conversation (or when asked) it parks and goes back to standby.

Reuses audio, ASR, TTS and the LLM loop from main_asr.py (never run both at once).
Run:  cd ~/lelamp_runtime && sudo /home/pi/.local/bin/uv run main_lamp.py
"""
import asyncio
import logging
import os
import sys
import threading
import time
from collections import deque

import numpy as np
from scipy import signal

import main_asr
from main_asr import DEV_SR, AudioIO, Agent, Recognizer, find_device, ASR_MODEL_DIR

sys.path.insert(0, "/home/pi/sim")
from motion import Motion, PLACES  # noqa: E402

from lelamp.service.rgb.rgb_service import RGBService  # noqa: E402

log = logging.getLogger("lelamp.main")

GREETING = os.getenv("LAMP_GREETING", "嗨，我在呢，有什么吩咐？")
SLEEP_LINE = "那我先眯一会儿，拍两下灯头就能叫醒我。"
IDLE_SLEEP_S = float(os.getenv("LAMP_IDLE_SLEEP_S", "60"))
LIGHT_AWAKE = (255, 170, 110)
LIGHT_STANDBY = (40, 22, 10)

# double-tap detection (measured 12-02: a tap moves a joint by >=0.1 unit for ~50-100 ms,
# mic band peak 0.014-0.07 against a floor of ~0.003; taps of one double were 0.34-0.36 s apart,
# single taps ~1.4 s apart)
TICK_UNITS = 0.08         # one encoder step is ~0.09 unit
TICK_MERGE_S = 0.25      # a knock rings for up to ~0.3 s
DOUBLE_MIN_S = 0.25
DOUBLE_MAX_S = 1.2
MIC_CONFIRM_X = 3.0
MIC_CONFIRM_MIN = 0.008


INSTRUCTIONS = main_asr.INSTRUCTIONS.split("4. You have the following movements")[0] + """4. You have a real robot body: a desk lamp arm with a head that holds the light. Move it with the motion tools
while you talk, like body language: look_at to look at something (user = the person in front of you, table = the desk,
left / right / up / down), nod to agree, shake to disagree, tilt to look curious or confused, bob when excited or happy,
droop when sad or tired, home to return to a neutral pose. Use at most one or two motions per reply, and only when they
fit what you say; do not move on every sentence. When the user asks you to move or look somewhere, you MUST call the
tool in that same turn. Never say you did an action without calling the tool. Directions are from your own point of
view: 左 = left, 右 = right, 上面/天花板 = up, 桌子 = table, 看我 = user. Only change the light color when it adds to the
mood or the user asks. If the user tells you to rest, sleep or go away (休息, 睡觉, 退下), say goodbye and call go_to_sleep.
""" + "5." + main_asr.INSTRUCTIONS.split("\n5.", 1)[1]


def _fn(name, description, properties=None, required=None):
    return main_asr._fn(name, description, properties, required)


TOOLS = [
    _fn("look_at", "Turn the head so the light points at a place.",
        {"target": {"type": "string", "enum": list(PLACES), "description": "where to look"}}, ["target"]),
    _fn("nod", "Nod the head (agree, yes, greeting).",
        {"times": {"type": "integer", "description": "1-3, default 2"}}),
    _fn("shake", "Shake the head (no, disagree).",
        {"times": {"type": "integer", "description": "1-3, default 2"}}),
    _fn("tilt", "Tilt the head to one side (curious, confused, cute).",
        {"direction": {"type": "string", "enum": ["left", "right"]}}),
    _fn("bob", "Bounce the whole body (excited, happy, laughing)."),
    _fn("droop", "Slowly let the head and arm sink (sad, tired, sorry)."),
    _fn("home", "Return to the neutral upright pose."),
    _fn("go_to_sleep", "Say goodbye first, then go to standby (head down, light dim)."),
] + [t for t in main_asr.TOOLS if t["function"]["name"] in
     ("set_rgb_solid", "turn_off_light", "turn_on_light", "paint_rgb_pattern", "set_volume")]


class Body:
    """Tool implementations: motion engine + lights + volume."""

    def __init__(self, motion: Motion, rgb: RGBService):
        self.m = motion
        self.rgb = rgb
        self.sleep_requested = False

    def call(self, name, args):
        fn = getattr(self, "tool_" + name, None)
        if fn is None:
            return f"Error: unknown tool {name}"
        try:
            return fn(**args)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except Exception as e:
            return f"Error running {name}: {e}"

    def tool_look_at(self, target):
        if target not in PLACES:
            return f"Error: target must be one of {', '.join(PLACES)}"
        self.m.look(target)
        return f"Looking at {target}"

    def tool_nod(self, times=2):
        self.m.nod(n=max(1, min(3, int(times))))
        return "Nodding"

    def tool_shake(self, times=2):
        self.m.shake(n=max(1, min(3, int(times))))
        return "Shaking head"

    def tool_tilt(self, direction="left"):
        self.m.tilt(18 if direction == "left" else -18)
        return f"Tilted head {direction}"

    def tool_bob(self):
        self.m.bob()
        return "Bouncing"

    def tool_droop(self):
        self.m.droop()
        return "Drooping"

    def tool_home(self):
        self.m.home()
        return "Back to neutral pose"

    def tool_go_to_sleep(self):
        self.sleep_requested = True
        return "Going to standby after this reply"

    def tool_set_rgb_solid(self, red, green, blue):
        if not all(0 <= int(v) <= 255 for v in (red, green, blue)):
            return "Error: RGB values must be between 0 and 255"
        self.rgb.dispatch("solid", (int(red), int(green), int(blue)))
        return f"Set RGB light to solid color: RGB({red}, {green}, {blue})"

    def tool_turn_off_light(self):
        self.rgb.dispatch("solid", (0, 0, 0))
        return "Light turned off"

    def tool_turn_on_light(self):
        self.rgb.dispatch("solid", LIGHT_AWAKE)
        return "Light turned on"

    def tool_paint_rgb_pattern(self, colors):
        if not isinstance(colors, list):
            return "Error: colors must be a list of RGB tuples"
        validated = []
        for i, c in enumerate(colors):
            if not isinstance(c, (list, tuple)) or len(c) != 3 or not all(isinstance(v, int) and 0 <= v <= 255 for v in c):
                return f"Error: color at index {i} must be 3 integers 0-255"
            validated.append(tuple(c))
        self.rgb.dispatch("paint", validated)
        return f"Painted RGB pattern with {len(validated)} colors"

    def tool_set_volume(self, volume_percent):
        if not 0 <= int(volume_percent) <= 100:
            return "Error: Volume must be between 0 and 100 percent"
        set_volume(int(volume_percent))
        return f"Set volume to {volume_percent}%"


def set_volume(pct):
    import subprocess
    for control in ("Line", "Line DAC", "HP"):
        subprocess.run(["sudo", "-u", "pi", "amixer", "-M", "sset", control, f"{pct}%"],
                       capture_output=True, text=True, timeout=5)


class TapAudio(AudioIO):
    """AudioIO that also keeps the raw (not echo-cancelled) band peak of every 10 ms block,
    because noise suppression removes most of a tap."""

    def __init__(self, device):
        super().__init__(device)
        self.tap_sos = signal.butter(4, [200, 8000], btype="bandpass", fs=DEV_SR, output="sos")
        self.tap_zi = np.zeros((self.tap_sos.shape[0], 2))
        self.peaks = deque(maxlen=600)          # (monotonic time, peak), 6 s

    def _callback(self, indata, outdata, frames, t, status):
        x = indata.astype(np.float64).mean(axis=1) / 32768.0
        y, self.tap_zi = signal.sosfilt(self.tap_sos, x, zi=self.tap_zi)
        # one peak per 10 ms, whatever the callback block size, so the tap timing and the 6 s
        # floor window stay what TapDetector was tuned for
        now, sub = time.monotonic(), 480
        n = max(1, len(y) // sub)
        for i in range(n):
            seg = y[i * sub:(i + 1) * sub] if i < n - 1 else y[i * sub:]
            if len(seg):
                self.peaks.append((now - (n - 1 - i) * 0.01, float(np.max(np.abs(seg)))))
        super()._callback(indata, outdata, frames, t, status)

    def mic_peak(self, t0, t1):
        return max((p for t, p in list(self.peaks) if t0 <= t <= t1), default=0.0)

    def mic_floor(self):
        p = [v for _, v in list(self.peaks)]
        return float(np.median(p)) if p else 0.003


class TapDetector:
    """Watches measured joint positions (torque off) for small knocks, confirmed by the mic."""

    def __init__(self, motion: Motion, audio: TapAudio):
        self.m, self.audio = motion, audio
        self.enabled = threading.Event()
        self.fired = threading.Event()
        self._last = None
        self._ticks = deque(maxlen=4)
        threading.Thread(target=self._run, daemon=True).start()

    def arm(self):
        self._last, self._ticks = None, deque(maxlen=4)
        self.fired.clear()
        self.enabled.set()

    def disarm(self):
        self.enabled.clear()

    def _run(self):
        while True:
            if not self.enabled.wait(0.5):
                continue
            time.sleep(0.01)
            q = dict(self.m.meas)
            now = time.monotonic()
            if self._last is None:
                self._last = q
                continue
            moved = max(abs(q[j] - self._last[j]) for j in q)
            self._last = q
            if moved < TICK_UNITS - 1e-6:
                continue
            if self._ticks and now - self._ticks[-1] < TICK_MERGE_S:
                continue          # same knock, still settling
            thr = max(self.audio.mic_floor() * MIC_CONFIRM_X, MIC_CONFIRM_MIN)
            pk = self.audio.mic_peak(now - 0.35, now + 0.05)
            # the second knock of a double only needs the joint tick: the first one was already confirmed
            second = bool(self._ticks) and DOUBLE_MIN_S <= now - self._ticks[-1] <= DOUBLE_MAX_S
            if pk < thr and not second:
                log.info("move %.2f without knock sound (mic %.3f < %.3f)", moved, pk, thr)
                continue          # moved without a knock sound (someone pushing it)
            log.info("tap tick: moved %.2f, mic %.3f (thr %.3f)%s", moved, pk, thr,
                     f", {now - self._ticks[-1]:.2f}s after previous" if self._ticks else "")
            self._ticks.append(now)
            if len(self._ticks) >= 2 and DOUBLE_MIN_S <= self._ticks[-1] - self._ticks[-2] <= DOUBLE_MAX_S:
                self.enabled.clear()
                self.fired.set()


class LampAgent(Agent):
    def __init__(self, body: Body, audio):
        super().__init__(body, audio)
        self.body = body
        self.last_activity = time.monotonic()

    def on_user_text(self, text):
        self.last_activity = time.monotonic()
        self.body.m.stop()
        super().on_user_text(text)

    def busy(self):
        return (self.turn_task is not None and not self.turn_task.done()) or self.audio.is_playing()


def rest_now(m: Motion):
    """From wherever the arm is (torque on or off), glide to REST and switch torque off."""
    m.cmd = m.bus.read()
    m.bus.set_torque(True)
    m.torque = True
    m.park()


async def wait_playback(audio, timeout=15):
    end = time.monotonic() + timeout
    while audio.is_playing() and time.monotonic() < end:
        await asyncio.sleep(0.05)


async def run():
    if not os.getenv("LLM_API_KEY"):
        raise SystemExit("LLM_API_KEY is missing in .env")
    main_asr.INSTRUCTIONS = INSTRUCTIONS
    main_asr.TOOLS = TOOLS

    log.info("loading ASR model ...")
    recognizer = Recognizer(ASR_MODEL_DIR)
    audio = TapAudio(find_device())
    audio.start(asyncio.get_running_loop())
    m = rgb = None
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

        rgb = RGBService(led_count=40, led_pin=12, led_freq_hz=800000, led_dma=10,
                         led_brightness=35, led_invert=False, led_channel=0)
        rgb.start()
        rgb.dispatch("solid", LIGHT_STANDBY)
        set_volume(60)
        m = Motion("real", publish_port=8002, tempo=1.0)
        log.info("moving to rest pose ...")
        await asyncio.to_thread(rest_now, m)

        body = Body(m, rgb)
        agent = LampAgent(body, audio)
        taps = TapDetector(m, audio)

        while True:
            # ---------------- standby
            rgb.dispatch("solid", LIGHT_STANDBY)
            await asyncio.sleep(1.0)            # let the arm settle before watching for knocks
            taps.arm()
            log.info("standby: tap the lamp head twice to wake me")
            while not taps.fired.is_set():
                try:
                    await asyncio.wait_for(audio.mic_q.get(), 0.2)
                except asyncio.TimeoutError:
                    pass
            taps.disarm()

            # ---------------- wake up
            log.info("double tap -> waking up")
            rgb.dispatch("solid", LIGHT_AWAKE)
            m.wake()                             # torque on, slow glide to the upright reference pose
            await asyncio.to_thread(m.wait, 20)
            m.look("user", tempo=1.4)
            await agent.say(GREETING)
            m.nod(n=1, amp=8)
            await wait_playback(audio)
            await asyncio.to_thread(m.wait, 10)
            while not audio.mic_q.empty():       # drop what was heard while greeting
                audio.mic_q.get_nowait()
            recognizer._reset()
            agent.last_activity = time.monotonic()
            body.sleep_requested = False
            log.info("listening, speak Chinese to the lamp (Ctrl+C to quit)")

            # ---------------- conversation
            while True:
                try:
                    x = await asyncio.wait_for(audio.mic_q.get(), 0.5)
                except asyncio.TimeoutError:
                    x = None
                if x is not None:
                    kind, text = recognizer.feed(x)
                    if kind == "start":
                        agent.last_activity = time.monotonic()
                    elif kind == "end":
                        if not text:
                            log.info("heard something, but could not recognize it")
                        elif m.busy() and len(text) <= 2:
                            log.info("ignored %r (probably servo noise)", text)
                        else:
                            log.info("user: %s", text)
                            agent.on_user_text(text)
                if agent.busy():
                    agent.last_activity = time.monotonic()
                    continue
                if body.sleep_requested or time.monotonic() - agent.last_activity > IDLE_SLEEP_S:
                    break

            # ---------------- back to standby
            if not body.sleep_requested:
                await agent.say(SLEEP_LINE)
                await wait_playback(audio)
            log.info("going to standby")
            m.stop()
            await asyncio.to_thread(m.park)
    finally:
        audio.stop()
        if m:
            try:
                await asyncio.to_thread(m.park)
            except Exception:
                pass
            m.close()
        if rgb:
            try:
                rgb.dispatch("solid", (0, 0, 0))
                time.sleep(0.2)
                rgb.stop()
            except Exception:
                pass


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "openai", "service.rgb", "lerobot", "draccus"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    sys.exit(main())
