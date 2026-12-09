"""LeLamp with the LLM as the scheduler: events + world state in, skills out.

Layers
  reflex (local, <100 ms): double-tap wake, stop speech/motion when the user talks, "停/别动"
                           emergency stop, joint limits and easing (motion.py), the visual
                           tracking loop of follow/scan.
  skills (registry):       every capability is one method with @skill metadata; tool schemas are
                           generated from it. Skills that need the neck stop a running task first.
  scheduler (LLM):         gets one event at a time (user speech, task progress) plus a short
                           world state, and decides what to say and which skills to call.
                           The skill manual is skills/lamp_skills.md.

Lifecycle (same as main_lamp.py): standby (parked, torque off) -> double tap -> wake + greet ->
conversation -> idle or sleep() -> park -> standby.

Run on the lamp:   cd ~/lelamp_runtime && sudo /home/pi/.local/bin/uv run main_agent.py
Text test (no mic, no TTS, motors simulated, camera real):
                   cd ~/lelamp_runtime && sudo /home/pi/.local/bin/uv run main_agent.py --text
"""
import argparse
import asyncio
import inspect
import json
import logging
import math
import os
import random
import signal
import socket
import sys
import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

import main_asr
from main_asr import Agent, HearQueue, Recognizer, SpeechToText, find_device, ASR_MODEL_DIR

sys.path.insert(0, "/home/pi/sim")
from motion import IDLE, Motion, PLACES, REST, S as MOTION_S  # noqa: E402
from kinematics import _norm, _sub  # noqa: E402
from vision import HANDS_FOLLOW, HANDS_ON, Camera, Obj, Vision, direction_words  # noqa: E402
import vision_settings  # noqa: E402
from pixels import EXPRESSIONS, PRESET_INFO, Face, Pattern, Pixels, Scene, SceneError, Strip, preset  # noqa: E402

import main_lamp  # noqa: E402
from main_lamp import TapAudio, TapDetector, rest_now, set_volume, wait_playback  # noqa: E402

log = logging.getLogger("lelamp.agent")

# Double-tap wake, stricter than main_lamp.TapDetector (shaking or bumping the arm used to wake it):
# both knocks need their own sharp click in the mic, a knock only nudges the joints a little and
# they settle back, and any extra movement around the pair (someone moving the lamp) cancels it.
TAP_MIC_X = 5.0           # click peak vs the mic level just before it
TAP_MIC_MIN = 0.012
TAP_MAX_MOVE = 0.6        # units; a knock is 0.09-0.3, pushing the arm is more
TAP_GAP_S = (0.18, 0.8)   # time between the two knocks
TAP_QUIET_S = 0.45        # no other movement this long before the first and after the second knock
TAP_DRIFT = 0.5           # units; the pose after the pair must be back where it was
TAP_RING_S = 0.4          # joints keep ringing this long after a knock (silent): not "other movement"


class StrictTapDetector(TapDetector):
    def _run(self):
        hist = deque(maxlen=200)      # (t, pose) at 100 Hz, 2 s
        moves = deque(maxlen=50)      # times of movements that were not confirmed knocks
        last_tick = 0.0
        while True:
            if not self.enabled.wait(0.5):
                hist.clear()
                continue
            time.sleep(0.01)
            q = dict(self.m.meas)
            now = time.monotonic()
            prev = hist[-1][1] if hist else None
            hist.append((now, q))
            if prev is None:
                continue
            moved = max(abs(q[j] - prev[j]) for j in q)
            if self._ticks and now - self._ticks[-1] > TAP_GAP_S[1] + TAP_QUIET_S + 0.2:
                self._ticks.clear()
            if self._ticks and len(self._ticks) >= 2 and now - self._ticks[-1] >= TAP_QUIET_S:
                self._check_pair(hist, moves)
                continue
            if moved < 0.08 - 1e-6:
                continue
            if now - last_tick < 0.22:
                continue              # the same knock still ringing in the joints
            pk = self.audio.mic_peak(now - 0.3, now + 0.05)
            before = [p for t, p in list(self.audio.peaks) if now - 1.2 <= t <= now - 0.4]
            base = float(np.median(before)) if before else self.audio.mic_floor()
            thr = max(base * TAP_MIC_X, TAP_MIC_MIN)
            if pk < thr and moved <= TAP_MAX_MOVE and last_tick and now - last_tick < TAP_RING_S:
                continue              # the last knock still ringing (silent): neither knock nor push
                moves.append(now)
                if self._ticks:
                    log.info("tap: cancelled by movement %.2f (mic %.3f < %.3f)", moved, pk, thr)
                    self._ticks.clear()
                continue
            if any(now - TAP_QUIET_S <= t < now for t in moves) and not self._ticks:
                log.info("tap: knock right after other movement, ignored")
                continue
            if self._ticks:
                gap = now - self._ticks[-1]
                if not TAP_GAP_S[0] <= gap <= TAP_GAP_S[1]:
                    self._ticks.clear()
            last_tick = now
            self._ticks.append(now)
            log.info("tap knock %d: moved %.2f, mic %.3f (thr %.3f)", len(self._ticks), moved, pk, thr)
            if len(self._ticks) > 2:
                log.info("tap: more than two knocks, start over")
                self._ticks.clear()

    def _check_pair(self, hist, moves):
        t1, t2 = self._ticks[-2], self._ticks[-1]
        self._ticks.clear()
        if any(t2 < t <= t2 + TAP_QUIET_S for t in moves):
            log.info("tap: movement after the second knock, ignored")
            return
        before = next((p for t, p in reversed(hist) if t < t1 - 0.05), None)
        after = hist[-1][1]
        if before is None:
            return
        drift = max(abs(after[j] - before[j]) for j in after)
        if drift > TAP_DRIFT:
            log.info("tap: pose moved %.2f units, not a tap", drift)
            return
        log.info("double tap confirmed (gap %.2fs, drift %.2f)", t2 - t1, drift)
        self.enabled.clear()
        self.fired.set()


class UI:
    """Live feed for the twin web page (twin_server.py on the Mac), over the motion publisher
    socket: {"type": "log", ...} lines for conversation / skills / tasks, and
    {"type": "frame", "jpeg": base64} camera previews with the latest detections drawn in."""

    FPS = 4
    def __init__(self):
        self.pub = None
        self.dets, self.dets_t = [], 0.0
        self.lock = threading.Lock()

    def send(self, msg):
        if self.pub and self.pub.clients:
            self.pub.send(msg)

    def log(self, kind, text, **extra):
        if self.pub:
            self.pub.send({"type": "log", "t": time.time(), "kind": kind, "text": str(text), **extra})

    def detections(self, objs):
        with self.lock:
            self.dets, self.dets_t = list(objs), time.monotonic()

    def run_frames(self, cam):
        import base64
        import cv2
        while True:
            time.sleep(1 / self.FPS)
            if not (self.pub and self.pub.clients and cam.running and cam.frame is not None):
                continue
            with cam.cond:
                frame = cam.frame.copy()
            with self.lock:
                dets = self.dets if time.monotonic() - self.dets_t < 2.0 else []
            for o in dets:
                x1, y1, x2, y2 = o.box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 200, 255), 2)
                cv2.putText(frame, f"{o.id} {o.cls} {o.conf:.0%}", (x1 + 3, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 200, 255), 1, cv2.LINE_AA)
            small = cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 65])
            if ok:
                self.pub.send({"type": "frame", "t": time.time(), "jpeg": base64.b64encode(jpg).decode()})


ui = UI()

HERE = os.path.dirname(os.path.abspath(__file__))
SKILLS_DOC = os.path.join(HERE, "skills", "lamp_skills.md")
GREETING = main_lamp.GREETING
SLEEP_LINE = main_lamp.SLEEP_LINE
IDLE_SLEEP_S = main_lamp.IDLE_SLEEP_S
LIGHT_AWAKE, LIGHT_STANDBY = main_lamp.LIGHT_AWAKE, main_lamp.LIGHT_STANDBY
MAX_ROUNDS = 5
IGNORE_TAG = "[忽略]"       # LLM reply for speech that was not meant for the lamp
GATHER_S = float(os.getenv("LAMP_GATHER_S", "1.0"))   # wait this long after a command for the rest of it
HEARD_KEEP_S = 90           # recent utterances shown to the LLM as context
HEARD_SHOW = 5
CALL_WORDS = ("台灯", "小灯", "等一下", "等等", "不对", "错了", "不是")   # named the lamp
MODE_IN = ("手势模式", "手势跟随", "打开手势", "开启手势", "切到手势", "进手势", "用手势")
MODE_OUT = ("退出语音", "语音模式", "关闭手势", "退出手势", "停止手势", "回到语音")
GESTURE_POSE_PORT = int(os.getenv("GESTURE_POSE_PORT", "8004"))
GESTURE_API = os.getenv("GESTURE_API", "http://127.0.0.1:8766")
GESTURE_HOLD_S = 1.5       # a hand older than this no longer holds the neck
OBJ_KEEP_S = 120.0
# Background watching: YOLO keeps running on the camera while awake, so "find / follow X" can act on
# what was just seen instead of starting from nothing.
WATCH_IMGSZ = 256          # ~220 ms wall / ~490 ms CPU per frame on the Pi (measured, 2 threads)
WATCH_MOVING_PAUSE = True  # skip frames while the arm moves (motion blur, pose mismatch)
SAME_OBJ_MM = 120.0        # sightings of one class closer than this are the same thing
TRUST_CONF = 0.45          # one sighting this sure is enough to act on
TRUST_HITS = 2             # otherwise it must have been seen on this many frames
RECENT_S = 8.0             # "just seen": follow / scan_for start from it without searching
HAND_KEEP_S = 15.0         # hands move away fast: forget a hand not seen for this long
HAND_SAME_MM = 250.0       # a hand this close to a known one is the same hand (keeps its id)
STOP_WORDS = ("停", "别动", "停下", "停止", "不要动")

# Wake word. While awake the mic stays open, but only speech that starts with the wake word (or
# comes within WAKE_WINDOW_S after it, for "小乐小乐" ... pause ... "帮我找杯子") reaches the
# LLM; everything else is only remembered as context. LAMP_WAKE_WORD="" turns this off (old
# behaviour: every utterance goes to the LLM).
WAKE_WORD = os.getenv("LAMP_WAKE_WORD", "小乐小乐")
WAKE_WINDOW_S = float(os.getenv("LAMP_WAKE_WINDOW_S", "6"))    # one utterance after the word / a reply
WAKE_ACK = "嗯？"                                               # said when the word comes alone


def _pinyin(text):
    """Syllables without tones; Chinese only. Falls back to the characters if pypinyin is missing."""
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return [c for c in text if "\u4e00" <= c <= "\u9fff"]
    return [p for p in lazy_pinyin(text) if p.isalpha() and p.isascii()]


# What the recognizers made of "小乐" (local model measured: 小了, 想了, 行了, 晓乐, 小勒).
_WAKE_SYL = {"xiao": {"xiao", "xiang", "xing", "shao", "jiao"}, "le": {"le", "lei", "ler", "la"}}


def wake_split(text, word=WAKE_WORD):
    """-> (heard the wake word, the command after it). Matches by sound, not characters: two
    syllables like 小乐 (either one may be misheard), once or twice, at the start of the utterance
    (after at most one filler syllable like 嗯/哎). The command is what follows."""
    if not word:
        return True, text
    t = text.strip()
    if t.startswith(word):                      # exact text: cheap path, keeps punctuation of the rest
        return True, t[len(word):].lstrip("，,。.！!？? ")
    syl = _pinyin(word)
    pat = syl[:2] if len(syl) >= 2 else syl     # "小乐小乐" is the same pair twice
    chars = [c for c in t if "\u4e00" <= c <= "\u9fff" or c.isalnum()]
    py = _pinyin("".join(chars))
    if len(py) != len(chars):                   # mixed text pypinyin split differently: give up
        return False, text

    def pair_at(i, loose):
        """小乐 at syllable i. strict: 小 heard right, 乐 may be 了/勒. loose: 小 misheard too."""
        if i + 1 >= len(py):
            return False
        a, b = py[i], py[i + 1]
        if b not in _WAKE_SYL.get(pat[1], {pat[1]}):
            return False
        return a == pat[0] or (loose and a in _WAKE_SYL.get(pat[0], {pat[0]}))

    def second_at(i):                           # the repeated half: 小乐 again, or 小子 (measured)
        return pair_at(i, True) or (i + 1 < len(py) and py[i] == pat[0] and py[i + 1] == "zi")

    for start in (0, 1):                        # allow one filler syllable in front
        first_strict = pair_at(start, False)
        first_loose = pair_at(start, True)
        if not first_loose:
            continue
        end = start + 2
        if second_at(end):
            end += 2                            # 小乐小乐 / 想了小子 / 行了小乐
        elif not first_strict or "".join(chars[start:start + 2]) != word[:2]:
            continue                            # once only: must read 小乐 exactly (行了/太小了 are words)
        # map syllable index back into the original text
        n, cut = 0, len(t)
        for k, c in enumerate(t):
            if "\u4e00" <= c <= "\u9fff" or c.isalnum():
                if n == end:
                    cut = k
                    break
                n += 1
        return True, t[cut:].lstrip("，,。.！!？? ")
    return False, text

# speech detection: start sooner and keep more audio from before the trigger, so the first
# syllables are not cut off (main_asr defaults: 6 blocks, 8 blocks preroll, 0.004)
main_asr.START_BLOCKS = 3          # 90 ms above threshold
main_asr.PREROLL_BLOCKS = 25       # 750 ms kept from before the trigger
main_asr.MIN_THRESHOLD = 0.0025
VOLUME = 85                        # used until the web panel saves one to VOLUME_FILE
VOLUME_FILE = "/home/pi/.config/lelamp/volume.json"


def load_volume():
    try:
        with open(VOLUME_FILE) as f:
            return max(0, min(100, int(json.load(f)["percent"])))
    except (OSError, ValueError, KeyError, TypeError):
        return VOLUME


MODE_FILE = "/home/pi/.config/lelamp/mode.json"      # written by the web control panel
AGENT_FILE = "/home/pi/.config/lelamp/agent.json"    # what this program is doing, for the panel
INPUT_FILE = "/home/pi/.config/lelamp/input.jsonl"   # typed commands from the web panel, one per line
INPUT_CONF = "/home/pi/.config/lelamp/input.json"    # {"mic": true|false}: voice on, or text only


def want_mode():
    """"agent" (voice, default) | "gesture" (gesture board drives the arm) | "off" (arm released)."""
    try:
        with open(MODE_FILE) as f:
            m = json.load(f).get("mode")
        return m if m in ("agent", "gesture", "off") else "agent"
    except (OSError, ValueError, AttributeError):
        return "agent"


def set_mode_file(mode):
    try:
        with open(MODE_FILE + ".tmp", "w") as f:
            json.dump({"mode": mode}, f)
        os.replace(MODE_FILE + ".tmp", MODE_FILE)
        os.chown(MODE_FILE, 1000, 1000)
    except OSError as e:
        log.warning("cannot write %s: %s", MODE_FILE, e)


def mic_enabled():
    """False: text-only fallback, the microphone is ignored (typed commands only)."""
    try:
        with open(INPUT_CONF) as f:
            return bool(json.load(f).get("mic", True))
    except (OSError, ValueError, AttributeError):
        return True


class TextInbox:
    """Typed commands from the web panel (twin_server appends JSON lines to INPUT_FILE). Only
    lines added after this program started count; each is read once."""

    def __init__(self, path=INPUT_FILE):
        self.path = path
        try:
            self.pos = os.path.getsize(path)
        except OSError:
            self.pos = 0

    def poll(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return []
        if size < self.pos:
            self.pos = 0                     # file was rotated by the web server
        if size == self.pos:
            return []
        with open(self.path, encoding="utf-8") as f:
            f.seek(self.pos)
            data = f.read()
        cut = data.rfind("\n") + 1           # keep a half-written last line for next time
        self.pos += len(data[:cut].encode("utf-8"))
        out = []
        for line in data[:cut].splitlines():
            try:
                t = str(json.loads(line).get("text", "")).strip()
            except (ValueError, AttributeError):
                continue
            if t:
                out.append(t[:500])
        return out


def report_arm(arm):
    try:
        with open(AGENT_FILE + ".tmp", "w") as f:
            json.dump({"arm": arm, "pid": os.getpid(), "t": time.time()}, f)
        os.replace(AGENT_FILE + ".tmp", AGENT_FILE)
        os.chown(AGENT_FILE, 1000, 1000)
    except OSError as e:
        log.warning("cannot write %s: %s", AGENT_FILE, e)


def save_volume(p):
    try:
        os.makedirs(os.path.dirname(VOLUME_FILE), exist_ok=True)
        with open(VOLUME_FILE, "w") as f:
            json.dump({"percent": p}, f)
        os.chown(VOLUME_FILE, 1000, 1000)      # keep it writable by the web server (user pi)
    except OSError as e:
        log.warning("cannot save volume: %s", e)


def _gesture_api(action, timeout=3.0):
    """POST /api/arm or /api/disarm to gesture_position.py. Fire and forget."""
    try:
        req = urllib.request.Request(f"{GESTURE_API}/api/{action}", data=b"{}",
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read() or b"{}")
        if not body.get("ok", True):
            log.warning("gesture %s: %s", action, body.get("error"))
        return body
    except Exception as e:
        log.warning("gesture %s failed: %s", action, e)
        return {}


def set_gesture_mode(on):
    """Switch the whole system between voice (with or without parallel gesture) and voice-only."""
    if on:
        set_mode_file("gesture")
    else:
        set_mode_file("agent")
    _gesture_api("arm" if on else "disarm")

# follow / scan tuning
TRACK_DIST_MM = 420.0      # keep the head this far from what it tracks: wider view, more time to react
FOLLOW_DEADBAND_DEG = 2.5  # ignore smaller aim errors (detection jitter)
FOLLOW_REDETECT_S = 0.6    # re-run YOLO at least this often to correct the KCF box
FOLLOW_IMGSZ = 256         # YOLO input for following: ~190 ms on the Pi instead of ~285 at 320
FOLLOW_LOST_S = 3.0
FOLLOW_GIVE_UP_S = 25.0
FOLLOW_EMA = 0.6
HAND_WORDS = ("hand", "hands", "手", "我的手", "手掌", "手指")


def _box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
SCAN_VIEWS = [(0, 350, 0), (35, 350, 0), (-35, 350, 0), (70, 300, 0), (-70, 300, 0),
              (0, 700, 300), (40, 700, 300), (-40, 700, 300)]   # (azimuth deg, distance mm, z mm)
SCAN_SETTLE_S = 0.4        # after the arm stops: let the image settle (blur, exposure) before looking
SCAN_FRAMES = 3            # frames used to fine-aim once the target is locked
SCAN_DWELL_S = 1.0         # keep detecting this long at each view after the arm stopped
SCAN_IMGSZ = 320           # ~3-4 detections/s on the Pi, also while the head is turning
SCAN_GAZE_S = 30.0         # after finding it, keep the eyes on it this long (idle life re-aims)

# What the user / LLM may call a thing -> the YOLO (COCO) classes that count as that thing.
# Matching only the exact class name missed e.g. scan_for("杯子") or a cup seen as a wine glass.
SCAN_ALIASES = {
    "cup": ("cup", "wine glass", "mug"), "杯子": ("cup", "wine glass"), "水杯": ("cup", "wine glass"),
    "杯": ("cup", "wine glass"), "马克杯": ("cup",), "wine glass": ("wine glass", "cup"),
    "bottle": ("bottle",), "瓶子": ("bottle",), "水瓶": ("bottle",),
    # COCO has no can: a can is seen as bottle or cup (measured: red can -> bottle 61%)
    "易拉罐": ("bottle", "cup"), "罐子": ("bottle", "cup"), "可乐": ("bottle", "cup"),
    "饮料": ("bottle", "cup"), "can": ("bottle", "cup"), "啤酒": ("bottle", "cup", "wine glass"),
    "bowl": ("bowl",), "碗": ("bowl",),
    "cell phone": ("cell phone",), "phone": ("cell phone",), "手机": ("cell phone",),
    "laptop": ("laptop",), "电脑": ("laptop",), "笔记本": ("laptop",),
    "keyboard": ("keyboard",), "键盘": ("keyboard",), "mouse": ("mouse",), "鼠标": ("mouse",),
    "book": ("book",), "书": ("book",), "remote": ("remote",), "遥控器": ("remote",),
    "person": ("person",), "人": ("person",),
    "banana": ("banana",), "香蕉": ("banana",),
    # the small model mixes up small round fruit: an apple is often seen as orange (measured)
    "apple": ("apple", "orange"), "苹果": ("apple", "orange"),
    "orange": ("orange", "apple"), "橙子": ("orange", "apple"), "桔子": ("orange", "apple"),
    "scissors": ("scissors",), "剪刀": ("scissors",), "chair": ("chair",), "椅子": ("chair",),
    "clock": ("clock",), "钟": ("clock",), "vase": ("vase",), "花瓶": ("vase",),
    "teddy bear": ("teddy bear",), "玩偶": ("teddy bear",), "backpack": ("backpack",), "书包": ("backpack",),
    "handbag": ("handbag",), "包": ("handbag", "backpack"), "umbrella": ("umbrella",), "伞": ("umbrella",),
    "toothbrush": ("toothbrush",), "牙刷": ("toothbrush",), "potted plant": ("potted plant",),
    "植物": ("potted plant",), "盆栽": ("potted plant",), "tv": ("tv",), "电视": ("tv",),
}


def scan_classes(target):
    """COCO classes that count as `target` (a class name, Chinese word or alias)."""
    t = str(target).strip().lower()
    if t in SCAN_ALIASES:
        return SCAN_ALIASES[t]
    for k, v in SCAN_ALIASES.items():           # "那个杯子" / "cups"
        if k in t or t.rstrip("s") == k:
            return v
    return (t,)


def persona():
    base = main_asr.INSTRUCTIONS
    head = base.split("4. You have the following movements")[0]
    tail = "5." + base.split("\n5.", 1)[1]
    doc = open(SKILLS_DOC, encoding="utf-8").read()
    return head + tail + "\n\n" + doc


# ---------------------------------------------------------------- skill registry
def skill(description, params=None, required=None, kind="action"):
    """kind: action (uses the neck, fire and forget), query (result is information the model must
    read before answering), task (long-running, reports with task events), misc."""
    def wrap(fn):
        fn._skill = {"description": description, "params": params or {}, "required": required or [],
                     "kind": kind}
        return fn
    return wrap


class World:
    """What the scheduler is told about the lamp at every event."""

    def __init__(self):
        self.objects = {}         # id -> vision.Obj
        self.light = LIGHT_AWAKE
        self.lock = threading.Lock()

    def remember(self, objs):
        """Add sightings. A sighting of a class near one already known updates that entry (same id,
        new position and time, hits + 1), so the id the LLM was told stays valid and repeated
        frames build up trust in a low-confidence thing."""
        with self.lock:
            now = time.monotonic()
            used = set()             # two cups side by side in one frame stay two entries
            for o in objs:
                if o.cls == "hand":
                    # hands move all the time: match the nearest known hand within HAND_SAME_MM so
                    # the id stays the same; a hand is trusted at once (MediaPipe has no low scores)
                    known = [k for k, p in self.objects.items() if p.cls == "hand" and k not in used
                             and now - p.t < HAND_KEEP_S and p.point]
                    if known and o.point:
                        k = min(known, key=lambda k: math.dist(self.objects[k].point, o.point))
                        if math.dist(self.objects[k].point, o.point) < HAND_SAME_MM:
                            o.id, o.hits = k, self.objects[k].hits + 1
                    used.add(o.id)
                    self.objects[o.id] = o
                    continue
                if not o.point:
                    self.objects[o.id] = o
                    continue
                same = [k for k, p in self.objects.items() if k not in used and p.cls == o.cls
                        and p.point and math.dist(p.point, o.point) < SAME_OBJ_MM]
                if same:
                    k = min(same, key=lambda k: math.dist(self.objects[k].point, o.point))
                    p = self.objects[k]
                    o.id = p.id
                    o.hits = p.hits + o.hits          # o.hits: frames in this batch (>= 1)
                    o.conf = max(o.conf, 0.7 * p.conf)      # keep some of the earlier certainty
                used.add(o.id)
                self.objects[o.id] = o
            self.objects = {k: o for k, o in self.objects.items()
                            if now - o.t < (HAND_KEEP_S if o.cls == "hand" else OBJ_KEEP_S)}

    @staticmethod
    def trusted(o):
        return o.cls == "hand" or o.conf >= TRUST_CONF or o.hits >= TRUST_HITS

    def find(self, target):
        with self.lock:
            if target in self.objects:
                return self.objects[target]
            if target in HAND_WORDS:
                target = "hand"
            hits = [o for o in self.objects.values() if o.cls == target and self.trusted(o)]
            return max(hits, key=lambda o: (o.t, o.conf)) if hits else None

    def recent(self, classes, within=RECENT_S, loose=False):
        """Newest trusted (loose: any) sighting of any of `classes` in the last `within` s, or None."""
        with self.lock:
            now = time.monotonic()
            hits = [o for o in self.objects.values() if o.cls in classes and now - o.t < within
                    and (loose or self.trusted(o))]
            return max(hits, key=lambda o: (o.t, o.conf)) if hits else None

    def visible(self, within=RECENT_S):
        """Trusted things seen in the last `within` seconds, newest first."""
        with self.lock:
            now = time.monotonic()
            return sorted((o for o in self.objects.values() if now - o.t < within and self.trusted(o)),
                          key=lambda o: -o.t)


class Watcher:
    """Runs YOLO (and MediaPipe hands, see vision_settings) on the camera in the background while
    the lamp is awake (every watch_s,
    only while the arm stands still), and stores what it sees in World. Pauses while a task,
    a perceive or the idle life runs its own detection, and while asleep."""

    def __init__(self, cam, vis, world, motion, quiet_fn=lambda: True):
        self.cam, self.vis, self.world, self.m = cam, vis, world, motion
        self.quiet_fn = quiet_fn         # False while the lamp speaks: keep the CPU for audio
        self.on = False
        self.paused = 0                  # >0: someone else is using YOLO / the neck
        self.lock = threading.Lock()
        self.n, self.n_hands, self.cpu, self.t0 = 0, 0, 0.0, time.monotonic()
        threading.Thread(target=self._run, daemon=True).start()

    def start(self):
        self.on = True

    def stop(self):
        self.on = False

    def pause(self):
        with self.lock:
            self.paused += 1

    def resume(self):
        with self.lock:
            self.paused = max(0, self.paused - 1)

    def _run(self):
        after = 0.0
        while True:
            cfg = vision_settings.load()
            every = cfg["watch_s"]
            time.sleep(every if every > 0 else 1.0)
            if every <= 0 or not self.on or self.paused or not self.cam.running:
                continue
            if WATCH_MOVING_PAUSE and (self.m.busy() or self.m.track_goal is not None):
                continue                 # moving: blurred frames, pose and picture out of step
            if not self.quiet_fn():
                continue
            try:
                frame, after, q = self.cam.get(after=after, timeout=1.0)
                c0 = time.thread_time()
                objs = self.vis.detect(frame, q, prefix="w", imgsz=WATCH_IMGSZ)
                hands = self._hands(frame, q, objs, cfg["hands"])
                self.cpu += time.thread_time() - c0
            except Exception as e:
                log.debug("watch: %s", e)
                continue
            if self.paused or not self.on:
                continue                 # a task started meanwhile: its own detections win
            if hands:
                pointed = self.vis.pointing(frame, objs, hands)
                for h in hands:
                    h.pointing = pointed.cls if pointed else None
                objs = objs + hands
            if objs:
                self.world.remember(objs)
                ui.detections(objs)
            self.n += 1
            self.n_hands += bool(hands)
            now = time.monotonic()
            if now - self.t0 > 60:
                log.info("watch: %d frames (%d with hands) in %.0f s, %.0f ms CPU each", self.n,
                         self.n_hands, now - self.t0, 1000 * self.cpu / max(1, self.n))
                self.n, self.n_hands, self.cpu, self.t0 = 0, 0, 0.0, now

    def _hands(self, frame, q, objs, mode):
        """mode 0 off, 1 only when YOLO sees a person (hands come with people), 2 every frame."""
        if mode <= 0 or not HANDS_FOLLOW:
            return []
        if mode == 1 and not any(o.cls == "person" for o in objs):
            return []
        try:
            return self.vis.detect_hands(frame, q, prefix="h")
        except Exception as e:
            log.info("watch: hands unavailable (%s)", e)
            return []


class Task:
    def __init__(self, kind, target):
        self.kind, self.target = kind, target
        self.stop = threading.Event()
        self.t0 = time.monotonic()
        self.status = "启动中"
        self.thread = None


class Body:
    """Skills. Each @skill method is one tool. Runs motion, light, camera and long tasks."""

    def __init__(self, motion: Motion, rgb, vision: Vision, camera: Camera, world: World, emit):
        self.m, self.rgb, self.vis, self.cam, self.world = motion, rgb, vision, camera, world
        self.emit = emit                      # emit(text): thread-safe task event to the scheduler
        self.task: Task | None = None
        self.task_lock = threading.Lock()
        self.sleep_requested = False
        self.face = None                      # pixels.Face while awake
        self.glink = None                     # GestureLink, set by App (parallel following)
        self.watch = None                     # Watcher, set by App (background detection)
        self.life = None                      # Life, set by App: keeps looking at what scan_for found
        self.stop_speaking_fn = None          # set by App

    # ---- registry
    def skills(self):
        return {n: f for n, f in inspect.getmembers(self, inspect.ismethod) if hasattr(f, "_skill")}

    def tools(self):
        out = []
        for n, f in sorted(self.skills().items()):
            s = f._skill
            out.append({"type": "function", "function": {
                "name": n, "description": s["description"],
                "parameters": {"type": "object", "properties": s["params"], "required": s["required"]}}})
        return out

    def kind(self, name):
        f = self.skills().get(name)
        return f._skill["kind"] if f else None

    async def call(self, name, args):
        f = self.skills().get(name)
        if f is None:
            return f"错误：没有技能 {name}"
        try:
            if f._skill["kind"] == "query":
                return await asyncio.to_thread(f, **args)
            return f(**args)
        except TypeError as e:
            return f"错误：{name} 参数不对：{e}"
        except Exception as e:
            log.exception("skill %s failed", name)
            return f"错误：{name} 执行失败：{e}"

    # ---- neck ownership
    def _neck_busy(self):
        """Motion skills may not fight a running long task or a hand on the gesture board."""
        if self.glink is not None and self.glink.busy():
            return "错误：手正在手势板上，灯头正跟着手。要自己控制灯头，先调用 arm_mode(mode=\"voice\")。"
        t = self.task
        if t:
            return f"错误：脖子正被 {t.kind}({t.target}) 占用。要做这个动作，先调用 stop_task。"
        return None

    def stop_task_now(self, why="已停止"):
        with self.task_lock:
            t, self.task = self.task, None
        if t:
            t.stop.set()
            if t.thread and t.thread is not threading.current_thread():
                t.thread.join(timeout=2.0)
            self.m.stop()
            log.info("task %s %s stopped: %s", t.kind, t.target, why)
            return f"已停止 {t.kind}({t.target})"
        return "当前没有在运行的任务"

    def _start_task(self, kind, target, fn):
        self.stop_task_now("被新任务替换")
        t = Task(kind, target)
        with self.task_lock:
            self.task = t
        t.thread = threading.Thread(target=self._task_main, args=(t, fn), daemon=True)
        t.thread.start()
        return t

    def _task_main(self, t, fn):
        if self.watch is not None:
            self.watch.pause()
        try:
            fn(t)
        except Exception as e:
            log.exception("task %s failed", t.kind)
            self.emit(f"{t.kind}({t.target}) 出错停止：{e}")
        finally:
            if self.watch is not None:
                self.watch.resume()
            with self.task_lock:
                if self.task is t:
                    self.task = None

    def _resolve(self, target):
        """Place name / object id / class -> (arg for Motion.look, label) or (None, error)."""
        target = str(target).strip()
        if target in PLACES:
            return target, target
        o = self.world.find(target)
        if o:
            return o.point, f"{o.cls}({o.id})"
        if target in HAND_WORDS:
            return None, "最近没看到手。要找用户的手就用 follow(hand)（会在画面里找并跟着它），或先 look_at(user)。"
        return None, f"不认识的目标 {target}：可以用 {', '.join(PLACES)}，或看到过的物品编号/类别"

    # ---- motion skills
    @skill("转头看向某处。target 是地点名（user/table/left/right/up/down）、物品编号（如 o3）或类别名（如 cup）。",
           {"target": {"type": "string"}}, ["target"])
    def look_at(self, target):
        aim, label = self._resolve(target)
        if aim is None:
            return label
        busy = self._neck_busy()
        if busy:
            return busy
        self.m.look(aim)
        return f"正在看向 {label}"

    @skill("身体语言。kind: nod 点头, shake 摇头, tilt_left / tilt_right 歪头, bob 弹跳, droop 垂头。",
           {"kind": {"type": "string", "enum": ["nod", "shake", "tilt_left", "tilt_right", "bob", "droop"]},
            "times": {"type": "integer", "description": "nod/shake/bob 的次数，1-3，默认 2"}}, ["kind"])
    def gesture(self, kind, times=2):
        busy = self._neck_busy()
        if busy:
            return busy
        n = max(1, min(3, int(times)))
        if kind == "nod":
            self.m.nod(n=n)
        elif kind == "shake":
            self.m.shake(n=n)
        elif kind == "tilt_left":
            self.m.tilt(18)
        elif kind == "tilt_right":
            self.m.tilt(-18)
        elif kind == "bob":
            self.m.bob(n=n)
        elif kind == "droop":
            self.m.droop()
        else:
            return f"错误：没有动作 {kind}"
        return f"正在做 {kind}"

    @skill("回到放松的待命姿态（灯头朝斜前方，轻轻浮动）。")
    def home(self):
        busy = self._neck_busy()
        if busy:
            return busy
        self.m.home()
        return "回到待命姿态"

    # ---- perception
    def _still_frame(self, settle=4.0):
        """Frame grabbed after the neck stopped moving (unless a task owns the neck). The idle
        float is paused meanwhile so the picture is sharp and the pose is exact."""
        if self.task:
            return self.cam.get(after=time.monotonic())
        self.m.float_on = False
        try:
            end = time.monotonic() + settle
            while self.m.busy() and time.monotonic() < end:
                time.sleep(0.03)
            time.sleep(0.08)
            return self.cam.get(after=time.monotonic())
        finally:
            self.m.float_on = True

    @skill("只看灯头当前朝向的一帧，返回看到的物品（编号、类别、方向）"
           + ("，以及用户手指指向的物品。" if HANDS_ON else "。"), kind="query")
    def perceive(self):
        frame, _, q = self._still_frame()
        objs = self.vis.detect(frame, q)
        hands = self.vis.detect_hands(frame, q, prefix="o") if HANDS_ON else []
        pointed = self.vis.pointing(frame, objs, hands) if hands else None
        objs = objs + hands
        self.world.remember(objs)
        ui.detections(objs)
        if not objs:
            return f"灯头朝{direction_words(self.m.kin.fk(q)[1])}，没看到能识别的物品。"
        lines = [f"{o.id} {o.cls} 在{o.where}（置信 {o.conf:.0%}）"
                 for o in sorted(objs, key=lambda o: -o.conf)[:8]]
        text = f"灯头朝{direction_words(self.m.kin.fk(q)[1])}，看到：" + "；".join(lines) + "。"
        if pointed:
            text += f" 用户手指指向 {pointed.id} {pointed.cls}。"
        return text

    # ---- long tasks
    @skill("一直盯着某个物品、人或用户的手，它移动时跟着转头。target 是物品编号、类别名，或 hand（用户的手）。"
           "在后台运行，进展通过任务事件告诉你。",
           {"target": {"type": "string"}}, ["target"], kind="task")
    def follow(self, target):
        name = str(target).strip()
        if name in HAND_WORDS:
            o = self.world.recent(("hand",))     # seen by the background watcher: start there
        else:
            o = self.world.find(name)
        if o is None and name not in HAND_WORDS:
            classes = scan_classes(name)
            # just seen by the background watcher: start right there, no search
            o = self.world.recent(classes) or next(
                (x for x in (self.world.find(c) for c in classes) if x), None)
        else:
            classes = (o.cls,) if o else ()
        cls = o.cls if o else (classes[0] if classes else name)
        if name in HAND_WORDS or cls in HAND_WORDS:
            if not HANDS_FOLLOW:
                return "错误：手部识别已关闭（LAMP_HANDS=off），不能用摄像头跟随手。可以让用户用手势板（arm_mode gesture）。"
            cls = "hand"
        if cls in PLACES:
            return "错误：follow 要用物品，不是地点"
        seed = o.point if o else None
        self._start_task("follow", cls, lambda t: self._follow_loop(t, cls, seed))
        if seed:
            self.m.look(seed, min_dist=TRACK_DIST_MM)
        if not o:
            return f"开始跟随 {cls}（还没看到它，先在当前画面里找）"
        age = time.monotonic() - o.t
        return f"开始跟随 {cls}({o.id})，{age:.0f} 秒前在{o.where}看到它，已转过去"

    def _follow_loop(self, t, cls, seed):
        """Hands: MediaPipe on every frame (YOLO has no hand class). Other things: YOLO finds the
        target, a KCF tracker follows its box on the frames in between, and YOLO re-checks it
        every FOLLOW_REDETECT_S. A YOLO miss does not drop a KCF lock that is still healthy (YOLO
        often misses a moving or blurred object for a frame or two), and when the target is
        lost the search prefers boxes near where it was last seen. Each sighting is projected
        with the pose of its frame and sent to Motion.track()."""
        if cls in HAND_WORDS:
            cls = "hand"
        if cls == "hand":
            # MediaPipe is loaded on first use (lazy): do it before the lost-timer starts
            t.status = "加载手部识别"
            from vision import _mediapipe
            if _mediapipe() is None:
                self.emit("手部识别加载失败，没法跟随手，可以用手势板代替")
                return
            t.status = "运行中"
        last_pt = seed
        last_box = None
        last_seen = time.monotonic()
        lost_reported = False
        t_frame = 0.0
        kcf, kcf_ok, last_yolo, misses = None, False, 0.0, 0
        n_frames, n_t0 = 0, time.monotonic()
        while not t.stop.is_set():
            frame, t_frame, q = self.cam.get(after=t_frame, timeout=3.0)
            now = time.monotonic()
            hit = None
            if cls == "hand":
                hands = self.vis.detect_hands(frame, q, prefix="f")
                ui.detections(hands)
                if hands:
                    ref = last_box and ((last_box[0] + last_box[2]) / 2, (last_box[1] + last_box[3]) / 2)
                    hit = min(hands, key=lambda h: math.dist(h.center, ref)) if ref else \
                        max(hands, key=lambda h: (h.box[2] - h.box[0]) * (h.box[3] - h.box[1]))
            else:
                if kcf is not None and kcf_ok:
                    ok, (x, y, w, h) = kcf.update(frame)
                    if ok and w > 4 and h > 4:
                        pt = self.vis.project(q, x + w / 2, y + h / 2, cls)
                        hit = Obj("ft", cls, 1.0, (int(x), int(y), int(x + w), int(y + h)), pt, "")
                    else:
                        kcf_ok = False
                if hit is None or now - last_yolo >= FOLLOW_REDETECT_S:
                    dets = self.vis.detect(frame, q, prefix="f", imgsz=FOLLOW_IMGSZ)
                    last_yolo = time.monotonic()
                    ui.detections(dets)
                    hits = [o for o in dets if o.cls == cls]
                    if not hits and last_box and dets and (hit is None) and misses >= 2:
                        # class flicker (cup <-> bowl, phone <-> remote): accept a box right where it was
                        near = [o for o in dets if o.cls != "person" and _box_iou(o.box, last_box) > 0.3]
                        hits = near[:1]
                    if hits:
                        ref = hit.center if hit else (last_box and ((last_box[0] + last_box[2]) / 2,
                                                                    (last_box[1] + last_box[3]) / 2))
                        if ref:
                            best = min(hits, key=lambda h: math.dist(h.center, ref))
                        elif last_pt:
                            best = min(hits, key=lambda h: math.dist(h.point, last_pt))
                        else:
                            best = max(hits, key=lambda h: h.conf)
                        hit = Obj(best.id, cls, best.conf, best.box, best.point, best.where)
                        x1, y1, x2, y2 = hit.box
                        kcf = cv2.TrackerKCF_create()
                        kcf.init(frame, (x1, y1, max(8, x2 - x1), max(8, y2 - y1)))
                        kcf_ok, misses = True, 0
                    elif hit is not None:
                        misses += 1               # keep the KCF lock, YOLO just missed it
                        if misses >= 6:
                            hit, kcf_ok = None, False
                if hit is not None and hit.id == "ft":
                    ui.detections([hit])
            if t.stop.is_set():
                return
            n_frames += 1
            if now - n_t0 > 5:
                log.info("follow: %.1f sightings/s", n_frames / (now - n_t0))
                n_frames, n_t0 = 0, now
            hits = [hit] if hit else []
            if not hits:
                gone = now - last_seen
                t.status = f"目标丢失 {gone:.0f} 秒"
                if gone > FOLLOW_LOST_S and not lost_reported:
                    lost_reported = True
                    self.emit(f"跟随的 {cls} 丢失超过 {FOLLOW_LOST_S:.0f} 秒，正在原地等它出现")
                if gone > FOLLOW_GIVE_UP_S:
                    self.emit(f"跟随的 {cls} 丢失 {gone:.0f} 秒，跟随已结束")
                    return
                continue
            o = hit
            last_box = o.box
            if last_pt:
                last_pt = [FOLLOW_EMA * a + (1 - FOLLOW_EMA) * b for a, b in zip(o.point, last_pt)]
            else:
                last_pt = list(o.point)
            if lost_reported:
                lost_reported = False
                log.info("follow: %s found again", cls)
            last_seen = now
            t.status = f"目标可见，在{self.vis.where(last_pt)}"
            hp, hd = self.m.kin.fk(q)
            v = _sub(last_pt, hp)
            off = math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(_norm(v), hd))))))
            # small deadband so sensor jitter does not keep the servos buzzing
            if off > FOLLOW_DEADBAND_DEG or self.m.track_goal is None:
                self.m.track(last_pt, min_dist=TRACK_DIST_MM)

    @skill("用户要找某样东西、问某样东西在哪或有没有时用这个：把桌面和前方一个个方向看遍（约 20 秒），找到后看向它并通过任务事件报告，"
           "找不到也会报告。perceive 只看当前一个方向，不能代替它。",
           {"target": {"type": "string", "description": "类别名，英文或中文，如 banana / 香蕉"}}, ["target"], kind="task")
    def scan_for(self, target):
        name = str(target).strip()
        classes = scan_classes(name)
        self._start_task("scan_for", name, lambda t: self._scan_loop(t, name, classes))
        return f"开始寻找 {name}（认这些类别：{'/'.join(classes)}）"

    def _scan_loop(self, t, name, classes):
        self.m.float_on = False
        try:
            self._scan_views(t, name, classes)
        finally:
            self.m.float_on = True

    def _look_still(self, t, classes=None):
        """Wait for the arm to stop and the picture to settle, then detect on SCAN_FRAMES fresh
        frames. Returns the best detection per class (highest confidence)."""
        time.sleep(0.1)
        while self.m.busy() and not t.stop.is_set():
            time.sleep(0.03)
        time.sleep(SCAN_SETTLE_S)
        best, after = {}, time.monotonic()
        for _ in range(SCAN_FRAMES):
            if t.stop.is_set():
                break
            try:
                frame, after, q = self.cam.get(after=after)
            except RuntimeError:
                break
            objs = self.vis.detect(frame, q, imgsz=SCAN_IMGSZ)
            ui.detections(objs)
            for o in objs:
                if o.cls not in best or o.conf > best[o.cls].conf:
                    best[o.cls] = o
        return best

    def _watch_for(self, t, classes, seen, until_still=True, dwell=SCAN_DWELL_S):
        """Detect on every new frame while the head moves to the current view and for `dwell`
        seconds after it stopped. Returns the first sighting of `classes` at ANY confidence (the
        threshold is the panel's det_conf), or None. `seen` collects the best of other classes."""
        after, still_since = time.monotonic(), None
        while not t.stop.is_set():
            moving = self.m.busy()
            if moving:
                still_since = None
            elif still_since is None:
                still_since = time.monotonic()
            elif time.monotonic() - still_since > SCAN_SETTLE_S + dwell:
                return None
            try:
                frame, after, q = self.cam.get(after=after, timeout=1.5)
            except RuntimeError:
                return None
            objs = self.vis.detect(frame, q, imgsz=SCAN_IMGSZ)
            ui.detections(objs)
            hits = [o for o in objs if o.cls in classes]
            for o in objs:
                if o.cls != "person" and (o.cls not in seen or o.conf > seen[o.cls].conf):
                    seen[o.cls] = o
            if hits:
                return max(hits, key=lambda h: h.conf)
        return None

    def _lock_on(self, t, name, o, classes, how):
        """Any sign of it is enough: stop the scan, turn to it, fine-aim if it shows up again, report
        it and keep looking at it."""
        self.m.look(o.point, now=True, min_dist=TRACK_DIST_MM)
        t.status = f"看到 {o.cls}，盯住它"
        again = self._look_still(t)
        hits = [x for c, x in again.items() if c in classes]
        c = max(hits, key=lambda h: h.conf) if hits else o
        if hits and math.dist(c.point, o.point) > 60:
            self.m.look(c.point, now=True, min_dist=TRACK_DIST_MM)          # fine aim
        self.world.remember([c] + [x for k, x in again.items() if k not in classes])
        if hits:
            sure = ""
        elif how == "just seen":
            sure = f"，{time.monotonic() - o.t:.0f} 秒前看到过，转过去后没再看到，可能被挪走了"
        else:
            sure = "，只看到一眼，不太确定"
        log.info("scan %s: locked on %s %s %.0f%% at %s (%s, seen again: %s)", name, c.id, c.cls,
                 c.conf * 100, c.point, how, bool(hits))
        if self.life is not None:                  # keep the eyes on it after the task ends
            self.life.gaze = (c.cls, list(c.point))
            self.life.gaze_until = time.monotonic() + SCAN_GAZE_S
        self.emit(f"找到了 {name}：{c.id} {c.cls}（置信 {c.conf:.0%}{sure}），在{c.where}，正盯着它")

    def _scan_views(self, t, name, classes):
        known = set(self.vis.model.names.values()) if getattr(self.vis, "model", None) else None
        if known is not None and not any(c in known for c in classes):
            self.emit(f"没法找 {name}：识别模型不认识这种东西（只认 {len(known)} 类常见物品）。"
                      f"换个说法再试，比如它像瓶子、杯子还是碗")
            return
        o = self.world.recent(classes, loose=True)
        if o is not None:
            log.info("scan %s: just seen %s %s %.0f%% (%.1f s ago), going there",
                     name, o.id, o.cls, o.conf * 100, time.monotonic() - o.t)
            return self._lock_on(t, name, o, classes, "just seen")
        seen = {}
        # look where the head points first, then every view; detect all the way, also while turning
        o = self._watch_for(t, classes, seen, dwell=0.3)
        if o is not None:
            return self._lock_on(t, name, o, classes, "in view")
        for i, (az, dist, z) in enumerate(SCAN_VIEWS):
            if t.stop.is_set():
                return
            a = math.radians(az)
            self.m.look([round(-dist * math.cos(a)), round(dist * math.sin(a)), z], now=True)
            t.status = f"第 {i + 1}/{len(SCAN_VIEWS)} 个方向"
            time.sleep(0.05)                       # let the move start, so busy() is true
            o = self._watch_for(t, classes, seen)
            log.info("scan %s view %d/%d (az %+d, z %d): %s", name, i + 1, len(SCAN_VIEWS), az, z,
                     f"{o.cls} {o.conf:.0%}" if o else "no")
            if o is not None:
                return self._lock_on(t, name, o, classes, f"view {i + 1}")
        if not t.stop.is_set():
            self.m.look("user")
            other = ", ".join(f"{c} {x.conf:.0%}" for c, x in
                              sorted(seen.items(), key=lambda kv: -kv[1].conf)[:5])
            self.emit(f"转了一圈没找到 {name}（认的类别：{'/'.join(classes)}），已经转回来看着用户。"
                      + (f"一路上看到过：{other}" if other else ""))

    @skill("停止正在运行的长任务（follow / scan_for）。", kind="misc")
    def stop_task(self):
        return self.stop_task_now("用户要求")

    # ---- misc
    @skill("设置灯光颜色，0-255。全 0 是关灯，暖白是 (255,170,110)。",
           {"red": {"type": "integer"}, "green": {"type": "integer"}, "blue": {"type": "integer"}},
           ["red", "green", "blue"], kind="misc")
    def set_light(self, red, green, blue):
        c = tuple(int(v) for v in (red, green, blue))
        if not all(0 <= v <= 255 for v in c):
            return "错误：颜色值要在 0-255"
        self.rgb.solid(c)
        self.world.light = c
        return f"整块灯亮 RGB{c}（脸已隐藏，clear_pixels 可回到脸）" if any(c) else "灯已关（clear_pixels 可回到脸）"

    @skill("灯头的 8×5 像素屏。醒着时默认显示一张会眨眼的脸（两只眼睛和嘴，说话时嘴会动）。"
           "preset 是表情名时，脸换成这个表情 duration 秒（0 = 一直保持）；其他 preset 是符号或动画，"
           "播完回到脸。也可以自己画：pattern 是逐像素网格图，scene 是矢量动画（格式见技能手册）。预设："
           + "；".join(f"{k} {v}" for k, v in PRESET_INFO.items()),
           {"preset": {"type": "string", "enum": list(PRESET_INFO)},
            "pattern": {"type": "object", "description": "网格图 {palette:{字符:[r,g,b]}, frames:[[8字符×5行],...], fps, hold_s}"},
            "scene": {"type": "object", "description": "矢量场景 {duration, period, shapes:[...]}"},
            "duration": {"type": "number", "description": "秒，默认 4；0 = 一直显示"}}, [], kind="misc")
    def show_pixels(self, preset=None, pattern=None, scene=None, duration=None):
        try:
            if preset and str(preset).strip() in EXPRESSIONS and self.face is not None:
                name = str(preset).strip()
                hold = 6.0 if duration is None else float(duration)
                self._show_face()
                self.face.express(name, hold)
                return f"脸换成 {name}" + (f"，{hold:g} 秒后回到平静" if hold else "，一直保持")
            if pattern:
                a = Pattern(pattern, name="pattern", duration=duration)
            elif scene:
                a = Scene(scene, name="custom", duration=duration)
            elif preset:
                a = globals()["preset"](preset, duration=4 if duration is None else duration)
            else:
                return "错误：preset、pattern、scene 至少给一个"
        except (SceneError, ValueError, TypeError) as e:
            if pattern or scene:
                self.rgb.play(globals()["preset"]("question", 2.5))
            return f"错误：{e}"
        self.rgb.play(a)
        d = f"{a.duration:g} 秒" if a.duration else "一直显示"
        return f"像素屏在播放 {a.name}（{d}），之后回到脸"

    def _show_face(self):
        if self.face is not None and self.rgb.base_anim is not self.face:
            self.rgb.set_base(self.face)
            self.world.light = None

    @skill("停止像素动画，回到平常的脸。", kind="misc")
    def clear_pixels(self):
        self.rgb.stop_anim()
        if self.face is not None:
            self.face.express("calm", 0)
            self._show_face()
        return "像素动画已停，显示平常的脸"

    @skill("切换灯头控制方式。mode=gesture 打开手势跟随（语音照常可用，手在感应区时灯头跟着手）；"
           "mode=voice 关闭手势跟随，灯头只由语音控制。",
           {"mode": {"type": "string", "enum": ["gesture", "voice"]}}, ["mode"], kind="misc")
    def arm_mode(self, mode):
        on = str(mode).strip().lower() in ("gesture", "手势", "手势跟随", "on", "开")
        if self.glink is not None:
            self.glink.enable(on)
        set_gesture_mode(on)
        return "手势跟随已打开：手放在感应区上方，灯头就跟着手；语音照常可用。" if on else \
            "手势跟随已关闭，灯头只听语音的。"

    @skill("立刻停止正在说的话（朗读当场打断），然后保持安静。", kind="misc")
    def stop_speaking(self):
        if self.stop_speaking_fn:
            self.stop_speaking_fn()
        return "停止了说话"

    @skill("设置音量 0-100。", {"percent": {"type": "integer"}}, ["percent"], kind="misc")
    def set_volume(self, percent):
        p = int(percent)
        if not 0 <= p <= 100:
            return "错误：音量要在 0-100"
        set_volume(p)
        save_volume(p)
        return f"音量 {p}%"

    @skill("先说再见，再调用它：回到待机（低头、下电、灯变暗）。", kind="misc")
    def sleep(self):
        self.sleep_requested = True
        return "这句话说完就去待机"

    # ---- world state text
    def state_text(self):
        p, d = self.m.kin.fk(self.m.cmd)
        lines = [f"灯头朝{direction_words(d)}，{'正在动' if self.m.busy() else '静止'}。"]
        t = self.task
        if t:
            lines.append(f"任务：{t.kind}({t.target}) 运行 {time.monotonic() - t.t0:.0f} 秒，{t.status}。")
        else:
            lines.append("任务：无。")
        with self.world.lock:
            objs = sorted((o for o in self.world.objects.values() if self.world.trusted(o)),
                          key=lambda o: -o.t)[:8]
        if objs:
            now = time.monotonic()
            def item(o):
                extra = f"，手指指向 {o.pointing}" if getattr(o, "pointing", None) else ""
                return f"{o.id} {o.cls} 在{o.where}（{now - o.t:.0f} 秒前{extra}）"
            lines.append("最近看到：" + "；".join(item(o) for o in objs) + "。")
        else:
            lines.append("最近看到：还没看过。")
        c = self.world.light
        name, left, _ = self.rgb.current()
        anim = ""
        if name:
            anim = f"，正在播放 {name}" + (f"（还剩 {left:.0f} 秒）" if left is not None else "（一直显示）")
        if c is None and self.face is not None:
            light = f"像素屏显示脸（表情 {self.face.expr}）"
        else:
            light = "灯光：" + ("关" if c == (0, 0, 0) else f"整块亮 RGB{c}")
        lines.append(light + anim + "。")
        if self.glink is not None:
            lines.append(self.glink.state_text() + "。")
        return "\n".join(lines)


# ---------------------------------------------------------------- idle life
# Small things the lamp does by itself while awake and nobody is talking: shift its weight, look
# somewhere else for a moment, tilt the head. Offsets are relative to motion.IDLE (units).
LIFE_MOVES = [
    ("shift", {"base_yaw": -14, "wrist_roll": -4}),
    ("shift", {"base_yaw": 10, "wrist_pitch": 6}),
    ("look_up", {"base_pitch": 6, "elbow_pitch": -8, "wrist_pitch": -10}),
    ("look_down", {"wrist_pitch": 14, "elbow_pitch": 4}),
    ("tilt", {"wrist_roll": 14}),
    ("tilt", {"wrist_roll": -12, "base_yaw": -6}),
    ("settle", {}),
]
LIFE_EVERY_S = (6.0, 14.0)      # random gap between moves at life = 1
LIFE_GAZE_P = 0.6               # chance that the next idle action is "look at some object"
LIFE_GAZE_S = (6.0, 16.0)       # how long to keep looking at one object before switching
LIFE_GAZE_RECHECK_S = 2.5       # while gazing, re-detect the object this often and re-aim


class Life:
    """While the lamp is awake and nobody talks: now and then pick a still object on the table
    (camera + YOLO), turn to it and keep it in view for a while, then switch to another one at
    random; in between, small posture changes (Motion.glance). Runs detection in its own thread
    and gives way at once to speech, turns and tasks."""

    def __init__(self, m: Motion, body):
        self.m, self.body = m, body
        self.on = False
        self.next = 0.0
        self.last = None
        self.gaze = None                 # (cls, point) currently looked at
        self.gaze_until = 0.0
        self.worker = None
        self.cancel = threading.Event()

    def _schedule(self, now):
        k = MOTION_S.get("life", 1.0)
        lo, hi = LIFE_EVERY_S
        self.next = now + random.uniform(lo, hi) / max(k, 0.05)

    def start(self):
        self.on = True
        self._schedule(time.monotonic())

    def stop(self):
        self.on = False
        self.cancel.set()
        self.gaze = None

    def _busy(self):
        return self.worker is not None and self.worker.is_alive()

    def _run(self, fn, *args):
        self.cancel.clear()
        self.worker = threading.Thread(target=fn, args=args, daemon=True)
        self.worker.start()

    def _candidates(self, objs):
        """Things worth looking at: not people (no staring at faces), on or near the table."""
        return [o for o in objs if o.cls != "person" and o.point and o.point[2] < 150]

    def _look_around(self):
        """Pick an object in view (or remembered) and turn to it."""
        b = self.body
        try:
            frame, _, q = b.cam.get(after=time.monotonic(), timeout=1.0)
            objs = b.vis.detect(frame, q, prefix="i")
        except Exception as e:
            log.info("life: no picture (%s)", e)
            objs = []
        if self.cancel.is_set():
            return
        if objs:
            b.world.remember(objs)
            ui.detections(objs)
        cands = self._candidates(objs)
        with b.world.lock:
            seen = [o for o in b.world.objects.values() if time.monotonic() - o.t < 60]
        cands += [o for o in self._candidates(seen) if all(o.id != c.id for c in cands)]
        if self.gaze and len(cands) > 1:   # switch: prefer something else than the current one
            cands = [o for o in cands if math.dist(o.point, self.gaze[1]) > 80] or cands
        if not cands:
            self.gaze = None
            self.m.glance({}, tempo=random.uniform(1.4, 2.0), label="life settle")
            return
        o = random.choice(cands)
        self.gaze = (o.cls, list(o.point))
        self.gaze_until = time.monotonic() + random.uniform(*LIFE_GAZE_S) / max(MOTION_S.get("life", 1.0), 0.3)
        log.info("life: looking at %s %s", o.cls, [round(v) for v in o.point])
        ui.log("skill", f"自己看看：{o.cls}")
        self.m.look(o.point, now=False, tempo=random.uniform(1.3, 1.8))

    def _recheck(self):
        """Still looking at the same thing: find it again and correct the aim if it is off."""
        b = self.body
        cls, pt = self.gaze
        try:
            frame, _, q = b.cam.get(after=time.monotonic(), timeout=1.0)
            objs = [o for o in b.vis.detect(frame, q, prefix="i") if o.cls == cls and o.point]
        except Exception:
            return
        if self.cancel.is_set() or not self.gaze:
            return
        if not objs:
            return
        o = min(objs, key=lambda o: math.dist(o.point, pt))
        if math.dist(o.point, pt) < 200:
            new = [0.7 * a + 0.3 * c for a, c in zip(pt, o.point)]
            self.gaze = (cls, new)
            if math.dist(new, pt) > 25 and not self.m.busy():
                self.m.look(new, now=False, tempo=2.2)

    def tick(self, quiet):
        """quiet: nobody is talking and no turn / speech / task is running."""
        now = time.monotonic()
        if not self.on or MOTION_S.get("life", 1.0) <= 0:
            return
        # A hand on the gesture board owns the neck: never queue idle looks over it.
        if self.body.glink is not None and self.body.glink.busy():
            self.cancel.set()
            self.next = max(self.next, now + 3.0)
            return
        if not quiet or self.body.task:
            self.cancel.set()
            self.next = max(self.next, now + 3.0)
            return
        if self._busy() or self.m.busy():
            return
        if self.gaze and now < self.gaze_until:
            if now >= self.next:
                self.next = now + LIFE_GAZE_RECHECK_S
                self._run(self._recheck)
            return
        if now < self.next:
            return
        self._schedule(now)
        if random.random() < LIFE_GAZE_P:
            self._run(self._look_around)
            return
        self.gaze = None
        choices = [mv for mv in LIFE_MOVES if mv is not self.last]
        mv = random.choice(choices)
        self.last = mv
        name, off = mv
        # a little randomness so the same move never repeats exactly
        off = {j: v * random.uniform(0.7, 1.2) for j, v in off.items()}
        self.m.glance(off, tempo=random.uniform(1.4, 2.0), label=f"life {name}")


# ---------------------------------------------------------------- scheduler
class Scheduler(Agent):
    """Feeds events to the LLM one at a time. The newest user command preempts the running turn;
    task events wait until nothing runs and are sent together."""

    def __init__(self, body: Body, audio, text_mode=False):
        super().__init__(body, audio)
        self.body = body
        self.text_mode = text_mode
        self.instructions = persona()
        self.tools = body.tools()
        self.events: asyncio.Queue = asyncio.Queue()
        self.last_activity = time.monotonic()
        self.turn_task = None
        self.heard = deque(maxlen=12)        # (t, text, note): everything heard, also ignored scraps
        self.last_user_text, self.last_user_t = "", 0.0
        self.spoke = False                   # the current turn has produced speech
        self.ignored = False                 # the current turn answered IGNORE_TAG
        self.pending, self.pending_t = None, 0.0   # newest command, waiting GATHER_S for its rest
        self.cur = None                      # (user_msg, spoken so far) of the running turn
        self.wake_until = 0.0                # commands without the wake word count until then
        self.loop = asyncio.get_running_loop()
        self.worker = asyncio.create_task(self._dispatch())

    # ---- event sources
    def emit_threadsafe(self, text):
        log.info("task event: %s", text)
        ui.log("task", text)
        self.loop.call_soon_threadsafe(self.events.put_nowait, ("task", text))

    def on_user_text(self, text, source="voice"):
        """Every recognized utterance (source="voice") or typed command (source="text") lands here.

        Only commands reach the LLM:
          - typed text, always;
          - speech that starts with the wake word (the word itself is cut off);
          - one utterance right after the name said alone, or right after the lamp answered.
        Everything else is only remembered as background ([最近还听到]), never answered and never
        interrupts anything.

        The newest command wins: if the lamp is thinking or talking, that turn is cancelled and
        the new command runs (older unfinished ones are dropped, not queued). Speech arriving
        within GATHER_S after a command, before its turn started, is the rest of the same sentence
        and is appended to it. 停 / 别动 brake at once, no wake word needed."""
        now = time.monotonic()
        text = text.strip()
        if not text:
            return
        ui.log("user", ("⌨ " if source == "text" else "") + text)
        t = text.replace(" ", "")
        if len(t) <= 4 and any(w in t for w in STOP_WORDS):
            log.info("stop word %r", text)
            self.last_activity = now
            self.body.stop_task_now("急停")
            self.body.m.stop()
            self._cancel_running()
            self._remember(text, "急停")
            return

        cmd = text if source == "text" else self._command_of(text, now)
        if cmd is None:
            return
        self.last_activity = now
        t = cmd.replace(" ", "")
        if len(t) <= 6 and any(w in t for w in MODE_IN):
            self._switch_mode(True)
            self._remember(cmd, "切换到手势模式")
            return
        if len(t) <= 6 and any(w in t for w in MODE_OUT):
            self._switch_mode(False)
            self._remember(cmd, "退出手势模式")
            return
        if self.pending is not None and now - self.pending_t < GATHER_S and source == "voice":
            self.pending = self.pending + "，" + cmd      # rest of the same sentence
            self.pending_t = now
            log.info("gathered: %r", self.pending)
            return
        if self._cancel_running():
            log.info("new command replaces the running turn: %r", cmd)
            ui.log("state", "换成新指令")
        self.pending, self.pending_t = cmd, now
        if self.body.face is not None:
            self.body.face.express("thinking", GATHER_S + 3)   # heard you, working on it

    def _command_of(self, text, now):
        """Voice -> the command part, or None when it was not meant for the lamp."""
        if not WAKE_WORD:
            return text
        woke, cmd = wake_split(text)
        if woke:
            if cmd.strip("，,。.！!？? "):
                self.wake_until = 0.0
                return cmd
            # the name alone: stop talking, say "嗯？", take the next utterance as the command
            log.info("wake word, waiting for the command")
            ui.log("state", f"听到「{WAKE_WORD}」，请说")
            self._cancel_running()
            self.pending = None
            self.wake_until = now + WAKE_WINDOW_S
            if self.body.face is not None:
                self.body.face.express("listening", WAKE_WINDOW_S)
            asyncio.ensure_future(self.say(WAKE_ACK))
            return None
        if self.pending is not None and now - self.pending_t < GATHER_S:
            return text                      # continuation of a command just given
        if now < self.wake_until and not self.busy_talking():
            self.wake_until = 0.0            # one utterance only: chatter cannot keep it open
            log.info("answer without the name: %r", text)
            return text
        log.info("no wake word, not for me: %r", text)
        self._remember(text, f"没叫「{WAKE_WORD}」，没回应")
        return None

    def busy_talking(self):
        return (self.turn_task is not None and not self.turn_task.done()) or self.audio.is_playing()

    def _cancel_running(self):
        """Stop the current turn and its speech. True if something was running."""
        was = self.busy_talking()
        if self.turn_task is not None and not self.turn_task.done():
            self.turn_task.cancel()
        self.audio.clear_playback()
        return was

    def _switch_mode(self, on):
        ui.log("state", "已切到手势跟随（语音照常可用）" if on else "已退出手势跟随，只用语音")
        log.info("voice command: gesture mode %s", on)
        if self.body.glink is not None:
            self.body.glink.enable(on)
        set_gesture_mode(on)

    def _remember(self, text, note):
        self.heard.append((time.monotonic(), text, note))

    def heard_text(self, exclude=None):
        now = time.monotonic()
        rows = [(t, s, n) for t, s, n in self.heard if now - t <= HEARD_KEEP_S and s != exclude]
        if not rows:
            return ""
        return "\n".join(f"- {now - t:.0f}秒前：「{s}」（{n}）" for t, s, n in rows[-HEARD_SHOW:])

    def cancel_turn(self):
        self._cancel_running()
        self.pending = None
        while not self.events.empty():
            self.events.get_nowait()

    def busy(self):
        return self.busy_talking() or self.pending is not None or not self.events.empty()

    async def _dispatch(self):
        """One turn at a time. A user command (after GATHER_S of quiet) starts a turn at once; task
        events wait until nothing runs and are sent together. A newer command cancels the running
        turn in on_user_text, so here the newest command always goes next."""
        while True:
            await asyncio.sleep(0.05)
            now = time.monotonic()
            lines = []
            if self.pending is not None and now - self.pending_t >= GATHER_S:
                cmd, self.pending = self.pending, None
                self.last_user_text, self.last_user_t = cmd, now
                lines.append("用户说：" + cmd)
            elif self.pending is not None or self.busy_talking() or self.events.empty():
                continue
            while not self.events.empty():
                kind, text = self.events.get_nowait()
                if kind == "task":
                    lines.append("任务事件：" + text)
            if not lines:
                continue
            self.turn_task = asyncio.create_task(self._safe_turn("\n".join(lines)))
            await asyncio.wait([self.turn_task])
            self.last_activity = time.monotonic()

    async def _safe_turn(self, event):
        try:
            await self.turn(event)
        except asyncio.CancelledError:
            log.info("turn cancelled (newer command or stop)")
            # keep the context: what was asked and how far the answer got
            if self.cur:
                msg, spoken = self.cur
                self.history.append(msg)
                self.history.append({"role": "assistant",
                                     "content": (spoken.strip() + "……（被打断）") if spoken.strip() else "（还没回答就被打断）"})
                self._trim_history()
            self.cur = None
        except Exception as e:
            log.exception("turn failed: %s", e)
            await self.say("抱歉，我的脑子刚才卡了一下。")

    # ---- one LLM turn
    async def turn(self, event):
        t0 = time.time()
        self.spoke = self.ignored = False
        heard = self.heard_text()
        ctx = f"\n\n[最近还听到]\n{heard}" if heard else ""
        user_msg = {"role": "user", "content": f"{event}{ctx}\n\n[当前状态]\n{self.body.state_text()}"}
        self.cur = (user_msg, "")
        log.info("event -> llm:\n%s", user_msg["content"])
        ui.log("event", user_msg["content"])
        base = [{"role": "system", "content": self.instructions}] + self.history
        new_items = [user_msg]
        spoken = ""
        for _round in range(MAX_ROUNDS):
            log.info("llm round %d (%.1fs)", _round + 1, time.time() - t0)
            resp = await self.client.chat.completions.create(
                model=main_asr.LLM_MODEL, messages=base + new_items, tools=self.tools, stream=True,
                max_tokens=400, temperature=0.7,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            text_parts, calls = [], {}
            queue: asyncio.Queue = asyncio.Queue()
            speaker = asyncio.create_task(self._speak(main_asr._drain(queue)))
            # Skills run as soon as each tool call is complete, while the speech is still being
            # synthesized and played, so the body moves with the words instead of after them.
            results, launched = {}, set()
            chain = None

            def launch(i):
                nonlocal chain
                launched.add(i)
                c = calls[i]
                prev = chain

                async def run():
                    if prev:
                        await prev
                    try:
                        args = json.loads(c["args"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    r = await self.body.call(c["name"], args)
                    log.info("skill %s(%s) -> %s", c["name"], args, r)
                    ui.log("skill", r, name=c["name"], args=args)
                    results[i] = r
                chain = asyncio.create_task(run())

            try:
                async for chunk in resp:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        text_parts.append(delta.content)
                        await queue.put(delta.content)
                    for tc in delta.tool_calls or []:
                        for i in sorted(calls):
                            if i < tc.index and i not in launched:
                                launch(i)       # a later call started, so this one is complete
                        c = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                        c["id"] = tc.id or c["id"]
                        if tc.function and tc.function.name:
                            c["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            c["args"] += tc.function.arguments
                for i in sorted(calls):
                    if i not in launched:
                        launch(i)
                if chain:
                    await chain
            except BaseException:
                speaker.cancel()
                if chain:
                    chain.cancel()
                raise
            await queue.put(None)
            text = "".join(text_parts)
            spoken += text
            assistant = {"role": "assistant", "content": text or None}
            if calls:
                assistant["tool_calls"] = [
                    {"id": c["id"] or f"call_{i}", "type": "function",
                     "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                    for i, c in sorted(calls.items())]
            new_items.append(assistant)
            need_more = False
            for i, tc in zip(sorted(calls), assistant.get("tool_calls", [])):
                name = tc["function"]["name"]
                result = results.get(i, "错误：没有执行")
                new_items.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
                if self.body.kind(name) == "query" or result.startswith("错误"):
                    need_more = True
            try:
                await speaker
            except asyncio.CancelledError:
                speaker.cancel()
                raise
            # Another round only when the model has to read a result (perceive, an error), or it
            # called skills without saying anything yet.
            if not calls or not (need_more or not spoken.strip()):
                break
        self.cur = None
        if self.ignored and not any(m.get("tool_calls") for m in new_items[1:]):
            # not meant for the lamp: remember it was heard, but keep it out of the dialogue
            first = event.split("\n")[0]
            if first.startswith("用户说："):
                self._remember(first[4:], "你判断不是对台灯说的，没回应")
            log.info("turn ignored %.1fs  (%s)", time.time() - t0, first)
            ui.log("state", "没回应：不像是在跟我说话")
            return
        self.history.extend(new_items)
        self._trim_history()
        if WAKE_WORD and spoken.strip():
            # the lamp just spoke: the user may answer once without the name
            self.wake_until = time.monotonic() + WAKE_WINDOW_S
        log.info("turn done %.1fs  reply=%r", time.time() - t0, spoken)
        if spoken.strip():
            ui.log("lamp", spoken.replace(IGNORE_TAG, "").strip(), secs=round(time.time() - t0, 1))

    async def _filtered(self, pieces):
        """Holds back the first characters until it is clear the reply is not IGNORE_TAG."""
        head, decided = "", False
        async for p in pieces:
            if decided:
                if not self.ignored:
                    self._spoken(p)
                    yield p
                continue
            head += p
            s = head.lstrip()
            if IGNORE_TAG.startswith(s) and len(s) < len(IGNORE_TAG):
                continue
            decided = True
            if s.startswith(IGNORE_TAG):
                self.ignored = True
                continue
            self._spoken(head)
            yield head
        if not decided and head.strip() and not IGNORE_TAG.startswith(head.strip()):
            self._spoken(head)
            yield head
        elif not decided and head.strip():
            self.ignored = True

    def _spoken(self, p):
        if p.strip():
            self.spoke = True
            if self.cur:
                self.cur = (self.cur[0], self.cur[1] + p)

    async def _speak(self, pieces):
        pieces = self._filtered(pieces)
        if not self.text_mode:
            return await self.speak_stream(pieces)
        out = ""
        async for p in pieces:
            out += p
        if out.strip():
            print("LAMP>", out.strip(), flush=True)

    async def say(self, text):
        ui.log("lamp", text)
        if self.text_mode:
            print("LAMP>", text, flush=True)
            return
        await super().say(text)


class NullAudio:
    """Audio stand-in for --text mode."""
    mic_q = None

    def enqueue(self, pcm):
        pass

    def clear_playback(self):
        pass

    def is_playing(self):
        return False

    def stop(self):
        pass


class NullRGB:
    def dispatch(self, *a):
        log.info("rgb %s", a)

    def start(self):
        pass

    def stop(self):
        pass


# ---------------------------------------------------------------- gesture link
class GestureLink:
    """Parallel gesture following: read the target stream from gesture_position.py and drive the
    head with Motion.track_head, so voice keeps listening and answering at the same time.

    gesture_position.py must be in `armed` state (POST /api/arm): it computes the target from the
    hand and never opens the servo port, so exactly one process owns the arm.

    While a hand is over the board it owns the neck; skills that move the neck get a soft
    "busy" error meanwhile. When the hand leaves, the arm goes back to the awake idle pose.
    """

    def __init__(self, motion):
        self.m = motion
        self.enabled = False       # parallel gesture mode chosen by the user
        self.hand = False          # a hand is over the board right now
        self.pos = None
        self.seen = 0.0
        self.driving = False       # we are moving the head from the hand right now
        self.sent = None
        self.misses = 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def enable(self, on):
        on = bool(on)
        with self.lock:
            if on == self.enabled:
                return
            self.enabled = on
        if on:
            log.info("gesture: parallel following on")
            _gesture_api("arm")
        else:
            log.info("gesture: parallel following off")
            _gesture_api("disarm")
            self._release_neck()

    def _release_neck(self):
        """Hand is gone or the mode ended: back to the relaxed awake pose, then float again."""
        with self.lock:
            was, self.driving, self.hand, self.sent = self.driving, False, False, None
        if not was:
            return
        try:
            self.m.float_on = False
            self.m.home(now=False, tempo=1.4)
            self.m.float_on = True
        except Exception as e:
            log.warning("gesture: cannot go home: %s", e)

    def busy(self):
        """True while the hand holds the neck (skills should not move it)."""
        with self.lock:
            return self.driving

    def state_text(self):
        with self.lock:
            if not self.enabled:
                return "手势跟随：关"
            if self.hand:
                return "手势跟随：开，手在感应区，灯头正跟着手"
            return "手势跟随：开，没有手"

    # ---- reader thread
    def _run(self):
        while True:
            try:
                s = socket.create_connection(("127.0.0.1", GESTURE_POSE_PORT), timeout=3)
            except OSError:
                time.sleep(1.0)
                continue
            s.settimeout(0.5)
            log.info("gesture: target stream connected")
            buf = b""
            try:
                while True:
                    try:
                        chunk = s.recv(4096)
                    except socket.timeout:
                        self._stale()
                        continue
                    if not chunk:
                        break                # peer closed: reconnect below
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        self._apply(raw)
            except OSError:
                pass
            finally:
                try:
                    s.close()
                except OSError:
                    pass
                self._release_neck()
                time.sleep(0.5)

    def _apply(self, raw):
        try:
            d = json.loads(raw)
        except ValueError:
            return
        now = time.monotonic()
        pos = d.get("pos")
        present = bool(d.get("hand")) and bool(pos)
        with self.lock:
            self.seen = now
            self.hand = present
            self.pos = pos
            enabled, driving = self.enabled, self.driving
        if not present:
            # gesture_position already applies its own `hold` before reporting hand:false, so this
            # really means the hand is gone: give the neck back instead of waiting for a timeout.
            if enabled and driving:
                self._release_neck()
            return
        if not enabled:
            return
        if driving and self.sent and math.dist(pos, self.sent) < 2.0:
            return                       # smaller than 2 mm: nothing to do
        try:
            self.m.track_head(pos)
        except Exception as e:
            log.warning("gesture: track failed: %s", e)
            return
        with self.lock:
            self.sent, self.driving = pos, True

    def _stale(self):
        """The stream went quiet (no frames at all): give the neck back."""
        with self.lock:
            age = time.monotonic() - self.seen if self.seen else 99.0
            driving = self.driving
            self.misses += 1
            misses = self.misses
        if driving and (age > GESTURE_HOLD_S or misses > 6):
            self._release_neck()


# ---------------------------------------------------------------- main loop
class App:
    def __init__(self, text_mode):
        self.text_mode = text_mode
        self.m = self.rgb = self.cam = self.vis = self.audio = None
        self.greet_pcm = None
        self.stt = self.hear = None
        self.standby_hear = None        # HearQueue used only in standby (wake word)
        self.wake_heard = None          # set by it: "" = the name alone, else the command after it
        self.typed_voice = deque()      # a command said together with the wake word in standby

    async def run(self):
        if not os.getenv("LLM_API_KEY"):
            raise SystemExit("LLM_API_KEY is missing in .env")
        loop = asyncio.get_running_loop()
        me = asyncio.current_task()
        loop.add_signal_handler(signal.SIGTERM, me.cancel)

        self.vis = Vision()
        log.info("loading YOLO ...")
        await asyncio.to_thread(self.vis.load)
        if self.text_mode:
            self.audio, self.rgb = NullAudio(), Pixels(None, preview=ui.send)
            self.rgb.start()
            self.m = Motion("sim", publish_port=8002)
        else:
            self.stt = SpeechToText(ASR_MODEL_DIR)
            asyncio.create_task(self.stt.keepalive())   # warm the hosted model before the first sentence
            recognizer = Recognizer()
            self.audio = TapAudio(find_device())
            self.audio.start(loop)
            await self._calibrate_noise(recognizer)
            try:
                self.greet_pcm = await main_asr.synthesize(main_asr.speakable(GREETING))
            except Exception as e:
                log.warning("greeting tts failed, will synthesize on wake: %s", e)
            self.rgb = Pixels(Strip(), preview=ui.send)
            self.rgb.start()
            self.rgb.dispatch("solid", LIGHT_STANDBY)
            set_volume(load_volume())
            self.m = Motion("real", publish_port=8002)
            log.info("moving to rest pose ...")
            await asyncio.to_thread(rest_now, self.m)
        self.cam = Camera(lambda: self.m.meas)
        ui.pub = self.m.pub
        threading.Thread(target=ui.run_frames, args=(self.cam,), daemon=True).start()
        await asyncio.to_thread(self.cam.open)
        world = World()
        body = Body(self.m, self.rgb, self.vis, self.cam, world, emit=lambda s: None)
        agent = Scheduler(body, self.audio, self.text_mode)
        body.emit = agent.emit_threadsafe
        self.gesture = GestureLink(self.m)
        body.glink = self.gesture
        body.stop_speaking_fn = self.audio.clear_playback
        self.m.home_pose = self.m.idle_pose()
        self.life = Life(self.m, body)
        body.life = self.life
        self.inbox = TextInbox()
        self.typed = deque()                    # typed commands that woke the lamp, not yet handled
        self.watch = Watcher(self.cam, self.vis, world, self.m,
                             quiet_fn=lambda: not self.audio.is_playing())
        body.watch = self.watch

        if self.text_mode:
            await self._text_loop(agent, body)
            return
        taps = StrictTapDetector(self.m, self.audio)
        report_arm("held")
        # Starting this program (panel 启动, systemctl start) means "voice awake". A mode file left
        # on "off" would release the arm right away; "gesture" is parallel and stays as it is.
        if want_mode() == "off":
            log.info("mode file said off at start: switching to agent")
            set_mode_file("agent")
        direct = True                           # just started on purpose: wake right away
        while True:
            mode = want_mode()
            # gesture is parallel now: voice keeps running, the hand drives the neck while present
            self.gesture.enable(mode == "gesture")
            if mode == "off":
                await self._away(agent, body)
                direct = True                   # switched back on purpose: wake right away
                continue
            if not direct and not await self._standby(taps, recognizer):
                continue
            direct = False
            await self._wake(agent, body, recognizer)
            left = await self._converse(agent, body, recognizer)
            if left == "mode":
                if want_mode() != "off":
                    continue                    # gesture on/off only: keep talking
                self.life.stop()
                self.watch.stop()
                body.stop_task_now("切换模式")
                agent.cancel_turn()
                self.audio.clear_playback()
                continue
            await self._sleep(agent, body)

    async def _away(self, agent, body):
        """Mode off: park, release the servo port, wait to be switched back."""
        mode = want_mode()
        log.info("mode %s: releasing the arm", mode)
        ui.log("state", "灯臂已释放，语音暂停")
        self.life.stop()
        self.watch.stop()
        body.stop_task_now("切换模式")
        self.rgb.solid(LIGHT_STANDBY)
        self.rgb.play(preset("standby", 0))
        await asyncio.to_thread(self.m.release)
        report_arm("released")
        while want_mode() == "off":
            while not self.audio.mic_q.empty():
                self.audio.mic_q.get_nowait()
            await asyncio.sleep(0.3)
        log.info("mode agent: taking the arm back")
        await asyncio.to_thread(self.m.acquire)
        report_arm("held")

    async def _calibrate_noise(self, recognizer):
        log.info("calibrating noise floor, stay quiet for 2 s ...")
        levels, skipped = [], 0
        while len(levels) < 200:
            x = await self.audio.mic_q.get()
            skipped += 1
            if skipped > 50:
                levels.append(float((x ** 2).mean() ** 0.5))
        recognizer.calibrate(levels)
        log.info("noise floor %.4f, threshold %.4f", recognizer.floor, recognizer.threshold)

    async def _standby(self, taps, recognizer):
        self.rgb.solid(LIGHT_STANDBY)
        self.rgb.play(preset("standby", 0))
        await asyncio.sleep(1.0)
        taps.arm()
        how = f"拍两下灯头或叫“{WAKE_WORD}”" if WAKE_WORD else "拍两下灯头"
        log.info("standby: tap the lamp head twice%s to wake me",
                 f" or say {WAKE_WORD!r}" if WAKE_WORD else "")
        ui.log("state", f"待机：{how}唤醒")
        next_mode = 0.0
        recognizer._reset()
        self.wake_heard = None
        heard = self._standby_hear() if WAKE_WORD else None
        try:
            while not taps.fired.is_set():
                try:
                    x = await asyncio.wait_for(self.audio.mic_q.get(), 0.2)
                except asyncio.TimeoutError:
                    x = None
                if heard is not None and x is not None and mic_enabled():
                    kind, pcm = recognizer.feed(x)
                    if kind == "end":
                        heard.put(pcm)
                if self.wake_heard is not None:
                    log.info("wake word wakes the lamp: %r", self.wake_heard)
                    if self.wake_heard:
                        self.typed_voice.append(self.wake_heard)   # "小乐小乐，找杯子": do it after waking
                    return True
                typed = self.inbox.poll()
                if typed:
                    log.info("typed command wakes the lamp: %r", typed)
                    self.typed.extend(typed)
                    return True
                if time.monotonic() > next_mode:
                    next_mode = time.monotonic() + 0.5
                    # "gesture" is parallel to voice now: standby stays armed in it too. Leaving
                    # here re-armed the tap detector every 0.5 s, so two taps were never seen.
                    if want_mode() == "off":
                        return False
        finally:
            taps.disarm()
        return True

    def _standby_hear(self):
        """While in standby: transcribe utterances and only look for the wake word."""
        def heard(text, raw, used, dt, t_end):
            if not text or self.wake_heard is not None:
                return
            woke, cmd = wake_split(text)
            if woke:
                self.wake_heard = cmd.strip("，,。.！!？? ")
            else:
                log.info("standby: heard %r (no wake word)", text)
        if self.standby_hear is None:
            self.standby_hear = HearQueue(self.stt, heard)
        return self.standby_hear

    async def _wake(self, agent, body, recognizer):
        if self.typed:
            why, txt = "typed command", "收到文字指令，唤醒"
        elif self.wake_heard is not None:
            why, txt = "wake word", f"听到“{WAKE_WORD}”，唤醒"
        else:
            why, txt = "double tap", "检测到拍两下，唤醒"
        self.wake_heard = None
        log.info("%s -> waking up", why)
        ui.log("state", txt)
        if body.face is None:
            body.face = Face("calm", talking_fn=self.audio.is_playing)
        body.face.express("happy", 2.5)
        body.face.set_default("calm")
        self.rgb.set_base(body.face)
        self.rgb.stop_anim()
        body.world.light = None
        # One movement up to the relaxed IDLE pose (arm like idle.csv, head lighting the table to the
        # front-left, not the user's face), and the
        # greeting starts at the same time (pre-synthesized, no TTS delay); a small nod at the end,
        # then the arm keeps floating gently instead of freezing.
        self.m.home_pose = self.m.idle_pose()
        self.m.look_at = None
        self.m.wake(tempo=1.2)
        self.m.float_on = True
        if self.greet_pcm is not None and len(self.greet_pcm):
            ui.log("lamp", GREETING)
            self.audio.enqueue(self.greet_pcm)
        else:
            await agent.say(GREETING)
        self.m.nod(n=1, amp=7)
        await wait_playback(self.audio)
        await asyncio.to_thread(self.m.wait, 10)
        self.life.start()
        self.watch.start()
        while not self.audio.mic_q.empty():
            self.audio.mic_q.get_nowait()
        recognizer._reset()
        agent.last_activity = time.monotonic()
        body.sleep_requested = False
        log.info("listening")
        ui.log("state", "在听")

    async def _converse(self, agent, body, recognizer):
        next_mode = 0.0
        mic_on = mic_enabled()
        while True:
            if time.monotonic() > next_mode:
                next_mode = time.monotonic() + 0.5
                mode = want_mode()
                if mode == "off":
                    return "mode"
                # parallel: turning the gesture mode on/off never interrupts the conversation
                self.gesture.enable(mode == "gesture")
                on = mic_enabled()
                if on != mic_on:
                    log.info("input: %s", "voice + text" if on else "text only (mic ignored)")
                    ui.log("state", "语音 + 文字输入" if on else "只用文字输入，麦克风已忽略")
                mic_on = on
            while self.typed:
                agent.on_user_text(self.typed.popleft(), source="text")
            while self.typed_voice:
                agent.on_user_text(WAKE_WORD + "，" + self.typed_voice.popleft())
            for line in self.inbox.poll():
                agent.on_user_text(line, source="text")
            try:
                x = await asyncio.wait_for(self.audio.mic_q.get(), 0.25)
            except asyncio.TimeoutError:
                x = None
            if x is not None and not mic_on:
                recognizer._reset()               # text only: the microphone is ignored
                x = None
            if x is not None:
                kind, pcm = recognizer.feed(x)
                if kind == "start":
                    agent.last_activity = time.monotonic()
                elif kind == "end":
                    agent.last_activity = time.monotonic()
                    self._hear_queue(agent).put(pcm)   # transcribed in order, off this loop
            quiet = not (agent.busy() or body.task or recognizer.speech or
                         (self.hear is not None and self.hear.pending()))
            self.life.tick(quiet)
            if agent.busy() or body.task:
                agent.last_activity = time.monotonic()
                continue
            if body.sleep_requested or time.monotonic() - agent.last_activity > IDLE_SLEEP_S:
                return

    def _hear_queue(self, agent):
        if self.hear is None:
            def heard(text, raw, used, dt, t_end):
                lag = time.monotonic() - t_end
                if not text:
                    log.info("heard something, but could not recognize it (%s %.2fs)", used, dt)
                elif self.m.busy() and len(text) <= 2 and not any(w in text for w in STOP_WORDS):
                    log.info("ignored %r (probably servo noise)", text)
                else:
                    log.info("user: %s  [asr %s %.2fs, lag %.2fs]", text, used, dt, lag)
                    agent.on_user_text(text)
            self.hear = HearQueue(self.stt, heard)
        return self.hear

    async def _sleep(self, agent, body):
        self.life.stop()
        self.watch.stop()
        body.stop_task_now("去待机")
        if not body.sleep_requested:
            await agent.say(SLEEP_LINE)
        await wait_playback(self.audio)
        log.info("going to standby")
        ui.log("state", "回到待机")
        self.m.stop()
        await asyncio.to_thread(self.m.park)

    async def _text_loop(self, agent, body):
        self.m.wake()
        self.m.float_on = True
        await asyncio.to_thread(self.m.wait, 20)
        print("text mode: type what the user says, Ctrl+D to quit", flush=True)
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if line:
                agent.on_user_text(line)
                await asyncio.sleep(0.3)
                while agent.busy():
                    await asyncio.sleep(0.1)

    def shutdown(self):
        """Always ends parked with torque off. Runs after the event loop is gone (plain threads)."""
        log.info("shutting down ...")
        for f in (lambda: self.cam and self.cam.close(), lambda: self.vis and self.vis.close(),
                  lambda: self.audio and self.audio.stop()):
            try:
                f()
            except Exception as e:
                log.warning("cleanup: %s", e)
        if self.m:
            try:
                if self.m.torque:
                    self.m.stop()
                    self.m.park()
                else:
                    self.m.bus.set_torque(False)
                log.info("parked, torque off")
            except Exception as e:
                log.error("park failed: %s", e)
            try:
                self.m.close()
            except Exception:
                pass
        if self.rgb:
            try:
                self.rgb.dispatch("solid", (0, 0, 0))
                time.sleep(0.2)
                self.rgb.stop()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="type user speech; motors simulated, camera real")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "openai", "service.rgb", "lerobot", "draccus", "ultralytics"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    app = App(a.text)
    try:
        asyncio.run(app.run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        app.shutdown()
        print("bye")


if __name__ == "__main__":
    sys.exit(main())
