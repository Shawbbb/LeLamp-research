#!/usr/bin/env python3
"""Drive LeLamp with the bbGesture board: hand position -> where the lamp looks,
flick / circle gestures -> named motions.

Data comes from ~/gesture_bridge/pi_bridge.py (SSE on :8765), so the web viewer can
watch at the same time. Motion comes from ~/sim/motion.py.

    cd ~/lelamp_runtime
    .venv/bin/python ~/gesture_bridge/gesture_arm.py --backend sim    # dry run, no servos
    .venv/bin/python ~/gesture_bridge/gesture_arm.py --backend real   # move the arm
"""
import argparse
import re
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/home/pi/sim")
from motion import Motion  # noqa: E402

RAW_MAX = 65535
POS_RE = re.compile(r"^X:\s*(\d+)\s+Y:\s*(\d+)\s+Z:\s*(\d+)")

# Target the lamp looks at, in the lamp frame (mm, base centre on the table, Z up, lamp faces -X,
# +Y = the lamp's own left). Hand X (board long side) -> target Y, hand Z (height) -> target Z.
TARGET_X = -450.0
TARGET_Y = (-300.0, 300.0)
TARGET_Z = (0.0, 600.0)

GESTURES = {
    "Flick Left to Right": lambda m: m.look("right"),
    "Flick Right to Left": lambda m: m.look("left"),
    "Flick Down to Up": lambda m: m.look("up"),
    "Flick Up to Down": lambda m: m.look("table"),
    "Circle clockwise": lambda m: m.nod(now=True),
    "Circle counterclockwise": lambda m: m.shake(now=True),
}


def lerp(r, a, b):
    return a + (b - a) * min(1.0, max(0.0, r))


def hand_to_target(rx, ry, rz, mirror):
    u = rx / RAW_MAX
    if mirror:
        u = 1.0 - u
    return [TARGET_X, lerp(u, *TARGET_Y), lerp(rz / RAW_MAX, *TARGET_Z)]


def lines(url):
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                for raw in r:
                    s = raw.decode(errors="replace").strip()
                    if s.startswith("data: "):
                        yield s[6:]
        except Exception as e:
            print("bridge:", e, "- retry in 2s", flush=True)
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--url", default="http://127.0.0.1:8765/events")
    ap.add_argument("--rate", type=float, default=8.0, help="max look updates per second")
    ap.add_argument("--smooth", type=float, default=0.35, help="0..1, higher = follows faster")
    ap.add_argument("--hold", type=float, default=1.5, help="s without hand before going home")
    ap.add_argument("--mirror", action="store_true", help="flip left/right (user faces the lamp)")
    a = ap.parse_args()

    m = Motion(a.backend, publish_port=None)
    m.wake()
    m.wait()
    print("ready, backend =", a.backend, flush=True)

    state = {"target": None, "seen": 0.0, "sent": 0.0, "home": True, "gesture_until": 0.0}
    lock = threading.Lock()

    def reader():
        for line in lines(a.url):
            now = time.monotonic()
            p = POS_RE.match(line)
            with lock:
                if p:
                    t = hand_to_target(*map(int, p.groups()), a.mirror)
                    old = state["target"]
                    state["target"] = t if old is None else [o + (n - o) * a.smooth for o, n in zip(old, t)]
                    state["seen"] = now
                elif line in GESTURES:
                    print("gesture:", line, flush=True)
                    GESTURES[line](m)
                    state["gesture_until"] = now + 1.5   # let the gesture motion play out

    threading.Thread(target=reader, daemon=True).start()
    try:
        while True:
            time.sleep(1.0 / a.rate)
            now = time.monotonic()
            with lock:
                t, seen, busy_gesture = state["target"], state["seen"], now < state["gesture_until"]
            if busy_gesture:
                continue
            if t and now - seen < a.hold:
                if m.jobs.unfinished_tasks == 0:        # IK takes 30-130 ms on the Pi; skip if behind
                    m.look([round(v) for v in t], now=True)
                    state["home"] = False
            elif not state["home"]:
                with lock:
                    state["target"] = None
                m.home(now=True)
                state["home"] = True
    except KeyboardInterrupt:
        pass
    finally:
        m.park()
        m.close()


if __name__ == "__main__":
    main()
