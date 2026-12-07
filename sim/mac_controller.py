"""Mac side of the split pipeline: vision + joint targets + browser preview.

  Pi  --MJPEG-->  this script (MediaPipe hands)  --JSON joint targets-->  Pi
                       |
                       +--> http://127.0.0.1:8080  (3D lamp model, video, stats)

The same Limiter as the Pi runs here, so the browser shows what the servos
would do even when no Pi is connected (--pi none, --source webcam).

  .venv/bin/python mac_controller.py --pi 172.20.10.9          # Pi camera, send to Pi
  .venv/bin/python mac_controller.py --source webcam --pi none # Mac camera, sim only
"""

import argparse
import json
import math
import mimetypes
import os
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
import numpy as np

from lamp_core import HOME, JOINTS, LIMITS, Limiter, split_jpegs

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
RECORDINGS = os.path.join(HERE, "..", "lelamp_runtime", "lelamp", "recordings")

state_lock = threading.Lock()
state = {
    "mode": "follow",          # follow: hand position -> pose | center: v0.1 incremental
    "enabled": True,
    "cmd": dict(HOME),
    "sim": dict(HOME),
    "pi": None,
    "pi_connected": False,
    "rtt_ms": None,
    "vision_fps": 0.0,
    "infer_ms": 0.0,
    "hand": False,
    "pinch": False,
}
sim = Limiter()
annotated = {"jpg": None}
ann_cond = threading.Condition()


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------- frames in
def pi_frames(url):
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                for jpg in split_jpegs(r.read1 if hasattr(r, "read1") else r.read):
                    yield cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        except OSError as e:
            print(f"video from Pi failed ({e}), retrying", flush=True)
            time.sleep(1)


def webcam_frames(index):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        yield cv2.flip(frame, 1)


# ---------------------------------------------------------------- vision -> joints
class Mapper:
    """Hand landmarks -> joint targets (RANGE_M100_100 units)."""

    def __init__(self):
        self.q = dict(HOME)
        self.smooth = dict(HOME)

    def follow(self, lm):
        # Absolute mapping for a fixed camera: the lamp mirrors the hand.
        wrist, mid_mcp = lm[0], lm[9]
        cx = (lm[0].x + lm[5].x + lm[17].x) / 3
        cy = (lm[0].y + lm[5].y + lm[17].y) / 3
        size = math.hypot(mid_mcp.x - wrist.x, mid_mcp.y - wrist.y)      # ~0.1 far .. 0.35 near
        roll = math.degrees(math.atan2(mid_mcp.x - wrist.x, wrist.y - mid_mcp.y))
        near = clamp((size - 0.12) / 0.2, 0.0, 1.0)
        target = {
            "base_yaw": HOME["base_yaw"] - (cx - 0.5) * 140,
            "base_pitch": -60 + 35 * near,
            "elbow_pitch": 90 - 30 * near,
            "wrist_roll": clamp(-roll * 1.2, -70, 70),
            "wrist_pitch": HOME["wrist_pitch"] + (cy - 0.5) * 110,
        }
        for k, v in target.items():
            lo, hi = LIMITS[k]
            self.smooth[k] += 0.35 * (clamp(v, lo, hi) - self.smooth[k])
        self.q = dict(self.smooth)
        return self.q

    def center(self, lm):
        # v0.1 main.py: camera on the head, nudge yaw/pitch to center the finger.
        ex, ey = lm[8].x - 0.5, lm[8].y - 0.5
        ex = 0 if abs(ex) < 0.05 else ex
        ey = 0 if abs(ey) < 0.05 else ey
        self.q["base_yaw"] = clamp(self.q["base_yaw"] + clamp(-20 * ex, -10, 10), *LIMITS["base_yaw"])
        self.q["wrist_pitch"] = clamp(self.q["wrist_pitch"] + clamp(20 * ey, -10, 10), *LIMITS["wrist_pitch"])
        self.smooth = dict(self.q)
        return self.q


def vision_loop(frames, link):
    hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=1,
                                     min_detection_confidence=0.5, min_tracking_confidence=0.5)
    draw = mp.solutions.drawing_utils
    mapper = Mapper()
    t_fps, n = time.time(), 0
    for frame in frames:
        if frame is None:
            continue
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        infer_ms = (time.perf_counter() - t0) * 1000
        with state_lock:
            mode, enabled = state["mode"], state["enabled"]
        hand = bool(res.multi_hand_landmarks)
        pinch = False
        if hand:
            lms = res.multi_hand_landmarks[0]
            draw.draw_landmarks(frame, lms, mp.solutions.hands.HAND_CONNECTIONS)
            lm = lms.landmark
            pinch = math.hypot(lm[8].x - lm[4].x, lm[8].y - lm[4].y) < 0.06
            q = mapper.center(lm) if mode == "center" else mapper.follow(lm)
            if enabled:
                with state_lock:
                    state["cmd"] = dict(q)
                sim.command(q)
                link.send(q)
            p = (int(lm[9].x * w), int(lm[9].y * h))
            cv2.line(frame, (w // 2, h // 2), p, (0, 0, 255), 2)
        cv2.drawMarker(frame, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        n += 1
        if time.time() - t_fps >= 1:
            with state_lock:
                state["vision_fps"] = n / (time.time() - t_fps)
            t_fps, n = time.time(), 0
        with state_lock:
            state.update(infer_ms=infer_ms, hand=hand, pinch=pinch)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with ann_cond:
                annotated["jpg"] = jpg.tobytes()
                ann_cond.notify_all()


def sim_loop():
    while True:
        pos = sim.tick()
        with state_lock:
            state["sim"] = pos
        time.sleep(0.02)


# ---------------------------------------------------------------- link to Pi
class PiLink:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.sock = None
        self.seq = 0
        self.lock = threading.Lock()
        if host:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(None)
                with self.lock:
                    self.sock = s
                with state_lock:
                    state["pi_connected"] = True
                print(f"connected to Pi {self.host}:{self.port}", flush=True)
                for line in s.makefile("rb"):
                    msg = json.loads(line)
                    rtt = (time.monotonic() - msg["t"]) * 1000 if msg.get("t") else None
                    with state_lock:
                        state["pi"] = msg.get("pos")
                        if rtt is not None:
                            r = state["rtt_ms"]
                            state["rtt_ms"] = rtt if r is None else r * 0.8 + rtt * 0.2
            except (OSError, ValueError) as e:
                print(f"Pi link down ({e}), retrying", flush=True)
            with self.lock:
                self.sock = None
            with state_lock:
                state["pi_connected"] = False
            time.sleep(1)

    def send(self, q):
        with self.lock:
            if not self.sock:
                return
            self.seq += 1
            msg = {"seq": self.seq, "t": time.monotonic(), "q": {k: round(q[k], 2) for k in JOINTS}}
            try:
                self.sock.sendall((json.dumps(msg) + "\n").encode())
            except OSError:
                self.sock = None


# ---------------------------------------------------------------- web
class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/video":
            return self._video()
        if path == "/events":
            return self._events()
        if path == "/recordings":
            names = sorted(f[:-4] for f in os.listdir(RECORDINGS) if f.endswith(".csv"))
            return self._send(json.dumps(names).encode(), "application/json")
        if path.startswith("/recordings/"):
            return self._file(os.path.join(RECORDINGS, os.path.basename(path)))
        return self._file(os.path.join(WEB, "index.html" if path == "/" else path.lstrip("/")))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with state_lock:
            if body.get("mode") in ("follow", "center"):
                state["mode"] = body["mode"]
            if "enabled" in body:
                state["enabled"] = bool(body["enabled"])
        if body.get("home"):
            sim.command(HOME)
            LINK.send(HOME)
        if isinstance(body.get("q"), dict):     # recording playback from the browser
            q = {k: float(v) for k, v in body["q"].items() if k in LIMITS}
            sim.command(q)
            LINK.send({**sim.target, **q})
        self._send(b"{}", "application/json")

    def _file(self, fp):
        fp = os.path.realpath(fp)
        if not (fp.startswith(os.path.realpath(WEB)) or fp.startswith(os.path.realpath(RECORDINGS))) \
                or not os.path.isfile(fp):
            return self.send_error(404)
        with open(fp, "rb") as f:
            self._send(f.read(), mimetypes.guess_type(fp)[0] or "application/octet-stream")

    def _send(self, data, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _video(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = None
        try:
            while True:
                with ann_cond:
                    ann_cond.wait_for(lambda: annotated["jpg"] is not last, timeout=2)
                    data = annotated["jpg"]
                if data is None or data is last:
                    continue
                last = data
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while True:
                with state_lock:
                    data = json.dumps(state)
                self.wfile.write(f"data: {data}\n\n".encode())
                time.sleep(1 / 30)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", default="172.20.10.9", help="Pi address, or 'none' for sim only")
    ap.add_argument("--source", default="pi", choices=["pi", "webcam"])
    ap.add_argument("--webcam", type=int, default=0)
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()

    pi = None if a.pi == "none" else a.pi
    LINK = PiLink(pi, 8001)
    if a.source == "pi":
        if not pi:
            raise SystemExit("--source pi needs --pi <address>")
        frames = pi_frames(f"http://{pi}:8000/stream")
    else:
        frames = webcam_frames(a.webcam)
    threading.Thread(target=vision_loop, args=(frames, LINK), daemon=True).start()
    threading.Thread(target=sim_loop, daemon=True).start()
    print(f"open http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Web).serve_forever()
