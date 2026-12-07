"""
LeLamp hand-tracking demo without servos.

Adapted from the v0.1 branch main.py: same MediaPipe hand tracking and the
same "error from frame center" that would drive the lamp, but the servo
commands are only printed. Frames are streamed as MJPEG so they can be
watched from any browser: http://<pi-host>:8000

Frames come from `rpicam-vid` (MJPEG on stdout) instead of picamera2, so this
runs on the Python 3.12 venv MediaPipe needs.

Run on the Pi:  ./.venv/bin/python hand_demo_pi.py
"""

import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp

WIDTH, HEIGHT = 640, 480
PORT = 8000
KP = 20          # same as v0.1 main.py
MAX_DELTA = 10   # same as v0.1 main.py

latest_jpeg = None
lock = threading.Lock()


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def frames():
    """Yield JPEG frames from rpicam-vid's MJPEG output on stdout."""
    proc = subprocess.Popen(
        ["rpicam-vid", "-t", "0", "--codec", "mjpeg", "--inline", "--nopreview",
         "--width", str(WIDTH), "--height", str(HEIGHT), "--framerate", "15",
         "--rotation", "180", "-o", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
    )
    buf = b""
    try:
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start + 2)
            if start >= 0 and end > start:
                yield buf[start:end + 2]
                buf = buf[end + 2:]
            elif len(buf) > 4_000_000:
                buf = b""
    finally:
        proc.kill()


def capture_loop():
    global latest_jpeg
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)
    draw = mp.solutions.drawing_utils
    last_print = 0.0
    fps_t, n, fps = time.time(), 0, 0.0

    for jpg in frames():
        frame = cv2.imdecode(__import__("numpy").frombuffer(jpg, dtype="uint8"), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cx, cy = WIDTH // 2, HEIGHT // 2
        cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        status = "no hand"

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            draw.draw_landmarks(frame, lm, mp.solutions.hands.HAND_CONNECTIONS)
            idx, thb = lm.landmark[8], lm.landmark[4]
            ip = (int(idx.x * WIDTH), int(idx.y * HEIGHT))
            tp = (int(thb.x * WIDTH), int(thb.y * HEIGHT))
            mid = ((ip[0] + tp[0]) // 2, (ip[1] + tp[1]) // 2)
            pinch = ((idx.x - thb.x) ** 2 + (idx.y - thb.y) ** 2) ** 0.5

            cv2.circle(frame, ip, 8, (0, 255, 0), -1)
            cv2.circle(frame, tp, 8, (255, 255, 0), -1)
            cv2.line(frame, ip, tp, (255, 255, 255), 2)
            cv2.line(frame, (cx, cy), mid, (0, 0, 255), 3)

            ex = (mid[0] - cx) / WIDTH
            ey = (mid[1] - cy) / HEIGHT
            d_yaw = clamp(-KP * ex, -MAX_DELTA, MAX_DELTA)
            d_pitch = clamp(KP * ey, -MAX_DELTA, MAX_DELTA)
            pinched = pinch < 0.1
            status = f"yaw {d_yaw:+.1f}  pitch {d_pitch:+.1f}  {'PINCH' if pinched else ''}"

            if time.time() - last_print > 0.5:
                print(f"[would send] base_yaw {d_yaw:+.1f}, wrist_pitch {d_pitch:+.1f}, pinch={pinch:.2f}", flush=True)
                last_print = time.time()

        n += 1
        if time.time() - fps_t >= 1:
            fps, n, fps_t = n / (time.time() - fps_t), 0, time.time()
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"{fps:.1f} fps", (10, HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        ok, out = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with lock:
                latest_jpeg = out.tobytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with lock:
                    data = latest_jpeg
                if data:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    print(f"Open http://pi.local:{PORT} in a browser. Ctrl+C to stop.", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
