"""Pi side of the split pipeline: camera out, joint commands in.

  - rpicam-vid MJPEG passthrough (no decoding on the Pi)  -> http://<pi>:8000/stream
  - TCP 8001, one JSON object per line:
        in : {"seq": 12, "t": 1732.5, "q": {"base_yaw": 10.0, ...}}
        out: {"ack": 12, "t": 1732.5, "pos": {...}, "holding": false}
  - Limiter (clamp + speed limit + hold on timeout) at 50 Hz.

Motors are not connected yet, so the limited pose is only printed (dry run).
Put the real bus write in `write_motors()` once the servos arrive.

Standard library only, runs on the system Python:  python3 pi_node.py
"""

import argparse
import json
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lamp_core import Limiter, split_jpegs

latest_jpeg = None
frame_cond = threading.Condition()
limiter = Limiter()
lim_lock = threading.Lock()


def camera_loop(width, height, fps):
    global latest_jpeg
    while True:
        proc = subprocess.Popen(
            ["rpicam-vid", "-t", "0", "--codec", "mjpeg", "--inline", "--nopreview",
             "--width", str(width), "--height", str(height), "--framerate", str(fps),
             "--ev", "0.5", "--denoise", "cdn_fast", "-q", "80", "-o", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
        )
        for jpg in split_jpegs(proc.stdout.read):
            with frame_cond:
                latest_jpeg = jpg
                frame_cond.notify_all()
        proc.kill()
        print("rpicam-vid exited, restarting in 2 s", flush=True)
        time.sleep(2)


class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/stream"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        last = None
        try:
            while True:
                with frame_cond:
                    frame_cond.wait_for(lambda: latest_jpeg is not last, timeout=2)
                    data = latest_jpeg
                if data is None or data is last:
                    continue
                last = data
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def write_motors(pos):
    """Dry run. Later: bus.sync_write("Goal_Position", pos) via lelamp_runtime."""


def control_loop(rate):
    last_print = 0.0
    period = 1.0 / rate
    while True:
        t0 = time.monotonic()
        with lim_lock:
            pos = limiter.tick()
            holding = limiter.holding
        write_motors(pos)
        if t0 - last_print > 1.0:
            state = "hold" if holding else "move"
            print(f"[{state}] " + "  ".join(f"{k} {v:+6.1f}" for k, v in pos.items()), flush=True)
            last_print = t0
        time.sleep(max(0.0, period - (time.monotonic() - t0)))


def serve_commands(port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(2)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"controller connected from {addr[0]}", flush=True)
        threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()


def handle_client(conn, addr):
    f = conn.makefile("rwb", buffering=0)
    try:
        for line in f:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            with lim_lock:
                if isinstance(msg.get("q"), dict):
                    limiter.command(msg["q"])
                reply = {"ack": msg.get("seq"), "t": msg.get("t"), "pos": dict(limiter.pos),
                         "holding": limiter.holding}
            f.write((json.dumps(reply) + "\n").encode())
    except (ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        print(f"controller {addr[0]} disconnected", flush=True)
        conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--video-port", type=int, default=8000)
    ap.add_argument("--cmd-port", type=int, default=8001)
    ap.add_argument("--rate", type=int, default=50)
    a = ap.parse_args()

    threading.Thread(target=camera_loop, args=(a.width, a.height, a.fps), daemon=True).start()
    threading.Thread(target=control_loop, args=(a.rate,), daemon=True).start()
    threading.Thread(target=serve_commands, args=(a.cmd_port,), daemon=True).start()
    print(f"video  http://0.0.0.0:{a.video_port}/stream\ncommands tcp 0.0.0.0:{a.cmd_port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.video_port), StreamHandler).serve_forever()
