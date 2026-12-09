"""Mac side of the digital twin: relay real servo positions to the browser.

  Pi twin_node.py --TCP :8002-->  this script  --SSE-->  http://127.0.0.1:8090/twin.html

Calibration made in the page is saved to twin_calib.json next to this file,
so later planning code can use the same joint -> angle mapping.

main_agent.py also sends conversation / skill log lines and camera previews on the same
socket; they are served as SSE "log" events and as an MJPEG stream at /cam.mjpg.

The gesture panel in the page talks to the Pi through this server:
  /gesture/api/*  -> http://<pi>:8766/api/*   (~/gesture_bridge/gesture_position.py)
Standard library only:  python3 twin_server.py --pi raspberrypi.local
"""

import argparse
import base64
import json
import mimetypes
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
CALIB_FILE = os.path.join(HERE, "twin_calib.json")

latest = {"msg": None, "connected": False, "frame": None, "frame_n": 0}
logs = []                # [(seq, dict)], newest last
LOG_KEEP = 300
PI = {"host": "raspberrypi.local", "gesture_port": 8766}
cond = threading.Condition()


def pi_loop(host, port, quiet=False):
    while True:
        try:
            s = socket.create_connection((host, port), timeout=3)
            s.settimeout(3)
            print(f"connected to {host}:{port}", flush=True)
            buf = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    raise OSError("closed")
                buf += chunk
                *lines, buf = buf.split(b"\n")
                if lines:
                    with cond:
                        for line in lines:
                            if line.strip():
                                handle(json.loads(line))
                        latest["connected"] = True
                        cond.notify_all()
        except (OSError, ValueError) as e:
            if not quiet:
                with cond:
                    latest["connected"] = False
                    cond.notify_all()
                print(f"Pi link: {e}, retrying", flush=True)
            time.sleep(1)


def handle(m):
    """Called with cond held."""
    kind = m.get("type")
    if kind == "log":
        seq = logs[-1][0] + 1 if logs else 1
        logs.append((seq, m))
        del logs[:-LOG_KEEP]
        if m.get("kind") == "state":
            latest["state"] = m.get("text")
    elif kind == "frame":
        latest["frame"] = base64.b64decode(m["jpeg"])
        latest["frame_n"] += 1
    elif kind == "led":
        latest["led"] = m["px"]
    else:
        latest["msg"] = m


class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path.startswith("/ctl/"):
            return self._ctl(path[5:], None)
        if path == "/events":
            return self._events()
        if path == "/cam.mjpg":
            return self._mjpeg()
        if path.startswith("/gesture/api/"):
            return self._proxy()
        if path == "/calib":
            data = open(CALIB_FILE, "rb").read() if os.path.exists(CALIB_FILE) else b"null"
            return self._send(data, "application/json")
        fp = os.path.normpath(os.path.join(WEB, (path.lstrip("/") or "twin.html")))
        if not fp.startswith(WEB) or not os.path.isfile(fp):
            return self.send_error(404)
        with open(fp, "rb") as f:
            self._send(f.read(), mimetypes.guess_type(fp)[0] or "application/octet-stream")

    def do_POST(self):
        if self.path.startswith("/gesture/api/"):
            return self._proxy()
        if self.path.startswith("/ctl/"):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
            try:
                args = json.loads(body or b"{}")
            except ValueError:
                return self._send(b'{"ok":false,"error":"bad json"}', "application/json", 400)
            return self._ctl(self.path[5:].split("?")[0], args)
        if self.path != "/calib":
            return self.send_error(404)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        json.loads(body)
        with open(CALIB_FILE, "wb") as f:
            f.write(body)
        self._send(b"{}", "application/json")

    def _ctl(self, what, args):
        """Control panel. Only works on the Pi itself (lamp_ctl talks to systemd and ALSA)."""
        if lamp_ctl is None:
            return self._send(json.dumps({"ok": False, "error": "总控只在树莓派上可用"}).encode(),
                              "application/json", 501)
        try:
            if args is None and what == "status":
                out = lamp_ctl.status()
                with cond:
                    out["state"] = latest.get("state") if out["running"] else None
                    out["linked"] = latest["connected"]
            elif args is None and what == "log":
                out = {"ok": True, "text": lamp_ctl.journal(120)}
            elif args is not None and what in ("start", "stop", "restart"):
                out = lamp_ctl.service(what)
                if what != "start":
                    with cond:
                        latest["state"] = None
            elif args is not None and what == "autostart":
                out = lamp_ctl.autostart(bool(args.get("on")))
            elif args is not None and what == "volume":
                out = lamp_ctl.set_volume(int(args.get("percent")))
            elif args is None and what == "motion":
                out = lamp_ctl.motion_settings()
            elif args is not None and what == "motion":
                out = lamp_ctl.set_motion(args.get("values"))
            elif args is None and what == "vision":
                out = lamp_ctl.vision_get()
            elif args is not None and what == "vision":
                out = lamp_ctl.vision_set(args.get("values"))
            elif args is not None and what == "say":
                out = lamp_ctl.send_text(args.get("text"))
            elif args is None and what == "input":
                out = lamp_ctl.get_input()
            elif args is not None and what == "input":
                out = lamp_ctl.set_input(bool(args.get("mic")))
            elif args is not None and what == "mode":
                out = lamp_ctl.set_mode(str(args.get("mode")))
            else:
                return self.send_error(404)
        except (ValueError, TypeError) as e:
            return self._send(json.dumps({"ok": False, "error": str(e)}).encode(), "application/json", 400)
        self._send(json.dumps(out, ensure_ascii=False).encode(), "application/json")

    def _proxy(self):
        url = f"http://{PI['host']}:{PI['gesture_port']}" + self.path[len("/gesture"):]
        body = None
        if self.command == "POST":
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        req = urllib.request.Request(url, data=body, method=self.command,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                code, data = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, data = e.code, e.read()
        except OSError as e:
            code, data = 502, json.dumps({"ok": False, "offline": True, "error": str(e)}).encode()
        self._send(data, "application/json", code)

    def _send(self, data, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        sent = 0                     # log seq already sent; a new page gets the recent history
        last_pose = 0.0
        try:
            while True:
                with cond:
                    cond.wait(timeout=1)
                    out = {"connected": latest["connected"], **(latest["msg"] or {}),
                           "led": latest.get("led")}
                    new = [m for q, m in logs if q > sent]
                    if logs:
                        sent = logs[-1][0]
                chunks = [f"event: log\ndata: {json.dumps(m, ensure_ascii=False)}\n\n" for m in new]
                now = time.monotonic()
                if now - last_pose > 1 / 30 or not out["connected"]:
                    chunks.append(f"data: {json.dumps(out)}\n\n")
                    last_pose = now
                if chunks:
                    self.wfile.write("".join(chunks).encode())
                    self.wfile.flush()
        except OSError:
            pass

    def _mjpeg(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        n = -1
        try:
            while True:
                with cond:
                    cond.wait_for(lambda: latest["frame_n"] != n, timeout=5)
                    n, jpg = latest["frame_n"], latest["frame"]
                if jpg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                 str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
        except OSError:
            pass

    def log_message(self, *args):
        pass


lamp_ctl = None

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", default="raspberrypi.local")
    ap.add_argument("--pi-port", type=int, default=8002)
    ap.add_argument("--pi-port2", type=int, default=8003,
                    help="second pose stream: gesture_position.py while the voice program keeps 8002")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--bind", default="127.0.0.1", help="0.0.0.0 when running on the Pi for the LAN")
    a = ap.parse_args()
    PI["host"] = a.pi
    if os.path.exists("/proc/device-tree/model"):
        import lamp_ctl                # noqa: F811  on the Pi: enable the control panel
    threading.Thread(target=pi_loop, args=(a.pi, a.pi_port), daemon=True).start()
    if a.pi_port2:
        threading.Thread(target=pi_loop, args=(a.pi, a.pi_port2, True), daemon=True).start()
    print(f"open http://{a.bind}:{a.port}/twin.html", flush=True)
    ThreadingHTTPServer((a.bind, a.port), Web).serve_forever()
