#!/usr/bin/env python3
"""Move the LeLamp head with the bbGesture board: the hand's 3D position over the board sets
where the lamp head is (not where it looks). The beam keeps the reference-pose direction.

Hand data comes from ~/gesture_bridge/pi_bridge.py (SSE on :8765). Motion comes from
~/sim/motion.py: the same quintic, velocity-blended moves as gesture_arm.py.

Runs as a small service with an HTTP control API on :8766, used by the gesture panel in the
twin page (Mac: python3 sim/twin_server.py, http://127.0.0.1:8090/twin.html). The arm pose is
published on TCP :8002 like motion.py, so the same page shows the arm live. The servo port is
only opened after "start", and released again after "stop", so other programs can use the arm
meanwhile.

    cd ~/lelamp_runtime
    nohup .venv/bin/python -u ~/gesture_bridge/gesture_position.py > ~/gesture_bridge/position.log 2>&1 &
    .venv/bin/python ~/gesture_bridge/gesture_position.py --autostart --backend sim   # dry run

API (JSON):
    GET  /api/state                      state, params, hand, joints, log
    POST /api/start   {"backend": "real"|"sim"}
    POST /api/pause | /api/resume | /api/home | /api/stop
    POST /api/params  {"speed": 2.0, "smooth": 0.6, ...}   (see DEFAULTS)
"""
import argparse
import collections
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "/home/pi/sim")
from kinematics import JOINTS, Lamp  # noqa: E402
from motion import REST, Motion  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "gesture_position.json")
RAW_MAX = 65535
POS_RE = re.compile(r"^X:\s*(\d+)\s+Y:\s*(\d+)\s+Z:\s*(\d+)")

# Head offset from the reference head position, lamp frame (mm; lamp faces -X, +Y = lamp's left,
# Z up). Board X (long side) -> lamp Y, board Y (short side) -> lamp X, hand height -> lamp Z.
# Measured on the Pi: inside these ranges IK reaches the point within 1 mm; above Z +100 the
# joints hit the soft limits and the error grows to 10-17 mm.
OFF_X = (-80.0, 80.0)      # board Y 0 -> 65535: head moves forward (towards -X) -> back
OFF_Y = (150.0, -150.0)    # board X 0 -> 65535: head moves left -> right
OFF_Z = (-120.0, 100.0)    # hand low -> high
DEADBAND = 3.0             # mm, smaller target changes are not re-planned
POSE_PORT = 8004           # armed mode: line-JSON target stream for main_agent.py

# Tunable from the gesture panel. Speed and acceleration limits are NOT here: they come from the
# control panel's motion settings (motion.S, ~/.config/lelamp/motion.json), shared by every mode.
DEFAULTS = {"smooth": 0.6, "rate": 12.0, "hold": 1.5, "beam": 30.0,
            "mirror": False, "flip_y": False}
LIMITS = {"smooth": (0.05, 1.0), "rate": (2.0, 20.0), "hold": (0.3, 10.0),
          "beam": (0.0, 300.0)}


def lerp(r, a, b):
    return a + (b - a) * min(1.0, max(0.0, r))


def hand_to_offset(rx, ry, rz, mirror, flip_y):
    u, v, w = rx / RAW_MAX, ry / RAW_MAX, rz / RAW_MAX
    if mirror:
        u = 1.0 - u
    if flip_y:
        v = 1.0 - v
    return [lerp(v, *OFF_X), lerp(u, *OFF_Y), lerp(w, *OFF_Z)]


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


class PosePub:
    """Line-JSON stream of the gesture target on its own port.

    Used by parallel mode: this process only computes *where the head should go* and main_agent.py
    drives the arm (it owns the servo port), so gesture following and voice run at the same time.
    Each client gets one JSON object per line: {"t", "hand", "pos", "raw"}.
    """

    def __init__(self, port=POSE_PORT):
        self.port = port
        self.clients = set()
        self.lock = threading.Lock()
        self.running = True
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # A socket left over by a just-stopped process can make bind fail for a moment; retry
        # briefly instead of leaving the mode unusable until someone restarts the service.
        deadline = time.monotonic() + 3.0
        while True:
            try:
                self.sock.bind(("0.0.0.0", port))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    self.sock.close()
                    raise
                time.sleep(0.2)
        self.sock.listen(4)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while self.running:
            try:
                c, addr = self.sock.accept()
            except OSError:
                return
            with self.lock:
                self.clients.add(c)
            print(f"pose client +{addr[0]}", flush=True)

    def send(self, obj):
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode()
        with self.lock:
            targets = list(self.clients)
        for c in targets:
            try:
                c.sendall(line)
            except OSError:
                with self.lock:
                    self.clients.discard(c)
                try:
                    c.close()
                except OSError:
                    pass

    def close(self):
        self.running = False
        try:
            self.sock.close()
        except OSError:
            pass
        with self.lock:
            for c in self.clients:
                try:
                    c.close()
                except OSError:
                    pass
            self.clients.clear()

def load_params():
    p = dict(DEFAULTS)
    try:
        p.update({k: v for k, v in json.load(open(CONFIG)).items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return p


class TwinPublisher:
    """motion.Publisher with close(): same JSON lines on TCP, so sim/twin_server.py and the twin
    page show the arm. Bound only while the arm runs, because main_lamp.py uses the same port."""

    def __init__(self, port):
        self.clients, self.lock = [], threading.Lock()
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port))
        self.srv.listen(4)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                self.clients.append(c)

    def send(self, msg):
        line = (json.dumps(msg) + "\n").encode()
        with self.lock:
            for c in list(self.clients):
                try:
                    c.sendall(line)
                except OSError:
                    self.clients.remove(c)

    def close(self):
        with self.lock:
            for c in self.clients:
                c.close()
            self.clients.clear()
        try:
            self.srv.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.srv.close()


class Controller:
    """States: off (servo port closed) -> starting -> running <-> paused -> stopping -> off.
    error = start failed; the port is closed again."""

    def __init__(self, url, publish_port=8002):
        self.url = url
        self.publish_port = publish_port
        self.pub = None
        self.p = load_params()
        self.m = None
        self.backend = "real"
        self.state = "off"
        self.error = ""
        self.log = collections.deque(maxlen=40)
        self.lock = threading.RLock()
        self.hand = {"off": None, "raw": None, "seen": 0.0}
        self.centre = self.beam = None
        self.sent = None
        self.at_home = True
        self.updates = 0
        self.reach_err = 0.0
        # armed: compute the target only, publish it, never open the servo port (parallel mode)
        self.pose_pub = None
        self.target = None
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()

    def say(self, msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)
        self.log.append([time.time(), msg])

    # ---- hand input
    def _reader(self):
        for line in lines(self.url):
            p = POS_RE.match(line)
            if not p:
                continue
            raw = list(map(int, p.groups()))
            with self.lock:
                o = hand_to_offset(*raw, self.p["mirror"], self.p["flip_y"])
                old, k = self.hand["off"], self.p["smooth"]
                self.hand = {"off": o if old is None else [x + (n - x) * k for x, n in zip(old, o)],
                             "raw": raw, "seen": time.monotonic()}

    # ---- follow loop
    def _move_head(self, m, pos, tempo):
        """Like Motion.look(), but the IK goal is the head position. Solved on the motion job
        thread from the reference posture, then blended in from the current velocity."""
        beam, w_dir = self.beam, self.p["beam"]

        def job():
            q, info = m.kin.ik(pos=pos, beam=beam, q0=m.ref, w_dir=w_dir, w_rest=0.02)
            self.reach_err = info["pos_err_mm"]
            m.look_at = [round(v) for v in pos]     # twin page draws it as the target marker
            if self.reach_err > 10:
                self.say(f"够不到目标点，差 {self.reach_err:.0f} mm")
            m._push(q, None, "head", replace=True, tempo=tempo)
        m.jobs.put(job)

    def _loop(self):
        while True:
            with self.lock:
                rate = self.p["rate"]
                armed = self.state == "armed"
            # armed mode only publishes the target; the follower needs a fresher stream than the
            # old IK planner did (main_agent chases it at 50 Hz).
            time.sleep(1.0 / (max(rate, 25.0) if armed else rate))
            with self.lock:
                m, state = self.m, self.state
                off, seen = self.hand["off"], self.hand["seen"]
                tempo, hold = 1.0, self.p["hold"]
                raw = self.hand["raw"]
            if state == "armed":
                # Parallel mode: publish the target and let main_agent.py move the head.
                now = time.monotonic()
                present = bool(off) and now - seen < hold
                pos = [c + d for c, d in zip(self.centre, off)] if present else None
                with self.lock:
                    self.target = pos
                if self.pose_pub:
                    self.pose_pub.send({"t": round(now, 3), "hand": present,
                                        "pos": [round(v, 1) for v in pos] if pos else None,
                                        "raw": raw})
                self.updates += 1 if present else 0
                continue
            if m is None or state != "running":
                continue
            now = time.monotonic()
            if off and now - seen < hold:
                pos = [c + d for c, d in zip(self.centre, off)]
                if self.sent and math.dist(pos, self.sent) < DEADBAND:
                    continue
                if m.jobs.unfinished_tasks == 0:        # IK takes 10-30 ms; skip if behind
                    self._move_head(m, pos, tempo)
                    self.sent, self.at_home = pos, False
                    self.updates += 1
            elif not self.at_home:
                with self.lock:
                    self.hand["off"] = None
                m.look_at = None
                m.home(now=True, tempo=tempo)
                self.sent, self.at_home = None, True
                self.say("手离开，回到参考姿态")

    # ---- commands (return immediately; slow work runs in a thread)
    def start(self, backend="real"):
        with self.lock:
            if self.state not in ("off", "error"):
                return False, f"当前状态是 {self.state}，不能启动"
            self.state, self.error, self.backend = "starting", "", backend
        threading.Thread(target=self._start, args=(backend,), daemon=True).start()
        return True, ""

    def _start(self, backend):
        self.say(f"启动（{'真机' if backend == 'real' else '模拟'}），上力矩并升到参考姿态…")
        m = None
        try:
            m = Motion(backend, publish_port=None)
            if self.publish_port:
                try:
                    self.pub = m.pub = TwinPublisher(self.publish_port)
                except OSError as e:
                    self.say(f"孪生页面端口 {self.publish_port} 被占用，不发布姿态：{e}")
            self.centre, self.beam = m.kin.fk(m.ref)
            m.wake()
            m.wait()
        except Exception as e:
            self.say(f"启动失败：{e}")
            if m:
                self._close(m)
            with self.lock:
                self.state, self.error = "error", str(e)
            return
        with self.lock:
            self.m, self.sent, self.at_home, self.state = m, None, True, "running"
        self.say("开始跟随")

    def pause(self):
        with self.lock:
            if self.state != "running":
                return False, "没有在跟随"
            self.state = "paused"
            self.m.stop()
        self.say("暂停：灯臂停在当前位置，保持力矩")
        return True, ""

    def resume(self):
        with self.lock:
            if self.state != "paused":
                return False, "没有暂停"
            self.sent, self.state = None, "running"
        self.say("继续跟随")
        return True, ""

    def home(self):
        with self.lock:
            if self.state not in ("running", "paused"):
                return False, "灯臂没有启动"
            self.m.look_at = None
            self.m.home(now=True, tempo=1.0)
            self.sent, self.at_home = None, True
        self.say("回到参考姿态")
        return True, ""

    def stop(self, block=False):
        with self.lock:
            if self.state not in ("running", "paused"):
                return False, "灯臂没有启动"
            self.state = "stopping"
            m = self.m
        t = threading.Thread(target=self._stop, args=(m,), daemon=True)
        t.start()
        if block:
            t.join()
        return True, ""

    def _stop(self, m):
        self.say("停止：慢慢回到 REST 姿态后卸力矩…")
        try:
            m._push(REST, label="park", replace=True, tempo=1.8)
            m.wait()
            time.sleep(1.0)
            m.torque = False
            self._retry(lambda: m.bus.set_torque(False), "卸力矩")
        finally:
            self._close(m)
            with self.lock:
                self.m, self.state = None, "off"
        self.say("已卸力矩，舵机串口已释放")

    def _retry(self, fn, what, tries=5):
        # the servo bus occasionally answers with a corrupt status packet; one retry fixes it
        for i in range(tries):
            try:
                return fn()
            except Exception as e:
                if i == tries - 1:
                    self.say(f"{what}失败：{e}")
                time.sleep(0.05)

    def _close(self, m):
        m.running = False
        time.sleep(0.1)                 # let the 30 Hz loop finish its last write
        self._retry(m.bus.close, "关闭舵机串口")
        if self.pub:
            self.pub.close()
            self.pub = None

    def arm(self, on=True, port=POSE_PORT):
        """Parallel mode: compute the hand target and publish it, without touching the servo port.

        main_agent.py keeps the port and runs the IK chase (Motion.track_head), so voice and
        gesture work at the same time instead of taking turns.
        """
        with self.lock:
            if on:
                if self.state in ("starting", "running", "paused", "stopping"):
                    return False, f"灯臂正被本程序占用（{self.state}），先停掉"
                if self.state == "armed":
                    return True, ""
                kin = Lamp()
                ref = {j: kin.c[j]["zero"] for j in JOINTS}
                self.centre, self.beam = kin.fk(ref)
                self.state, self.error = "armed", ""
                self.target, self.at_home = None, True
        if self.pose_pub is None:
            try:
                self.pose_pub = PosePub(port)
            except OSError as e:
                with self.lock:
                    self.state, self.error = "off", f"目标流端口 {port} 打开失败：{e}"
                return False, self.error
        self.say(f"进入并行手势模式：只算目标点，姿态流在 :{port}")
        return True, ""

    def disarm(self):
        with self.lock:
            if self.state != "armed":
                return True, ""
            self.state = "off"
            pub, self.pose_pub = self.pose_pub, None
            self.target = None
        if pub:
            pub.send({"t": time.time(), "hand": False, "pos": None, "raw": None})
            pub.close()
        self.say("退出手势模式")
        return True, ""

    def set_params(self, upd):
        with self.lock:
            for k, v in upd.items():
                if k not in DEFAULTS:
                    continue
                if isinstance(DEFAULTS[k], bool):
                    self.p[k] = bool(v)
                else:
                    lo, hi = LIMITS[k]
                    self.p[k] = min(hi, max(lo, float(v)))
            if "mirror" in upd or "flip_y" in upd:
                self.hand["off"] = None
            p = dict(self.p)
        with open(CONFIG, "w") as f:
            json.dump(p, f, indent=1)
        return True, ""

    def snapshot(self):
        with self.lock:
            m, now = self.m, time.monotonic()
            off, seen = self.hand["off"], self.hand["seen"]
            present = bool(off) and now - seen < self.p["hold"]
            return {
                "state": self.state, "backend": self.backend, "error": self.error,
                "params": self.p, "defaults": DEFAULTS, "limits": LIMITS,
                "hand": {"present": present, "age": round(now - seen, 2) if seen else None,
                         "raw": self.hand["raw"], "offset": [round(v) for v in off] if off else None},
                "target": [round(v, 1) for v in self.target] if self.target else None,
                "joints": {j: round(v, 1) for j, v in m.meas.items()} if m else None,
                "reach_err": round(self.reach_err, 1), "updates": self.updates,
                "log": list(self.log)[-12:],
            }


class Api(BaseHTTPRequestHandler):
    ctl = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/state":
            return self._send(200, self.ctl.snapshot())
        self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except ValueError as e:
            return self._send(400, {"ok": False, "error": str(e)})
        c = self.ctl
        actions = {
            "/api/start": lambda: c.start("sim" if body.get("backend") == "sim" else "real"),
            "/api/pause": c.pause, "/api/resume": c.resume,
            "/api/home": c.home, "/api/stop": c.stop,
            "/api/arm": lambda: c.arm(True, int(body.get("port") or POSE_PORT)),
            "/api/disarm": c.disarm,
            "/api/params": lambda: c.set_params(body),
        }
        if path not in actions:
            return self._send(404, {"ok": False, "error": "not found"})
        try:
            ok, err = actions[path]()
        except (TypeError, ValueError) as e:
            ok, err = False, str(e)
        self._send(200 if ok else 409, {"ok": ok, "error": err, "state": c.snapshot()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765/events", help="pi_bridge SSE")
    ap.add_argument("--port", type=int, default=8766, help="HTTP control API port")
    ap.add_argument("--publish", type=int, default=8002,
                    help="TCP port for the twin page (sim/twin_server.py); 0 = off")
    ap.add_argument("--autostart", action="store_true", help="start following right away")
    ap.add_argument("--backend", choices=["sim", "real"], default="real", help="for --autostart")
    ap.add_argument("--pose-port", type=int, default=POSE_PORT,
                    help="line-JSON target stream used by main_agent.py in parallel mode")
    ap.add_argument("--arm", action="store_true", help="come up in armed (parallel) mode")
    a = ap.parse_args()

    ctl = Controller(a.url, a.publish)
    Api.ctl = ctl
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Api)
    srv.daemon_threads = True
    ctl.say(f"控制接口 http://0.0.0.0:{a.port}/api/state")
    if a.arm:
        ok, err = ctl.arm(True, a.pose_port)
        if not ok:
            ctl.say(f"armed 模式没起来：{err}")
    if a.autostart:
        ctl.start(a.backend)

    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        while ctl.state == "starting":
            time.sleep(0.1)
        ctl.stop(block=True)
        while ctl.state == "stopping":       # a stop requested from the web panel
            time.sleep(0.1)


if __name__ == "__main__":
    main()
