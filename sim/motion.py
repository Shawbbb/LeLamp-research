"""Coordinate-based motion for LeLamp: primitives -> smooth joint trajectory -> servos.

Instead of replaying recorded CSVs, every motion is generated from the calibrated
twin (kinematics.py): "look at a point", "nod", "shake", "tilt", ... with
parameters. A 30 Hz loop blends towards the current keyframe with a min-jerk
profile and per-joint speed / acceleration limits, so commands can arrive at any time (e.g.
while the LLM is still streaming text) and a new command smoothly replaces the
old one. `stop()` freezes in place; `park()` moves slowly to a pose that stays
put without torque before switching torque off.

Every tick the commanded pose and the plan are published on TCP :8002 in the
same format as twin_node.py, so twin_server.py / web/twin.html show it live.

Backends:
  sim   : no hardware, the "measured" pose is the commanded pose (Mac preview)
  real  : FeetechMotorsBus on /dev/ttyACM0 (Pi, lelamp_runtime venv)

  python3 motion.py --backend sim demo        # Mac, watch twin.html
  .venv/bin/python ~/sim/motion.py --backend real demo   # Pi
"""

import argparse
import json
import math
import os
import queue
import socket
import threading
import time

from kinematics import JOINTS, SAFE, Lamp

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 50
# Per-joint limits for generated motion (RANGE_M100_100 units). The shoulder and elbow carry the
# whole arm, so they get lower speed / acceleration than the light wrist joints.
VMAX = {"base_yaw": 35.0, "base_pitch": 22.0, "elbow_pitch": 26.0, "wrist_roll": 40.0, "wrist_pitch": 40.0}
AMAX = {"base_yaw": 60.0, "base_pitch": 35.0, "elbow_pitch": 40.0, "wrist_roll": 80.0, "wrist_pitch": 80.0}
MIN_DUR = 0.6          # s, even tiny moves take this long so they never look twitchy
TRACK_KP = 6.0         # track(): 1/s, how hard the speed follows the remaining error

# Global tuning shared by every program that drives the arm (agent, gesture follow, demos). The web
# control panel writes SETTINGS_FILE; the motion loop re-reads it when it changes, so new limits
# apply within a second. key: (default, min, max, label, help)
SETTINGS_FILE = os.getenv("LAMP_MOTION_FILE", "/home/pi/.config/lelamp/motion.json")
SETTINGS_SPEC = {
    "speed": (1.6, 0.3, 4.0, "最大速度", "关节速度上限的倍数，1 = 最初的保守值"),
    "accel": (1.8, 0.3, 5.0, "最大加速度", "关节加速度上限的倍数，越大起停越干脆"),
    "track": (1.4, 0.5, 3.0, "跟随速度", "跟随物体时在上面两个上限之上再乘的倍数"),
    "float": (1.0, 0.0, 2.0, "浮动幅度", "空闲时轻轻浮动的幅度，0 = 完全静止"),
    "life": (1.0, 0.0, 3.0, "自主小动作", "对话空闲时自己换个姿势、四处看看的频率，0 = 关闭"),
}
S = {k: v[0] for k, v in SETTINGS_SPEC.items()}
_settings_mtime = None


def clean_settings(d):
    out = {}
    for k, v in (d or {}).items():
        if k in SETTINGS_SPEC:
            lo, hi = SETTINGS_SPEC[k][1:3]
            out[k] = round(min(hi, max(lo, float(v))), 3)
    return out


def load_settings(force=False):
    """Refresh S from SETTINGS_FILE if it changed. Cheap enough to call every second."""
    global _settings_mtime
    try:
        mt = os.path.getmtime(SETTINGS_FILE)
    except OSError:
        return S
    if force or mt != _settings_mtime:
        _settings_mtime = mt
        try:
            with open(SETTINGS_FILE) as f:
                S.update(clean_settings(json.load(f)))
        except (OSError, ValueError, TypeError):
            pass
    return S


def save_settings(upd):
    new = {**S, **clean_settings(upd)}
    os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(new, f, indent=1)
    os.replace(tmp, SETTINGS_FILE)
    S.update(new)
    return dict(S)


def vmax(j):
    return VMAX[j] * S["speed"]


def amax(j):
    return AMAX[j] * S["accel"]


def min_dur():
    return MIN_DUR / max(1.0, S["speed"]) ** 0.5
# Measured steady-state sag under gravity (actual - goal, units) on base_pitch / elbow_pitch.
GRAVITY_COMP = {"base_pitch": -2.0, "elbow_pitch": -1.5}
# Pose that stays put with torque off (measured: <2 units drift).
REST = {"base_yaw": 0.5, "base_pitch": -30.0, "elbow_pitch": 98.0, "wrist_roll": -0.3, "wrist_pitch": 2.0}
# Relaxed awake pose, first frame of the recorded idle.csv: arm leans back, head looks out to the
# front-left a little below horizontal.
IDLE = {"base_yaw": 29.1, "base_pitch": -44.7, "elbow_pitch": 82.8, "wrist_roll": 5.4, "wrist_pitch": 3.1}
# The awake default keeps that relaxed arm but aims the beam down at the table in front-left,
# not at the user's face (Motion.idle_pose() solves it with IK once).
IDLE_LOOK = [-330.0, 150.0, 0.0]

# Idle float: while nothing is planned the head drifts along a smooth random curve in space. Every
# FLOAT_KNOT_S a new control point is drawn: head position and the point the beam looks at, each
# moved a little at random around the home pose. IK turns each control point into joint offsets,
# and a uniform cubic B-spline through them (a chain of cubic Bezier pieces with continuous
# velocity and acceleration) gives the offset at any instant, so position and beam direction
# glide continuously instead of following separate per-joint wiggles.
FLOAT_KNOT_S = 2.0                 # s between control points
FLOAT_POS_MM = (16.0, 22.0, 12.0)  # max random head offset x, y, z (at float = 1)
FLOAT_LOOK_MM = (60.0, 150.0, 70.0)  # max random offset of the look point, 500 mm ahead
FLOAT_LOOK_AHEAD = 500.0
FLOAT_MAX_UNITS = 8.0              # safety cap per joint
FLOAT_DELAY = 0.8      # s still before the float fades in
FLOAT_RISE = 2.0       # s to fade in

# Named places in the lamp frame (mm, base centre on the table, Z up, lamp faces -X).
PLACES = {
    "user": [-650, 0, 380],        # someone sitting in front of the lamp
    "table": [-300, 0, 0],
    "left": [-250, 250, 0],
    "right": [-250, -250, 0],
    "up": [-250, 0, 900],
    "down": [-150, 0, 0],
}


def _quintic_coeffs(p0, v0, p1, T):
    """p(t) = sum c_i t^i with p(0)=p0, p'(0)=v0, p''(0)=0, p(T)=p1, p'(T)=p''(T)=0."""
    D = p1 - p0 - v0 * T          # remaining distance after coasting at v0
    E = v0
    c3 = (10 * D) / T ** 3 + (4 * E) / T ** 2
    c4 = (-15 * D) / T ** 4 + (-7 * E) / T ** 3
    c5 = (6 * D) / T ** 5 + (3 * E) / T ** 4
    return (p0, v0, 0.0, c3, c4, c5)


def adaptive_duration(start, goal, v0=None, tempo=1.0):
    """Shortest time that keeps every joint inside VMAX / AMAX on a min-jerk profile.

    Min-jerk over distance d in time T peaks at 1.875 d/T speed and 5.77 d/T^2 acceleration,
    so T = max(1.875 d / vmax, sqrt(5.77 d / amax)). Short moves are dominated by the
    acceleration term (sqrt), long moves by the speed term (linear), which gives slow
    starts/stops for big moves without making small ones sluggish. tempo > 1 is slower.
    """
    T = min_dur()
    for j in JOINTS:
        d = abs(goal[j] - start[j])
        if v0:
            d += abs(v0[j]) * 0.3      # braking an existing motion needs extra time
        T = max(T, 1.875 * d / vmax(j), math.sqrt(5.77 * d / amax(j)))
    return T * tempo


class Segment:
    """Point-to-point move with a quintic profile. Starts with the current velocity v0, so
    redirecting a motion mid-way bends the path smoothly instead of stopping and restarting."""

    def __init__(self, start, goal, dur, label="", v0=None, tempo=1.0):
        self.start, self.goal, self.label = dict(start), dict(goal), label
        v0 = v0 or {}
        dur = max(dur, 1 / FPS)
        # With a starting velocity the profile is no longer symmetric, so check the real peaks and
        # stretch the duration until every joint is inside VMAX / AMAX (scaled by tempo).
        for _ in range(40):
            self.dur = dur
            self.c = {j: _quintic_coeffs(start[j], v0.get(j, 0.0), goal[j], dur) for j in JOINTS}
            if self._within(tempo):
                break
            dur *= 1.12

    def _within(self, tempo):
        for i in range(21):
            t = self.dur * i / 20
            for j in JOINTS:
                c = self.c[j]
                v = c[1] + 2 * c[2] * t + 3 * c[3] * t ** 2 + 4 * c[4] * t ** 3 + 5 * c[5] * t ** 4
                a = 2 * c[2] + 6 * c[3] * t + 12 * c[4] * t ** 2 + 20 * c[5] * t ** 3
                # the start velocity itself may exceed a slower tempo's limit; only ask not to speed up
                vlim = max(vmax(j) / tempo, abs(c[1]) * 1.001)
                if abs(v) > vlim or abs(a) > amax(j) / tempo:
                    return False
        return True

    def at(self, t):
        t = min(max(t, 0.0), self.dur)
        return {j: sum(c * t ** i for i, c in enumerate(self.c[j])) for j in JOINTS}

    def vel(self, t):
        if t >= self.dur:
            return {j: 0.0 for j in JOINTS}
        t = max(t, 0.0)
        return {j: sum(i * c * t ** (i - 1) for i, c in enumerate(self.c[j]) if i) for j in JOINTS}


class Oscillate:
    """Continuous swing around `base` (nod, shake, bounce): amplitude fades in and out with a
    smooth envelope, so the joint never stops between swings. `amps` maps joint -> amplitude."""

    def __init__(self, base, amps, n, period, label=""):
        self.base, self.amps, self.n, self.period, self.label = dict(base), amps, n, period, label
        self.dur = n * period
        self.goal = dict(base)

    def _env(self, t):
        ramp = min(self.period * 0.75, self.dur / 2)
        e = min(1.0, t / ramp, (self.dur - t) / ramp)
        e = max(0.0, e)
        return e * e * (3 - 2 * e)

    def at(self, t):
        t = min(max(t, 0.0), self.dur)
        w = math.sin(2 * math.pi * t / self.period) * self._env(t)
        return {j: self.base[j] + self.amps.get(j, 0.0) * w for j in JOINTS}

    def vel(self, t, h=1e-3):
        a, b = self.at(t - h), self.at(t + h)
        return {j: (b[j] - a[j]) / (2 * h) for j in JOINTS}


class FloatPath:
    """Endless smooth random path of joint offsets around a base pose (see FLOAT_KNOT_S).
    A planner thread keeps a few control points ready ahead of time (IK is ~20-40 ms on the Pi),
    the 50 Hz loop only evaluates the spline."""

    def __init__(self, kin, base_fn, seed=None):
        import random
        self.kin, self.base_fn = kin, base_fn
        self.rng = random.Random(seed)
        self.t0 = time.monotonic()
        self.first = -1                     # index of pts[0]; three zero points = start at rest
        self.pts = [{j: 0.0 for j in JOINTS} for _ in range(3)]
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._planner, daemon=True).start()

    def _wander(self):
        """Next control point of a smooth random walk in space (unit-free, |w| <= 1 per axis).

        Independent random points every knot made a regular, metronome-like drift. Here the head
        and the look point each carry a velocity that changes a little per knot (a damped random
        walk), so the path sweeps in long arcs; sometimes the look point jumps to a new spot
        (attention shift), and sometimes a point is repeated, which makes the spline slow down and
        rest there for a moment."""
        r = self.rng
        st = getattr(self, "_st", None)
        if st is None:
            st = self._st = {"p": [0.0] * 3, "vp": [0.0] * 3, "l": [0.0] * 3, "vl": [0.0] * 3, "last": None}
        if st["last"] is not None and r.random() < 0.22:
            return st["last"]                                    # pause
        for k, v, damp, kick in (("p", "vp", 0.75, 0.28), ("l", "vl", 0.7, 0.32)):
            for i in range(3):
                st[v][i] = damp * st[v][i] + r.gauss(0, kick) - 0.25 * st[k][i]
                st[k][i] = max(-1.0, min(1.0, st[k][i] + st[v][i]))
        if r.random() < 0.15:                                    # attention shift
            st["l"] = [r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-0.7, 0.7)]
            st["vl"] = [0.0] * 3
        st["last"] = (list(st["p"]), list(st["l"]))
        return st["last"]

    def _sample(self):
        base = self.base_fn()
        p0, d0 = self.kin.fk(base)
        look0 = [p + FLOAT_LOOK_AHEAD * d for p, d in zip(p0, d0)]
        wp, wl = self._wander()
        pos = [p0[i] + wp[i] * FLOAT_POS_MM[i] for i in range(3)]
        look = [look0[i] + wl[i] * FLOAT_LOOK_MM[i] for i in range(3)]
        q, _ = self.kin.ik(pos=pos, look_at=look, q0=base, w_pos=1.0, w_dir=300.0, w_rest=0.0,
                           step=2.0, iters=120)
        return {j: max(-FLOAT_MAX_UNITS, min(FLOAT_MAX_UNITS, q[j] - base[j])) for j in JOINTS}

    def _planner(self):
        while self.running:
            now_i = int((time.monotonic() - self.t0) / FLOAT_KNOT_S)
            with self.lock:
                have = self.first + len(self.pts) - 1
                drop = now_i - 2 - self.first
                if drop > 0:                  # keep a couple of past points for the basis
                    del self.pts[:drop]
                    self.first += drop
            if have < now_i + 5:
                try:
                    p = self._sample()
                except Exception as e:      # never let the planner die
                    print("float planner:", e, flush=True)
                    p = {j: 0.0 for j in JOINTS}
                with self.lock:
                    self.pts.append(p)
                continue
            time.sleep(0.2)

    def at(self, t):
        """(offset, velocity) in units and units/s at monotonic time t."""
        u = (t - self.t0) / FLOAT_KNOT_S
        i = int(math.floor(u))
        s = u - i
        with self.lock:
            n = len(self.pts)
            # planner behind (should not happen): hold on to the newest points instead of jumping
            P = [self.pts[max(0, min(n - 1, i - 1 + k - self.first))] for k in range(4)]
        s2, s3 = s * s, s * s * s
        b = ((1 - s) ** 3 / 6, (3 * s3 - 6 * s2 + 4) / 6, (-3 * s3 + 3 * s2 + 3 * s + 1) / 6, s3 / 6)
        db = (-(1 - s) ** 2 / 2, (3 * s2 - 4 * s) / 2, (-3 * s2 + 2 * s + 1) / 2, s2 / 2)
        off = {j: sum(b[k] * P[k][j] for k in range(4)) for j in JOINTS}
        vel = {j: sum(db[k] * P[k][j] for k in range(4)) / FLOAT_KNOT_S for j in JOINTS}
        return off, vel


def _clamp(q):
    return {j: max(SAFE[j][0], min(SAFE[j][1], q[j])) for j in JOINTS}


def safe_period(amps, period):
    """Stretch the swing period until peak speed (2*pi*A/P) and peak acceleration
    ((2*pi/P)^2 * A, plus margin for the envelope) fit VMAX / AMAX."""
    for j, a in amps.items():
        period = max(period, 2 * math.pi * abs(a) / vmax(j),
                     2 * math.pi * math.sqrt(1.3 * abs(a) / amax(j)))
    return period


# ---------------------------------------------------------------- backends
class SimBus:
    def __init__(self, start):
        self.q = dict(start)
        self.torque = False

    def read(self):
        return dict(self.q)

    def write(self, q):
        if self.torque:
            self.q = dict(q)

    def set_torque(self, on):
        self.torque = on

    def close(self):
        pass


class RealBus:
    CALIB = "/home/pi/.cache/huggingface/lerobot/calibration/robots/lelamp_follower/lelamp.json"

    def __init__(self, port="/dev/ttyACM0"):
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
        cal = json.load(open(self.CALIB))
        self.bus = FeetechMotorsBus(
            port=port,
            motors={j: Motor(cal[j]["id"], "sts3215", MotorNormMode.RANGE_M100_100) for j in JOINTS},
            calibration={j: MotorCalibration(**cal[j]) for j in JOINTS})
        self.bus.connect()
        # The control loop reads/writes from its own thread while torque changes come from others;
        # the serial port handler is not thread-safe ("Port is in use!"), so serialize everything.
        self.io = threading.RLock()
        self.last = self.read()

    def read(self):
        for _ in range(4):
            try:
                with self.io:
                    self.last = self.bus.sync_read("Present_Position")
                return dict(self.last)
            except Exception:
                time.sleep(0.01)
        return dict(self.last)

    def write(self, q):
        cmd = {j: q[j] + GRAVITY_COMP.get(j, 0.0) for j in JOINTS}
        for _ in range(3):
            try:
                with self.io:
                    self.bus.sync_write("Goal_Position", cmd)
                return
            except Exception:
                time.sleep(0.01)

    def set_torque(self, on):
        if on:
            self.write(self.read())
        for k in range(4):
            try:
                with self.io:
                    if on:
                        self.bus.enable_torque(num_retry=2)
                    else:
                        self.bus.disable_torque(num_retry=2)
                return
            except ConnectionError:
                if k == 3:
                    raise
                time.sleep(0.05)

    def close(self):
        with self.io:
            self.bus.disconnect(disable_torque=True)


# ---------------------------------------------------------------- twin link
class Publisher:
    """Same line format as twin_node.py, plus the plan and current label."""

    def __init__(self, port=8002):
        self.clients, self.lock = [], threading.Lock()
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port))
        srv.listen(4)
        threading.Thread(target=self._accept, args=(srv,), daemon=True).start()

    def _accept(self, srv):
        while True:
            c, _ = srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            c.settimeout(0.5)          # a stalled viewer must never block the 30 Hz loop
            with self.lock:
                self.clients.append(c)

    def send(self, msg):
        """One JSON line to every client. Thread-safe: pose ticks, camera frames and agent log
        lines come from different threads and must not interleave."""
        line = (json.dumps(msg, ensure_ascii=False) + "\n").encode()
        with self.lock:
            for c in list(self.clients):
                try:
                    c.sendall(line)
                except OSError:
                    self.clients.remove(c)


# ---------------------------------------------------------------- engine
class Motion:
    """Thread-safe motion engine. All public methods return immediately.

    Queue items are ("move", goal, min_dur, tempo, label) or ("osc", amps, n, period, label).
    Move durations are chosen when the move starts, from the real start pose and velocity
    (adaptive_duration), so the same command is slower when the arm has further to go.
    `tempo` scales a move: 1 = normal, 1.5 = calm, 0.8 = lively (never beyond VMAX/AMAX).
    """

    def __init__(self, backend="sim", publish_port=8002, tempo=1.0):
        self.kin = Lamp()
        self.ref = {j: self.kin.c[j]["zero"] for j in JOINTS}
        self.backend = backend
        self.bus = SimBus(REST) if backend == "sim" else RealBus()
        self.pub = Publisher(publish_port) if publish_port else None
        self.tempo = tempo
        self.cmd = self.bus.read()
        self.meas = dict(self.cmd)         # last measured position (also while torque is off)
        self.seg = None
        self.seg_t0 = 0.0
        self.queue = []
        self.look_at = None
        self.label = ""
        self.lock = threading.RLock()
        self._preempt = False
        self.track_goal = None             # set by track(): continuous follow of a moving goal
        self.tvel = {j: 0.0 for j in JOINTS}
        self.jobs = queue.Queue()          # IK requests, solved off the 30 Hz thread
        self.home_pose = self.ref          # home() goes here; the agent uses IDLE
        self.float_on = False              # drift gently while idle (see FLOAT)
        self.float_r = 0.0                 # 0..1 fade of the float (smoothstep applied)
        self.float_still = time.monotonic()
        self.float_path = FloatPath(self.kin, lambda: self.home_pose)
        load_settings(force=True)
        self.running = True
        self.torque = False
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._solver, daemon=True).start()

    # ---- low level (call with self.lock held)
    def _vel_now(self):
        if not self.seg:
            return {j: 0.0 for j in JOINTS}
        return self.seg.vel(time.monotonic() - self.seg_t0)

    def _plan_from(self):
        """Pose the next queued move starts from (None = not known until the arm gets there)."""
        for item in reversed(self.queue):
            if item[0] == "move":
                return item[1]
            if item[0] == "brake":
                return None
        return self.seg.goal if self.seg else self.cmd

    def _float_at(self, t):
        r = self.float_r
        a = S["float"] * r * r * (3 - 2 * r)
        off, vel = self.float_path.at(t)
        return {j: a * off[j] for j in JOINTS}, {j: a * vel[j] for j in JOINTS}

    def _bake_float(self, t, v0):
        """Fold the current float offset into cmd before planned motion takes over, so the new
        move starts exactly where the arm is and with its drift velocity."""
        if self.float_r > 0:
            off, vel = self._float_at(t)
            self.cmd = _clamp({j: self.cmd[j] + off[j] for j in JOINTS})
            v0 = {j: (v0 or {}).get(j, 0.0) + vel[j] for j in JOINTS}
            self.float_r = 0.0
        self.float_still = t
        return v0

    def _interrupt(self):
        """Drop the queue. The running segment keeps going until the next item starts, which then
        takes over its exact position and velocity (no frame where the arm freezes)."""
        self.queue.clear()
        self._preempt = self.seg is not None
        self.track_goal = None

    def _push(self, goal, dur=None, label="", replace=False, tempo=None):
        with self.lock:
            if replace:
                self._interrupt()
            goal = _clamp({**(self._plan_from() or self.cmd), **goal})
            self.queue.append(("move", goal, dur or 0.0, tempo or self.tempo, label))

    def _push_osc(self, amps, n, period, label, replace=False, tempo=None):
        """Swing around wherever the arm is when the swing starts (after braking if moving)."""
        self.jobs.put(lambda: self._push_osc_now(amps, n, period, label, replace, tempo))

    def _push_osc_now(self, amps, n, period, label, replace, tempo):
        with self.lock:
            if replace:
                self._interrupt()
                self.queue.append(("brake", "brake"))
            self.queue.append(("osc", dict(amps), n, period * (tempo or self.tempo), label))

    def _start_next(self, t0, v0):
        item = self.queue.pop(0)
        moving = v0 and any(abs(x) > 1.0 for x in v0.values())
        if item[0] == "brake" or (item[0] == "osc" and moving):
            if item[0] == "osc":
                self.queue.insert(0, item)
            # glide to a halt: end point is where the current velocity carries the arm
            goal = _clamp({j: self.cmd[j] + v0.get(j, 0.0) * 0.35 for j in JOINTS}) if v0 else dict(self.cmd)
            dur = adaptive_duration(self.cmd, goal, v0, 1.0)
            self.seg = Segment(self.cmd, goal, dur, "brake", v0)
            label = self.label
        elif item[0] == "move":
            _, goal, min_dur, tempo, label = item
            dur = max(min_dur, adaptive_duration(self.cmd, goal, v0, tempo))
            self.seg = Segment(self.cmd, goal, dur, label, v0, tempo)
        else:
            _, amps, n, period, label = item
            base = dict(self.cmd)
            # keep the swing inside the joint limits and the speed limit
            amps = {j: math.copysign(min(abs(a), base[j] - SAFE[j][0], SAFE[j][1] - base[j]), a)
                    for j, a in amps.items()}
            self.seg = Oscillate(base, amps, n, safe_period(amps, period), label)
        self.seg_t0 = t0
        self.label = label

    def _loop(self):
        period = 1 / FPS
        next_cfg = 0.0
        while self.running:
            t0 = time.monotonic()
            if t0 > next_cfg:
                load_settings()
                next_cfg = t0 + 1.0
            with self.lock:
                v0 = None
                if self.seg and t0 - self.seg_t0 >= self.seg.dur:
                    self.cmd = dict(self.seg.goal)
                    self.seg = None
                elif self.seg and self._preempt and self.queue:
                    t = t0 - self.seg_t0
                    self.cmd, v0 = _clamp(self.seg.at(t)), self.seg.vel(t)
                    self.seg = None
                if self.seg is None and self.queue:
                    self._preempt = False
                    if v0 is None and any(abs(v) > 0.5 for v in self.tvel.values()):
                        v0 = dict(self.tvel)      # leave tracking with its current speed
                    self.tvel = {j: 0.0 for j in JOINTS}
                    self.track_goal = None
                    v0 = self._bake_float(t0, v0)
                    self._start_next(t0, v0)
                if self.seg:
                    self.cmd = _clamp(self.seg.at(t0 - self.seg_t0))
                elif self.track_goal is not None:
                    self._track_step(period)
                cmd = dict(self.cmd)
                plan = dict(self.seg.goal) if self.seg else dict(self.track_goal or cmd)
                idle = self.seg is None and self.track_goal is None and self.torque
                if not idle:
                    self.float_still, self.float_r = t0, 0.0
                elif self.float_on and S["float"] > 0 and t0 - self.float_still > FLOAT_DELAY:
                    self.float_r = min(1.0, self.float_r + period / FLOAT_RISE)
                elif self.float_r > 0:
                    self.float_r = max(0.0, self.float_r - period / FLOAT_RISE)   # fade out in place
                if self.float_r > 0:
                    off, _ = self._float_at(t0)
                    cmd = _clamp({j: cmd[j] + off[j] for j in JOINTS})
            bus = self.bus
            if bus is None:                 # released to another program (see release())
                time.sleep(period)
                continue
            if self.torque:
                bus.write(cmd)
            meas = bus.read()
            self.meas = meas
            if self.pub:
                self.pub.send({"t": time.time(), "pos": {j: round(meas[j], 2) for j in JOINTS},
                               "cmd": {j: round(cmd[j], 2) for j in JOINTS},
                               "plan": {j: round(plan[j], 2) for j in JOINTS},
                               "look_at": self.look_at, "name": self.label})
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _track_step(self, dt):
        """One tick of continuous tracking: per joint, accelerate towards the goal and brake so it
        arrives without overshoot (v <= sqrt(2 a d)), inside the tracking speed / acceleration."""
        for j in JOINTS:
            e = self.track_goal[j] - self.cmd[j]
            vm, am = vmax(j) * S["track"], amax(j) * S["track"]
            want = math.copysign(min(vm, TRACK_KP * abs(e), math.sqrt(2 * am * 0.8 * abs(e))), e)
            dv = max(-am * dt, min(am * dt, want - self.tvel[j]))
            self.tvel[j] += dv
            self.cmd[j] += self.tvel[j] * dt
        self.cmd = _clamp(self.cmd)

    def track(self, target, min_dist=None):
        """Follow a moving point [x, y, z] mm continuously (call it as often as new sightings arrive,
        e.g. 20-30 times a second). Unlike look(), there is no planned segment: the 50 Hz loop
        chases the newest goal with speed and acceleration limits, so updates never restart the
        motion. Any other primitive, stop() or park() ends tracking. Returns the IK info."""
        p = list(target)
        with self.lock:
            seed = dict(self.track_goal or self.cmd)
        # warm start from the previous goal: small steps, a few ms
        q, info = self.kin.ik(look_at=p, q0=seed, q_rest=self.ref, w_rest=0.2, min_dist=min_dist,
                              step=2.0, iters=60)
        with self.lock:
            now = time.monotonic()
            if self.seg is not None:
                # take over a running look() with its exact position and speed
                t = now - self.seg_t0
                self.cmd, self.tvel = _clamp(self.seg.at(t)), self.seg.vel(t)
                self.seg = None
            elif self.track_goal is None:
                self.tvel = self._bake_float(now, self.tvel)
            self.queue.clear()
            self._preempt = False
            self.track_goal = _clamp(q)
            self.look_at = p
            self.label = "track"
        return info

    def track_head(self, pos, beam=None, w_dir=0.5):
        """Follow a moving *head position* goal [x, y, z] mm continuously (gesture board).

        Same chase loop as track(), but the IK goal is where the head should be, not what it
        should aim at: the head keeps `beam` (or the current beam direction) while its position
        follows the hand. Call it 20-30 times a second; a stale goal is harmless.
        """
        p = list(pos)
        with self.lock:
            seed = dict(self.track_goal or self.cmd)
        if beam is None:
            beam = self._beam_now()
        q, info = self.kin.ik(pos=p, beam=beam, q0=seed, q_rest=self.ref, w_dir=w_dir, w_rest=0.02,
                              step=2.0, iters=60)
        with self.lock:
            now = time.monotonic()
            if self.seg is not None:
                t = now - self.seg_t0
                self.cmd, self.tvel = _clamp(self.seg.at(t)), self.seg.vel(t)
                self.seg = None
            elif self.track_goal is None:
                self.tvel = self._bake_float(now, self.tvel)
            self.queue.clear()
            self._preempt = False
            self.track_goal = _clamp(q)
            self.look_at = [round(v) for v in p]
            self.label = "gesture"
        return info

    def _beam_now(self):
        """Current beam direction (unit vector) from the measured pose."""
        try:
            _, beam = self.kin.fk(self.meas)
            return beam
        except Exception:
            return [0.0, 0.0, -1.0]

    def _solver(self):
        while self.running:
            fn = self.jobs.get()
            try:
                fn()
            except Exception as e:
                print("motion job failed:", e, flush=True)
            finally:
                self.jobs.task_done()

    def busy(self):
        with self.lock:
            return self.seg is not None or bool(self.queue)

    def wait(self, timeout=60):
        end = time.monotonic() + timeout
        while self.busy() or self.jobs.unfinished_tasks:
            if time.monotonic() > end:
                return False
            time.sleep(0.02)
        return True

    # ---- power
    def wake(self, look=None, tempo=1.8):
        """Torque on where the lamp is, then glide to the reference pose, or, with look=place/point,
        straight to the pose aiming at it (one movement instead of two)."""
        goal = self.home_pose
        if look is not None:
            p = PLACES[look] if isinstance(look, str) else list(look)
            goal, _ = self.kin.ik(look_at=p, q0=self.ref, w_rest=0.2)
            self.look_at = p
        self.cmd = self.bus.read()
        self.bus.set_torque(True)
        self.torque = True
        self._push(goal, label="wake", tempo=tempo)

    def park(self):
        """Slowly to REST, settle, then torque off. Blocks until done."""
        self.float_on = False
        self._push(REST, label="park", replace=True, tempo=1.8)
        self.wait()
        time.sleep(1.0)
        self.torque = False
        self.bus.set_torque(False)
        self.label = "parked"

    def idle_pose(self):
        """IDLE arm, head turned to light the table at IDLE_LOOK. Cached."""
        if getattr(self, "_idle", None) is None:
            p0, _ = self.kin.fk(IDLE)
            q, info = self.kin.ik(pos=p0, look_at=IDLE_LOOK, q0=IDLE, q_rest=IDLE, w_pos=0.3,
                                  w_rest=0.05)
            self._idle = _clamp(q)
        return dict(self._idle)

    def release(self):
        """Park, switch torque off and close the servo port so another program can drive the arm.
        The engine keeps running without hardware until acquire()."""
        if self.bus is None:
            return
        if self.torque:
            self.stop()
            self.park()
        bus, self.bus = self.bus, None
        time.sleep(2 / FPS)               # let the loop finish a tick that still holds the old bus
        try:
            bus.close()
        except Exception as e:
            print("release: close failed:", e, flush=True)

    def acquire(self):
        """Reopen the servo port after release(). Torque stays off until wake()."""
        if self.bus is not None:
            return
        bus = SimBus(REST) if self.backend == "sim" else RealBus()
        with self.lock:
            self.cmd = bus.read()
            self.meas = dict(self.cmd)
            self.seg, self.queue, self.track_goal = None, [], None
            self.torque = False
            self.bus = bus

    def close(self):
        self.running = False
        self.float_path.running = False
        if self.bus is not None:
            self.bus.close()

    # ---- primitives (all non-blocking; now=True blends out of what is playing)
    def stop(self):
        """Brake smoothly to a halt from the current velocity. Takes effect immediately and
        drops primitives that were requested but not solved yet."""
        while True:
            try:
                self.jobs.get_nowait()
                self.jobs.task_done()
            except queue.Empty:
                break
        with self.lock:
            self._interrupt()
            self.queue.append(("brake", "brake"))

    def pose(self, q, dur=None, now=False, tempo=None, label="pose"):
        self.jobs.put(lambda: self._push(q, dur, label, replace=now, tempo=tempo))

    def home(self, now=False, tempo=None):
        self.jobs.put(lambda: self._push(self.home_pose, label="home", replace=now, tempo=tempo))

    def look(self, target, now=True, tempo=None, min_dist=None):
        """Aim the beam at a point [x, y, z] mm or a name in PLACES. min_dist (mm): keep the head
        at least that far from the point (more of the scene in view, used for tracking)."""
        p = PLACES[target] if isinstance(target, str) else list(target)

        def job():
            # Always solve from the reference posture: the same target gives the same natural pose,
            # and the pattern search does not get stuck in odd local minima from extreme poses.
            q, info = self.kin.ik(look_at=p, q0=self.ref, w_rest=0.2, min_dist=min_dist)
            self.look_at = p
            self._push(q, None, f"look {target}", replace=now, tempo=tempo)
        self.jobs.put(job)

    def glance(self, offset, hold=None, tempo=1.6, label="glance"):
        """Small spontaneous shift relative to home_pose (units per joint), then the float carries on.
        Only queued if nothing else is planned, so it never interrupts a real command."""
        def job():
            with self.lock:
                if self.seg is not None or self.queue or self.track_goal is not None:
                    return
            self._push({j: self.home_pose[j] + offset.get(j, 0.0) for j in JOINTS}, None, label, tempo=tempo)
        self.jobs.put(job)

    def nod(self, n=2, amp=10, period=1.0, now=False, tempo=None):
        self._push_osc({"wrist_pitch": amp}, n, period, "nod", now, tempo)

    def shake(self, n=2, amp=10, period=1.2, now=False, tempo=None):
        self._push_osc({"base_yaw": amp, "wrist_roll": -amp * 0.3}, n, period, "shake", now, tempo)

    def tilt(self, deg=18, now=False, tempo=None):
        """Head tilt (wrist_roll) by deg degrees, positive = toward +Y."""
        def job():
            with self.lock:
                base = self._plan_from() or self.cmd
            units = deg / (self.kin.c["wrist_roll"]["sign"] * self.kin.c["wrist_roll"]["k"])
            self._push({"wrist_roll": base["wrist_roll"] + units}, None, "tilt", replace=now, tempo=tempo)
        self.jobs.put(job)

    def bob(self, depth=12, n=2, period=1.1, now=False, tempo=None):
        """Whole-arm bounce: shoulder and elbow swing together, the head counter-rotates."""
        self._push_osc({"base_pitch": -depth * 0.4, "elbow_pitch": depth, "wrist_pitch": -depth * 0.6},
                       n, period, "bob", now, tempo)

    def droop(self, now=False, tempo=None):
        """Sad / tired: head down, arm sinks, slowly."""
        self.jobs.put(lambda: self._push({"base_pitch": self.ref["base_pitch"] - 12, "elbow_pitch": self.ref["elbow_pitch"] + 20,
                    "wrist_pitch": min(SAFE["wrist_pitch"][1], self.ref["wrist_pitch"] + 12)},
                   None, "droop", replace=now, tempo=(tempo or self.tempo) * 1.8))


def demo(m):
    m.wake()
    m.wait()
    steps = [
        ("look user", lambda: m.look("user")),
        ("nod", lambda: m.nod()),
        ("look left", lambda: m.look("left")),
        ("look right", lambda: m.look("right")),
        ("tilt", lambda: (m.look("user"), m.tilt(20))),
        ("shake", lambda: m.shake()),
        ("look up", lambda: m.look("up")),
        ("bob", lambda: (m.look("table"), m.bob())),
        ("droop", lambda: m.droop()),
        ("home", lambda: m.home()),
    ]
    for name, fn in steps:
        print("->", name, flush=True)
        fn()
        time.sleep(0.1)
        m.wait()
        time.sleep(1.0)
    m.park()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("cmd", nargs="?", default="demo")
    a = ap.parse_args()
    m = Motion(a.backend, a.port)
    try:
        if a.cmd == "demo":
            demo(m)
    except KeyboardInterrupt:
        m.park()
    finally:
        m.close()
