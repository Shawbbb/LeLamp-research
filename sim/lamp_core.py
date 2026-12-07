"""Shared pieces for the split pipeline (Pi = camera + motors, Mac = vision).

Joint values use lelamp_runtime's default units: MotorNormMode.RANGE_M100_100
(`use_degrees = False` in config_lelamp_follower.py), same as the recordings.
Standard library only, so the Pi side can run on the system Python.
"""

import time

JOINTS = ["base_yaw", "base_pitch", "elbow_pitch", "wrist_roll", "wrist_pitch"]

# Range seen across all 11 recordings in lelamp_runtime/lelamp/recordings,
# widened by ~15 units. Commands outside are clamped.
LIMITS = {
    "base_yaw": (-65.0, 88.0),
    "base_pitch": (-90.0, -6.0),
    "elbow_pitch": (9.0, 100.0),
    "wrist_roll": (-87.0, 82.0),
    "wrist_pitch": (-37.0, 85.0),
}

# Start pose: first frame of idle.csv.
HOME = {
    "base_yaw": 29.1,
    "base_pitch": -44.7,
    "elbow_pitch": 82.8,
    "wrist_roll": 5.4,
    "wrist_pitch": 3.1,
}

MAX_SPEED = 150.0      # units/s per joint; STS3215 at 5 V is roughly 180 deg/s
HOLD_AFTER = 0.5       # s without a command -> stop moving, keep last position


class Limiter:
    """Runs at a fixed rate between the (jittery) network and the motors.

    Targets are clamped to LIMITS and approached at MAX_SPEED, so a late,
    duplicated or wild command can never make a joint jump. If no command
    arrives for HOLD_AFTER seconds the target is frozen at the current pose.
    """

    def __init__(self, start=None, max_speed=MAX_SPEED, hold_after=HOLD_AFTER):
        self.pos = dict(start or HOME)
        self.target = dict(self.pos)
        self.max_speed = max_speed
        self.hold_after = hold_after
        self.last_cmd = 0.0
        self.last_tick = time.monotonic()
        self.holding = True

    def command(self, q):
        for name, value in q.items():
            if name in LIMITS:
                lo, hi = LIMITS[name]
                self.target[name] = max(lo, min(hi, float(value)))
        self.last_cmd = time.monotonic()
        self.holding = False

    def tick(self):
        now = time.monotonic()
        dt = min(now - self.last_tick, 0.1)
        self.last_tick = now
        if now - self.last_cmd > self.hold_after and not self.holding:
            self.target = dict(self.pos)
            self.holding = True
        step = self.max_speed * dt
        for name in JOINTS:
            err = self.target[name] - self.pos[name]
            self.pos[name] += max(-step, min(step, err))
        return dict(self.pos)


def split_jpegs(read):
    """Yield complete JPEG frames from a byte stream (MJPEG / multipart)."""
    buf = b""
    while True:
        chunk = read(16384)
        if not chunk:
            return
        buf += chunk
        while True:
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start + 2) if start >= 0 else -1
            if start < 0 or end < 0:
                break
            yield buf[start:end + 2]
            buf = buf[end + 2:]
        if len(buf) > 4_000_000:
            buf = b""
