"""Aim test on the real lamp, mirrored live in the twin page.

Runs on the Pi (needs /dev/ttyACM0, so twin_node.py must be stopped). It also
serves the same TCP :8002 stream as twin_node.py, plus the current look_at
target, so twin_server.py / twin.html show the real pose and the target point.

  cd ~/lelamp_runtime && .venv/bin/python ~/aim_test.py ~/aim_targets.json

targets file: {"ref": {joint: units}, "rest": {...}, "points": [{"name", "look_at", "q"}]}
Ends by moving slowly to "rest" (a pose that stays put without torque), then torque off.
"""

import json
import socket
import sys
import threading
import time

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

CALIB = "/home/pi/.cache/huggingface/lerobot/calibration/robots/lelamp_follower/lelamp.json"
J = ["base_yaw", "base_pitch", "elbow_pitch", "wrist_roll", "wrist_pitch"]
SPEED = 20.0          # units/s, peak joint
MIN_MOVE = 2.0        # s, every move takes at least this long
DWELL = 6.0           # s at each target
FPS = 30

clients, lock = [], threading.Lock()
state = {"look_at": None, "name": "", "q": None}


def serve(port=8002):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(4)
    while True:
        c, _ = srv.accept()
        with lock:
            clients.append(c)


def publish(pos):
    line = (json.dumps({"t": time.time(), "pos": {j: round(pos[j], 2) for j in J},
                        "look_at": state["look_at"], "name": state["name"], "plan": state["q"]}) + "\n").encode()
    with lock:
        for c in list(clients):
            try:
                c.sendall(line)
            except OSError:
                clients.remove(c)


def main():
    T = json.load(open(sys.argv[1]))
    cal = json.load(open(CALIB))
    bus = FeetechMotorsBus(port="/dev/ttyACM0",
                           motors={j: Motor(cal[j]["id"], "sts3215", MotorNormMode.RANGE_M100_100) for j in J},
                           calibration={j: MotorCalibration(**cal[j]) for j in J})
    bus.connect()
    threading.Thread(target=serve, daemon=True).start()

    def read():
        for _ in range(5):
            try:
                return bus.sync_read("Present_Position")
            except Exception:
                time.sleep(0.03)
        raise RuntimeError("servo read failed")

    def wait(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            publish(read())
            time.sleep(1 / FPS)

    def move(goal, name):
        cur = read()
        dist = max(abs(goal[j] - cur[j]) for j in J)
        n = int(max(MIN_MOVE, 1.5 * dist / SPEED) * FPS)   # smoothstep peak speed = 1.5x mean
        print(f"-> {name}: {n / FPS:.1f}s", flush=True)
        for i in range(1, n + 1):
            a = i / n
            s = a * a * (3 - 2 * a)
            bus.sync_write("Goal_Position", {j: max(-99, min(99, cur[j] + (goal[j] - cur[j]) * s)) for j in J})
            try:
                publish(read())
            except RuntimeError:
                pass
            time.sleep(1 / FPS)

    print("waiting 5 s for the twin page to connect", flush=True)
    wait(5)
    cur = read()
    bus.sync_write("Goal_Position", cur)
    bus.enable_torque()
    try:
        state.update(name="标定姿态", q=T["ref"])
        move(T["ref"], "ref")
        wait(2)
        for p in T["points"]:
            state.update(look_at=p["look_at"], name=p["name"], q=p["q"])
            move(p["q"], p["name"])
            wait(DWELL)
            pos = read()
            print("  at", {j: round(pos[j], 1) for j in J},
                  "err", {j: round(pos[j] - p["q"][j], 1) for j in J}, flush=True)
    finally:
        state.update(look_at=None, name="收回", q=T["rest"])
        move(T["rest"], "rest")
        wait(1.5)
        before = read()
        bus.disable_torque()
        print("torque off at rest", flush=True)
        state["name"] = "已下电"
        wait(2)
        after = read()
        print("drift after torque off", {j: round(after[j] - before[j], 1) for j in J}, flush=True)
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
