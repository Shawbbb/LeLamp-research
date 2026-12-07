"""Pi side of the digital twin: stream real servo positions over TCP.

Read-only: torque is switched off so the lamp can be moved by hand, and the
script never writes a goal position. Do not run while main.py / main_asr.py
own /dev/ttyACM0.

  cd ~/lelamp_runtime && .venv/bin/python ~/twin_node.py          # TCP :8002

Out, one JSON object per line at --hz:
  {"t": 1733.2, "pos": {"base_yaw": 0.5, ...}, "raw": {"base_yaw": 2122, ...}}
"""

import argparse
import json
import socket
import threading
import time

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

CALIB = "/home/pi/.cache/huggingface/lerobot/calibration/robots/lelamp_follower/lelamp.json"
JOINTS = ["base_yaw", "base_pitch", "elbow_pitch", "wrist_roll", "wrist_pitch"]

clients = []
clients_lock = threading.Lock()


def accept_loop(port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(4)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"client {addr[0]} connected", flush=True)
        with clients_lock:
            clients.append(conn)


def broadcast(line):
    with clients_lock:
        for c in list(clients):
            try:
                c.sendall(line)
            except OSError:
                clients.remove(c)
                c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--hz", type=float, default=30)
    ap.add_argument("--serial", default="/dev/ttyACM0")
    a = ap.parse_args()

    cal = json.load(open(CALIB))
    bus = FeetechMotorsBus(
        port=a.serial,
        motors={j: Motor(cal[j]["id"], "sts3215", MotorNormMode.RANGE_M100_100) for j in JOINTS},
        calibration={j: MotorCalibration(**cal[j]) for j in JOINTS},
    )
    bus.connect()
    bus.disable_torque()
    print("torque off, move the lamp by hand", flush=True)

    threading.Thread(target=accept_loop, args=(a.port,), daemon=True).start()
    period = 1.0 / a.hz
    errors = 0
    try:
        while True:
            t0 = time.monotonic()
            try:
                raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
            except Exception as e:  # serial glitch / missed packet: skip this frame
                errors += 1
                if errors % 20 == 1:
                    print(f"read failed ({errors}x): {e}", flush=True)
                time.sleep(0.05)
                continue
            pos = {j: round((raw[j] - cal[j]["range_min"]) / (cal[j]["range_max"] - cal[j]["range_min"]) * 200 - 100, 2)
                   for j in JOINTS}
            msg = {"t": time.time(), "pos": pos, "raw": raw}
            broadcast((json.dumps(msg) + "\n").encode())
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
