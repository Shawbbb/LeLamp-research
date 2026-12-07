"""Record what a tap on the lamp head looks like, to tune double-tap detection.

Torque stays off. For `--secs` seconds it logs, every 10 ms, the mic peak (band-passed)
and every ~20 ms the servo positions. Saves /tmp/tap_probe.npz and prints candidate events.
Run:  cd ~/sim && /home/pi/lelamp_runtime/.venv/bin/python tap_probe.py --secs 40
"""
import argparse
import json
import threading
import time

import numpy as np
import sounddevice as sd
from scipy import signal

JOINTS = ["base_yaw", "base_pitch", "elbow_pitch", "wrist_roll", "wrist_pitch"]
CALIB = "/home/pi/.cache/huggingface/lerobot/calibration/robots/lelamp_follower/lelamp.json"
SR = 48000


def find_device():
    for i, d in enumerate(sd.query_devices()):
        if "seeed" in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    raise SystemExit("ReSpeaker not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=40)
    a = ap.parse_args()

    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    cal = json.load(open(CALIB))
    bus = FeetechMotorsBus(port="/dev/ttyACM0",
                           motors={j: Motor(cal[j]["id"], "sts3215", MotorNormMode.RANGE_M100_100) for j in JOINTS},
                           calibration={j: MotorCalibration(**cal[j]) for j in JOINTS})
    bus.connect()
    bus.disable_torque()

    sos = signal.butter(4, [200, 8000], btype="bandpass", fs=SR, output="sos")
    zi = np.zeros((sos.shape[0], 2))
    mic_t, mic_pk, mic_rms = [], [], []
    t_start = time.monotonic()

    def cb(indata, frames, t, status):
        nonlocal zi
        x = indata.astype(np.float64).mean(axis=1) / 32768.0
        y, zi = signal.sosfilt(sos, x, zi=zi)
        mic_t.append(time.monotonic() - t_start)
        mic_pk.append(float(np.max(np.abs(y))))
        mic_rms.append(float(np.sqrt(np.mean(y ** 2))))

    pos_t, pos, load = [], [], []
    stop = threading.Event()

    def servo():
        last, last_l = None, [0] * 5
        while not stop.is_set():
            try:
                p = bus.sync_read("Present_Position")
                last = [p[j] for j in JOINTS]
                l = bus.sync_read("Present_Load", normalize=False)
                last_l = [l[j] for j in JOINTS]
            except Exception:
                pass
            if last:
                pos_t.append(time.monotonic() - t_start)
                pos.append(list(last))
                load.append(list(last_l))
            time.sleep(0.005)

    th = threading.Thread(target=servo, daemon=True)
    with sd.InputStream(device=find_device(), samplerate=SR, channels=2, dtype="int16",
                        blocksize=480, callback=cb):
        th.start()
        print("recording", a.secs, "s ... tap now", flush=True)
        for k in range(int(a.secs)):
            time.sleep(1)
            if k % 5 == 4:
                print(f"  {k + 1}s", flush=True)
    stop.set()
    th.join()
    bus.disconnect(disable_torque=True)

    mic_t, mic_pk, mic_rms = map(np.array, (mic_t, mic_pk, mic_rms))
    pos_t, pos, load = np.array(pos_t), np.array(pos), np.array(load)
    np.savez("/tmp/tap_probe.npz", mic_t=mic_t, mic_pk=mic_pk, mic_rms=mic_rms, pos_t=pos_t, pos=pos, load=load)
    if len(mic_pk) == 0:
        print("NO MIC DATA")
        return

    floor = float(np.median(mic_pk))
    print(f"mic peak median {floor:.4f}  p99 {np.percentile(mic_pk, 99):.4f}  max {mic_pk.max():.4f}")
    print("servo samples", len(pos_t), "rate %.0f Hz" % (len(pos_t) / max(pos_t[-1], 1e-3)))
    # mic transients: peak > 8x median, local maxima at least 60 ms apart
    thr = max(floor * 8, 0.02)
    ev, last = [], -1
    for i in np.where(mic_pk > thr)[0]:
        if mic_t[i] - last > 0.06:
            ev.append(i)
            last = mic_t[i]
    print(f"mic transients (thr {thr:.3f}):")
    for i in ev:
        w = slice(max(0, i - 2), i + 8)
        # attack/decay shape: how many 10 ms blocks stay above thr/2
        dur = int(np.sum(mic_pk[i:i + 30] > thr / 2))
        k = np.searchsorted(pos_t, mic_t[i])
        lo, hi = max(0, k - 5), min(len(pos), k + 15)
        d = (pos[lo:hi].max(axis=0) - pos[lo:hi].min(axis=0)) if hi > lo else np.zeros(5)
        print(f"  t={mic_t[i]:6.2f}s pk={mic_pk[w].max():.3f} rms={mic_rms[w].max():.3f} above_half={dur * 10}ms "
              f"servo_span={' '.join(f'{x:.1f}' for x in d)}")


if __name__ == "__main__":
    main()
