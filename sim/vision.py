"""Head camera perception for LeLamp: frames -> objects with directions in the lamp frame.

The camera sits on the lamp head, so every pixel is turned into a ray using the head pose
at the moment the frame was grabbed (forward kinematics from the measured joints). The
ray is intersected with the table plane (z = 0) or, if it does not hit the table nearby,
placed at a fixed distance. That point is what Motion.look() aims the beam at, so tracking
does not chase its own head movement.

Camera model (sim/camera_calib.json), the camera looks along the beam:
  f_px      focal length in pixels of the WIDTH x HEIGHT frames used here
  frame     "640x360"; files from the old 640x480 capture (no key) are converted on load
  roll_deg  image-right = cos(roll) * side + sin(roll) * up   (head axes from Lamp.fk_frame)
  mirror    false: image-down = beam x right; true: the opposite

  python3 vision.py snap                    # save /tmp/cam.jpg (no motors)
  python3 vision.py calibrate               # moves the arm a little, fits camera_calib.json
"""
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field

import cv2

from kinematics import Lamp, _add, _cross, _dot, _norm, _sub

HERE = os.path.dirname(os.path.abspath(__file__))
CAM_CALIB = os.path.join(HERE, "camera_calib.json")
# The webcam's 640x480 mode is a centre crop of the sensor (measured: it equals the middle 640 of
# the 1280x720 picture scaled to 854x480, i.e. only 75 % of the width). So capture 1280x720 MJPG,
# which is the full field of view, and let the JPEG decoder halve it (IMREAD_REDUCED_COLOR_2):
# 640x360 frames with the whole picture for about the same CPU as the old 640x480 capture.
CAP_W, CAP_H = 1280, 720
WIDTH, HEIGHT = 640, 360
FRAME_TAG = f"{WIDTH}x{HEIGHT}"
OLD_TO_NEW_F = (WIDTH / CAP_W) / (480 / CAP_H)      # f_px of the old 640x480 crop -> this frame
DEFAULT_CALIB = {"f_px": 470.0, "roll_deg": 180.0, "mirror": False, "frame": FRAME_TAG}
CAMERA_DEVICES = ("/dev/v4l/by-id/usb-DHZJ-240229-XH_Integrated_Webcam_HD-video-index0",
                  "/dev/video0", "/dev/video1", "/dev/video2")   # the number changes after a USB reset
FAR_MM = 800.0            # distance used when the ray does not hit the table within reach
HAND_MM = 450.0           # hands are held in the air: place them this far along the ray
_MP = []
# MediaPipe hands cost ~105 ms CPU per frame and ~110 MB RAM on the Pi.
#   lazy (default): not loaded at start and not used by perceive(); loaded the first time
#                   follow(hand) runs, so hand following still works.
#   on            : also used by perceive() for "what am I pointing at" (runs on every look).
#   off           : never loaded; follow(hand) is refused.
HANDS_MODE = os.getenv("LAMP_HANDS", "lazy").strip().lower()
HANDS_MODE = {"1": "on", "0": "lazy", "true": "on", "false": "lazy"}.get(HANDS_MODE, HANDS_MODE)
if HANDS_MODE not in ("off", "lazy", "on"):
    HANDS_MODE = "lazy"
HANDS_ON = HANDS_MODE == "on"            # pointing in perceive()
HANDS_FOLLOW = HANDS_MODE != "off"       # follow(hand)


def _mediapipe():
    """Import mediapipe once, on first use (never when HANDS_MODE is off). It was built for protobuf < 5 and calls GetPrototype(), which the
    protobuf 6 in this venv (needed by livekit) removed; GetMessageClass() is the replacement."""
    if not HANDS_FOLLOW:
        return None
    if not _MP:
        try:
            from google.protobuf import message_factory, symbol_database

            def _get_prototype(self, descriptor):
                return message_factory.GetMessageClass(descriptor)
            for c in (message_factory.MessageFactory, symbol_database.SymbolDatabase):
                if not hasattr(c, "GetPrototype"):
                    c.GetPrototype = _get_prototype
            t0 = time.monotonic()
            import mediapipe as mp
            _MP.append(mp)
            print(f"mediapipe loaded on demand in {time.monotonic() - t0:.1f}s", flush=True)
        except Exception as e:
            print("mediapipe unavailable:", e, flush=True)
            _MP.append(None)
    return _MP[0]
TABLE_MAX_MM = 1500.0


@dataclass
class Obj:
    id: str
    cls: str
    conf: float
    box: tuple
    point: list           # aim point in the lamp frame (mm)
    where: str            # direction in words, from the lamp base
    t: float = field(default_factory=time.monotonic)
    hits: int = 1         # how many separate frames saw it (World merges repeated sightings)

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def direction_words(v):
    """Unit vector (lamp frame, front = -X, left = +Y, up = +Z) -> short Chinese description."""
    az = math.degrees(math.atan2(v[1], -v[0]))
    el = math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))
    if abs(az) <= 12:
        h = "正前方"
    elif abs(az) >= 100:
        h = ("左" if az > 0 else "右") + "后方"
    else:
        h = f"{'左' if az > 0 else '右'}前方{abs(az):.0f}°"
    if el <= -65:
        return "正下方"
    if el <= -20:
        return h + "偏下"
    if el >= 20:
        return h + "偏上"
    return h


class Camera:
    """Grabs frames in the background; each frame carries the joint pose at grab time."""

    def __init__(self, pose_fn, device=None):
        self.pose_fn, self.device = pose_fn, device
        self.cap = None
        self.cond = threading.Condition()
        self.frame = None
        self.t = 0.0
        self.q = None
        self.running = False

    def open(self):
        if self.running:
            return
        cap = None
        for dev in ([self.device] if self.device else CAMERA_DEVICES):
            if not os.path.exists(dev):
                continue
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if cap.isOpened():
                self.device = dev
                break
            cap.release()
            cap = None
        if cap is None:
            raise RuntimeError(f"cannot open camera {self.device or CAMERA_DEVICES}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.raw = bool(cap.set(cv2.CAP_PROP_CONVERT_RGB, 0))   # hand us the JPEG bytes
        self.cap, self.running = cap, True
        threading.Thread(target=self._grab, daemon=True).start()

    def _decode(self, data):
        if self.raw and data.ndim == 2 and data.shape[0] == 1:
            f = cv2.imdecode(data.reshape(-1), cv2.IMREAD_REDUCED_COLOR_2)
        else:
            f = data
        if f is None:
            return None
        if f.shape[1] != WIDTH or f.shape[0] != HEIGHT:
            f = cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        return f

    def _grab(self):
        while self.running:
            q = dict(self.pose_fn())         # pose sampled right before the frame is taken
            ok, data = self.cap.read()
            frame = self._decode(data) if ok else None
            if frame is None:
                time.sleep(0.05)
                continue
            with self.cond:
                self.frame, self.t, self.q = frame, time.monotonic(), q
                self.cond.notify_all()

    def get(self, after=0.0, timeout=2.0):
        """Newest frame taken after `after` (monotonic): (frame, t, q)."""
        end = time.monotonic() + timeout
        with self.cond:
            while self.frame is None or self.t <= after:
                left = end - time.monotonic()
                if left <= 0:
                    raise RuntimeError("no camera frame")
                self.cond.wait(left)
            return self.frame, self.t, self.q

    def close(self):
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
            self.cap = None


import vision_settings  # noqa: E402  det_conf lives there (web panel adjustable)


class Vision:
    def __init__(self, kin: Lamp = None, weights="/home/pi/lelamp_runtime/yolov8n.pt", conf=None):
        self.kin = kin or Lamp()
        self.weights, self.conf = weights, conf
        self.model = None
        self.hands = None
        self.lock = threading.Lock()         # YOLO is not re-entrant
        self.hand_lock = threading.Lock()    # nor is MediaPipe (separate, so both can run at once)
        self.calib = dict(DEFAULT_CALIB)
        if os.path.exists(CAM_CALIB):
            c = json.load(open(CAM_CALIB))
            if c.get("frame") != FRAME_TAG:          # calibrated on the old 640x480 crop
                c["f_px"] = c["f_px"] * OLD_TO_NEW_F
                c["frame"] = FRAME_TAG
            self.calib.update(c)
        self._n = 0

    def load(self):
        if self.model is None:
            import torch
            from ultralytics import YOLO
            self.model = YOLO(self.weights)
            # after import + load: ultralytics resets the torch thread count (measured 3 instead of 2)
            torch.set_num_threads(2)         # leave cores for audio, ASR and the motion loop
            import numpy as np
            self.model(np.zeros((HEIGHT, WIDTH, 3), np.uint8), imgsz=320, verbose=False)  # warm up

    # ---- geometry
    def cam_axes(self, q):
        p, d, s, u = self.kin.fk_frame(q)
        a = math.radians(self.calib["roll_deg"])
        r = [math.cos(a) * s[i] + math.sin(a) * u[i] for i in range(3)]
        dn = _cross(d, r)
        return p, d, r, ([-x for x in dn] if self.calib.get("mirror") else dn)

    def ray(self, q, px, py):
        p, d, r, dn = self.cam_axes(q)
        f = self.calib["f_px"]
        x, y = (px - WIDTH / 2) / f, (py - HEIGHT / 2) / f
        return p, _norm([d[i] + x * r[i] + y * dn[i] for i in range(3)])

    def pixel_of(self, q, point):
        """Lamp-frame point -> pixel (inverse of ray)."""
        p, d, r, dn = self.cam_axes(q)
        v = _sub(point, p)
        z = _dot(v, d)
        f = self.calib["f_px"]
        return (WIDTH / 2 + f * _dot(v, r) / z, HEIGHT / 2 + f * _dot(v, dn) / z)

    def project(self, q, px, py, cls=""):
        """Pixel -> aim point in the lamp frame."""
        p, v = self.ray(q, px, py)
        if cls == "hand":
            return _add(p, [HAND_MM * x for x in v])
        if v[2] < -0.05 and cls != "person":
            t = -p[2] / v[2]
            if t < TABLE_MAX_MM:
                return [p[0] + t * v[0], p[1] + t * v[1], 0.0]
        return _add(p, [FAR_MM * x for x in v])

    def where(self, point):
        return direction_words(_norm(point))

    # ---- detection
    def detect(self, frame, q, prefix="o", imgsz=320):
        self.load()
        with self.lock:
            # YOLO confidence threshold: lower finds more (small, far, partly hidden things) but also
            # more false hits; main_agent only trusts a low one once several frames agree (World).
            conf = self.conf if self.conf is not None else vision_settings.load()["det_conf"]
            res = self.model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            cls = self.model.names[int(b.cls)]
            pt = self.project(q, (x1 + x2) / 2, (y1 + y2) / 2, cls)
            self._n += 1
            out.append(Obj(f"{prefix}{self._n}", cls, float(b.conf), (x1, y1, x2, y2),
                           [round(v) for v in pt], self.where(pt)))
        return out

    # ---- hands (MediaPipe; YOLO has no hand class)
    def _hand_landmarks(self, frame):
        mp = _mediapipe()
        if mp is None:
            return []
        with self.hand_lock:
            if self.hands is None:
                # video mode: after the first detection it tracks landmarks frame to frame (~60-110
                # ms on the Pi with the light model) instead of running the palm detector each time
                self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                                      model_complexity=0, min_detection_confidence=0.5,
                                                      min_tracking_confidence=0.4)
            res = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return res.multi_hand_landmarks or []

    def detect_hands(self, frame, q, prefix="h"):
        out = []
        for hand in self._hand_landmarks(frame):
            xs = [p.x * WIDTH for p in hand.landmark]
            ys = [p.y * HEIGHT for p in hand.landmark]
            x1, y1, x2, y2 = (int(max(0, min(xs))), int(max(0, min(ys))),
                              int(min(WIDTH - 1, max(xs))), int(min(HEIGHT - 1, max(ys))))
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            pt = self.project(q, (x1 + x2) / 2, (y1 + y2) / 2, "hand")
            self._n += 1
            o = Obj(f"{prefix}{self._n}", "hand", 0.9, (x1, y1, x2, y2), [round(v) for v in pt], self.where(pt))
            o.landmarks = [(p.x * WIDTH, p.y * HEIGHT) for p in hand.landmark]
            out.append(o)
        return out

    def pointing(self, frame, objs, hands=None):
        """Object the index finger points at, or None. Person boxes are ignored."""
        cands = [o for o in objs if o.cls not in ("person", "hand")]
        if not cands:
            return None
        lms = [h.landmarks for h in hands] if hands else \
            [[(p.x * WIDTH, p.y * HEIGHT) for p in h.landmark] for h in self._hand_landmarks(frame)]
        if not lms:
            return None
        best, best_d = None, 1e9
        for lm in lms:
            (tx, ty), (kx, ky) = lm[8], lm[5]
            dx, dy = tx - kx, ty - ky
            n = math.hypot(dx, dy) or 1.0
            for o in cands:
                cx, cy = o.center
                # distance from the box centre to the finger ray (only in front of the fingertip)
                along = ((cx - tx) * dx + (cy - ty) * dy) / n
                off = abs((cx - tx) * dy - (cy - ty) * dx) / n
                x1, y1, x2, y2 = o.box
                inside = x1 <= tx <= x2 and y1 <= ty <= y2
                d = 0.0 if inside else (off + max(0.0, -along) * 2)
                if d < best_d:
                    best, best_d = o, d
        return best if best_d < 120 else None

    def close(self):
        if self.hands:
            self.hands.close()


# ---------------------------------------------------------------- calibration
def calibrate():
    """Rotate the head a little around two axes, measure the image shift of the table, and fit
    the focal length and image orientation. Needs a textured surface under the head."""
    import numpy as np
    from motion import Motion
    m = Motion("real", publish_port=8002)
    vis = Vision(m.kin)
    cam = Camera(lambda: m.meas)
    cam.open()
    try:
        m.cmd = m.bus.read()
        m.bus.set_torque(True)
        m.torque = True
        m.home(tempo=1.5)
        m.wait()
        time.sleep(1.0)
        f0, _, q0 = cam.get(after=time.monotonic())
        cv2.imwrite("/tmp/calib_0.jpg", f0)
        win = cv2.createHanningWindow((WIDTH, HEIGHT), cv2.CV_32F)
        g0 = np.float32(cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY))
        p0, d0 = m.kin.fk(q0)
        if d0[2] > -0.3:
            raise SystemExit("head must look down at the table for calibration")
        P = _add(p0, [(-p0[2] / d0[2]) * x for x in d0])     # table point at the image centre
        samples = []
        # With the head looking down, base_yaw mostly rotates the image, which phaseCorrelate
        # cannot measure. wrist_roll and wrist_pitch shift it in two near-orthogonal directions.
        for j, dq in (("wrist_roll", 4), ("wrist_roll", -4), ("wrist_pitch", 4), ("wrist_pitch", -4),
                      ("wrist_roll", 8), ("wrist_roll", -8), ("wrist_pitch", 8), ("wrist_pitch", -8)):
            m.pose({j: q0[j] + dq}, tempo=1.5)
            m.wait()
            time.sleep(0.8)
            f1, _, q1 = cam.get(after=time.monotonic())
            cv2.imwrite(f"/tmp/calib_{j}_{dq}.jpg", f1)
            (sx, sy), resp = cv2.phaseCorrelate(g0, np.float32(cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)), win)
            print(f"{j} {dq:+d}: image shift ({sx:+.1f}, {sy:+.1f}) px, response {resp:.2f}", flush=True)
            samples.append((q1, sx, sy, resp))
            m.home(tempo=1.5)
            m.wait()
            time.sleep(0.5)
        # pixel shift = f * R(roll, mirror) @ (offset along side, offset along up) / depth
        good = [x for x in samples if x[3] >= 0.08]
        print(f"{len(good)}/{len(samples)} samples with response >= 0.08", flush=True)
        if len(good) < 3:
            raise SystemExit("image shifts could not be measured; put something textured under the head")
        samples = good
        A, S = [], []
        for q1, sx, sy, _ in samples:
            p1, d1, s1, u1 = m.kin.fk_frame(q1)
            v = _sub(P, p1)
            A.append([_dot(v, s1) / _dot(v, d1), _dot(v, u1) / _dot(v, d1)])
            S.append([sx, sy])
        A, S = np.array(A), np.array(S)
        M = np.linalg.lstsq(A, S, rcond=None)[0].T          # S.T ~ M @ A.T
        mirror = bool(np.linalg.det(M) > 0)                # det(R) for right=(c,s), down=d x right is -1
        f = float(np.sqrt(abs(np.linalg.det(M))))
        roll = math.degrees(math.atan2(M[0, 1], M[0, 0]))
        vis.calib.update({"f_px": f, "roll_deg": roll, "mirror": mirror})
        pred = []
        for q1, _, _, _ in samples:
            pp = vis.pixel_of(q1, P)
            pred.append([pp[0] - WIDTH / 2, pp[1] - HEIGHT / 2])
        err = float(np.sqrt(np.mean((np.array(pred) - S) ** 2)))
        hfov = math.degrees(2 * math.atan(WIDTH / 2 / f))
        print(f"fit: f={f:.0f} px (horizontal FOV {hfov:.0f} deg), roll {roll:.0f} deg, mirror {mirror}, "
              f"rms {err:.1f} px", flush=True)
        json.dump({"f_px": round(f, 1), "roll_deg": round(roll, 1), "mirror": mirror, "rms_px": round(err, 1),
                   "frame": FRAME_TAG},
                  open(CAM_CALIB, "w"), indent=1)
        print("saved", CAM_CALIB)
    finally:
        cam.close()
        m.park()
        m.close()


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["snap"]:
        c = Camera(lambda: {})
        c.open()
        fr, _, _ = c.get(after=time.monotonic() + 0.5, timeout=5)
        cv2.imwrite("/tmp/cam.jpg", fr)
        c.close()
        print("saved /tmp/cam.jpg", fr.shape)
    elif sys.argv[1:] == ["calibrate"]:
        calibrate()
    else:
        print(__doc__)
