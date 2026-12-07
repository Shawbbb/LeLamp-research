"""USB-camera object recognition and visual tracking for LeLamp.

This module never talks to the motor bus. It only turns camera frames into
object detections and a *look target point* in the lamp frame (mm). The caller
feeds that point to the existing Motion engine (`m.look(point)`), which owns all
IK solving, smoothing and serial traffic.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
from ultralytics import YOLO

log = logging.getLogger("lelamp.cv")

# Chinese names the user is likely to say -> COCO class names.
ALIASES = {
    "人": "person", "那个人": "person", "有人": "person", "一个人": "person",
    "手机": "cell phone", "电话": "cell phone",
    "杯子": "cup", "水杯": "cup", "马克杯": "cup",
    "瓶子": "bottle", "水瓶": "bottle",
    "书": "book", "书本": "book",
    "苹果": "apple", "香蕉": "banana", "橙子": "orange",
    "键盘": "keyboard", "鼠标": "mouse", "电脑": "laptop", "笔记本": "laptop",
    "遥控器": "remote", "剪刀": "scissors", "椅子": "chair", "桌子": "dining table",
    "瓶子": "bottle", "碗": "bowl", "叉子": "fork", "刀": "knife", "勺子": "spoon",
}

# Camera-relative look plane: the lamp looks at a point ~700 mm ahead; pixel
# offsets are mapped onto that plane. This is a first-order approximation until
# the camera is extrinsically calibrated to the lamp frame.
LOOK_DISTANCE = 700.0
LAMP_YAW_SCALE = 450.0     # mm of lateral offset at full frame edge
LAMP_PITCH_SCALE = 300.0   # mm of vertical offset at full frame edge
LOOK_Z_CENTER = 380.0      # roughly the "user" height from PLACES
Y_LIMIT = 550.0
Z_MIN, Z_MAX = -100.0, 850.0

DEADZONE = 0.08            # normalized error below this: no new command
MIN_INTERVAL = 0.25        # seconds between look commands
MIN_STEP = 0.03            # normalized error change required to resend
LOST_AFTER_S = 3.0
SMOOTHING = 0.45           # EMA factor for the followed point


@dataclass
class Detection:
    name: str
    confidence: float
    box: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) // 2, (y1 + y2) // 2)


def normalize_name(name: str) -> str:
    n = name.strip().lower()
    return ALIASES.get(n, n)


class CVService:
    def __init__(self, camera="/dev/video0",
                 weights="/home/pi/lelamp_runtime/yolov8n.pt",
                 width=640, height=480, imgsz=320, confidence=0.35):
        self.camera = camera
        self.weights = weights
        self.width, self.height, self.imgsz = width, height, imgsz
        self.confidence = confidence
        self.model = None
        self.lock = threading.Lock()
        self.follow_thread: threading.Thread | None = None
        self.follow_stop = threading.Event()
        self.follow_target: str | None = None
        self.last_detections: list[Detection] = []
        self.last_frame = None
        self._mp_hands = None

    # ---------------- capture / detect
    def load(self):
        if self.model is None:
            self.model = YOLO(self.weights)
            log.info("YOLO loaded: %s", self.weights)

    def _open(self):
        cap = cv2.VideoCapture(self.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.camera}")
        return cap

    def _detect(self, frame) -> list[Detection]:
        result = self.model(frame, imgsz=self.imgsz, conf=self.confidence, verbose=False)[0]
        out = []
        for box in result.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            out.append(Detection(self.model.names[int(box.cls)], float(box.conf), (x1, y1, x2, y2)))
        return out

    def detect_once(self) -> list[Detection]:
        self.load()
        cap = self._open()
        try:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("camera frame read failed")
            detections = self._detect(frame)
            with self.lock:
                self.last_frame = frame
                self.last_detections = detections
            return detections
        finally:
            cap.release()

    @staticmethod
    def describe(detections: list[Detection]) -> str:
        if not detections:
            return "没有识别到足够可信的物品。"
        best: dict[str, Detection] = {}
        for d in detections:
            if d.name not in best or d.confidence > best[d.name].confidence:
                best[d.name] = d
        items = "、".join(f"{n}（{d.confidence:.0%}）" for n, d in
                         sorted(best.items(), key=lambda kv: -kv[1].confidence))
        return f"我看到：{items}。"

    # ---------------- pointing
    def pointed_object(self) -> tuple[Detection | None, str]:
        """Match the index fingertip to a YOLO box. Never moves motors."""
        try:
            import mediapipe as mp
        except ImportError:
            return None, "MediaPipe 不可用，请直接说出物品名称。"

        with self.lock:
            frame = None if self.last_frame is None else self.last_frame.copy()
            detections = list(self.last_detections)
        if frame is None:
            return None, "还没有可用画面，请先说开始识别。"
        if not detections:
            return None, "画面里没有已识别的物品，请先说开始识别。"

        if self._mp_hands is None:
            self._mp_hands = mp.solutions.hands.Hands(
                static_image_mode=True, max_num_hands=2,
                min_detection_confidence=0.55, min_tracking_confidence=0.55)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._mp_hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None, "我没有看清你的手指，请直接说物品名称。"

        h, w = frame.shape[:2]
        tips = [(hand.landmark[8].x * w, hand.landmark[8].y * h)
                for hand in result.multi_hand_landmarks]

        best, best_dist = None, float("inf")
        for d in detections:
            x1, y1, x2, y2 = d.box
            for tx, ty in tips:
                dx = max(x1 - tx, 0.0, tx - x2)
                dy = max(y1 - ty, 0.0, ty - y2)
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best, best_dist = d, dist

        max_dist = max(80.0, min(self.width, self.height) * 0.22)
        if best is None or best_dist > max_dist:
            return None, "我没把指尖和物品对应上，请直接说物品名称。"
        return best, f"你的指尖最接近 {best.name}，置信度 {best.confidence:.0%}。"

    # ---------------- tracking
    def pixel_to_point(self, cx: float, cy: float) -> list[float]:
        """Image pixel -> look target in the lamp frame (mm)."""
        nx = (cx - self.width / 2.0) / (self.width / 2.0)
        ny = (cy - self.height / 2.0) / (self.height / 2.0)
        y = max(-Y_LIMIT, min(Y_LIMIT, -LAMP_YAW_SCALE * nx))
        z = max(Z_MIN, min(Z_MAX, LOOK_Z_CENTER - LAMP_PITCH_SCALE * ny))
        return [-LOOK_DISTANCE, y, z]

    def follow(self, name: str, on_target: Callable[[list[float]], None],
               on_lost: Callable[[], None] | None = None) -> str:
        self.stop_following()
        self.load()
        self.follow_target = normalize_name(name)
        self.follow_stop.clear()
        self.follow_thread = threading.Thread(
            target=self._follow_loop, args=(on_target, on_lost), daemon=True)
        self.follow_thread.start()
        return f"开始跟随 {self.follow_target}。"

    def _follow_loop(self, on_target, on_lost):
        cap = self._open()
        sx = sy = None
        last_sent = 0.0
        last_nx = last_ny = 0.0
        lost_since = None
        frames = 0
        try:
            while not self.follow_stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    continue
                detections = self._detect(frame)
                frames += 1
                hits = [d for d in detections if d.name.lower() == self.follow_target]
                if not hits:
                    if lost_since is None:
                        lost_since = time.monotonic()
                    elif on_lost and time.monotonic() - lost_since > LOST_AFTER_S:
                        on_lost()
                        lost_since = None
                    continue
                lost_since = None
                target = max(hits, key=lambda d: d.confidence)
                cx, cy = target.center
                nx = (cx - self.width / 2.0) / (self.width / 2.0)
                ny = (cy - self.height / 2.0) / (self.height / 2.0)
                sx = nx if sx is None else SMOOTHING * nx + (1 - SMOOTHING) * sx
                sy = ny if sy is None else SMOOTHING * ny + (1 - SMOOTHING) * sy

                now = time.monotonic()
                if abs(sx) < DEADZONE and abs(sy) < DEADZONE:
                    continue
                moved = max(abs(sx - last_nx), abs(sy - last_ny))
                if now - last_sent < MIN_INTERVAL or moved < MIN_STEP:
                    continue
                last_sent, last_nx, last_ny = now, sx, sy
                point = self.pixel_to_point(
                    self.width / 2.0 * (1 + sx), self.height / 2.0 * (1 + sy))
                log.info("follow %s: pixel=(%d,%d) norm=(%.2f,%.2f) point=%s",
                         self.follow_target, cx, cy, sx, sy,
                         [round(v, 1) for v in point])
                try:
                    on_target(point)
                except Exception as exc:      # never let a look failure kill tracking
                    log.error("look failed: %s", exc)
        finally:
            cap.release()

    def stop_following(self) -> str:
        self.follow_stop.set()
        t = self.follow_thread
        if t and t.is_alive():
            t.join(timeout=2.0)
        self.follow_thread = None
        target, self.follow_target = self.follow_target, None
        return f"已停止跟随 {target}。" if target else "当前没有在跟随。"

    def close(self):
        self.stop_following()
        if self._mp_hands:
            self._mp_hands.close()
