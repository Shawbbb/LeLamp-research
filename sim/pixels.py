"""8x5 LED matrix in the lamp head: vector scenes with sub-pixel anti-aliasing, presets, 60 FPS.

Coordinates: x 0..8 (left -> right), y 0..5 (top -> bottom); pixel (i, j) covers [i, i+1) x [j, j+1),
so its centre is (i + 0.5, j + 0.5). Shapes may sit at fractional positions: every pixel is the
average of 4x4 samples, so a dot moving 0.25 px per frame glides instead of jumping.

Colours are LED drive values 0-255 (same meaning as the old set_rgb_solid). The global
brightness cap (LED_MAX, like the old strip brightness 35) is applied here in float, then
temporal error diffusion turns it into integers, so dim anti-aliased edges keep their levels.

Scene JSON (what the LLM writes):
{
  "duration": 4,            # seconds to show; 0 = until replaced
  "period": 2,              # loop length for keyframes / waves (default: duration or 2)
  "background": [r, g, b],
  "shapes": [
    {"type": "circle", "x": 2.5, "y": 2, "r": 1, "color": [255, 200, 0]},
    {"type": "ring",   "x": 4, "y": 2.5, "r": 2, "width": 0.6, "color": [...]},
    {"type": "rect",   "x": 0, "y": 4, "w": 8, "h": 1, "color": [...]},
    {"type": "line",   "x1": 1, "y1": 1, "x2": 3, "y2": 2, "width": 0.7, "color": [...]},
    {"type": "polygon","points": [[x, y], ...], "color": [...]}
  ]
}
Every shape also takes alpha (0-1), dx / dy (offset), scale, rotate (degrees) and cx / cy
(centre for scale / rotate, default the shape's own centre). Any number can be animated:
  number                                       constant
  [[t, v], [t, v], ...]                        keyframes, t in seconds within the period
  {"base": b, "amp": a, "period": p, "phase": f}  b + a*sin(2*pi*(t/p + f))
A colour can be [r, g, b] or keyframes [[t, [r, g, b]], ...].
"""
import colorsys
import json
import math
import os
import threading
import time

import numpy as np

W, H = 8, 5
N = W * H
SS = 4                      # samples per pixel per axis
FPS = 60
OUT_HZ = int(os.getenv("LED_OUT_HZ", "120"))   # strip refreshes per second (dithering rate)
# Dark cut-off: channel levels below this (after the brightness cap) are switched off instead of
# dithered. At 120 Hz a pixel toggling between 0 and 1 flickers visibly; cutting the darkest
# fringe away avoids that, at the price of slightly harder edges on dim shapes.
DARK_CUT = float(os.getenv("LED_DARK_CUT", "1.0"))
LED_MAX = 35 / 255          # same overall brightness as the old strip setting (35)
FADE_S = 0.35               # base colour changes (solid) only
# Animation <-> animation / base transitions: the old picture keeps playing while the new one
# spreads out from the centre (each pixel crossfades for TRANS_PIX_S, starting up to TRANS_SPREAD_S
# later the further it is from the centre, plus a little jitter), so changes look like a soft bloom
# rather than a cut or a flat dissolve.
TRANS_S = 0.9
TRANS_PIX_S = 0.45
TRANS_SPREAD_S = TRANS_S - TRANS_PIX_S
MAX_SHAPES = 24
LAYOUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "led_layout.json")
DEFAULT_LAYOUT = {"serpentine": False, "flip_x": False, "flip_y": False}

# sample grid (H*SS, W*SS)
_sx = (np.arange(W * SS) + 0.5) / SS
_sy = (np.arange(H * SS) + 0.5) / SS
SX, SY = np.meshgrid(_sx, _sy)


class SceneError(ValueError):
    pass


# ---------------------------------------------------------------- animated values
def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SceneError(f"{what} 应该是数字，收到 {v!r}")
    return float(v)


def _ease(a, b, u):
    u = 0.5 - 0.5 * math.cos(math.pi * u)
    return a + (b - a) * u


class Value:
    """number | [[t, v], ...] | {"base", "amp", "period", "phase"}"""

    def __init__(self, spec, what, period):
        self.const = None
        self.keys = None
        self.wave = None
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            self.const = _num(spec, what)
        elif isinstance(spec, list) and spec and all(isinstance(k, list) and len(k) == 2 for k in spec):
            self.keys = sorted((_num(t, what + " 的关键帧时间"), _num(v, what)) for t, v in spec)
        elif isinstance(spec, dict):
            self.wave = (_num(spec.get("base", 0), what + ".base"), _num(spec.get("amp", 1), what + ".amp"),
                         _num(spec.get("period", period), what + ".period") or period,
                         _num(spec.get("phase", 0), what + ".phase"))
        else:
            raise SceneError(f"{what} 格式不对：{spec!r}")
        self.period = period

    def at(self, t):
        if self.const is not None:
            return self.const
        if self.wave:
            b, a, p, f = self.wave
            return b + a * math.sin(2 * math.pi * (t / p + f))
        return _keys_at(self.keys, t % self.period if self.period > 0 else t)


def _keys_at(keys, t):
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return _ease(v0, v1, (t - t0) / (t1 - t0) if t1 > t0 else 1.0)
    return keys[-1][1]


class Color:
    def __init__(self, spec, what, period):
        self.period = period
        if _is_rgb(spec):
            self.const = np.array([_chan(c, what) for c in spec], float)
            self.keys = None
        elif isinstance(spec, list) and spec and all(isinstance(k, list) and len(k) == 2 and _is_rgb(k[1])
                                                     for k in spec):
            self.const = None
            self.keys = sorted((_num(t, what + " 的关键帧时间"), np.array([_chan(c, what) for c in rgb], float))
                               for t, rgb in spec)
        else:
            raise SceneError(f"{what} 应该是 [r, g, b] 或 [[t, [r, g, b]], ...]，收到 {spec!r}")

    def at(self, t):
        if self.const is not None:
            return self.const
        tt = t % self.period if self.period > 0 else t
        k = self.keys
        if tt <= k[0][0]:
            return k[0][1]
        for (t0, c0), (t1, c1) in zip(k, k[1:]):
            if tt <= t1:
                u = (tt - t0) / (t1 - t0) if t1 > t0 else 1.0
                u = 0.5 - 0.5 * math.cos(math.pi * u)
                return c0 + (c1 - c0) * u
        return k[-1][1]


def _is_rgb(v):
    return isinstance(v, list) and len(v) == 3 and all(isinstance(c, (int, float)) and not isinstance(c, bool)
                                                      for c in v)


def _chan(c, what):
    c = _num(c, what)
    if not 0 <= c <= 255:
        raise SceneError(f"{what} 的颜色值要在 0-255，收到 {c}")
    return c


# ---------------------------------------------------------------- shapes
COMMON = ("alpha", "dx", "dy", "scale", "rotate", "cx", "cy")
FIELDS = {
    "circle": ("x", "y", "r"),
    "ring": ("x", "y", "r", "width"),
    "rect": ("x", "y", "w", "h"),
    "line": ("x1", "y1", "x2", "y2", "width"),
    "polygon": (),
}
DEFAULTS = {"alpha": 1.0, "dx": 0.0, "dy": 0.0, "scale": 1.0, "rotate": 0.0, "width": 1.0}


class Shape:
    def __init__(self, spec, i, period):
        if not isinstance(spec, dict):
            raise SceneError(f"shapes[{i}] 应该是对象")
        self.kind = spec.get("type")
        if self.kind not in FIELDS:
            raise SceneError(f"shapes[{i}].type 只能是 {', '.join(FIELDS)}，收到 {self.kind!r}")
        self.v = {}
        for f in FIELDS[self.kind] + COMMON:
            if f in spec:
                self.v[f] = Value(spec[f], f"shapes[{i}].{f}", period)
            elif f in DEFAULTS:
                self.v[f] = Value(DEFAULTS[f], f, period)
            elif f not in ("cx", "cy"):
                raise SceneError(f"shapes[{i}]（{self.kind}）缺少 {f}")
        self.points = None
        if self.kind == "polygon":
            pts = spec.get("points")
            if not (isinstance(pts, list) and 3 <= len(pts) <= 16):
                raise SceneError(f"shapes[{i}].points 要有 3-16 个 [x, y]")
            self.points = np.array([[_num(p[0], "points"), _num(p[1], "points")] for p in pts], float)
        self.color = Color(spec.get("color", [255, 255, 255]), f"shapes[{i}].color", period)

    def _centre(self, g):
        k = self.kind
        if k in ("circle", "ring"):
            return g("x"), g("y")
        if k == "rect":
            return g("x") + g("w") / 2, g("y") + g("h") / 2
        if k == "line":
            return (g("x1") + g("x2")) / 2, (g("y1") + g("y2")) / 2
        return tuple(self.points.mean(axis=0))

    def coverage(self, t):
        """Per-sample coverage (H*SS, W*SS) in 0..1 times alpha, and the colour."""
        vals = {f: v.at(t) for f, v in self.v.items()}
        g = vals.get
        a = max(0.0, min(1.0, g("alpha")))
        if a <= 0:
            return None, None
        c0 = self._centre(g)
        cx = g("cx") if "cx" in vals else c0[0]
        cy = g("cy") if "cy" in vals else c0[1]
        # inverse transform the samples into shape space: undo offset, rotation about c, scale about c
        x = SX - g("dx") - cx
        y = SY - g("dy") - cy
        rot = math.radians(g("rotate"))
        if rot:
            cr, sr = math.cos(rot), math.sin(rot)
            x, y = cr * x + sr * y, -sr * x + cr * y
        s = g("scale")
        if abs(s) < 1e-3:
            return None, None
        x = x / s + cx
        y = y / s + cy
        k = self.kind
        if k == "circle":
            m = (x - g("x")) ** 2 + (y - g("y")) ** 2 <= g("r") ** 2
        elif k == "ring":
            d = np.hypot(x - g("x"), y - g("y"))
            m = np.abs(d - g("r")) <= g("width") / 2
        elif k == "rect":
            m = (x >= g("x")) & (x < g("x") + g("w")) & (y >= g("y")) & (y < g("y") + g("h"))
        elif k == "line":
            x1, y1, x2, y2 = g("x1"), g("y1"), g("x2"), g("y2")
            vx, vy = x2 - x1, y2 - y1
            L2 = vx * vx + vy * vy
            u = np.clip(((x - x1) * vx + (y - y1) * vy) / L2, 0, 1) if L2 > 1e-9 else 0.0
            m = np.hypot(x - (x1 + u * vx), y - (y1 + u * vy)) <= g("width") / 2
        else:
            m = _inside(self.points, x, y)
        return m.astype(np.float32) * a, self.color.at(t)


def _inside(pts, x, y):
    inside = np.zeros(x.shape, bool)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= cond & (x < xi)
    return inside


# ---------------------------------------------------------------- animations
class Anim:
    """render(t) -> float array (H, W, 3), LED drive values 0..255. duration 0 = endless."""
    name = "anim"
    duration = 0.0

    def render(self, t):
        raise NotImplementedError


class Scene(Anim):
    def __init__(self, spec, name="custom", duration=None):
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except json.JSONDecodeError as e:
                raise SceneError(f"scene 不是合法 JSON：{e}")
        if not isinstance(spec, dict):
            raise SceneError("scene 应该是对象，含 shapes 列表")
        self.name = name
        self.duration = _num(spec.get("duration", 4) if duration is None else duration, "duration")
        self.duration = max(0.0, min(self.duration, 600.0))
        self.period = _num(spec.get("period", self.duration or 2.0), "period") or 2.0
        # "background" is accepted for old scenes but not drawn (house style: unlit background)
        shapes = spec.get("shapes", [])
        if not isinstance(shapes, list) or not shapes:
            raise SceneError("shapes 至少要有一个形状")
        if len(shapes) > MAX_SHAPES:
            raise SceneError(f"shapes 最多 {MAX_SHAPES} 个")
        self.shapes = [Shape(s, i, self.period) for i, s in enumerate(shapes)]

    def render(self, t):
        # House style: no background fill (pixels outside the shapes stay off) and pale colours.
        img = np.zeros((H * SS, W * SS, 3), np.float32)
        for s in self.shapes:
            cov, col = s.coverage(t)
            if cov is None:
                continue
            img += (soften(np.asarray(col, np.float32)) - img) * cov[..., None]
        return img.reshape(H, SS, W, SS, 3).mean(axis=(1, 3))


class Proc(Anim):
    """Procedural preset: fn(t, X, Y) on the pixel-centre grid."""

    def __init__(self, name, fn, duration=0.0):
        self.name, self.fn, self.duration = name, fn, duration

    def render(self, t):
        return np.clip(self.fn(t), 0, 255).astype(np.float32)


_PX, _PY = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)


def _hsv(h, s, v):
    h = np.asarray(h) % 1.0
    out = np.zeros(h.shape + (3,), np.float32)
    flat = out.reshape(-1, 3)
    for i, (hh, ss, vv) in enumerate(np.broadcast(h, s, v)):
        flat[i] = colorsys.hsv_to_rgb(hh, ss, vv)
    return out * 255



_SX, _SY = np.meshgrid((np.arange(W * SS) + 0.5) / SS, (np.arange(H * SS) + 0.5) / SS)
WHITE_STANDBY_A = (255, 228, 200)    # warm white
WHITE_STANDBY_B = (200, 206, 255)    # pale blue-lilac
# two blobs, each drifting on a slow non-repeating path (sum of incommensurate sines)
_BLOBS = [
    {"fx": (0.071, 0.113), "fy": (0.089, 0.137), "ph": (0.0, 1.3, 2.1, 0.4), "breath": 5.3, "bph": 0.0,
     "color": WHITE_STANDBY_A},
    {"fx": (0.083, 0.127), "fy": (0.061, 0.149), "ph": (2.7, 0.6, 1.1, 3.3), "breath": 6.1, "bph": 0.45,
     "color": WHITE_STANDBY_B},
]


def _standby(t):
    """Two breathing metaballs wandering around. Field sum r²/d² thresholded with a soft edge,
    computed on the supersampled grid so the blobs glide and merge smoothly."""
    field = np.zeros_like(_SX)
    col = np.zeros(_SX.shape + (3,), np.float32)
    for b in _BLOBS:
        fx, fy, ph = b["fx"], b["fy"], b["ph"]
        x = 4 + 2.6 * (0.6 * math.sin(2 * math.pi * fx[0] * t + ph[0]) + 0.4 * math.sin(2 * math.pi * fx[1] * t + ph[1]))
        y = 2.5 + 1.4 * (0.6 * math.sin(2 * math.pi * fy[0] * t + ph[2]) + 0.4 * math.sin(2 * math.pi * fy[1] * t + ph[3]))
        breath = 0.5 - 0.5 * math.cos(2 * math.pi * (t / b["breath"] + b["bph"]))
        r = 0.95 + 0.45 * breath
        f = r * r / ((_SX - x) ** 2 + (_SY - y) ** 2 + 0.05)
        field += f
        col += f[..., None] * (np.asarray(b["color"], np.float32) * (0.55 + 0.45 * breath))
    col /= np.maximum(field, 1e-6)[..., None]
    a = np.clip((field - 0.6) / 0.8, 0, 1)
    a = a * a * (3 - 2 * a)
    img = col * a[..., None]
    return img.reshape(H, SS, W, SS, 3).mean(axis=(1, 3))


# ---------------------------------------------------------------- visual style
# One look for everything on the matrix: pixels that are not part of the picture stay OFF (no
# background fill), lines are about one pixel wide, and colours are white or pale tints.
SAT = 0.45                       # saturation kept from colours written by the LLM


def soften(img, sat=SAT):
    """Pull colours toward white of the same brightness: (H, W, 3) or (3,) arrays."""
    img = np.asarray(img, np.float32)
    v = img.max(axis=-1, keepdims=True)
    return v + (img - v) * sat


WHITE = (255, 236, 214)          # warm white, the default face colour
ICE = (196, 214, 255)
MINT = (186, 255, 214)
PEACH = (255, 206, 168)
ROSE = (255, 176, 198)
LILAC = (214, 196, 255)
AMBER = (255, 214, 150)
CORAL = (255, 160, 145)


def _smooth(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    u = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9), 0.0, 1.0)
    return np.hypot(px - (ax + u * dx), py - (ay + u * dy))


# ---------------------------------------------------------------- face
# Two eyes and a mouth on the 8x5 grid (LeLamp-灯板表情-实现指令.md): eyes 2 px wide on columns 1-2
# and 5-6, up to 2 px tall, the mouth a 1 px curve on rows 3-4. Every parameter is smoothed
# (tau 90 ms), the eyes blink every 3-7 s and glance around a little, and while the lamp talks the
# mouth opens and closes with a speech-like rhythm.
FACE_KEYS = ("gaze_x", "gaze_y", "eye_open", "smile", "mouth_open", "happy", "slant", "wink",
             "mouth", "level")
FACE_BASE = {"gaze_x": 0.0, "gaze_y": 0.0, "eye_open": 1.0, "smile": 0.3, "mouth_open": 0.0,
             "happy": 0.0, "slant": 0.0, "wink": 0.0, "mouth": 1.0, "level": 1.0}
EXPRESSIONS = {
    "calm":      ({}, WHITE),
    "happy":     ({"smile": 1.0, "happy": 1.0}, WHITE),
    "love":      ({"smile": 0.9, "happy": 1.0}, ROSE),
    "sad":       ({"smile": -1.0, "eye_open": 0.6, "mouth_open": 0.0, "gaze_y": 0.6, "slant": -1.0}, ICE),
    "surprised": ({"smile": 0.0, "eye_open": 1.0, "mouth_open": 1.0, "gaze_y": -0.4}, WHITE),
    "sleepy":    ({"smile": 0.0, "eye_open": 0.15, "gaze_y": 0.5, "level": 0.7}, AMBER),
    "angry":     ({"smile": -0.6, "eye_open": 0.8, "slant": 1.0}, CORAL),
    "thinking":  ({"smile": 0.0, "eye_open": 0.8, "gaze_x": 0.7, "gaze_y": -0.8}, LILAC),
    "listening": ({"smile": 0.15, "eye_open": 1.0}, ICE),
    "wink":      ({"smile": 0.9, "wink": 1.0}, WHITE),
    "confused":  ({"smile": -0.3, "eye_open": 0.85, "gaze_x": -0.6, "slant": 0.5}, PEACH),
    "asleep":    ({"eye_open": 0.0, "smile": 0.0, "mouth": 0.0, "level": 0.45, "gaze_y": 0.6}, AMBER),
}
FACE_TAU = 0.09


class Face(Anim):
    """Live face. express(name, hold) changes the expression (back to `default` after hold
    seconds, 0 = keep); talking_fn() -> bool makes the mouth move."""
    name = "face"
    duration = 0.0

    def __init__(self, expression="calm", talking_fn=None, seed=None):
        import random
        self.rng = random.Random(seed)
        self.talking_fn = talking_fn
        self.default = expression
        self.cur = dict(FACE_BASE)
        self.col = np.array(WHITE, np.float32)
        self.expr, self.until = expression, 0.0
        self._set(expression)
        self.cur.update(self.target)
        self.col = self.tcol.copy()
        self.last_t = None
        self.next_blink = self.rng.uniform(3, 7)
        self.blink_t = -1.0
        self.next_glance = self.rng.uniform(1.5, 4)
        self.glance = (0.0, 0.0)
        self.lock = threading.Lock()

    def _set(self, name):
        params, col = EXPRESSIONS[name]
        self.target = dict(FACE_BASE, **params)
        self.tcol = np.array(col, np.float32)

    def express(self, name, hold=0.0):
        if name not in EXPRESSIONS:
            raise SceneError(f"没有表情 {name}，可用：{', '.join(EXPRESSIONS)}")
        with self.lock:
            self.expr = name
            self._set(name)
            self.until = (time.monotonic() + hold) if hold else 0.0

    def set_default(self, name):
        with self.lock:
            self.default = name
            if not self.until:
                self.expr = name
                self._set(name)

    def render(self, t):
        with self.lock:
            now = time.monotonic()
            if self.until and now >= self.until:
                self.until, self.expr = 0.0, self.default
                self._set(self.default)
            dt = 0.0 if self.last_t is None else max(0.0, min(0.2, t - self.last_t))
            self.last_t = t
            a = 1 - math.exp(-dt / FACE_TAU) if dt else 1.0
            tgt = dict(self.target)
            # small glances while the expression does not set a gaze of its own
            if t >= self.next_glance:
                self.next_glance = t + self.rng.uniform(1.5, 4.5)
                self.glance = (0.0, 0.0) if self.rng.random() < 0.35 else \
                    (self.rng.uniform(-0.6, 0.6), self.rng.uniform(-0.3, 0.3))
            if abs(tgt["gaze_x"]) < 0.05 and abs(tgt["gaze_y"]) < 0.05:
                tgt["gaze_x"], tgt["gaze_y"] = self.glance
            talking = bool(self.talking_fn and self.talking_fn())
            if talking:
                m = 0.45 + 0.45 * math.sin(13 * t) * math.sin(4.1 * t + 1) + 0.15 * math.sin(29 * t)
                tgt["mouth_open"] = max(tgt["mouth_open"] * 0.5, min(1.0, max(0.0, m)))
                tgt["mouth"] = 1.0
            for k in FACE_KEYS:
                rate = min(1.0, a * 2.5) if (k == "mouth_open" and talking) else a
                self.cur[k] += (tgt[k] - self.cur[k]) * rate
            self.col += (self.tcol - self.col) * a
            p = dict(self.cur)
            if t >= self.next_blink and tgt["eye_open"] > 0.3:
                self.blink_t, self.next_blink = t, t + self.rng.uniform(3, 7)
            e = (t - self.blink_t) / 0.16
            blink = abs(1 - 2 * e) if 0 <= e <= 1 else 1.0
            col = self.col.copy()
        return face_image(p, col, blink)


def face_image(p, col, blink=1.0):
    X, Y = _SX, _SY
    cov = np.zeros_like(X)
    gx, gy = p["gaze_x"], p["gaze_y"]
    bottom = 2 + 0.5 * gy
    for side, e, closed in ((1, 2 + gx, 0.0), (-1, 6 + gx, p["wink"])):
        op = p["eye_open"] * blink * (1 - closed)
        eye_h = 0.5 + 1.5 * op
        top = bottom - eye_h
        dxe = (X - e) * side                     # > 0 toward the nose
        sl = p["slant"]
        top_line = top + abs(sl) * 0.5 * (1 + (dxe if sl > 0 else -dxe)) * (eye_h > 1.0)
        rect = (np.abs(X - e) <= 1) & (Y <= bottom) & (Y >= np.maximum(top, top_line))
        rect = rect.astype(np.float32)
        if p["happy"] > 0.01 and closed < 0.5:
            d = np.minimum(_seg_dist(X, Y, e - 1, bottom, e, bottom - 1.4),
                           _seg_dist(X, Y, e, bottom - 1.4, e + 1, bottom))
            arc = (d <= 0.42).astype(np.float32)
            rect = rect * (1 - p["happy"]) + arc * p["happy"]
        if closed > 0.5:                          # wink: the closed eye as a smiling ^ line
            d = np.minimum(_seg_dist(X, Y, e - 1, bottom, e, bottom - 0.9),
                           _seg_dist(X, Y, e, bottom - 0.9, e + 1, bottom))
            rect = (d <= 0.4).astype(np.float32)
        cov = np.maximum(cov, rect)
    if p["mouth"] > 0.01:
        s, m = p["smile"], p["mouth_open"]
        y_mid = 4.5 - max(0.0, -s)
        y_end = 4.5 - max(0.0, s)
        half_w = (3 + 0.9 * abs(s)) * (1 - 0.35 * m)
        half_t = 0.35 + 0.65 * m
        u = (X - 4) / half_w
        yc = y_mid + (y_end - y_mid) * u * u - 0.5 * m
        mouth = ((np.abs(u) <= 1) & (np.abs(Y - yc) <= half_t)).astype(np.float32) * p["mouth"]
        cov = np.maximum(cov, mouth)
    k = cov.reshape(H, SS, W, SS).mean(axis=(1, 3))
    b = _smooth(0.1, 0.9, k) * p["level"]
    return b[..., None] * col[None, None, :]


class FaceStill(Anim):
    """One expression as a stand-alone animation (CLI / previews); main_agent uses a live Face."""

    def __init__(self, name, duration=0.0):
        self.name, self.duration = name, duration
        self.face = Face(name, seed=1)

    def render(self, t):
        return self.face.render(t)


# ---------------------------------------------------------------- grid patterns
# {"palette": {"Y": [r, g, b]}, "frames": [[8-char rows x 5], ...], "fps": 2, "hold_s": 4}
# '.' is an unlit pixel. Pixel art for symbols the vector shapes draw poorly.
class Pattern(Anim):
    def __init__(self, spec, name="pattern", duration=None, soft=True):
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except json.JSONDecodeError as e:
                raise SceneError(f"pattern 不是合法 JSON：{e}")
        if not isinstance(spec, dict):
            raise SceneError("pattern 应该是对象，含 palette 和 frames")
        pal = spec.get("palette")
        if not isinstance(pal, dict) or not 1 <= len(pal) <= 4:
            raise SceneError("palette 要有 1-4 种颜色，如 {\"W\": [255, 236, 214]}")
        colors = {}
        for ch, c in pal.items():
            if not isinstance(ch, str) or len(ch) != 1 or ch == ".":
                raise SceneError(f"palette 的键要是单个字符且不能是 '.'，收到 {ch!r}")
            if not _is_rgb(c):
                raise SceneError(f"palette[{ch}] 应该是 [r, g, b]")
            rgb = np.array([_chan(v, f"palette[{ch}]") for v in c], np.float32)
            colors[ch] = soften(rgb) if soft else rgb
        frames = spec.get("frames")
        if isinstance(frames, list) and frames and all(isinstance(r, str) for r in frames):
            frames = [frames]                       # a single frame given without the outer list
        if not isinstance(frames, list) or not 1 <= len(frames) <= 6:
            raise SceneError("frames 要有 1-6 帧，每帧 5 行、每行 8 个字符")
        self.frames = []
        for fi, fr in enumerate(frames):
            if not isinstance(fr, list) or len(fr) != H or not all(isinstance(r, str) and len(r) == W for r in fr):
                raise SceneError(f"frames[{fi}] 要是 5 个字符串，每个正好 8 个字符")
            img = np.zeros((H, W, 3), np.float32)
            for y, row in enumerate(fr):
                for x, ch in enumerate(row):
                    if ch == ".":
                        continue
                    if ch not in colors:
                        raise SceneError(f"frames[{fi}] 第 {y + 1} 行用了 palette 里没有的字符 {ch!r}")
                    img[y, x] = colors[ch]
            self.frames.append(img)
        self.fps = max(0.5, min(8.0, _num(spec.get("fps", 2), "fps")))
        hold = max(1.0, min(15.0, _num(spec.get("hold_s", 4), "hold_s")))
        self.duration = hold if duration is None else max(0.0, min(float(duration), 600.0))
        self.name = name

    def render(self, t):
        n = len(self.frames)
        if n == 1:
            return self.frames[0]
        f = t * self.fps
        i = int(f) % n
        u = f - int(f)
        blend = 0.12 * self.fps                     # ~120 ms cross-fade into the next frame
        if u > 1 - blend:
            w = (u - (1 - blend)) / blend
            w = w * w * (3 - 2 * w)
            return self.frames[i] * (1 - w) + self.frames[(i + 1) % n] * w
        return self.frames[i]


PATTERNS = {
    "question": {"palette": {"Y": list(AMBER)}, "frames": [[
        "..YYYY..", ".YY..YY.", "....YY..", "........", "....YY.."]], "hold_s": 2.5},
    "exclaim": {"palette": {"O": list(PEACH)}, "frames": [[
        "...OO...", "...OO...", "...OO...", "........", "...OO..."]], "hold_s": 2.5},
    "check": {"palette": {"G": list(MINT)}, "frames": [[
        ".......G", "......G.", "G....G..", ".G..G...", "..GG...."]], "hold_s": 2.5},
    "cross": {"palette": {"R": list(CORAL)}, "frames": [[
        ".R...R..", "..R.R...", "...R....", "..R.R...", ".R...R.."]], "hold_s": 2.5},
    "heart": {"palette": {"P": list(ROSE)}, "fps": 2.5, "frames": [
        [".PP..PP.", "PPPPPPPP", ".PPPPPP.", "..PPPP..", "...PP..."],
        ["........", ".PP.PP..", ".PPPPP..", "..PPP...", "...P...."]], "hold_s": 4},
    "arrow": {"palette": {"W": list(WHITE)}, "fps": 4, "frames": [
        [".....W..", ".....WW.", "WWWWWWWW", ".....WW.", ".....W.."],
        ["....W...", "....WW..", "WWWWWWW.", "....WW..", "....W..."]], "hold_s": 3},
}
# the heart's second frame should stay centred on the same columns as the first
PATTERNS["heart"]["frames"][1] = ["........", "..P..P..", ".PPPPPP.", "..PPPP..", "...PP..."]


# ---------------------------------------------------------------- procedural presets
def _breathe(t):
    """A soft round glow in the middle that breathes; the edge pixels stay dark."""
    b = 0.5 - 0.5 * math.cos(2 * math.pi * t / 4.5)
    r = 1.3 + 1.2 * b
    d = np.hypot((_SX - 4) / 1.0, (_SY - 2.5) / 0.8)
    k = _smooth(r + 0.4, r - 0.6, d) * (0.35 + 0.65 * b)
    img = k[..., None] * np.array(WHITE, np.float32)
    return img.reshape(H, SS, W, SS, 3).mean(axis=(1, 3))


def _scanning(t):
    """A thin pale line sweeping left and right with a short trail."""
    x = 4 + 3.6 * math.sin(2 * math.pi * t / 2.0)
    v = math.cos(2 * math.pi * t / 2.0)
    out = np.zeros((H, W, 3), np.float32)
    for k, a in ((0, 1.0), (1, 0.35), (2, 0.12)):
        xx = x - math.copysign(0.9 * k, v)
        w = np.clip(1 - np.abs(_PX - xx) / 0.7, 0, 1) * a
        out = np.maximum(out, w[..., None] * np.array(ICE, np.float32))
    return out


def _rainbow(t):
    return soften(_hsv(_PX / W * 0.9 + _PY * 0.04 - t * 0.25, 0.9, 0.8), 0.5)


def _sparkle(t):
    out = np.zeros((H, W, 3), np.float32)
    for k in range(6):
        ph = (t * 0.7 + k * 0.137) % 1.0
        rng = np.random.default_rng(int(t * 0.7 + k * 0.137) * 31 + k)
        x, y = rng.integers(0, W), rng.integers(0, H)
        out[y, x] = np.maximum(out[y, x], np.array(WHITE, np.float32) * math.sin(math.pi * ph) ** 2)
    return out


def _rain(t):
    out = np.zeros((H, W, 3), np.float32)
    for x in range(1, W, 2):
        sp = 2.6 + (x * 37 % 5) * 0.3
        y = ((t * sp + x * 1.7) % (H + 3)) - 1.5
        d = np.clip(1 - np.abs(_PY[:, x] - y) / 1.0, 0, 1) ** 1.5
        out[:, x] = np.maximum(out[:, x], np.outer(d, ICE))
    return out


PROCEDURAL = {"breathe": _breathe, "scanning": _scanning, "rainbow": _rainbow, "sparkle": _sparkle,
              "rain": _rain, "standby": _standby}
FACE_INFO = {
    "calm": "平静的眼睛和浅笑（醒着时的默认脸）", "happy": "弯弯的笑眼，开心", "love": "粉色笑眼，喜欢、感谢",
    "sad": "垂眼、嘴角向下，难过", "surprised": "眼睛向上、嘴张开，惊讶", "sleepy": "眯眼，困了",
    "angry": "眉头压低，生气（开玩笑地）", "thinking": "眼睛看向右上，思考", "listening": "睁眼认真听",
    "wink": "眨一只眼，调皮", "confused": "斜眼、嘴角微撇，疑惑", "asleep": "闭眼，睡着",
}
PATTERN_INFO = {
    "question": "问号，没听懂、疑问", "exclaim": "感叹号，注意、提醒", "check": "对勾，好的、成功",
    "cross": "叉号，不行、失败", "heart": "跳动的爱心", "arrow": "向右移动的箭头，方向、下一步",
}
PROC_INFO = {
    "breathe": "中间一团柔光呼吸，平静、放松", "scanning": "一条细光左右扫，在找东西",
    "rainbow": "淡彩流动，庆祝", "sparkle": "零星白光闪烁，惊喜", "rain": "细雨落下，忧郁",
    "standby": "两个呼吸的融球慢慢游动，待机",
}
PRESET_INFO = {**FACE_INFO, **PATTERN_INFO, **PROC_INFO}


def preset(name, duration=None):
    name = str(name).strip()
    if name in PROCEDURAL:
        return Proc(name, PROCEDURAL[name], 0.0 if duration is None else float(duration))
    if name in PATTERNS:
        return Pattern(PATTERNS[name], name=name, duration=duration, soft=False)
    if name in EXPRESSIONS:
        return FaceStill(name, 0.0 if duration is None else float(duration))
    raise SceneError(f"没有预设动画 {name}，可用：{', '.join(PRESET_INFO)}")


# ---------------------------------------------------------------- output
def load_layout():
    lay = dict(DEFAULT_LAYOUT)
    if os.path.exists(LAYOUT_FILE):
        lay.update(json.load(open(LAYOUT_FILE)))
    return lay


def index_map(layout):
    """(H, W) -> strip index."""
    idx = np.zeros((H, W), int)
    for y in range(H):
        for x in range(W):
            xx = W - 1 - x if layout.get("flip_x") else x
            yy = H - 1 - y if layout.get("flip_y") else y
            if layout.get("serpentine") and yy % 2 == 1:
                xx = W - 1 - xx
            idx[y, x] = yy * W + xx
    return idx


class Strip:
    """rpi_ws281x strip at full hardware brightness; Pixels does the scaling and dithering."""

    def __init__(self, pin=12, count=N):
        from rpi_ws281x import PixelStrip
        self.count = count
        self.s = PixelStrip(count, pin, 800000, 10, False, 255, 0)
        self.s.begin()

    def write(self, vals):
        """vals: list of N (r, g, b) ints, strip order."""
        for i, (r, g, b) in enumerate(vals):
            self.s.setPixelColor(i, (int(r) << 16) | (int(g) << 8) | int(b))
        self.s.show()

    def write_packed(self, vals):
        """vals: list of N 0xRRGGBB ints, strip order."""
        set_px = self.s.setPixelColor
        for i, v in enumerate(vals):
            set_px(i, v)
        self.s.show()

    def close(self):
        self.write([(0, 0, 0)] * self.count)


class Pixels:
    """Owns the matrix. solid() sets the base light; play() shows an animation on top for its
    duration, then fades back. A preview (hex string) goes to `preview(msg)` ~15 times a second."""

    def __init__(self, strip=None, preview=None, fps=FPS, max_level=LED_MAX, out_hz=OUT_HZ):
        self.strip, self.preview = strip, preview
        self.fps, self.max_level, self.out_hz = fps, max_level, out_hz
        self.out_rate = 0.0
        self.k = 0
        self.phase = np.random.default_rng(3).integers(0, 12, (H, W, 1)).astype(np.float32)
        self.idx = index_map(load_layout()).ravel()
        self.base = np.zeros((H, W, 3), np.float32)
        self.base_color = (0, 0, 0)
        self.anim, self.anim_t0 = None, 0.0
        self.base_anim, self.base_t0 = None, 0.0   # shown instead of the solid base (the face)
        self.prev, self.fade_t0 = np.zeros((H, W, 3), np.float32), -1e9
        self.fade_len = FADE_S
        self.old = None                      # (anim, t0) still rendered while a transition runs
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot((xx - (W - 1) / 2) / (W / 2), (yy - (H - 1) / 2) / (W / 2))
        jit = np.random.default_rng(5).random((H, W)).astype(np.float32) * 0.25
        delay = (d / d.max()) * 0.75 + jit
        self.delay = (delay / delay.max() * TRANS_SPREAD_S)[..., None]
        self.out = np.zeros((H, W, 3), np.float32)
        self.err = np.zeros((H, W, 3), np.float32)
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.last_preview = 0.0

    # ---- control
    def _start_fade(self, length=FADE_S, keep_old=False):
        """Begin a transition from what is on screen now. keep_old: the outgoing animation keeps
        moving during the transition instead of freezing on its last frame."""
        self.prev = self.out.copy()
        self.fade_t0 = time.monotonic()
        self.fade_len = length
        self.old = (self.anim, self.anim_t0) if keep_old and self.anim else None

    def solid(self, color, keep_anim=False):
        """Fill the whole matrix with one colour (the lamp used as a light). Replaces the face."""
        with self.lock:
            self._start_fade(TRANS_S if self.base_anim is not None else FADE_S,
                             keep_old=self.base_anim is not None and not self.anim)
            if self.base_anim is not None and not self.anim:
                self.old = (self.base_anim, self.base_t0)
            self.base_anim = None
            self.base_color = tuple(int(c) for c in color)
            self.base[:] = self.base_color
            if not keep_anim:
                self.anim = None

    def set_base(self, anim):
        """Show `anim` (endless, e.g. the face) whenever no other animation plays."""
        with self.lock:
            if not self.anim:
                self._start_fade(TRANS_S, keep_old=False)
            self.base_anim, self.base_t0 = anim, time.monotonic()

    def play(self, anim: Anim):
        with self.lock:
            self._start_fade(TRANS_S, keep_old=True)
            self.anim, self.anim_t0 = anim, time.monotonic()

    def stop_anim(self):
        with self.lock:
            if self.anim:
                self._start_fade(TRANS_S, keep_old=True)
                self.anim = None

    def current(self):
        """(animation name or None, seconds left or None, base colour)."""
        with self.lock:
            a = self.anim
            if not a:
                return None, None, self.base_color
            left = a.duration - (time.monotonic() - self.anim_t0) if a.duration else None
            return a.name, left, self.base_color

    # ---- loop
    def start(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _frame(self, now):
        with self.lock:
            a = self.anim
            if a and a.duration and now - self.anim_t0 >= a.duration:
                self._start_fade(TRANS_S, keep_old=True)
                self.anim = a = None
            if a:
                try:
                    img = a.render(now - self.anim_t0)
                except Exception:
                    self.anim = a = None
                    img = self.base
            elif self.base_anim is not None:
                try:
                    img = self.base_anim.render(now - self.base_t0)
                except Exception:
                    self.base_anim = None
                    img = self.base
            else:
                img = self.base
            el = now - self.fade_t0
            if el < self.fade_len:
                prev = self.prev
                if self.old:
                    oa, ot0 = self.old
                    try:
                        prev = oa.render(now - ot0)
                    except Exception:
                        self.old = None
                if self.fade_len >= TRANS_S:
                    u = np.clip((el - self.delay) / TRANS_PIX_S, 0.0, 1.0)
                else:
                    u = np.float32(el / self.fade_len)
                u = u * u * (3 - 2 * u)
                img = prev + (img - prev) * u
            else:
                self.old = None
            self.out = np.clip(img, 0, 255).astype(np.float32)
            return self.out

    def _dither(self, want):
        """Float levels -> integers with short, regular duty patterns.

        Plain error diffusion of a small fraction (e.g. 1.15) emits one extra step every ~7
        refreshes, i.e. a pulse train at ~40 Hz, which the eye sees as flicker on dim edges. Here
        the fraction is rounded to m/D with a small D, and the m extra steps are spread evenly
        over every D refreshes, so the slowest possible pattern repeats at out_hz / D. D grows with
        the level (2 below level 2, up to 6 from level 8) because a one-step change matters less
        on a brighter pixel. Each pixel has its own phase so neighbours do not pulse together."""
        n = np.floor(want)
        D = np.where(n < 2, 2, np.where(n < 4, 3, np.where(n < 8, 4, 6)))
        m = np.round((want - n) * D)
        k = self.k + self.phase
        q = n + np.floor((k + 1) * m / D) - np.floor(k * m / D)
        self.k = (self.k + 1) % 12          # 12 = lcm(2, 3, 4, 6)
        q = np.where(want < DARK_CUT, 0, q)  # dark cut-off: no 0<->1 flicker on dim fringes
        return np.clip(q, 0, 255)

    def _loop(self):
        """Scenes are rendered at `fps`; the strip is refreshed `out_hz` times a second from the
        latest frame, each refresh with fresh temporal dithering. At 60 Hz a pixel alternating
        between levels 1 and 2 flickers visibly; at a few hundred Hz the eye only sees the average."""
        dt_out = 1.0 / (self.out_hz if self.strip else self.fps)
        dt_render = 1.0 / self.fps
        nxt = time.monotonic()
        next_render = 0.0
        img = self.out
        n_out, t_stat = 0, time.monotonic()
        while self.running:
            now = time.monotonic()
            if now >= next_render:
                img = self._frame(now)
                next_render = now + dt_render
            if self.strip:
                q = self._dither(img * self.max_level)
                packed = (q[..., 0].astype(np.int64) << 16 | q[..., 1].astype(np.int64) << 8
                          | q[..., 2].astype(np.int64)).ravel()
                vals = np.empty(N, np.int64)
                vals[self.idx] = packed
                try:
                    self.strip.write_packed(vals.tolist())
                except Exception:
                    pass
                n_out += 1
                if now - t_stat > 10:
                    self.out_rate = n_out / (now - t_stat)
                    n_out, t_stat = 0, now
            if self.preview and now - self.last_preview > 1 / 15:
                self.last_preview = now
                try:
                    self.preview({"type": "led", "w": W, "h": H,
                                  "px": "".join(f"{int(r):02x}{int(g):02x}{int(b):02x}"
                                                for r, g, b in img.reshape(N, 3))})
                except Exception:
                    pass
            nxt += dt_out
            time.sleep(max(0.0, nxt - time.monotonic()))
            if time.monotonic() - nxt > 0.5:
                nxt = time.monotonic()

    # RGBService-compatible calls used by main_lamp / main_agent
    def dispatch(self, event, payload):
        if event == "solid":
            self.solid(payload)

    def stop(self):
        self.close()

    def close(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.strip:
            try:
                self.strip.close()
            except Exception:
                pass


# ---------------------------------------------------------------- CLI
def _ascii(img):
    chars = " .:-=+*#%@"
    lines = []
    for y in range(H):
        lines.append("".join(chars[min(9, int(img[y, x].max() / 256 * 10))] * 2 for x in range(W)))
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ascii", "play", "layout", "bench"])
    ap.add_argument("name", nargs="?", default="happy")
    ap.add_argument("--secs", type=float, default=6)
    a = ap.parse_args()
    if a.cmd == "ascii":
        an = preset(a.name)
        for t in (0, 0.25, 0.5):
            print(f"--- {a.name} t={t}")
            print(_ascii(an.render(t)))
        return
    if a.cmd == "bench":
        for n in PRESET_INFO:
            an = preset(n)
            t0 = time.perf_counter()
            for i in range(60):
                an.render(i / 60)
            print(f"{n:10s} {(time.perf_counter() - t0) / 60 * 1000:.2f} ms/frame")
        return
    strip = Strip()
    px = Pixels(strip)
    px.start()
    try:
        if a.cmd == "layout":
            # strip order test: pixel 0 red, 1 green, 2 blue, then one white dot walking along the strip
            raw = [(0, 0, 0)] * N
            raw[0], raw[1], raw[2] = (90, 0, 0), (0, 90, 0), (0, 0, 90)
            px.running = False
            px.thread.join()
            strip.write(raw)
            time.sleep(a.secs)
            for i in range(N):
                raw = [(0, 0, 0)] * N
                raw[i] = (60, 60, 60)
                strip.write(raw)
                time.sleep(0.25)
        else:
            px.play(preset(a.name))
            time.sleep(a.secs)
    finally:
        px.close()


if __name__ == "__main__":
    main()
