"""LeLamp kinematics from the calibrated digital twin.

Joint values are lelamp RANGE_M100_100 units (what send_action / recordings use).
Cartesian frame: origin at the base centre on the table, Z up, mm, same axes
as Robot.step (the twin page shows the same numbers).

  q (units) --calib--> angle from STEP pose (deg) --geometry--> head pos / dir

Standard library only, so it also runs on the Pi system Python.

  python3 kinematics.py                      # self test
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
JOINTS = ["base_yaw", "base_pitch", "elbow_pitch", "wrist_roll", "wrist_pitch"]
GEOM_FILE = os.path.join(HERE, "twin_geometry.json")
CALIB_FILE = os.path.join(HERE, "twin_calib.json")
# Joint limits in units: calibration range is -100..100, keep a margin to the end stops.
SAFE = {j: (-92.0, 92.0) for j in JOINTS}
SAFE["elbow_pitch"] = (-92.0, 99.0)     # rest pose folds the elbow to ~98

# Servo horn parts [drive, idler] per joint and the head parts, as in web/twin.html.
_HORNS = {"base_yaw": (22, 23), "base_pitch": (30, 28), "elbow_pitch": (43, 49),
          "wrist_roll": (10, 16), "wrist_pitch": (40, 35)}
_HEAD, _DIFFUSER = 6, 7


# ---------------------------------------------------------------- vector helpers
def _sub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def _add(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def _norm(v):
    n = math.sqrt(_dot(v, v)) or 1.0
    return [v[0] / n, v[1] / n, v[2] / n]


def _rot(v, k, t):
    """Rodrigues: rotate v about unit axis k by t radians."""
    c, s = math.cos(t), math.sin(t)
    kx, kd = _cross(k, v), _dot(k, v)
    return [v[i] * c + kx[i] * s + k[i] * kd * (1 - c) for i in range(3)]


# ---------------------------------------------------------------- geometry
def build_geometry(meshes=os.path.join(HERE, "web", "robot_meshes.json")):
    """Extract joint axes/pivots and head frame from the STEP meshes (run once on the Mac)."""
    parts = json.load(open(meshes))["parts"]

    def centre(i):
        p = parts[i]["pos"]
        return [(min(p[a::3]) + max(p[a::3])) / 2 for a in range(3)]

    geom = {"axis": {}, "pivot": {}}
    for j, (d, i) in _HORNS.items():
        cd, ci = centre(d), centre(i)
        geom["axis"][j] = _norm(_sub(cd, ci))
        geom["pivot"][j] = [(x + y) / 2 for x, y in zip(cd, ci)]
    geom["head_pos"] = centre(_DIFFUSER)
    geom["head_dir"] = _norm(_sub(centre(_DIFFUSER), centre(_HEAD)))
    with open(GEOM_FILE, "w") as f:
        json.dump(geom, f, indent=1)
    return geom


class Lamp:
    def __init__(self, geom_file=GEOM_FILE, calib_file=CALIB_FILE):
        if not os.path.exists(geom_file):
            build_geometry()
        self.g = json.load(open(geom_file))
        self.c = json.load(open(calib_file))

    # units <-> degrees (relative to the STEP assembly pose)
    def to_deg(self, q):
        c = self.c
        return {j: c[j]["ref_deg"] + c[j]["sign"] * c[j]["k"] * (q[j] - c[j]["zero"]) for j in JOINTS}

    def to_units(self, deg):
        c = self.c
        return {j: c[j]["zero"] + (deg[j] - c[j]["ref_deg"]) / (c[j]["sign"] * c[j]["k"]) for j in JOINTS}

    def fk(self, q):
        """Joint units -> (head position mm, unit beam direction)."""
        a = self.to_deg(q)
        p, d = list(self.g["head_pos"]), list(self.g["head_dir"])
        for j in reversed(JOINTS):           # child-most joint first, in STEP coordinates
            k, c, t = self.g["axis"][j], self.g["pivot"][j], math.radians(a[j])
            p = _add(_rot(_sub(p, c), k, t), c)
            d = _rot(d, k, t)
        return p, d

    def fk_frame(self, q):
        """Joint units -> (head pos, beam dir, side, up): an orthonormal frame fixed to the head.

        side/up are the head's own axes (they turn with wrist_roll), defined at the STEP pose as
        side = beam x Z and up = side x beam. The head camera is calibrated against this frame."""
        a = self.to_deg(q)
        p, d = list(self.g["head_pos"]), list(self.g["head_dir"])
        s = _norm(_cross(d, [0.0, 0.0, 1.0]))
        if _dot(s, s) < 0.5:                 # beam vertical at the STEP pose: use X for the side axis
            s = _norm(_cross(d, [1.0, 0.0, 0.0]))
        for j in reversed(JOINTS):
            k, c, t = self.g["axis"][j], self.g["pivot"][j], math.radians(a[j])
            p = _add(_rot(_sub(p, c), k, t), c)
            d = _rot(d, k, t)
            s = _rot(s, k, t)
        return p, d, s, _cross(s, d)

    def ik(self, pos=None, look_at=None, beam=None, q0=None, q_rest=None, w_pos=1.0, w_dir=300.0,
           w_rest=0.02, iters=300, min_dist=None, w_dist=0.05, step=8.0):
        """Find joint units that reach the goals, starting from q0.

        pos      : head position target (mm)
        look_at  : point the beam should aim at (mm)
        beam     : beam direction target (unit vector), alternative to look_at
        min_dist : keep the head at least this far (mm) from look_at (soft, w_dist)
        Cost is a weighted sum; w_rest pulls the solution towards q_rest (default q0), which picks
        one posture out of the many that aim the same way.
        Returns (q, info) with info = {"pos_err_mm", "dir_err_deg"}.
        """
        q0 = dict(q0 or self.to_units({j: self.c[j]["ref_deg"] for j in JOINTS}))
        x = [q0[j] for j in JOINTS]
        q_rest = dict(q_rest or q0)

        def cost(xv):
            q = dict(zip(JOINTS, xv))
            p, d = self.fk(q)
            e = 0.0
            if pos is not None:
                e += w_pos * _dot(_sub(p, pos), _sub(p, pos))
            want = _norm(_sub(look_at, p)) if look_at is not None else (_norm(beam) if beam else None)
            if want is not None:
                e += w_dir * (1 - _dot(d, want)) * 1000
            if min_dist and look_at is not None:
                short = min_dist - math.dist(p, look_at)
                if short > 0:
                    e += w_dist * short * short
            e += w_rest * sum((xv[i] - q_rest[j]) ** 2 for i, j in enumerate(JOINTS))
            return e

        # coordinate-wise pattern search with shrinking step: no numpy needed, ~ms per call
        f = cost(x)
        for _ in range(iters):
            improved = False
            for i, j in enumerate(JOINTS):
                for s in (step, -step):
                    y = list(x)
                    y[i] = max(SAFE[j][0], min(SAFE[j][1], y[i] + s))
                    fy = cost(y)
                    if fy < f:
                        x, f, improved = y, fy, True
                        break
            if not improved:
                step /= 2
                if step < 0.05:
                    break
        q = dict(zip(JOINTS, x))
        p, d = self.fk(q)
        info = {}
        if pos is not None:
            info["pos_err_mm"] = math.dist(p, pos)
        want = _norm(_sub(look_at, p)) if look_at is not None else (_norm(beam) if beam else None)
        if want is not None:
            info["dir_err_deg"] = math.degrees(math.acos(max(-1, min(1, _dot(d, want)))))
        return q, info


if __name__ == "__main__":
    build_geometry()
    lamp = Lamp()
    ref_q = {j: lamp.c[j]["zero"] for j in JOINTS}
    p, d = lamp.fk(ref_q)
    print("reference pose units", {j: round(v, 1) for j, v in ref_q.items()})
    print("  head pos", [round(v) for v in p], "beam", [round(v, 2) for v in d])
    q2 = lamp.to_units(lamp.to_deg(ref_q))
    assert all(abs(q2[j] - ref_q[j]) < 1e-9 for j in JOINTS)
    for tgt in ([-300, 0, 0], [-200, 150, 0], [-250, -150, 0], [-400, 0, 300]):
        q, info = lamp.ik(look_at=tgt, q0=ref_q)
        print("look_at", tgt, "->", {j: round(v, 1) for j, v in q.items()}, {k: round(v, 1) for k, v in info.items()})
