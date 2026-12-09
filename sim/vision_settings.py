"""Background vision settings shared by main_agent.py (uses them) and the web panel (edits them).

No heavy imports here: lamp_ctl.py runs on the system python without OpenCV. The panel writes
SETTINGS_FILE; main_agent.py re-reads it when it changes, so new values apply within a second
and survive restarts. key: (default, min, max, label, help)
"""
import json
import os

SETTINGS_FILE = os.getenv("LAMP_VISION_FILE", "/home/pi/.config/lelamp/vision.json")
HAND_MODES = {0: "关", 1: "画面里有人时", 2: "每次都识别"}
SETTINGS_SPEC = {
    "watch_s": (float(os.getenv("LAMP_WATCH_S", "1.0")), 0.0, 5.0, "识别间隔",
                "秒，灯头静止时多久看一次，0 = 关闭后台识别。越短越及时，CPU 越高（每次约 0.2 秒 CPU）"),
    "det_conf": (float(os.getenv("LAMP_DET_CONF", "0.25")), 0.1, 0.7, "识别阈值",
                 "物体置信度下限，越低认出越多（也越多误认）。低于 0.45 的东西要连续看到 2 次才算数"),
    "hands": (1, 0, 2, "后台识别手",
              "关 / 画面里有人时 / 每次都识别。识别到的手会出现在“最近看到”里，并算出手指指向哪个物品；"
              "每次约多 0.1 秒 CPU，首次开启要加载几秒"),
}
S = {k: v[0] for k, v in SETTINGS_SPEC.items()}
_mtime = None


def clean(d):
    out = {}
    for k, v in (d or {}).items():
        if k in SETTINGS_SPEC:
            lo, hi = SETTINGS_SPEC[k][1:3]
            x = min(hi, max(lo, float(v)))
            out[k] = int(round(x)) if k == "hands" else round(x, 3)
    return out


def load(force=False):
    """Refresh S from SETTINGS_FILE if it changed. Cheap: one stat() when nothing changed."""
    global _mtime
    try:
        mt = os.path.getmtime(SETTINGS_FILE)
    except OSError:
        return S
    if force or mt != _mtime:
        _mtime = mt
        try:
            with open(SETTINGS_FILE) as f:
                S.update(clean(json.load(f)))
        except (OSError, ValueError, TypeError):
            pass
    return S


def save(upd):
    new = {**S, **clean(upd)}
    os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(new, f, indent=1)
    os.replace(tmp, SETTINGS_FILE)
    S.update(new)
    return dict(S)
