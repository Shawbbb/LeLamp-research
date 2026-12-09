"""Control panel back end, used by twin_server.py when it runs on the Pi.

The lamp program runs as the systemd unit lelamp-agent.service. The web server runs as user pi
and may only run these exact commands through sudo (see /etc/sudoers.d/lelamp-web):
  systemctl start|stop|restart|enable|disable lelamp-agent.service
  journalctl -u lelamp-agent.service ...
Volume is plain ALSA on the ReSpeaker card and is saved to VOLUME_FILE, which main_agent.py
reads at start so the setting survives restarts.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time

UNIT = "lelamp-agent.service"
CARD = os.getenv("LAMP_ALSA_CARD", "3")
CONTROLS = ("Line", "Line DAC", "HP")        # same set as main_lamp.set_volume
VOLUME_FILE = "/home/pi/.config/lelamp/volume.json"
CONF_DIR = "/home/pi/.config/lelamp"
MODE_FILE = os.path.join(CONF_DIR, "mode.json")      # read by main_agent.py every 0.5 s
AGENT_FILE = os.path.join(CONF_DIR, "agent.json")    # main_agent.py: {"arm": "held"|"released"}
INPUT_FILE = os.path.join(CONF_DIR, "input.jsonl")   # typed commands, read by main_agent.py
INPUT_CONF = os.path.join(CONF_DIR, "input.json")    # {"mic": bool}: voice + text, or text only
INPUT_MAX_BYTES = 64 * 1024
GESTURE_UNITS = ("lelamp-gesture-bridge.service", "lelamp-gesture.service")
GESTURE_PORT = int(os.getenv("GESTURE_PORT", "8766"))
MODES = {"agent": "语音对话", "gesture": "手势跟随（与语音并行）", "off": "释放灯臂"}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motion  # noqa: E402  only for the motion settings (file + limits), no hardware
import vision_settings  # noqa: E402  background detection settings (file + limits)


def _run(argv, timeout=10):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def _prop(name, unit=UNIT):
    _, out = _run(["systemctl", "show", unit, "-p", name, "--value"])
    return out


def _read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def get_volume():
    code, out = _run(["amixer", "-M", "-c", CARD, "sget", "Line DAC"])
    m = re.search(r"\[(\d+)%\]", out)
    return int(m.group(1)) if code == 0 and m else None


def status():
    active = _prop("ActiveState")                 # active / inactive / activating / deactivating / failed
    try:
        temp = int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except OSError:
        temp = None
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        mem[k] = int(v.split()[0]) // 1024
    load = os.getloadavg()[0]
    return {
        "ok": True,
        "running": active == "active",
        "active": active,
        "sub": _prop("SubState"),
        "since": _prop("ActiveEnterTimestamp") if active == "active" else _prop("InactiveEnterTimestamp"),
        "pid": int(_prop("MainPID") or 0),
        "autostart": _prop("UnitFileState") == "enabled",
        "result": _prop("Result"),
        "volume": get_volume(),
        "cpu_temp": temp,
        "load": round(load, 2),
        "mem_free_mb": mem.get("MemAvailable"),
        "mem_total_mb": mem.get("MemTotal"),
        "mode": get_mode(),
        "mic": get_input()["mic"],
        "mode_busy": _switch["busy"],
        "mode_msg": _switch["msg"],
        "gesture": _prop("ActiveState", GESTURE_UNITS[1]),
        "arm": (_read_json(AGENT_FILE, {}) or {}).get("arm") if active == "active" else None,
    }


# ---------------------------------------------------------------- typed commands
def get_input():
    return {"ok": True, "mic": bool((_read_json(INPUT_CONF, {}) or {}).get("mic", True))}


def set_input(mic):
    _write_json(INPUT_CONF, {"mic": bool(mic)})
    return get_input()


def send_text(text):
    """Append one typed command for main_agent.py (it reads new lines every 0.25 s)."""
    text = " ".join(str(text or "").split())[:500]
    if not text:
        raise ValueError("指令是空的")
    if _prop("ActiveState") != "active":
        raise ValueError("台灯程序没在运行，先在上面点“启动”")
    os.makedirs(CONF_DIR, exist_ok=True)
    try:
        if os.path.getsize(INPUT_FILE) > INPUT_MAX_BYTES:
            os.remove(INPUT_FILE)        # main_agent.py notices the shrink and starts over
    except OSError:
        pass
    with open(INPUT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "text": text}, ensure_ascii=False) + "\n")
    return {"ok": True, "text": text}


# ---------------------------------------------------------------- motion settings
def motion_settings():
    motion.load_settings(force=True)
    spec = [{"key": k, "default": d, "min": lo, "max": hi, "label": lab, "help": h}
            for k, (d, lo, hi, lab, h) in motion.SETTINGS_SPEC.items()]
    return {"ok": True, "values": dict(motion.S), "spec": spec}


def vision_get():
    vision_settings.load(force=True)
    spec = [{"key": k, "default": d, "min": lo, "max": hi, "label": lab, "help": h}
            for k, (d, lo, hi, lab, h) in vision_settings.SETTINGS_SPEC.items()]
    return {"ok": True, "values": dict(vision_settings.S), "spec": spec,
            "hand_modes": vision_settings.HAND_MODES}


def vision_set(upd):
    vision_settings.load(force=True)
    return {"ok": True, "values": vision_settings.save(upd or {})}   # main_agent re-reads within 1 s


def set_motion(upd):
    motion.load_settings(force=True)
    vals = motion.save_settings(upd or {})       # every program re-reads the file within 1 s
    return {"ok": True, "values": vals}


# ---------------------------------------------------------------- modes
# agent   main_agent.py owns the arm (voice, tasks)
# gesture main_agent.py parks and releases the servo port, then the gesture units start
# off     main_agent.py parks and releases the arm, nothing drives it
_switch = {"busy": False, "msg": ""}
_switch_lock = threading.Lock()


def get_mode():
    m = (_read_json(MODE_FILE, {}) or {}).get("mode")
    return m if m in MODES else "agent"


def _unit_active(unit):
    return _prop("ActiveState", unit) in ("active", "activating", "deactivating")


def _gesture(action):
    for u in (GESTURE_UNITS if action == "start" else GESTURE_UNITS[::-1]):
        _run(["sudo", "-n", "systemctl", action, u], timeout=40)


def _gesture_api(action, timeout=5):
    """POST /api/arm or /api/disarm to gesture_position.py (parallel mode)."""
    import urllib.request
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{GESTURE_PORT}/api/{action}", data=b"{}",
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _do_switch(mode):
    """agent  = voice only
    gesture = voice AND gesture together: gesture_position.py only publishes the hand target and
              main_agent.py (already holding the arm) follows it, so nothing is stopped.
    off     = park and release the arm.
    """
    try:
        if mode in ("agent", "gesture"):
            if not _unit_active(GESTURE_UNITS[1]):
                _switch["msg"] = "启动手势板程序…"
                _gesture("start")                 # bridge, then the (idle) gesture program
            agent_on = _prop("ActiveState") == "active"
            if not agent_on:
                _switch["msg"] = "启动语音程序…"
                service("start")
                end = time.monotonic() + 30
                while time.monotonic() < end and _prop("ActiveState") != "active":
                    time.sleep(0.3)
            _write_json(MODE_FILE, {"mode": mode})
            _switch["msg"] = "手势跟随中（语音照常可用）…" if mode == "gesture" else ""
            _gesture_api("arm" if mode == "gesture" else "disarm")
            return
        # off
        _gesture_api("disarm")
        _write_json(MODE_FILE, {"mode": mode})
        _switch["msg"] = "语音程序正在收起灯臂…"
        end = time.monotonic() + 30
        while time.monotonic() < end:
            if (_read_json(AGENT_FILE, {}) or {}).get("arm") == "released":
                _switch["msg"] = ""
                return
            agent_on = _prop("ActiveState") == "active"
            if not agent_on:
                _switch["msg"] = ""
                return
            time.sleep(0.3)
        _switch["msg"] = "语音程序没有及时释放灯臂"
    except Exception as e:                           # shown in the panel
        _switch["msg"] = f"切换失败：{e}"
    finally:
        _switch["busy"] = False


def set_mode(mode):
    if mode not in MODES:
        raise ValueError(f"未知模式 {mode}")
    with _switch_lock:
        if _switch["busy"]:
            return {"ok": False, "error": "正在切换，请稍等"}
        _switch["busy"], _switch["msg"] = True, f"切换到{MODES[mode]}…"
    threading.Thread(target=_do_switch, args=(mode,), daemon=True).start()
    return {"ok": True, "mode": mode}


def service(action):
    if action in ("start", "restart") and get_mode() == "off":
        # starting voice from the "released" mode: the arm is free, voice takes it back
        _write_json(MODE_FILE, {"mode": "agent"})
    code, out = _run(["sudo", "-n", "systemctl", "--no-block", action, UNIT])
    return {"ok": code == 0, "error": out if code else None}


def autostart(on):
    code, out = _run(["sudo", "-n", "systemctl", "enable" if on else "disable", UNIT])
    return {"ok": code == 0, "error": out if code else None}


def set_volume(pct):
    pct = int(pct)
    if not 0 <= pct <= 100:
        raise ValueError("音量要在 0-100")
    errs = []
    for c in CONTROLS:
        code, out = _run(["amixer", "-M", "-c", CARD, "sset", c, f"{pct}%"])
        if code:
            errs.append(out)
    os.makedirs(os.path.dirname(VOLUME_FILE), exist_ok=True)
    with open(VOLUME_FILE, "w") as f:
        json.dump({"percent": pct}, f)
    return {"ok": not errs, "volume": get_volume(), "error": "; ".join(errs) or None}


def journal(lines=120):
    _, out = _run(["sudo", "-n", "journalctl", "-u", UNIT, "-n", str(int(lines) * 3), "--no-pager", "-o", "cat"])
    keep = [l for l in out.splitlines() if not l.startswith(("pam_unix(sudo", "    root : "))]
    return "\n".join(keep[-int(lines):])
