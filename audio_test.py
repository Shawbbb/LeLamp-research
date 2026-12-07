#!/usr/bin/env python3
"""在本机控制树莓派(LeLamp)的音频录制 / 播放测试。

只依赖 Python 标准库和本机的 ssh/scp。树莓派端使用 arecord / aplay / amixer。

用法示例:
    export PI_PASSWORD='...'            # 已配好免密登录时可省略
    ./audio_test.py info                # 查看声卡、混音器、占用情况
    ./audio_test.py tone                # 让树莓派播放 440Hz 测试音
    ./audio_test.py record -d 5         # 在树莓派录 5 秒,拉回本机 recordings/ 并显示电平
    ./audio_test.py play some.wav       # 把本机 wav 传到树莓派播放
    ./audio_test.py test -d 5           # 录音 -> 拉回 -> 在树莓派上回放
    ./audio_test.py volume              # 查看音量;volume 80 设置播放音量百分比

录音时 lelamp-behavior.service 会占用麦克风,默认会先停掉它,结束(含异常)后自动恢复。
不想动它用 --no-pause。
"""
import argparse
import array
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
import wave

HOST = os.environ.get("PI_HOST", "raspberrypi.local")
USER = os.environ.get("PI_USER", "pi")
CARD = os.environ.get("PI_CARD", "3")
DEV = "plughw:%s,0" % CARD
BEHAVIOR_SVC = "lelamp-behavior.service"
REMOTE_DIR = "/tmp/audio_test"
LOCAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")

SSH_OPTS = [
    "-o", "ConnectTimeout=8",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=/tmp/lelamp-audio-%C",
    "-o", "ControlPersist=120",
]


_ASKPASS = None


def _env():
    """有 PI_PASSWORD 时通过 SSH_ASKPASS 传密码,否则走密钥。askpass 脚本整个进程复用一个。"""
    global _ASKPASS
    env = dict(os.environ)
    if not env.get("PI_PASSWORD"):
        return env, ["-o", "BatchMode=yes"]
    if _ASKPASS is None:
        fd, path = tempfile.mkstemp(prefix="askpass_", suffix=".sh")
        with os.fdopen(fd, "w") as f:
            f.write('#!/bin/sh\nprintf "%s\\n" "$PI_PASSWORD"\n')
        os.chmod(path, 0o700)
        _ASKPASS = path
    env.update(SSH_ASKPASS=_ASKPASS, SSH_ASKPASS_REQUIRE="force",
               DISPLAY=env.get("DISPLAY", "none"))
    return env, ["-o", "PubkeyAuthentication=no"]


def _cleanup_askpass():
    global _ASKPASS
    if _ASKPASS and os.path.exists(_ASKPASS):
        os.remove(_ASKPASS)
    _ASKPASS = None


def _run_retry(argv, what, check, capture, tries=3):
    """ssh/scp 偶发 exit 255(连接被拒、连接复用竞争)时重试。"""
    r = None
    for n in range(tries):
        env, extra = _env()
        cmd = [argv[0]] + SSH_OPTS + extra + argv[1:]
        r = subprocess.run(cmd, env=env, text=True, capture_output=capture)
        if r.returncode != 255:
            break
        if n < tries - 1:
            time.sleep(1.5 * (n + 1))
    if check and r.returncode != 0:
        if capture and r.stderr:
            sys.stderr.write(r.stderr)
        sys.exit("%s 失败 (exit %d)" % (what, r.returncode))
    return r


def ssh(remote_cmd, check=True, capture=False):
    return _run_retry(["ssh", "%s@%s" % (USER, HOST), remote_cmd],
                      "远程命令 %s" % remote_cmd, check, capture)


def scp(src, dst):
    _run_retry(["scp", "-q", src, dst], "scp %s -> %s" % (src, dst), True, True)


def pull(remote, local):
    os.makedirs(os.path.dirname(local), exist_ok=True)
    scp("%s@%s:%s" % (USER, HOST, remote), local)


def push(local, remote):
    ssh("mkdir -p %s" % REMOTE_DIR)
    scp(local, "%s@%s:%s" % (USER, HOST, remote))


def wav_levels(path):
    """返回 (时长秒, 声道数, 采样率, 每声道峰值dBFS, 每声道RMS dBFS)。仅支持 16 位 PCM。"""
    with wave.open(path, "rb") as w:
        ch, sw, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        return n / float(rate), ch, rate, None, None
    a = array.array("h")
    a.frombytes(raw)
    if sys.byteorder == "big":
        a.byteswap()
    peaks, rmss = [], []
    for c in range(ch):
        s = a[c::ch]
        if not s:
            peaks.append(-120.0)
            rmss.append(-120.0)
            continue
        pk = max(abs(x) for x in s) / 32768.0
        rms = math.sqrt(sum(x * x for x in s) / len(s)) / 32768.0
        peaks.append(20 * math.log10(pk) if pk > 0 else -120.0)
        rmss.append(20 * math.log10(rms) if rms > 0 else -120.0)
    return n / float(rate), ch, rate, peaks, rmss


def report(path):
    dur, ch, rate, peaks, rmss = wav_levels(path)
    print("文件: %s" % path)
    print("时长 %.2fs, %d 声道, %d Hz, %d 字节" % (dur, ch, rate, os.path.getsize(path)))
    if peaks is None:
        print("(非 16 位 PCM,跳过电平分析)")
        return
    for i in range(ch):
        print("  声道%d: 峰值 %6.1f dBFS, RMS %6.1f dBFS" % (i, peaks[i], rmss[i]))
    if max(peaks) < -80:
        print("警告: 几乎是静音。检查麦克风、混音器 Capture 开关/增益。")
    elif max(peaks) >= -0.5:
        print("警告: 峰值接近满幅,可能削波,请降低输入增益。")


def make_tone(path, freq=440.0, secs=2.0, rate=48000, amp=0.4):
    n = int(rate * secs)
    fade = int(rate * 0.02)
    buf = array.array("h")
    for i in range(n):
        env = min(1.0, i / float(fade), (n - 1 - i) / float(fade))
        v = int(32767 * amp * env * math.sin(2 * math.pi * freq * i / rate))
        buf.extend((v, v))
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(buf.tobytes())


def with_paused_behavior(inner, pause):
    """包一层:先停麦克风占用者,结束(含被中断)时恢复。在树莓派端用 trap 保证恢复。"""
    if not pause:
        return inner
    svc = BEHAVIOR_SVC
    return (
        "was=$(systemctl is-active %s); "
        "if [ \"$was\" = active ]; then sudo systemctl stop %s; "
        "trap 'sudo systemctl start %s' EXIT INT TERM HUP; fi; "
        "%s" % (svc, svc, svc, inner)
    )


def remote_record(path, secs, rate, channels, pause):
    inner = "arecord -q -D %s -f S16_LE -r %d -c %d -d %d %s" % (
        DEV, rate, channels, secs, shlex.quote(path))
    ssh("mkdir -p %s" % REMOTE_DIR)
    ssh(with_paused_behavior(inner, pause))


def remote_play(path):
    ssh("aplay -q -D %s %s" % (DEV, shlex.quote(path)))


def stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def cmd_info(a):
    ssh(
        "echo '--- 声卡'; cat /proc/asound/cards;"
        "echo '--- 采集设备'; arecord -l | grep -E '^card'; "
        "echo '--- 播放设备'; aplay -l | grep -E '^card'; "
        "echo '--- 采集口状态'; cat /proc/asound/card%s/pcm0c/sub0/status | head -2; "
        "echo '--- 占用麦克风的服务'; systemctl is-active %s; "
        "echo '--- 播放音量'; amixer -c %s sget PCM | tail -2; "
        "echo '--- 采集增益'; amixer -c %s sget PGA | tail -2" % (CARD, BEHAVIOR_SVC, CARD, CARD)
    )


def cmd_record(a):
    out = a.output or os.path.join(LOCAL_DIR, "rec_%s.wav" % stamp())
    remote = "%s/rec_%s.wav" % (REMOTE_DIR, stamp())
    print("录音 %d 秒 (%d Hz, %d 声道)..." % (a.duration, a.rate, a.channels))
    remote_record(remote, a.duration, a.rate, a.channels, not a.no_pause)
    pull(remote, out)
    report(out)
    if a.playback:
        print("在树莓派上回放...")
        remote_play(remote)
    return out


def cmd_play(a):
    if a.remote:
        remote = a.file
    else:
        if not os.path.isfile(a.file):
            sys.exit("找不到文件: %s" % a.file)
        remote = "%s/play_%s.wav" % (REMOTE_DIR, stamp())
        push(a.file, remote)
    print("播放: %s" % a.file)
    remote_play(remote)


def cmd_tone(a):
    local = os.path.join(tempfile.gettempdir(), "tone_%d.wav" % a.freq)
    make_tone(local, a.freq, a.duration)
    remote = "%s/tone.wav" % REMOTE_DIR
    push(local, remote)
    print("播放 %d Hz 测试音 %.1f 秒" % (a.freq, a.duration))
    remote_play(remote)


def cmd_test(a):
    print("[1/2] 提示音后开始录音")
    cmd_tone(argparse.Namespace(freq=880, duration=0.3))
    a.playback = True
    print("[2/2] 录音并回放(请对着麦克风说话)")
    cmd_record(a)


def cmd_volume(a):
    if a.percent is None:
        ssh("amixer -c %s sget PCM | tail -2" % CARD)
    else:
        if not 0 <= a.percent <= 100:
            sys.exit("音量需在 0-100")
        ssh("amixer -q -c %s sset PCM %d%% && amixer -c %s sget PCM | tail -2" % (CARD, a.percent, CARD))


def main():
    p = argparse.ArgumentParser(description="树莓派音频录制/播放测试(本机控制)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="查看声卡与占用情况").set_defaults(fn=cmd_info)

    def add_rec_opts(sp):
        sp.add_argument("-d", "--duration", type=int, default=5, help="录音秒数 (默认 5)")
        sp.add_argument("-o", "--output", help="本机保存路径 (默认 recordings/rec_时间.wav)")
        sp.add_argument("-r", "--rate", type=int, default=16000, help="采样率 (默认 16000)")
        sp.add_argument("-c", "--channels", type=int, default=2, help="声道数 (默认 2)")
        sp.add_argument("--no-pause", action="store_true", help="不暂停 lelamp-behavior 服务")

    sp = sub.add_parser("record", help="树莓派录音并拉回本机")
    add_rec_opts(sp)
    sp.add_argument("--playback", action="store_true", help="录完在树莓派上回放")
    sp.set_defaults(fn=cmd_record)

    sp = sub.add_parser("play", help="在树莓派上播放 wav")
    sp.add_argument("file", help="本机 wav 路径 (加 --remote 则为树莓派上的路径)")
    sp.add_argument("--remote", action="store_true")
    sp.set_defaults(fn=cmd_play)

    sp = sub.add_parser("tone", help="播放正弦测试音")
    sp.add_argument("-f", "--freq", type=int, default=440)
    sp.add_argument("-d", "--duration", type=float, default=2.0)
    sp.set_defaults(fn=cmd_tone)

    sp = sub.add_parser("test", help="提示音 -> 录音 -> 回放")
    add_rec_opts(sp)
    sp.set_defaults(fn=cmd_test)

    sp = sub.add_parser("volume", help="查看/设置播放音量 (0-100)")
    sp.add_argument("percent", nargs="?", type=int)
    sp.set_defaults(fn=cmd_volume)

    a = p.parse_args()
    try:
        a.fn(a)
    except KeyboardInterrupt:
        sys.exit("已中断")
    finally:
        _cleanup_askpass()


if __name__ == "__main__":
    main()
