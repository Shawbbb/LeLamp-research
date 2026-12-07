# LeLamp 手势控制调用文档

用 bbGesture（MGC3130）手势板控制 LeLamp 灯臂：手在感应区上方移动时灯头跟着看，挥手和画圈触发预设动作。

- 编写：2026-12-02
- 适用：树莓派 `raspberrypi.local`，`~/lelamp_runtime` 项目，`~/sim/motion.py` 运动引擎

## 1. 整体结构

```
bbGesture 手势板 ──I2C──> ESP32（runtime 固件）──USB──> 树莓派 /dev/ttyUSB0
                                                          │
                                          ~/gesture_bridge/pi_bridge.py
                                          （读串口，SSE 推送到 :8765/events）
                                             │                     │
                          ~/gesture_bridge/gesture_arm.py     电脑浏览器 3D 可视化
                          （手势 → ~/sim/motion.py → 舵机）   http://raspberrypi.local:8765/
```

- 串口只能被一个程序打开，所以统一由 `pi_bridge.py` 读，其他程序都从 `http://127.0.0.1:8765/events` 拿数据。灯臂控制和网页可视化可以同时用。
- 舵机串口是 `/dev/ttyACM0`，手势是 `/dev/ttyUSB0`，两者互不影响。

## 2. 硬件接线

ESP32 DevKit v1 和手势板（J1 PH2.0 6P）：

| bbGesture J1 | 功能 | ESP32 |
|---|---|---|
| J1-1 | MCLR 复位 | GPIO17 |
| J1-2 | SCL | GPIO22 |
| J1-3 | SDA | GPIO21 |
| J1-4 | GND | GND |
| J1-5 | VDD | 3V3（不要接 5V） |
| J1-6 | EIO0/TS | GPIO4 |

ESP32 用 USB 线插到树莓派任意 USB 口，固件是 `bbGesture_ESP32_PlatformIO` 的 `runtime` 环境，115200 波特率。

## 3. 数据格式（`/events`）

`pi_bridge.py` 把 ESP32 输出的每一行原样转成一个 SSE 事件（`data: <一行文本>`）。共四种行：

| 类型 | 示例 | 说明 |
|---|---|---|
| 坐标 | `X: 32768   Y: 20000   Z: 15000` | 16 位原始值 0~65535。只在手被识别到时输出，约 30~36 帧/秒 |
| 手势 | `Flick Left to Right` | 另有 `Flick Right to Left`、`Flick Down to Up`、`Flick Up to Down`、`Circle clockwise`、`Circle counterclockwise` |
| 状态 | `MGC stream: frames=… (+36/s), SystemInfo=0x81, DSP=1, …, PositionValid=1, rawXYZ=…` | 每秒一行。`+N/s` 是帧率，没有手时一般是 0 |
| 桥状态 | `# bridge: serial open /dev/ttyUSB0` | `pi_bridge.py` 自己发的，以 `# bridge:` 开头 |

坐标方向：X 沿板子长边（感应区 90 mm），Y 沿短边（50 mm），Z 是高度（约 0~300 mm，原始值越大越高，非线性）。

### 最小读取示例（Python，只用标准库）

```python
import re, urllib.request

POS = re.compile(r"^X:\s*(\d+)\s+Y:\s*(\d+)\s+Z:\s*(\d+)")
with urllib.request.urlopen("http://127.0.0.1:8765/events") as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        line = line[6:]
        if m := POS.match(line):
            x, y, z = map(int, m.groups())
            print("hand", x, y, z)
        elif line.startswith(("Flick", "Circle")):
            print("gesture", line)
```

在局域网其他电脑上，把地址换成 `http://raspberrypi.local:8765/events`。

## 4. 灯臂运动接口（`~/sim/motion.py`）

灯臂统一用 `Motion` 类控制，所有方法都**立即返回**，运动在后台 30 Hz 线程里平滑执行。新命令带 `now=True` 时会从当前速度平滑切换过去，不会急停。

```python
import sys
sys.path.insert(0, "/home/pi/sim")
from motion import Motion

m = Motion("real", publish_port=None)   # "sim" = 不动舵机，只算轨迹
m.wake()          # 上力矩，慢慢升到参考姿态
m.wait()          # 阻塞到运动做完
m.look([-450, 0, 300], now=True)   # 灯头看向某点
...
m.park()          # 慢慢回到 REST 姿态后卸力矩（阻塞）
m.close()
```

| 方法 | 作用 |
|---|---|
| `look(target, now=True)` | 灯头对准一个点。`target` 是 `[x, y, z]`（mm）或 `PLACES` 里的名字：`user`、`table`、`left`、`right`、`up`、`down` |
| `nod(n=2, amp=10, now=False)` | 点头 |
| `shake(n=2, amp=10, now=False)` | 摇头 |
| `tilt(deg=18)` | 歪头，正值往 +Y 方向 |
| `bob()` | 整臂弹跳（开心） |
| `droop()` | 低头垂下（难过、累） |
| `home(now=False)` | 回到参考姿态 |
| `pose(q, dur=None, now=False)` | 直接给关节目标，`q` 是 `{关节名: 值}`，值域 -100~100 |
| `stop()` | 从当前速度平滑刹停 |
| `busy()` / `wait(timeout)` | 是否在动 / 等运动结束 |

坐标系（灯的坐标系）：原点在底座中心、桌面上，Z 向上，灯正面朝 -X，+Y 是灯自己的左边。单位 mm。

关节名：`base_yaw`、`base_pitch`、`elbow_pitch`、`wrist_roll`、`wrist_pitch`。速度和加速度上限在 `motion.py` 的 `VMAX`、`AMAX` 里，关节软限位在 `kinematics.py` 的 `SAFE` 里。

`look()` 每次要解一次逆运动学，树莓派上实测 30~130 ms，所以连续跟随时更新频率不要超过 8~10 次/秒，并且在上一次没解完时跳过（判断 `m.jobs.unfinished_tasks == 0`）。

## 5. 现成的控制程序 `gesture_arm.py`

文件：`~/gesture_bridge/gesture_arm.py`（电脑上的副本在 `Space/gesture_viewer/gesture_arm.py`）。

### 映射规则

| 输入 | 灯臂动作 |
|---|---|
| 手在感应区上方 | 灯头看向点 `[-450, Y, Z]`：手的 X（长边）映射到 Y = -300~300 mm，手的高度映射到 Z = 0~600 mm |
| 手离开超过 1.5 秒 | 回到参考姿态 `home` |
| `Flick Left to Right` | 看右边 `look("right")` |
| `Flick Right to Left` | 看左边 `look("left")` |
| `Flick Down to Up` | 抬头看上方 `look("up")` |
| `Flick Up to Down` | 低头看桌面 `look("table")` |
| `Circle clockwise` | 点头 |
| `Circle counterclockwise` | 摇头 |

手势动作触发后 1.5 秒内不再跟随手的位置，让动作做完。坐标会做指数平滑（`--smooth`），避免灯头抖。

映射参数在文件顶部：`TARGET_X`、`TARGET_Y`、`TARGET_Z`、`GESTURES`，按需要改。

### 运行

```bash
# 1. 启动数据桥（已在运行就跳过：pgrep -af pi_bridge）
cd ~/gesture_bridge && nohup python3 pi_bridge.py > bridge.log 2>&1 &

# 2. 先空跑，不动舵机，看终端输出的手势是否正常
cd ~/lelamp_runtime
.venv/bin/python ~/gesture_bridge/gesture_arm.py --backend sim

# 3. 真机
.venv/bin/python ~/gesture_bridge/gesture_arm.py --backend real
```

按 `Ctrl+C` 停止，程序会先让灯臂慢慢回到 REST 姿态再卸力矩。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend` | `sim` | `real` 才会动舵机 |
| `--url` | `http://127.0.0.1:8765/events` | 数据桥地址 |
| `--rate` | `8` | 每秒最多更新几次目标 |
| `--smooth` | `0.35` | 0~1，越大跟得越快、越容易抖 |
| `--hold` | `1.5` | 手离开几秒后回 home |
| `--mirror` | 关 | 左右反过来。人面对灯站、方向感觉反了时加上 |

真机运行不需要 `sudo`（不用灯带）。如果要加灯光反馈，需要用 `sudo` 并参考交接摘要里灯带的注意事项。

## 6. 注意事项

- **不能和这些程序同时用舵机**：`main.py`、`main_asr.py`、`main_lamp.py`、`lelamp-behavior` 服务、`hold_pose.py`。它们都会打开 `/dev/ttyACM0`。先用 `pgrep -af "main|behavior|hold_pose"` 查一下。
- `--backend real` 第一次用时，人站在旁边，手放在电源附近。`wake()` 会从当前位置慢慢升到参考姿态，幅度较大。
- `/dev/ttyUSB0` 被 `pi_bridge.py` 占着，其他程序不要直接开这个串口，改读 `/events`。
- `pi_bridge.py` 是手动后台启动的，树莓派重启后需要重新启动。要开机自启可以做成 systemd 服务（需要 sudo）。
- 手势板帧率为 0、没有坐标时，先看网页可视化或 `curl -s http://127.0.0.1:8765/events` 是否有 `X:` 行，再查 TS（GPIO4）和 MCLR（GPIO17）两根线。

## 7. 接入其他程序（例如 `main_lamp.py`）

`main_lamp.py` 里已经有 `m = Motion("real", publish_port=8002, tempo=1.0)`。要让语音程序也响应手势，在里面开一个线程读 `/events`，收到手势时调用同一个 `m` 的方法即可，参考 `gesture_arm.py` 的 `reader()`。不要再单独运行 `gesture_arm.py`，否则两个程序会同时打开舵机串口。
