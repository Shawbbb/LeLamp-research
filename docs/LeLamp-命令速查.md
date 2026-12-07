# LeLamp 树莓派命令速查

> 适用机器：Raspberry Pi 4 / Debian 13 (trixie) / Python 3.12
> 登录：`ssh pi@raspberrypi.local`（密码见团队内部记录，不要写进仓库）
> 项目目录：`~/lelamp_runtime`

---

## 0. 准备工作

每次打开终端，先进入项目目录：

```bash
cd ~/lelamp_runtime
```

**三个铁律**

1. **灯带同一时刻只能有一个进程占用** —— 跑 `test_rgb`、`main.py` 前，先 `sudo /home/pi/led.py --mode off`
2. **舵机串口 `/dev/ttyACM0` 同一时刻只能有一个进程占用** —— `replay`、`record`、`calibrate` 不能同时跑
3. **命令末尾不要多打符号**（比如 `~`），否则参数会变成 `off~` 这类无效值

---

## 1. 灯板控制（WS2812B，40 颗，GPIO12 / 物理 32 脚）

控制脚本：`/home/pi/led.py`

### 1.1 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--pin` | `12` | GPIO 编号，12 = 物理 32 脚 |
| `--count` | `40` | 灯珠总数 |
| `--brightness` | `35` | 全局亮度 0–255，**超过 60 容易掉灯** |
| `--color` | `255,255,255` | 颜色 `R,G,B` |
| `--mode` | `solid` | `solid` / `blink` / `breath` / `rainbow` / `chase` / `index` / `off` |
| `--hold` | `1800` | 持续秒数，`0` = 一直亮 |
| `--period` | `1.5` | blink / breath / chase 的循环周期（秒） |

### 1.2 常用命令

```bash
# ---- 基础 ----
sudo /home/pi/led.py                        # 白光，亮度 35，30 分钟
sudo /home/pi/led.py --hold 0               # 白光一直亮
sudo /home/pi/led.py --hold 60              # 只亮 60 秒
sudo /home/pi/led.py --mode off             # 关灯

# ---- 换颜色 ----
sudo /home/pi/led.py --color 255,0,0        # 红
sudo /home/pi/led.py --color 0,255,0        # 绿
sudo /home/pi/led.py --color 0,0,255        # 蓝
sudo /home/pi/led.py --color 255,160,60     # 暖白
sudo /home/pi/led.py --color 0,150,255      # 冰蓝

# ---- 调亮度 ----
sudo /home/pi/led.py --brightness 50        # 临时调亮
sudo /home/pi/led.py --brightness 20        # 很暗，适合夜间

# ---- 动态效果 ----
sudo /home/pi/led.py --mode breath --color 255,120,0     # 呼吸（橙色）
sudo /home/pi/led.py --mode rainbow                      # 彩虹流动
sudo /home/pi/led.py --mode chase --color 0,255,120      # 跑马灯
sudo /home/pi/led.py --mode blink --color 255,0,0 --period 0.6

# ---- 自检 ----
sudo /home/pi/led.py --mode index           # 前 8 颗显示 8 种不同颜色
sudo /home/pi/led.py --help                 # 查看全部参数
```

### 1.3 亮度与供电（重要）

| 亮度 | 单颗白光电流 | 40 颗总计 | 是否安全 |
|---|---|---|---|
| 255 | 60 mA | 2.4 A | ❌ 绝对不行 |
| 100 | 23.5 mA | 0.94 A | ⚠️ 线一长就掉压 |
| **35** | **9.4 mA** | **0.38 A** | ✅ 当前设置 |

- 现象：**从头亮一段、后面整段全黑** = 供电压降（WS2812B 数据是菊花链，某颗掉电复位失败，后面全部收不到数据）
- 现象：**零星几颗不亮** = 灯珠或焊点坏了
- 根因：那根 50cm 网线线径太细，0.66A 时压降就有 0.2–0.3V
- 彻底解决：双端供电 / 换粗线 / 独立 5V 3A 电源（GND 必须与 Pi 34 脚共地）

测你的实际安全上限：

```bash
sudo /home/pi/led_ladder.sh       # 从亮度 20 逐档升到 100，每档 6 秒
```

---

## 2. 动作回放与录制

### 2.1 内置动作（11 个）

```
curious  excited  happy_wiggle  headshake  idle  nod
sad  scanning  shock  shy  wake_up
```

### 2.2 命令

```bash
# 列出所有动作
uv run -m lelamp.list_recordings --id lelamp

# 回放单个动作
uv run -m lelamp.replay --id lelamp --port /dev/ttyACM0 --name nod
uv run -m lelamp.replay --id lelamp --port /dev/ttyACM0 --name excited
uv run -m lelamp.replay --id lelamp --port /dev/ttyACM0 --name happy_wiggle
uv run -m lelamp.replay --id lelamp --port /dev/ttyACM0 --name nod --fps 30

# 录制新动作（手动掰着灯臂做动作，Ctrl+C 结束并保存）
uv run -m lelamp.record --id lelamp --port /dev/ttyACM0 --name my_move
```

> 回放前建议把灯臂手动摆到接近直立的中位，避免第一帧猛甩。
>
> **已修改**：`replay.py` 现在播完会**保持力矩**（`disable_torque_on_disconnect=False`），灯臂会停在动作的最后一帧，不会瘫下去。

---

## 3. 校准与舵机

```bash
# 完整校准（先 follower 再 leader）
uv run -m lelamp.calibrate --id lelamp --port /dev/ttyACM0

# 只校准其中一个
uv run -m lelamp.calibrate --id lelamp --port /dev/ttyACM0 --follower-only
uv run -m lelamp.calibrate --id lelamp --port /dev/ttyACM0 --leader-only

# 给舵机分配 ID（⚠️ 只在更换舵机时使用，会改写舵机内部 ID）
uv run -m lelamp.setup_motors --id lelamp --port /dev/ttyACM0

# 关灯并断开连接（⚠️ 会关闭力矩，灯臂会直接垂下来）
uv run -m lelamp.turn_off --id lelamp --port /dev/ttyACM0
```

校准文件位置（`robots/lelamp_follower/`，不是 `robots/lelamp/`）：

```
~/.cache/huggingface/lerobot/calibration/robots/lelamp_follower/lelamp.json
```

---

## 3.5 开机姿态锁定（lelamp-pose）

开机后自动把灯臂推到固定姿态，然后断开串口但**保持力矩**，让舵机自己锁住。

### 原理

Feetech STS3215 是绝对位置舵机，只要力矩开启，即使串口断开、主机不再发指令，它也会一直锁在最后的目标角度。所以：

- 串口被**释放**，不影响后续 `replay` / `record` / `main.py`
- 不占 CPU、不占内存
- 断电后需要重新执行（由开机服务负责）

### 服务状态

```bash
systemctl status lelamp-pose      # 查看状态
sudo systemctl start lelamp-pose  # 手动执行一次（灯臂会动）
sudo systemctl disable lelamp-pose # 关掉开机自启
```

服务文件：`/etc/systemd/system/lelamp-pose.service`
脚本：`/home/pi/hold_pose.py`

### 手动使用

```bash
# 锁到 idle 首帧（默认）
sudo /home/pi/lelamp_runtime/.venv/bin/python /home/pi/hold_pose.py

# 锁到别的动作的首帧
sudo /home/pi/lelamp_runtime/.venv/bin/python /home/pi/hold_pose.py --pose nod

# 慢一点摆（6 秒）
sudo /home/pi/lelamp_runtime/.venv/bin/python /home/pi/hold_pose.py --seconds 6

# 用自定义姿态 JSON（键名带 .pos 或不带都行）
sudo /home/pi/lelamp_runtime/.venv/bin/python /home/pi/hold_pose.py --pose-json /home/pi/pose.json
```

当前锁定的姿态（idle 首帧）：

| 关节 | 角度 |
|---|---|
| base_yaw | 29.06 |
| base_pitch | -44.68 |
| elbow_pitch | 82.83 |
| wrist_roll | 5.43 |
| wrist_pitch | 3.06 |

### 换成你想要的姿态

1. 先把灯臂摆成你要的样子，扶住
2. 跑下面的脚本读出当前角度

```bash
cd ~/lelamp_runtime
.venv/bin/python - <<'PY'
import sys, json
sys.path.insert(0, "/home/pi/lelamp_runtime")
from lelamp.follower import LeLampFollower, LeLampFollowerConfig
r = LeLampFollower(LeLampFollowerConfig(port="/dev/ttyACM0", id="lelamp"))
r.connect(calibrate=False)
pose = r.get_observation()
r.disconnect()
json.dump(pose, open("/home/pi/pose.json", "w"), indent=2)
print(json.dumps(pose, indent=2))
PY
```

3. 改服务里的参数为 `--pose-json /home/pi/pose.json`，重载即可

```bash
sudo systemctl daemon-reload && sudo systemctl start lelamp-pose
```

### 注意

- 力矩开启会持续发热，正常范围是 35–45°C，摸上去温温的
- 如果断电（拔 USB 或跳闸），舵机会失去力矩，需要重新执行一次
- `turn_off.py` 依然会关力矩（这是它的本意）

---

## 3.6 行为状态机（behavior daemon）

让台灯"活着"：常驻状态机持续驱动舵机和灯光，默认开机自启。

### 六个状态

| 状态 | 姿态 | 灯光 | 触发 |
|---|---|---|---|
| `sleeping` | 低头缩回 | 极暗暖橙，缓慢呼吸 | 90 秒无活动 |
| `idle` | 待机 + 微呼吸 + 偶尔抬头 | 暖白呼吸 | 默认 |
| `attending` | 抬头对准 | 提亮冷白 | 检测到声音（VAD） |
| `thinking` | 歪头小幅摆动 | 蓝色脉冲 | 接口调用 |
| `speaking` | 轻微点头 | 暖白 | 接口调用 |
| `error` | 快速小幅抖动 | 红色闪烁 | 接口调用 |

**"呼吸"**：`base_pitch` 做 ±1.6° 的正弦微摆（周期 5 秒），灯光亮度同步起伏；每 45 秒还会抬头扫一眼。这是让人感到"它还活着"的关键。

### 常用命令

```bash
# 服务控制
systemctl status lelamp-behavior
sudo systemctl stop lelamp-behavior      # 要用 replay/record 前必须先停
sudo systemctl start lelamp-behavior
sudo systemctl disable lelamp-behavior   # 关掉开机自启

# 查看实时状态
curl -s 127.0.0.1:8765/status

# 切换状态
curl -s -X POST 127.0.0.1:8765/state/thinking
curl -s -X POST 127.0.0.1:8765/state/speaking
curl -s -X POST 127.0.0.1:8765/state/error
curl -s -X POST 127.0.0.1:8765/state/idle

# 播放动作（不用停服务，走接口）
curl -s -X POST 127.0.0.1:8765/motion/nod
curl -s -X POST 127.0.0.1:8765/motion/excited

# 前台调试
sudo /home/pi/lelamp_runtime/.venv/bin/python /home/pi/behavior.py --demo
sudo /home/pi/lelamp_runtime/.venv/bin/python /home/pi/behavior.py --duration 30 --verbose
```

### 注意

- **运行期间独占 `/dev/ttyACM0` 和灯带**
  - 要用 `replay` / `record` / `main.py`，先 `sudo systemctl stop lelamp-behavior`
  - 或者直接用 `POST /motion/<name>` 接口
- **`lelamp-led.service` 已停用**，灯光改由 behavior 管理
- 实测稳态 CPU **1.4%**，内存 294MB

### VAD（声音触发）当前不可用

麦克风采集路径有问题，`arecord` 报 `Input/output error`，`sounddevice` 读取会一直阻塞。内核日志：

```
bcm2835-i2s fe203000.i2s: FIFO clear timed out: no PCM clock
tlv320aic3x 1-0018: Invalid supply voltage(s) AVDD: -22, DVDD: -22
```

所以服务启动时用了 `--no-vad`。等麦克风修好后去掉这个参数即可启用：
检测到说话 → 自动切 `attending`，静音 3 秒 → 回 `idle`。

---

## 4. 硬件自检

```bash
# 灯板：红 → 绿 → 蓝 → 彩色 → 白 → 红（约 14 秒）
sudo .venv/bin/python lelamp/test/test_rgb.py

# 音频：3 秒 440Hz 音调 → 录 3 秒 → 回放
.venv/bin/python lelamp/test/test_audio.py

# 舵机：播放第一个动作（灯臂会动）
sudo .venv/bin/python lelamp/test/test_motors.py --id lelamp --port /dev/ttyACM0

# 查找舵机串口（需手动拔插 USB 并按回车）
.venv/bin/lerobot-find-port
```

---

## 5. 语音交互（尚未配置）

### 5.1 原版方案

官方 LeLamp 用的是 **OpenAI 实时语音模型**（一个模型同时完成听、想、说），代码在 `main.py`：

```python
session = AgentSession(
    llm=openai.realtime.RealtimeModel(
        voice="ballad"
    )
)
```

| 项目 | 值 |
|---|---|
| 模型 | `gpt-4o-realtime-preview`（插件默认值） |
| 音色 | `ballad` |
| 降噪 | `noise_cancellation.BVC()`（需 LiveKit Cloud） |
| Pi 负担 | 极低（只搬运音频字节） |
| 延迟 | 0.8–1.5 秒 |

**当前阻塞**：`api.openai.com` 在国内无法直连（DNS 污染 + TCP 超时），且缺 4 个密钥。

### 5.2 国内替代方案（已实测网络可达）

| 服务商 | 端点 | 实测 |
|---|---|---|
| 阿里百炼 Qwen-Omni | `dashscope.aliyuncs.com/api-ws/v1/realtime` | ✅ 401（需 key） |
| 火山引擎豆包 | `openspeech.bytedance.com/api/v3/realtime/dialogue` | ✅ 400（需鉴权） |
| 智谱 GLM-Realtime | `open.bigmodel.cn/api/paas/v4/realtime` | ✅ 401（需 key） |
| DeepSeek（纯文本） | `api.deepseek.com/v1` | ✅ 401（需 key） |
| Edge-TTS（免费 TTS） | `speech.platform.bing.com` | ✅ 可达 |

### 5.3 需要的 `.env`（放在 `~/lelamp_runtime/.env`）

```bash
OPENAI_API_KEY=
LIVEKIT_URL=
LIVEKIT_API_KEY=
LIVEKIT_API_SECRET=
```

### 5.4 运行命令

```bash
# 第一次先下载 VAD / 降噪模型
sudo /home/pi/.local/bin/uv run main.py download-files

# 本地语音对话（不需要 LiveKit 服务器）
sudo /home/pi/.local/bin/uv run main.py console

# 平滑动画版本
sudo /home/pi/.local/bin/uv run smooth_animation.py console

# 其它子命令
sudo /home/pi/.local/bin/uv run main.py dev        # 开发模式（热重载）
sudo /home/pi/.local/bin/uv run main.py start      # 生产模式
sudo /home/pi/.local/bin/uv run main.py connect    # 连接指定房间
```

> `sudo` 必须写全路径 `/home/pi/.local/bin/uv`，因为 `sudo` 的 PATH 里没有 `~/.local/bin`。

---

## 6. 系统诊断

```bash
vcgencmd measure_temp        # CPU 温度（正常 40–55°C）
vcgencmd get_throttled       # 是否掉压，0x0 = 正常
ls -l /dev/ttyACM0           # 舵机串口是否存在
pinctrl get 12               # 灯带 GPIO12 状态（应为 PWM0_0）
free -m                      # 内存（当前约 1.3GB 可用）
df -h /                      # 磁盘（当前 33% 已用）
dmesg | tail -20             # 最近的内核日志
```

---

## 7. 常见问题

### 7.1 `ModuleNotFoundError: No module named 'rpi_ws281x'`

原因：用了系统自带的 python 而不是项目 venv。

```bash
# 正确写法（led.py 已内置自动切换，直接 sudo 即可）
sudo /home/pi/led.py --mode off

# 其它脚本需要显式指定解释器
sudo /home/pi/lelamp_runtime/.venv/bin/python 某个脚本.py
```

### 7.2 `RuntimeError: Failed to open the DMA`

原因：有别的进程正在占用灯带。

```bash
# 用新脚本会自动顶掉旧实例
sudo /home/pi/led.py --mode off

# 手动清理（注意 ^ 锚定，否则会误杀自己的 shell）
pids=$(pgrep -f "^/home/pi/lelamp_runtime/.venv/bin/python /home/pi/led.py")
[ -n "$pids" ] && sudo kill -9 $pids
```

### 7.3 灯不亮

按顺序排查：

1. 灯板背面写的是 **5V / WS2812B** 还是 **12V / WS2815**？
2. 量灯板 `5V`–`GND` 是否有 4.8–5.2V
3. DIN 方向对不对（丝印箭头**指进来**的那端才是 DIN）
4. 电阻是不是 330Ω（色环橙-橙-棕-金），不是 330kΩ
5. 用 3 根 10cm 短线直连测试，排除 50cm 网线

### 7.4 亮度一高就有灯不亮

供电压降，见 [1.3 亮度与供电](#13-亮度与供电重要)。

### 7.5 `argument --mode: invalid choice: 'off~'`

命令末尾多了 `~` 号，删掉即可。

### 7.6 `sudo: uv: command not found`

```bash
# 用全路径
sudo /home/pi/.local/bin/uv run main.py console
```

或者修 `visudo` 的 `secure_path`，把 `/home/pi/.local/bin` 加进去。

---

## 8. 一键速查

| 我想…… | 命令 |
|---|---|
| 点灯 | `sudo /home/pi/led.py` |
| 关灯 | `sudo /home/pi/led.py --mode off` |
| 换颜色 | `sudo /home/pi/led.py --color R,G,B` |
| 彩虹 | `sudo /home/pi/led.py --mode rainbow` |
| 看有哪些动作 | `uv run -m lelamp.list_recordings --id lelamp` |
| 让灯臂点头 | `uv run -m lelamp.replay --id lelamp --port /dev/ttyACM0 --name nod` |
| 录新动作 | `uv run -m lelamp.record --id lelamp --port /dev/ttyACM0 --name 名字` |
| 重新校准 | `uv run -m lelamp.calibrate --id lelamp --port /dev/ttyACM0` |
| 测灯板 | `sudo .venv/bin/python lelamp/test/test_rgb.py` |
| 测音频 | `.venv/bin/python lelamp/test/test_audio.py` |
| 测舵机 | `sudo .venv/bin/python lelamp/test/test_motors.py --id lelamp --port /dev/ttyACM0` |
| 锁到固定姿态 | `sudo systemctl start lelamp-pose` |
| 让灯"活着" | `sudo systemctl start lelamp-behavior` |
| 查当前状态 | `curl -s 127.0.0.1:8765/status` |
| 语音对话 | `sudo /home/pi/.local/bin/uv run main.py console`（需 .env） |
| 看温度 | `vcgencmd measure_temp` |

---

*最后更新：2026-12-01*
