# LeLamp 项目研究笔记

> 调研日期:2026-11-23
> 源码位置(本文件夹内,均为 `--depth 1` 浅克隆):
> - `LeLamp/`:硬件仓库 https://github.com/humancomputerlab/LeLamp (最新提交 4a0ef2c,2026-08-17)
> - `lelamp_runtime/`:软件仓库 https://github.com/humancomputerlab/lelamp_runtime (最新提交 ee23699,2025-11-13)

## 1. 一句话概括

LeLamp 是 Human Computer Lab 做的开源桌面机器人台灯,参考 Apple 的 ELEGNT 论文(用动作表达情绪的台灯机器人)。5 个舵机驱动的机械臂、LED 灯板、麦克风和扬声器,加一个基于 LiveKit + OpenAI Realtime 的语音 Agent。LLM 通过 function calling 调用"播放预录动作"和"设置灯光颜色",让台灯边说话边做动作。

- 成本约 260–310 美元,组装 8–12 小时,中级难度
- 许可证:GPL-3.0(硬件仓库);运行时仓库未单独声明,指向主仓库
- 状态:早期开发。官方在做闭源商业版(README 里一处写 2026、一处写 2027 年底发布),开源版更新已明显放缓,运行时仓库一年没有新提交

## 2. 两个仓库的分工

| 仓库 | 内容 | 体量 |
|---|---|---|
| `LeLamp` | 3D 打印件(`.3mf`)、组装文档(`docs/0–6`)、接线图、MuJoCo/URDF 仿真模型 | 无代码,主要是文档和模型 |
| `lelamp_runtime` | Python 控制程序:舵机初始化、标定、录制/回放、LED、音频测试、语音 Agent | 约 24 个 `.py` 文件 + 11 个动作 CSV |

## 3. 硬件组成

```
头部 (Head)                 机身 (Body)                    底座 (Base)
├─ WS2812B LED 灯板          5 × Feetech STS3215 总线舵机      ├─ Raspberry Pi (Zero 2W 等)
│  (代码里 40 或 64 颗,     daisy-chain 串联                 ├─ ReSpeaker 2-Mics Pi HAT V2.0
│   8×5 网格)                                               │  (麦克风 + 扬声器输出)
├─ 4Ω/3W 扬声器                                             ├─ 舵机驱动板 (USB 接 Pi)
└─ Pi Camera(可选)                                         └─ 两路 5V 2A 电源(舵机/Pi 分开)
```

- 头部到底座的线用拆开的网线(GND / 5V / Data + 扬声器线)
- 舵机 ID 固定映射:

| 关节 | ID | 说明 |
|---|---|---|
| base_yaw | 1 | 底座水平旋转 |
| base_pitch | 2 | 底座俯仰 |
| elbow_pitch | 3 | 肘部俯仰 |
| wrist_roll | 4 | 腕部滚转 |
| wrist_pitch | 5 | 腕部俯仰 |

- 舵机走 LeRobot 的 `FeetechMotorsBus`,和 HuggingFace SO-100/SO-101 机械臂同一套生态(代码注释里甚至保留了 "designed by TheRobotStudio and Hugging Face" 的模板文字)
- 3D 打印 7 个件:底座、底座盖、Base-Elbow 臂、Elbow-Wrist 臂、2 个 Pitch 臂、灯头、灯头扩散罩。PLA,0.2mm 层高,15% 填充,树状支撑
- CAD 在 OnShape 公开:https://cad.onshape.com/documents/16c9706360b5ad34f9c8db49
- 官方提醒:连续使用超过 1 小时可能烧舵机;两个 yaw/roll 舵机标定时只能转 ±90°

## 4. 软件架构(lelamp_runtime)

### 4.1 依赖

- `lerobot`(直接装 GitHub 最新版)、`feetech-servo-sdk`:舵机
- `livekit-agents[openai]~=1.2`、`livekit-plugins-noise-cancellation`:语音 Agent
- `pvporcupine`、`pvrecorder`:唤醒词(声明了依赖,主程序里没用到)
- `sounddevice`、`pyaudio`:音频
- 硬件可选组:`rpi_ws281x`、`adafruit-circuitpython-neopixel`(LED)
- Python ≥ 3.12,用 `uv` 管理

### 4.2 目录与职责

```
lelamp_runtime/
├── main.py                 # 语音 Agent(离散动作模式)
├── smooth_animation.py     # 语音 Agent(平滑动画模式),与 main.py 只差动作服务
└── lelamp/
    ├── follower/           # LeLampFollower(Robot):真正驱动舵机,带 PID 参数
    ├── leader/             # LeLampLeader(Teleoperator):录制时关扭矩,人手掰动读位置
    ├── setup_motors.py     # 逐个接舵机写 ID
    ├── calibrate.py        # leader + follower 各标定一次
    ├── record.py           # 以 30fps 读关节位置写 CSV
    ├── replay.py / list_recordings.py
    ├── recordings/*.csv    # 11 个预录情绪动作
    ├── service/
    │   ├── base.py         # ServiceBase:后台线程 + 单槽事件 + 优先级
    │   ├── motors/motors_service.py     # 阻塞式逐帧回放 CSV
    │   ├── motors/animation_service.py  # 带插值、空闲循环、可打断的回放
    │   └── rgb/rgb_service.py           # rpi_ws281x PixelStrip:solid / paint
    └── test/               # test_rgb / test_audio / test_motors
```

### 4.3 动作的实现方式:示教录制 + 回放

没有运动规划,也没有逆运动学。所有动作靠"示教":

1. `record.py` 用 leader 模式关闭舵机扭矩,人手把台灯掰成想要的动作,按 30fps 记录 5 个关节位置到 CSV
2. 回放时按帧把位置发给 follower 舵机

CSV 格式:

```
timestamp,base_yaw.pos,base_pitch.pos,elbow_pitch.pos,wrist_roll.pos,wrist_pitch.pos
843.24,5.24,-26.27,59.91,-0.38,14.50
```

位置是 LeRobot 归一化值(默认 -100~100,可切换为角度)。

预置动作及帧数(30fps):

| 动作 | 帧数 | 时长 |
|---|---|---|
| idle | 1798 | 约 60s,循环播放 |
| wake_up | 258 | 8.6s |
| shy | 220 | 7.3s |
| scanning | 189 | 6.3s |
| nod | 187 | 6.2s |
| curious | 177 | 5.9s |
| happy_wiggle / sad | 149 | 5.0s |
| excited / headshake / shock | 144 | 4.8s |

### 4.4 两种动作服务的区别

| | `MotorsService`(main.py) | `AnimationService`(smooth_animation.py) |
|---|---|---|
| 执行方式 | 在事件线程里阻塞地把整个 CSV 播完 | 每帧一个 tick,事件队列可随时切换 |
| 动作衔接 | 直接跳到新动作第一帧(可能猛地一动) | 用 `duration`(3s)线性插值过渡到新动作首帧 |
| 播完之后 | 停在最后一帧 | 插值回到 `idle` 并循环 |
| 打断 | 不能打断正在播的动作 | 新事件下一帧就生效 |

`AnimationService` 是更完整的做法,让台灯看起来一直"活着"。

### 4.5 语音 Agent(main.py)

- `livekit.agents.AgentSession` + `openai.realtime.RealtimeModel(voice="ballad")`,语音到语音,没有单独的 STT/TTS
- 降噪用 LiveKit BVC
- `python main.py console` 在本机终端直接跑,不需要前端
- 系统提示词把台灯设成"笨拙、毒舌、好奇"的人设,要求每次回复都换灯色、配动作
- 暴露给 LLM 的工具(`@function_tool`):

| 工具 | 作用 |
|---|---|
| `get_available_recordings()` | 列出可用动作 |
| `play_recording(name)` | 派发 play 事件给动作服务 |
| `set_rgb_solid(r,g,b)` | 整体纯色 |
| `paint_rgb_pattern(colors)` | 传 40 个 RGB,按 8×5 网格逐颗设置 |
| `set_volume(percent)` | 调 `amixer` 设 Line / Line DAC / HP 音量 |

- 需要的环境变量:`OPENAI_API_KEY`、`LIVEKIT_URL`、`LIVEKIT_API_KEY`、`LIVEKIT_API_SECRET`
- 可用 systemd 开机自启(README 第 4 节有 service 文件)

### 4.6 仿真(LeLamp/simulation)

- 用 `onshape-to-robot` 从 OnShape 自动导出,有 `robot.urdf` 和 MuJoCo 的 `robot.xml` / `scene.xml`
- 5 个 hinge 关节都带 `sts3215` 类参数:`kp=17.8`、`forcerange=±3.35`、`damping=0.60`、`armature=0.028`,是按 STS3215 实测辨识过的值
- 附带 IMU 传感器(加速度计 + 陀螺仪)
- 运行时代码里没有调用仿真,仿真只是模型资产,可以拿来做离线动作预览或 RL

## 5. 典型使用流程

```bash
# 电脑上:写舵机 ID
uv sync
uv run lerobot-find-port
uv run -m lelamp.setup_motors --id lelamp --port /dev/tty.usbmodemXXXX

# 树莓派上
sudo apt-get install portaudio19-dev
uv sync --extra hardware
# 按 docs/4 装 ReSpeaker 驱动、配 /etc/asound.conf
sudo uv run -m lelamp.test.test_rgb
uv run -m lelamp.test.test_audio
sudo uv run -m lelamp.calibrate --id lelamp --port /dev/ttyACM0

# 录一个动作、回放
sudo uv run -m lelamp.record --id lelamp --port /dev/ttyACM0 --name wave
sudo uv run -m lelamp.replay --id lelamp --port /dev/ttyACM0 --name wave

# 语音 Agent
sudo uv run main.py download-files
sudo uv run smooth_animation.py console
```

LED 依赖 `rpi_ws281x` 直接操作 GPIO/DMA,所以必须 `sudo`。

## 6. 读代码时发现的问题

- **LED 数量不一致**:`main.py` 用 `led_count=64`,`smooth_animation.py` 用 40,`paint_rgb_pattern` 的说明写 40 颗(8×5),README 写 24 颗。实际以你买的灯板为准,在 `lelamp/service/rgb/rgb_service.py` 里改
- **lamp_id 不一致**:`smooth_animation.py` 的 `LeLamp()` 用默认 id `lelamp`,如果标定时用了别的名字,要改构造参数,否则读不到标定文件
- **`MotorsService` 的事件模型**:`ServiceBase` 只有一个事件槽,新事件只在优先级更高或相等时覆盖;但 `handle_event` 运行时槽位仍被占用,播完后 `finally` 把槽清空,播放期间进来的事件会被丢掉
- **`AnimationService` 插值是线性的**,过渡时长固定 3 秒,不区分距离远近,短动作之间切换会显得拖
- `pvporcupine`(唤醒词,需 Picovoice key)装了但没用
- 系统提示词里写死了公司介绍、"30 万播放量"这类演示话术,还有一句 "never in Vietnamese",自用前应改掉
- `lerobot` 直接依赖 GitHub 主分支,版本漂移可能导致 `FeetechMotorsBus` 接口变化后跑不起来,建议锁到某个 commit
- 文档里有若干坏链接(`2. Electronics.md`、`6. Troubleshooting.md`、`.md.md`)

## 7. 可借鉴的点 / 二次开发方向

- **低成本表达型机器人的最小闭环**:LLM 工具调用 → 预录动作 + 灯光 + 语音,技术门槛低,效果直观
- **沿用 LeRobot 生态**:Leader/Follower 结构天然支持遥操作数据采集,可以接 LeRobot 的模仿学习(ACT、Diffusion Policy)训练策略,替代纯回放
- **动作层改进**:按距离算插值时长、用 ease-in-out 曲线、支持动作叠加(如说话时轻微点头)
- **感知层**:摄像头在配置里预留了(`cameras` 字段),但运行时没用。可加人脸跟踪让 base_yaw / wrist_pitch 跟随人
- **模型替换**:LiveKit Agents 支持换成其他 STT/LLM/TTS 组合或本地模型,适合中文场景(当前提示词强制只说英语)
- **仿真**:MuJoCo 模型参数已辨识,可以在仿真里先预览/生成动作再下发真机

## 8. 参考链接

- 主仓库:https://github.com/humancomputerlab/LeLamp
- 运行时:https://github.com/humancomputerlab/lelamp_runtime
- Apple ELEGNT 论文:https://machinelearning.apple.com/research/elegnt-expressive-functional-movement
- 官网:https://www.lelamp.com/
- BOM 表格:https://docs.google.com/spreadsheets/d/1C50qqSxJjCHEnh6j_Dcfx8JzyLlGobKSOYA0ePJUDVk
- ReSpeaker 2-Mics HAT V2 驱动:https://wiki.seeedstudio.com/respeaker_2_mics_pi_hat_raspberry_v2/
