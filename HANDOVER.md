# LeLamp 交接文档

写给接手这个仓库、要继续改它的人。读完这一份，你应该能：在一台新树莓派上把台灯跑起来，知道每个功能在哪个文件，改完怎么部署和验证，以及哪些坑已经踩过。

- 整理时间：2026-12-07
- 代码状态：和树莓派上正在运行的版本一致（逐文件比对过）。
- 密钥、模型接口地址、树莓派密码都**不在仓库里**，见“密钥和配置”。

---

## 1. 这是什么

基于开源项目 [LeLamp](https://github.com/humancomputerlab/LeLamp)（硬件）和 [lelamp_runtime](https://github.com/humancomputerlab/lelamp_runtime)（官方软件）做的一盏会说话、会动的台灯。官方的实时语音方案被换掉了，换成：

```
麦克风 → 回声消除 → 语音切句（本地 VAD）→ 语音识别（云端 SenseVoice，失败退回本地 sherpa）
       → 大模型（OpenAI 兼容接口，带工具调用）→ 技能（转头、点头、看、找、跟随、像素屏、灯光）
       → edge-tts 语音合成 → 扬声器
```

另外有：

- **手势板跟随**：bbGesture（MGC3130）手势板直接接树莓派 I2C，手在板子上方移动，灯头跟着走。和语音**同时运行**。
- **数字孪生网页**：3D 模型实时显示灯臂姿态，带控制面板、摄像头画面、像素屏预览、对话日志。
- **运动引擎**：五次多项式规划 + 速度衔接 + 空闲浮动，所有模式共用。

## 2. 仓库结构

```
pi/                       树莓派上 ~/lelamp_runtime/ 里的文件（主程序）
  main_agent.py           ★ 主程序：调度、技能、视觉任务、手势并行、主循环
  main_asr.py             ★ 音频：回声消除、VAD、语音识别、TTS、大模型对话基类
  main_lamp.py            拍两下唤醒、音量、待机姿态（main_agent 引用它）
  lamp_skills.md          ★ 给大模型的“身体和技能手册”，每轮都作为 system prompt 发出去
  gesture_position.py     手势 → 灯头目标点（部署到 ~/gesture_bridge/）
  gesture_position.json   手势跟随参数（网页可调）
  gesture_bridge/
    mgc3130.py            ★ MGC3130 手势板 I2C 驱动（由 ESP32 固件移植）
    pi_bridge.py          手势板 → SSE :8765（I2C / 串口两种后端）
    index.html            手势板 3D 可视化（独立小页面）
    gesture_arm.py        早期的手势 → 灯臂脚本（已被 gesture_position 取代，留作参考）
  main_lamp_cv.py, cv_service.py   早期的摄像头版本，主程序已不用
  upstream_patches/lelamp_runtime.patch   对官方 lelamp_runtime 的本地修改，部署时要打上

sim/                      树莓派上 ~/sim/（运动、视觉、像素屏、孪生网页）
  motion.py               ★ 运动引擎（Motion 类）：规划、跟随 track/track_head、浮动、上电/卸力
  kinematics.py           正逆运动学（Lamp 类）
  vision.py               ★ 摄像头、YOLO 检测、投影到台灯坐标、MediaPipe 手（按需加载）
  pixels.py               ★ 8×5 像素屏：表情、动画、矢量场景、抖动、亮度
  lamp_ctl.py             网页总控的后端：systemd、模式切换、音量、运动参数
  twin_server.py          孪生网页服务（:8090），也能在 Mac 上跑
  web/twin.html           ★ 孪生网页（单文件）
  web/robot_meshes.json   3D 网格，由 hardware/Robot.step 导出
  deploy/*.service        systemd 服务文件；lelamp-web.sudoers 是网页可执行的 sudo 白名单
  camera_calib.json       摄像头标定（焦距、安装旋转角）
  twin_calib.json, twin_geometry.json, led_layout.json   孪生/像素屏标定
  tools/                  从 STEP 导出网格的 Node 脚本（npm install 后用）
  其余 *.py               早期的 Mac 遥控 / 节点脚本，主流程不用

docs/                     产品需求、命令速查、手势调用文档、灯板表情说明、BOM
hardware/Robot.step       整机 3D 模型
experiments_camera_v0.1/  早期摄像头 + 手部追踪实验
audio_test.py             Mac 上测树莓派麦克风/扬声器的小工具
```

★ = 改功能时最常动的文件。

## 3. 硬件和接线

| 部件 | 说明 |
|---|---|
| 主控 | Raspberry Pi 4（实测 Rev 1.5，1.8 GB 内存），Debian 13 trixie，Python 3.12 |
| 声卡 | ReSpeaker 2-Mic HAT（`respeaker-2mic-v2_0-overlay`），I2S 占用 GPIO18–21 |
| 舵机 | 5 个 Feetech ST3215，USB 串口 `/dev/ttyACM0` |
| 像素屏 | WS2812B 8×5 = 40 颗，数据线 **GPIO12（物理 32 脚）**，`rpi_ws281x` 需要 root |
| 摄像头 | USB 摄像头（DHZJ Integrated_Webcam_HD），装在灯头，1280×720 MJPG |
| 手势板 | bbGesture（MGC3130），I2C 地址 0x42 |

40 针通过一分二扩展板分给 ReSpeaker 和外设（纯分线板，针脚一一对应）。

**手势板 J1（PH2.0 6P）→ 树莓派**

| J1 | 功能 | 树莓派 | 物理脚 |
|---|---|---|---|
| 1 | MCLR 复位 | GPIO17 | 11 |
| 2 | SCL | GPIO3 | 5 |
| 3 | SDA | GPIO2 | 3 |
| 4 | GND | GND | 9 |
| 5 | VDD | **3.3V**（不要接 5V） | 1 |
| 6 | TS（EIO0） | GPIO4 | 7 |

接好后 `sudo i2cdetect -y 1` 应能看到 `42`（`18` 是 ReSpeaker 编解码器，显示 `UU`）。

**像素屏**：5V 和 GND 接 4、34 脚。40 颗满亮约 3.8 A，树莓派供不起，亮度在代码里限到 35/255；要更亮就给灯板单独 5V 电源并共地。

> ⚠️ GPIO18 是 I2S 音频时钟，**不要在 GPIO18 上测灯带**，会让声卡失去时钟，麦克风和扬声器一起失效，要重启才恢复。

## 4. 树莓派上的部署结构

```
/home/pi/
  lelamp_runtime/          官方 lelamp_runtime 的克隆 + 本仓库 pi/ 下的文件
    .venv/                 uv 建的虚拟环境（主程序用它）
    .env                   ★ 密钥和配置（不进仓库）
    main_agent.py main_asr.py main_lamp.py lamp_skills.md
    skills/lamp_skills.md  → main_agent 读的是这个路径（见下）
    yolov8n.pt             YOLO 权重（首次运行时 ultralytics 会自动下载）
  sim/                     本仓库 sim/ 下的文件
  gesture_bridge/          本仓库 pi/gesture_bridge/ + pi/gesture_position.py(.json)
  models/sherpa-zh-14m/    本地语音识别模型（sherpa-onnx zipformer 中文 14M）
  .config/lelamp/          运行状态：mode.json（当前模式）agent.json motion.json volume.json
```

> ⚠️ `main_agent.py` 读的是 `~/lelamp_runtime/skills/lamp_skills.md`。部署时这个文件要有最新版，
> 或者把它改成指向上级目录那份的软链接 `ln -sf ../lamp_skills.md ~/lelamp_runtime/skills/lamp_skills.md`。
> 改了 `lamp_skills.md` 却没有生效，多半是忘记也改 `skills/` 下那份。

**systemd 服务**（文件在 `sim/deploy/`，装到 `/etc/systemd/system/`）

| 服务 | 程序 | 端口 | 说明 |
|---|---|---|---|
| `lelamp-agent` | `main_agent.py`（venv，root） | 8002 姿态流 | 主程序：语音、运动、摄像头、像素屏 |
| `lelamp-gesture-bridge` | `pi_bridge.py`（系统 python3） | 8765 SSE | 读手势板 |
| `lelamp-gesture` | `gesture_position.py`（venv） | 8766 API，8004 目标流 | 手势 → 灯头目标点 |
| `lelamp-web` | `twin_server.py`（系统 python3） | **8090** 网页 | 孪生网页 + 总控 |

网页地址：`http://raspberrypi.local:8090/twin.html`

`lelamp-web.sudoers` 放到 `/etc/sudoers.d/lelamp-web`，网页才能启停服务。三个 lelamp 服务目前**没有设开机自启**，可以在网页总控里打开，或 `sudo systemctl enable ...`。

**谁占用什么**（同一时刻只能有一个程序打开）

- `/dev/ttyACM0` 舵机：只有 `main_agent` 打开。手势并行模式下 `gesture_position` 只算目标点，不碰串口。
- 声卡：只有 `main_agent`。
- I2C 0x42 + GPIO4/17：只有 `pi_bridge`。

## 5. 从零搭一台

1. 树莓派装 Debian 13（Raspberry Pi OS trixie），`/boot/firmware/config.txt` 里需要：
   `dtoverlay=respeaker-2mic-v2_0-overlay`、`dtoverlay=i2s-mmap`。
   手势板用的 I2C-1 由 ReSpeaker 的 overlay 打开（它的编解码器也在这条总线上），现有机器上
   `dtparam=i2c_arm=on` 是注释掉的。如果 `/dev/i2c-1` 不存在，再打开它。
2. 系统包：`sudo apt install ffmpeg i2c-tools python3-smbus2 python3-lgpio python3-serial`
3. 克隆官方 runtime 并打补丁：
   ```bash
   cd ~ && git clone https://github.com/humancomputerlab/lelamp_runtime.git
   cd lelamp_runtime && git checkout ee23699
   git apply /path/to/this/repo/pi/upstream_patches/lelamp_runtime.patch
   uv sync
   uv pip install ultralytics opencv-contrib-python mediapipe==0.10.14 openai edge-tts sherpa-onnx scipy
   ```
   补丁改了依赖（livekit 版本、加了 scipy/edge-tts/sherpa-onnx、清华镜像源）和几处官方代码。
   在国内网络下 HuggingFace 和 GitHub 可能连不上：上面 `git remote` 用过 `gh-proxy.com` 代理。
4. 本地识别模型放到 `~/models/sherpa-zh-14m/`（sherpa-onnx 的 streaming zipformer 中文小模型，
   需要 `tokens.txt` 和 `encoder/decoder/joiner-epoch-99-avg-1.int8.onnx`）。
5. 复制本仓库文件：
   ```bash
   cp pi/main_agent.py pi/main_asr.py pi/main_lamp.py pi/lamp_skills.md ~/lelamp_runtime/
   mkdir -p ~/lelamp_runtime/skills && cp pi/lamp_skills.md ~/lelamp_runtime/skills/
   mkdir -p ~/gesture_bridge && cp pi/gesture_bridge/* pi/gesture_position.py pi/gesture_position.json ~/gesture_bridge/
   cp -r sim ~/sim
   ```
6. 配置：`cp .env.example ~/lelamp_runtime/.env`，填上大模型接口地址、模型名、密钥（见第 6 节）。
7. 装服务：
   ```bash
   sudo cp ~/sim/deploy/*.service /etc/systemd/system/
   sudo cp ~/sim/deploy/lelamp-web.sudoers /etc/sudoers.d/lelamp-web && sudo chmod 440 /etc/sudoers.d/lelamp-web
   sudo systemctl daemon-reload
   sudo systemctl start lelamp-gesture-bridge lelamp-gesture lelamp-web lelamp-agent
   ```
8. 打开 `http://raspberrypi.local:8090/twin.html`，先在“模型标定”页对齐 3D 模型和实物。

## 6. 密钥和配置

所有密钥只放在树莓派的 `~/lelamp_runtime/.env`，模板是仓库根目录的 `.env.example`。

| 变量 | 必填 | 说明 |
|---|---|---|
| `LLM_BASE_URL` | 是 | OpenAI 兼容的对话接口地址（要支持 tools 和 stream）。代码里**没有默认值**，不填会直接报错退出 |
| `LLM_API_KEY` | 是 | 对应密钥 |
| `LLM_MODEL` | 建议 | 现在机器上用 `deepseek-v4.1-flash`；不填时代码默认 `Qwen3.6-27B`。请求会带 `chat_template_kwargs.enable_thinking=False` 关掉思考 |
| `SILICONFLOW_API_KEY` | 云端识别时 | 硅基流动的密钥，`ASR_BACKEND` 为 `cloud`/`auto` 时用 |
| `ASR_BACKEND` | | `local` / `cloud` / `auto`（当前用 `auto`） |
| `ASR_TIMEOUT` | | 云端识别超时秒数，超时用本地结果（当前 2.5） |
| `ASR_SAVE_DIR` | | 非空时把每句话存成 WAV，用于离线对比识别效果。**会录下周围所有人说话** |

**接手时向上一任要**：大模型接口地址和密钥、硅基流动密钥、树莓派登录密码。不要把它们写进仓库或文档。

## 7. 日常操作

```bash
ssh pi@raspberrypi.local                     # IP 会随网络变，用 mDNS 名字最稳

journalctl -u lelamp-agent -f -o cat          # 看主程序实时日志
sudo systemctl restart lelamp-agent           # 改了 pi/ 或 sim/ 的 Python 后重启
sudo systemctl restart lelamp-gesture lelamp-gesture-bridge   # 改了手势相关
# 改 sim/web/twin.html 只需刷新浏览器；改 twin_server.py / lamp_ctl.py 要重启 lelamp-web

sudo i2cdetect -y 1                          # 手势板在不在（42）
curl -sN http://127.0.0.1:8765/events        # 手势板原始数据（手放上去才有 X: Y: Z:）
curl -s http://127.0.0.1:8766/api/state      # 手势程序状态（armed = 并行模式）
vcgencmd measure_temp; vcgencmd get_throttled  # 温度、是否降频/欠压（0x0 = 正常）
```

**模式**（网页总控，或对台灯说）

- `语音`：只有语音控制灯臂。
- `语音 + 手势`：两者同时。手在板子上方时灯头跟手，动作技能会被拦下；手拿开回到待命姿态。口令“打开手势”“退出手势”。
- `释放灯臂`：主程序收起灯臂、卸力、交出串口，语音暂停。

醒来方式：拍两下灯头（检测舵机位置的微小抖动 + 麦克风的敲击声）。

## 8. 改功能该看哪里

| 想改 | 看这里 |
|---|---|
| 加/改技能（大模型能调的动作） | `main_agent.py` 里 `class Body` 的 `@skill(...)` 方法。描述就是给模型看的说明，写清楚什么时候用。同时更新 `lamp_skills.md` |
| 模型怎么理解指令、什么时候调哪个技能 | `lamp_skills.md`（规则和例子）+ `main_asr.py` 的 `INSTRUCTIONS`（人设） |
| 说话时被打断的判断 | `main_agent.py` `Scheduler.on_user_text` / `_interrupt`：只输出 `[回应]` `[停止]` `[忽略]`，回应时交给正常回合（带工具） |
| 本地口令（不走模型，立即生效） | `main_agent.py` 顶部 `STOP_WORDS` `MODE_IN` `MODE_OUT` `CALL_WORDS` |
| 语音识别 | `main_asr.py`：`Recognizer`（只切句）、`SpeechToText`（选后端/回退）、`HearQueue`（按顺序识别不丢句） |
| 说话断句的灵敏度 | `main_asr.py` `START_BLOCKS` `END_BLOCKS` `END_BLOCKS_LONG`（单位 30 ms） |
| 声音卡顿 | `main_asr.py` `DEV_BLOCK`（40 ms）`AUDIO_LATENCY`（0.16 s）；日志每 10 秒打印 `audio: xruns=` |
| TTS 声音/流式播放 | `main_asr.py` `TTS_VOICE` `synthesize_stream` `speak_stream` |
| 运动速度、平滑度 | 网页“运动参数”（存 `~/.config/lelamp/motion.json`）；代码在 `sim/motion.py` |
| 找东西（scan_for） | `main_agent.py` `SCAN_VIEWS` `SCAN_SETTLE_S` `SCAN_FRAMES` `SCAN_ALIASES`（中文名 → YOLO 类别） |
| 跟随物体/手（follow） | `main_agent.py` `_follow_loop`；手用 MediaPipe（`sim/vision.py`，`LAMP_HANDS`） |
| 空闲时自己东张西望 | `main_agent.py` `class Life`，`LIFE_*` 常量 |
| 手势板 → 灯头 | 读板子：`mgc3130.py`；坐标映射和范围：`gesture_position.py` `OFF_X/Y/Z`；跟随：`main_agent.py` `GestureLink` + `sim/motion.py` `track_head` |
| 像素屏表情/动画 | `sim/pixels.py` `EXPRESSIONS` `PRESET_INFO`；刷新率和暗部 `LED_OUT_HZ` `LED_DARK_CUT` |
| 网页 | `sim/web/twin.html`（单文件，无构建步骤）；后端接口 `sim/twin_server.py` + `sim/lamp_ctl.py` |

## 9. 验证方法

没有正式测试框架。下面这些是这次修改中用过的办法，改完对应部分建议照做：

- **语法**：`python3 -m py_compile pi/*.py sim/*.py`
- **离线逻辑测试**：用桩对象替换 Motion / 摄像头 / 大模型，直接调用方法。例子：
  - 手势跟随：起一个假的 :8004 服务发 JSON 行，检查 `GestureLink` 是否调用 `track_head`、手离开是否回位、断线是否重连。
  - 找东西：假的 `Vision.detect` 按“第几帧”返回结果，检查角落物体能否找到、误检是否继续扫。
  - 识别：假的云端/本地后端，检查顺序不丢句、超时回退、并行时耗时。
- **大模型行为**：用真实接口 + 当前 `persona()` + 工具列表，问一组典型句子，检查调用了哪个技能。例：“帮我找一下桌上的香蕉” → 必须是 `scan_for`。改 `lamp_skills.md` 之后尤其要跑。
- **性能**：采样 `/proc/<pid>/stat` 算各进程 CPU；`py-spy record --pid <pid>` 看是哪段代码在吃 CPU（树莓派 venv 里已装）。
- **音频**：日志里的 `audio: xruns=N gaps=M`。xruns = 回调来不及（CPU/GIL 忙），gaps = 播放队列空了（TTS 跟不上）。

## 10. 已知问题和注意事项

- **CPU 偏紧**：对话时 `main_agent` 占 60–110%（4 核里约一核），温度 55–60°C，没有降频。大头是摄像头 1280×720 解码（~15%）、像素屏刷新（~11%）、YOLO。下一步可以考虑摄像头改 640×480 采集（要重新验证视觉标定）。
- **声音偶尔卡**：已把声卡缓冲加到 240 ms，xrun 从每 10 秒 10–28 次降到个位数，没有完全消除。
- **云端识别会把麦克风听到的所有话（包括旁人聊天）发给硅基流动。** 是否收费没有核实。
- **识别 A/B（2026-12-07，40 句真实录音）**：本地中位 0.38 s、空结果 13 句；云端中位 1.16 s、最长 5.96 s、空结果 2 句，准确率明显更好。所以默认 `auto`。
- **重启时摄像头偶尔在 USB 上重新枚举**，第一次启动报“cannot open camera”，systemd 自动重启后正常。
- **MediaPipe 只在 `follow(hand)` 时才加载**（首次约 2.6 s）。“识别手指指向哪个物体”默认关闭（`LAMP_HANDS=on` 打开，代价是每次 `perceive` 多约 105 ms CPU）。
- **手势板帧率**：直连约 20–30 帧/秒（ESP32 时 30–36）。没有手时帧率接近 0 是正常的。
- **lgpio 的坑**：对已占用的引脚再次 `gpio_claim_output` 返回 0 但**不改电平**。`mgc3130.py` 里已绕开，改那段代码时注意。
- **大模型偶尔自作主张**：例如为了调 `home()` 先把手势跟随关掉。`lamp_skills.md` 里写了禁止，但要定期看日志里的 `skill arm_mode`。
- **`gesture_arm.py`、`main_lamp_cv.py`、`cv_service.py`、`sim/` 下的 `mac_controller.py` `pi_node.py` `twin_node.py` `lamp_core.py`** 是早期版本，主流程不用，删之前确认没有服务引用。
- 树莓派上还有一些没进仓库的早期脚本（`~/behavior.py` `~/hold_pose.py` `~/led.py` `~/local_asr.py` 等），以及 `lelamp-behavior` `lelamp-led` `lelamp-pose` 三个旧服务，都已停用。

## 11. 修改历史（摘要）

| 日期 | 内容 |
|---|---|
| 12-01–12-02 | 换掉官方实时语音：本地 sherpa 识别 + 云端大模型 + edge-tts；像素屏、舵机调试 |
| 12-03 | 运动引擎（五次多项式、浮动）、孪生网页、摄像头视觉、找东西/跟随 |
| 12-07 | 手势板改为直连 I2C（新驱动 `mgc3130.py`）；手势与语音并行、语音切换模式；打断不先停嘴；技能手册瘦身；TTS 流式播放；声卡缓冲加大、像素屏 120 Hz + 暗部截断；找东西多帧确认 + 类别别名；云端识别（auto 回退本地）；MediaPipe 按需加载；网页重构（状态与坐标、日志与对话单独一栏） |

更细的过程记录在交接人本地（含内部接口和对话，不放仓库），需要可以找上一任要。
