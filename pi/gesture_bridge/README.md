# bbGesture 手势 3D 可视化（本地 Web）

单文件 `index.html`，无任何外部依赖，直接在浏览器打开即可运行。

## 用法

1. 给 ESP32 烧录 `runtime` 环境固件并保持 USB 连接（115200）。
2. 用 **Chrome / Edge** 打开 `index.html`（需要 Web Serial API；也可在此目录下执行
   `python3 -m http.server 8000` 后访问 http://localhost:8000）。
3. 点击“连接 ESP32”，在弹出的对话框里选择 CH340 串口（macOS 上通常是
   `/dev/cu.wchusbserial-110`，界面里显示为设备名或 VID/PID）。
4. 把手放到感应区上方移动，即可看到 3D 坐标点与渐消轨迹；手势事件显示在顶部横幅和右侧日志里。

## Wi-Fi 方式（ESP32 插在树莓派上）

1. 把 `pi_bridge.py` 和 `index.html` 复制到树莓派同一目录，运行
   `python3 pi_bridge.py`（默认读 `/dev/ttyUSB0`，监听 8765 端口，只依赖 pyserial）。
2. 电脑浏览器打开 `index.html`，连接方式选“Wi-Fi（树莓派）”，地址填
   `raspberrypi.local:8765`，点“连接 ESP32”。
   也可以直接访问 http://raspberrypi.local:8765/ ，页面由树莓派提供，默认就是 Wi-Fi 方式。
3. Wi-Fi 方式用的是 Server-Sent Events（`/events`），任何浏览器都能用，包括 Safari。

## 坐标系

- 感应面 90×50 mm：X 沿板长边、Y 沿短边，Z 为高度（0~300 mm，近似）。
- 串口输出的是 MGC3130 的 16 位原始坐标，面板同时显示原始值和毫米近似值。

## 轨迹渐消

- 默认 0.5 秒：每段轨迹先保持约 30% 时长，再在剩余时间渐隐至消失。
- 右侧面板的“渐消时间”滑杆可调 0.1~2 秒。

## 交互

- Z 轴始终朝上：鼠标拖拽只绕 Z 轴旋转水平方位角，滚轮缩放；“复位视角”回到默认角度。

## 浏览器要求

- 需要 Chromium 内核（Chrome / Edge / 新版 Opera）。Safari 暂不支持 Web Serial。
- 如果从 `file://` 打开时浏览器不允许串口，改用 `python3 -m http.server` 方式访问。
