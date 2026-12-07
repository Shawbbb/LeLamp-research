"""main_lamp.py + voice-driven computer vision (recognition / pointing / follow).

Lifecycle copied from main_lamp.py: standby -> double-tap wake -> greet ->
conversation -> idle sleep -> park. CV only produces a look target point; all
movement goes through Motion (`m.look`), which owns IK, smoothing and the 30 Hz
serial loop.

Short commands are routed directly (no LLM): "开始识别 / 这是什么东西",
"跟随苹果", "结束跟随". Everything else is normal LLM conversation.

Run:  cd ~/lelamp_runtime && CV_MODE=real sudo -E /home/pi/.local/bin/uv run main_lamp_cv.py
"""
import asyncio
import logging
import os
import sys
import time

import main_lamp
from main_asr import find_device, Recognizer, ASR_MODEL_DIR
from cv_service import CVService
from lelamp.service.rgb.rgb_service import RGBService
from motion import Motion

log = logging.getLogger("lelamp.main_cv")

CV_MODE = os.getenv("CV_MODE", "sim").lower()
BACKEND = "real" if CV_MODE == "real" else "sim"

CV_INSTRUCTIONS = main_lamp.INSTRUCTIONS + """

可用的视觉工具（只在这些情况下使用）：
- start_recognition：用户问“这是什么东西”时调用。它只拍一帧，不移动。用一句话说出识别到的物品，并问要跟随哪个。
- select_pointed_object：用户说“我指的这个”时调用，把指尖和物品匹配。拿到结果先确认，再等用户同意。
- follow_object：用户明确说要跟随某物时调用（中文名换成英文类别：人=person，手机=cell phone，杯子=cup，瓶子=bottle，书=book，苹果=apple）。
- stop_following：用户说“结束跟随”“别跟了”时调用。
跟随期间不要调用 look_at、nod、shake、tilt、bob、droop、home。
"""

MOTION_TOOLS = {"look_at", "nod", "shake", "tilt", "bob", "droop", "home"}

FOLLOW_ALIASES = {
    "那个人": "person", "人": "person", "有人": "person",
    "手机": "cell phone", "电话": "cell phone",
    "杯子": "cup", "水杯": "cup", "马克杯": "cup",
    "瓶子": "bottle", "水瓶": "bottle",
    "书": "book", "书本": "book",
    "苹果": "apple", "香蕉": "banana", "橙子": "orange",
    "键盘": "keyboard", "鼠标": "mouse", "电脑": "laptop", "笔记本": "laptop",
    "遥控器": "remote", "剪刀": "scissors", "椅子": "chair", "桌子": "dining table",
    "碗": "bowl", "刀": "knife", "勺子": "spoon",
}

START_WORDS = ("开始识别", "这是什么东西", "什么东西", "看看画面", "看看",
               "识别一下", "识别", "看到", "看见", "能不能看")
STOP_WORDS = ("结束跟随", "停止跟随", "结束跟踪", "停止跟踪", "别跟了",
              "不要跟了", "停止追踪", "结束追踪")


def classify(text: str):
    t = text.replace(" ", "").replace("，", "").replace("。", "")
    if any(k in t for k in STOP_WORDS):
        return ("stop", None)
    if "跟随" in t or "跟着" in t or "跟踪" in t or "盯住" in t:
        for cn, en in FOLLOW_ALIASES.items():
            if cn in t:
                return ("follow", en)
        return ("follow_ask", None)
    if any(k in t for k in START_WORDS):
        return ("recognize", None)
    return None


class CVBody(main_lamp.Body):
    """Body plus vision tools; refuses motion tools while tracking."""

    def __init__(self, motion: Motion, rgb: RGBService, cv: CVService):
        super().__init__(motion, rgb)
        self.cv = cv
        self.tracking = False

    def call(self, name, args):
        if self.tracking and name in MOTION_TOOLS:
            return "正在视觉跟随中，先让我结束跟随再做这个动作。"
        return super().call(name, args)

    # ---- shared follow start (used by tool and by direct router)
    def start_follow(self, name: str) -> str:
        name = str(name).strip()
        if not name:
            return "Error: name is required"
        if self.tracking:
            self.cv.stop_following()
            self.tracking = False

        def on_target(point):
            try:
                self.m.look(point, now=True, tempo=1.6)
                log.info("look -> %s", [round(v, 1) for v in point])
            except Exception as exc:
                log.error("look failed: %s", exc)

        def on_lost():
            log.info("目标丢失超过 3 秒，暂停发送新目标")

        self.tracking = True
        return self.cv.follow(name, on_target, on_lost)

    def stop_follow(self) -> str:
        message = self.cv.stop_following()
        if self.tracking:
            self.tracking = False
            self.m.stop()
        return message

    # ---- LLM tools
    def tool_start_recognition(self):
        detections = self.cv.detect_once()
        return self.cv.describe(detections) + " 要跟随哪个？也可以指着它说：我指的这个。"

    def tool_select_pointed_object(self):
        detection, message = self.cv.pointed_object()
        if detection is None:
            return message
        return f"{message} 确认后调用 follow_object(name={detection.name})。"

    def tool_follow_object(self, name):
        return self.start_follow(name) + " 说结束跟随可以停止。"

    def tool_stop_following(self):
        return self.stop_follow()


class CVAgent(main_lamp.LampAgent):
    def __init__(self, body: CVBody, audio):
        super().__init__(body, audio)
        self.body = body

    def on_user_text(self, text):
        self.last_activity = time.monotonic()
        self.body.m.stop()
        action = classify(text)
        if action is None:
            super().on_user_text(text)
            return
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
        self.audio.clear_playback()
        self.turn_task = asyncio.create_task(self._direct(action))

    async def _direct(self, action):
        kind, arg = action
        try:
            if kind == "stop":
                self.body.stop_follow()
                await self.say("好，结束了。")
            elif kind == "recognize":
                detections = await asyncio.to_thread(self.body.cv.detect_once)
                await self.say(self.body.cv.describe(detections) + "要跟随哪个？")
            elif kind == "follow":
                self.body.start_follow(arg)
                await self.say(f"好，跟着{arg}。")
            elif kind == "follow_ask":
                await self.say("要跟随哪个？说名字，或者指给我看。")
        except Exception as exc:
            log.error("direct command failed: %s", exc)
            await self.say("这一步没成功，再试一次吧。")

    async def _safe_handle(self, text):
        try:
            await self.handle(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error("turn failed: %s", exc)
            await self.say("抱歉，我的脑子刚才卡了一下。")
            return
        last = None
        for item in reversed(self.history):
            if item.get("role") == "assistant":
                last = item.get("content")
                break
        if not (last or "").strip():
            await self.say("我没太听明白，再说一遍？")


async def wait_playback(audio, timeout=15):
    end = time.monotonic() + timeout
    while audio.is_playing() and time.monotonic() < end:
        await asyncio.sleep(0.05)


async def run():
    if not os.getenv("LLM_API_KEY"):
        raise SystemExit("LLM_API_KEY is missing in .env")
    main_lamp.INSTRUCTIONS = CV_INSTRUCTIONS
    tools = main_lamp.TOOLS + [
        main_lamp._fn("start_recognition",
                      "拍一张 USB 摄像头画面并识别物品。不会移动舵机。"),
        main_lamp._fn("select_pointed_object",
                      "用 MediaPipe 把用户指尖和已识别物品匹配。不会移动舵机。"),
        main_lamp._fn("follow_object",
                      "开始视觉跟随指定物品。只有用户确认目标后才能调用。",
                      {"name": {"type": "string",
                                "description": "YOLO 类别名，如 apple / person / cell phone"}},
                      ["name"]),
        main_lamp._fn("stop_following", "立即结束视觉跟随。"),
    ]
    main_lamp.TOOLS = tools
    import main_asr
    main_asr.INSTRUCTIONS = CV_INSTRUCTIONS
    main_asr.TOOLS = tools

    log.info("CV_MODE=%s (backend=%s)", CV_MODE, BACKEND)
    recognizer = Recognizer(ASR_MODEL_DIR)
    audio = main_lamp.TapAudio(find_device())
    audio.start(asyncio.get_running_loop())
    m = rgb = cv = None
    try:
        log.info("calibrating noise floor, stay quiet for 2 s ...")
        levels, skipped = [], 0
        while len(levels) < 200:
            x = await audio.mic_q.get()
            skipped += 1
            if skipped > 50:
                levels.append(float((x ** 2).mean() ** 0.5))
        recognizer.calibrate(levels)
        log.info("noise floor %.4f, threshold %.4f", recognizer.floor, recognizer.threshold)

        rgb = RGBService(led_count=40, led_pin=12, led_freq_hz=800000, led_dma=10,
                         led_brightness=35, led_invert=False, led_channel=0)
        rgb.start()
        rgb.dispatch("solid", main_lamp.LIGHT_STANDBY)
        main_lamp.set_volume(60)

        cv = CVService()
        cv.load()
        m = Motion(BACKEND, publish_port=8002, tempo=1.0)
        log.info("moving to rest pose ...")
        await asyncio.to_thread(main_lamp.rest_now, m)

        body = CVBody(m, rgb, cv)
        agent = CVAgent(body, audio)
        taps = main_lamp.TapDetector(m, audio)

        while True:
            # ---------------- standby
            rgb.dispatch("solid", main_lamp.LIGHT_STANDBY)
            await asyncio.sleep(1.0)
            taps.arm()
            if os.getenv("CV_SKIP_TAP") == "1":
                taps.fired.set()
            log.info("standby: tap the lamp head twice to wake me")
            while not taps.fired.is_set():
                try:
                    await asyncio.wait_for(audio.mic_q.get(), 0.2)
                except asyncio.TimeoutError:
                    pass
            taps.disarm()

            # ---------------- wake
            log.info("double tap -> waking up")
            rgb.dispatch("solid", main_lamp.LIGHT_AWAKE)
            m.wake()
            await asyncio.to_thread(m.wait, 20)
            m.look("user", tempo=1.4)
            greeting = main_lamp.GREETING
            if BACKEND == "sim":
                greeting = "视觉空跑模式，我不会真的动。"
            await agent.say(greeting)
            m.nod(n=1, amp=8)
            await wait_playback(audio)
            await asyncio.to_thread(m.wait, 10)
            while not audio.mic_q.empty():
                audio.mic_q.get_nowait()
            recognizer._reset()
            agent.last_activity = time.monotonic()
            body.sleep_requested = False
            log.info("listening, speak Chinese to the lamp (Ctrl+C to quit)")

            # ---------------- conversation
            while True:
                try:
                    x = await asyncio.wait_for(audio.mic_q.get(), 0.5)
                except asyncio.TimeoutError:
                    x = None
                if x is not None:
                    kind, text = recognizer.feed(x)
                    if kind == "start":
                        agent.last_activity = time.monotonic()
                    elif kind == "end":
                        if not text:
                            log.info("heard something, but could not recognize it")
                        elif m.busy() and len(text) <= 2:
                            log.info("ignored %r (probably servo noise)", text)
                        else:
                            log.info("user: %s", text)
                            agent.on_user_text(text)
                if agent.busy():
                    agent.last_activity = time.monotonic()
                    continue
                if body.sleep_requested or time.monotonic() - agent.last_activity > main_lamp.IDLE_SLEEP_S:
                    break

            # ---------------- back to standby
            if body.tracking:
                body.stop_follow()
            if not body.sleep_requested:
                await agent.say(main_lamp.SLEEP_LINE)
                await wait_playback(audio)
            log.info("going to standby")
            m.stop()
            await asyncio.to_thread(m.park)
    finally:
        if cv:
            cv.close()
        audio.stop()
        if m:
            try:
                await asyncio.to_thread(m.park)
            except Exception:
                pass
            m.close()
        if rgb:
            try:
                rgb.dispatch("solid", (0, 0, 0))
                time.sleep(0.2)
                rgb.stop()
            except Exception:
                pass


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "openai", "service.rgb", "lerobot", "draccus", "ultralytics"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    sys.exit(main())
