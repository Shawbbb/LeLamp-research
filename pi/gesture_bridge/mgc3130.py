#!/usr/bin/env python3
"""MGC3130 (bbGesture) direct I2C driver for Raspberry Pi.

Python port of the ESP32 runtime path (DFRobot_MGC3130 read side +
runtime.cpp). The board's gesture firmware is already flashed and its AFE
parameters persist on the board, so the host only has to:

  1. reset via MCLR (250 ms low, then wait ~2 s),
  2. poll the TS (transfer) line, pull it low and clock out data frames,
  3. decode the 24/26-byte sensor frames (message id 0x91).

Wiring (bbGesture J1 -> Pi 40-pin header):
    J1-1 MCLR  -> GPIO17 (pin 11)
    J1-2 SCL   -> GPIO3  (pin 5)
    J1-3 SDA   -> GPIO2  (pin 3)
    J1-4 GND   -> GND    (pin 9)
    J1-5 VDD   -> 3V3    (pin 1)
    J1-6 TS    -> GPIO4  (pin 7)

Standalone smoke test:
    sudo python3 mgc3130.py            # frames + gestures for 10 s
    sudo python3 mgc3130.py --seconds 3
"""
import argparse
import time

from smbus2 import SMBus, i2c_msg

# eGestureInfo_t (gestureInfo low byte), matches DFRobot_MGC3130.h
GESTURE_NAMES = {
    2: "Flick Left to Right",
    3: "Flick Right to Left",
    4: "Flick Down to Up",
    5: "Flick Up to Down",
    6: "Circle clockwise",
    7: "Circle counterclockwise",
}

MSG_SENSOR_DATA = 0x91
MSG_FW_VERSION = 0x83


class MGC3130Error(RuntimeError):
    pass


class _Gpio:
    """TS + MCLR pins with fast direction switching (lgpio, RPi.GPIO fallback)."""

    def __init__(self, ts_pin, mclr_pin):
        self.ts_pin, self.mclr_pin = ts_pin, mclr_pin
        try:
            import lgpio
            self._be = "lgpio"
            self._lg = lgpio
            self._h = lgpio.gpiochip_open(0)
            for pin in (ts_pin, mclr_pin):
                self._free(pin)
            lgpio.gpio_claim_input(self._h, ts_pin)
            self._ts_is_input = True
            # MCLR idles high (reset released); level changes via gpio_write.
            # NOTE: re-claim_output on an already-claimed pin returns 0 but
            # silently does NOT change the level, so never re-claim here.
            lgpio.gpio_claim_output(self._h, mclr_pin, 1)
            self._close = lambda: lgpio.gpiochip_close(self._h)
        except ImportError:
            import RPi.GPIO as GPIO
            self._be = "rpigpio"
            self._gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(ts_pin, GPIO.IN)
            GPIO.setup(mclr_pin, GPIO.OUT, initial=1)
            self._close = GPIO.cleanup

    def _free(self, pin):
        try:
            self._lg.gpio_free(self._h, pin)
        except Exception:
            pass  # not currently claimed by this handle

    # lgpio requires free + re-claim to switch a pin's direction or level
    # claim; RPi.GPIO accepts repeated setup() calls. Both wrapped here.

    def ts_read(self):
        if self._be == "lgpio":
            # Only re-claim when the direction actually changed; a free/claim
            # pair per poll would burn CPU when the device has no new frame.
            if not self._ts_is_input:
                self._free(self.ts_pin)
                self._lg.gpio_claim_input(self._h, self.ts_pin)
                self._ts_is_input = True
            return self._lg.gpio_read(self._h, self.ts_pin)
        return self._gpio.input(self.ts_pin)

    def ts_drive_low(self):
        self._ts_drive(0)

    def ts_drive_high(self):
        self._ts_drive(1)

    def _ts_drive(self, level):
        if self._be == "lgpio":
            self._free(self.ts_pin)
            self._lg.gpio_claim_output(self._h, self.ts_pin, level)
            self._ts_is_input = False
        else:
            self._gpio.setup(self.ts_pin, self._gpio.OUT, initial=level)

    def ts_release(self):
        if self._be == "lgpio":
            if not self._ts_is_input:
                self._free(self.ts_pin)
                self._lg.gpio_claim_input(self._h, self.ts_pin)
                self._ts_is_input = True
        else:
            self._gpio.setup(self.ts_pin, self._gpio.IN)

    def mclr_low(self):
        if self._be == "lgpio":
            self._lg.gpio_write(self._h, self.mclr_pin, 0)
        else:
            self._gpio.output(self.mclr_pin, 0)

    def mclr_high(self):
        if self._be == "lgpio":
            self._lg.gpio_write(self._h, self.mclr_pin, 1)
        else:
            self._gpio.output(self.mclr_pin, 1)

    def close(self):
        try:
            self._close()
        except Exception:
            pass


class MGC3130:
    def __init__(self, ts_pin=4, mclr_pin=17, addr=0x42, bus_num=1):
        self.addr = addr
        self.bus = SMBus(bus_num)
        self.gpio = _Gpio(ts_pin, mclr_pin)
        self.data_size = 0  # 24 or 26 once probing succeeds

    def close(self):
        try:
            self.bus.close()
        finally:
            self.gpio.close()

    # ---------- low level ----------

    def reset(self):
        self.gpio.ts_release()
        self.gpio.mclr_low()
        time.sleep(0.25)
        self.gpio.mclr_high()
        time.sleep(2.0)

    def _read(self, size):
        """TS handshake + one I2C read; returns bytes or None."""
        self.gpio.ts_drive_low()
        try:
            msg = i2c_msg.read(self.addr, size)
            self.bus.i2c_rdwr(msg)
            return bytes(msg)
        except OSError:
            return None
        finally:
            self.gpio.ts_drive_high()
            self.gpio.ts_release()
            time.sleep(0.005)

    def read_wait(self, size, timeout_ms=3000):
        """Wait for TS low (data available), then read. None on timeout."""
        deadline = time.monotonic() + timeout_ms / 1000.0
        while self.gpio.ts_read() != 0:
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.001)
        return self._read(size)

    # ---------- init / data ----------

    def begin(self):
        """Reset and probe the data stream. True once frames of 24/26 B flow."""
        self.reset()
        probe = self.read_wait(26, 3000)
        if probe is not None and len(probe) == 26 and probe[3] == MSG_SENSOR_DATA \
                and probe[0] in (24, 26):
            self.data_size = probe[0]
            return True
        if probe is not None and len(probe) == 26 and probe[0] == 132 \
                and probe[3] == MSG_FW_VERSION:
            # A valid FW Version Info: reset once more and consume it.
            self.reset()
            version = self.read_wait(132, 3000)
            if version is None or version[0] != 132 or version[3] != MSG_FW_VERSION:
                raise MGC3130Error("FW version info failed after reset")
            probe = self.read_wait(26, 1500)
            if probe is not None and probe[3] == MSG_SENSOR_DATA and probe[0] in (24, 26):
                self.data_size = probe[0]
                return True
        raise MGC3130Error(
            "no supported data stream (probe=%s)" % (probe.hex() if probe else None))

    def recv(self):
        """Read one data frame.

        Returns dict(gesture, x, y, z, position_valid, system_info) or None
        when no valid frame was available (mirrors sensorDataRecv()).
        """
        expected = self.data_size or 26
        if self.gpio.ts_read() != 0:
            return None  # TS high: device has no new frame ready (like cpp read())
        buf = self._read(expected)
        if not (buf and len(buf) == expected and buf[0] == expected
                and buf[3] == MSG_SENSOR_DATA):
            time.sleep(0.005)
            return None
        system_info = buf[7]
        config = buf[4] | (buf[5] << 8)
        cursor = 8
        gesture, x, y, z, valid = 0, 0, 0, 0, False
        if config & 0x0001:          # DSP status
            cursor += 2
        if config & 0x0002:          # gesture info
            gesture = int.from_bytes(buf[cursor:cursor + 4], "little")
            cursor += 4
        if config & 0x0004:          # touch info
            cursor += 4
        if config & 0x0008:          # air wheel info
            cursor += 2
        if config & 0x0010 and cursor + 6 <= expected:  # position
            x = buf[cursor] | (buf[cursor + 1] << 8)
            y = buf[cursor + 2] | (buf[cursor + 3] << 8)
            z = buf[cursor + 4] | (buf[cursor + 5] << 8)
            valid = bool(system_info & 0x01)
        return dict(gesture=gesture, x=x, y=y, z=z,
                    position_valid=valid, system_info=system_info)


def main():
    ap = argparse.ArgumentParser(description="MGC3130 direct-I2C smoke test")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--bus", type=int, default=1)
    ap.add_argument("--addr", type=lambda s: int(s, 0), default=0x42)
    args = ap.parse_args()

    g = MGC3130(addr=args.addr, bus_num=args.bus)
    try:
        g.begin()
        print(f"MGC3130 ready (frame size {g.data_size}), streaming "
              f"{args.seconds:g} s ...", flush=True)
        end = time.monotonic() + args.seconds
        frames = 0
        last = time.monotonic()
        last_frames = 0
        while time.monotonic() < end:
            f = g.recv()
            if f is None:
                continue
            frames += 1
            if f["gesture"] in GESTURE_NAMES:
                print(GESTURE_NAMES[f["gesture"]], flush=True)
            if f["position_valid"]:
                print("X: %u   Y: %u   Z: %u" % (f["x"], f["y"], f["z"]), flush=True)
            if time.monotonic() - last >= 1.0:
                s = f["system_info"]
                print("MGC stream: frames=%u (+%u/s), SystemInfo=0x%02X, "
                      "DSP=%u, Clipping=%u, Noise=%u, PositionValid=%u, "
                      "rawXYZ=%u/%u/%u" % (
                          frames, frames - last_frames, s,
                          bool(s & 0x80), bool(s & 0x20), bool(s & 0x10),
                          bool(s & 0x01), f["x"], f["y"], f["z"]), flush=True)
                last_frames = frames
                last = time.monotonic()
    finally:
        g.close()


if __name__ == "__main__":
    main()
