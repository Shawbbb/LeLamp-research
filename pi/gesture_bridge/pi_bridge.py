#!/usr/bin/env python3
"""bbGesture -> LAN bridge for Raspberry Pi.

Publishes gesture-board lines as Server-Sent Events so index.html (and
gesture_position.py) can consume them without caring about the hardware
backend.

    python3 pi_bridge.py [--backend auto|i2c|serial]
                         [--bus 1] [--addr 0x42]
                         [--port /dev/ttyUSB0] [--baud 115200] [--http 8765]

Backends:
    i2c     MGC3130 wired directly to the Pi (J1-2 SCL->GPIO3, J1-3 SDA->GPIO2,
            J1-1 MCLR->GPIO17, J1-6 TS->GPIO4). Uses mgc3130.py in this dir.
    serial  ESP32 runtime firmware on USB serial (legacy path).
    auto    try i2c first, fall back to serial (default).

Endpoints:
    GET /events   text/event-stream, one `data:` event per line
    GET /         index.html from the same directory (if present)
"""
import argparse
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mgc3130 import GESTURE_NAMES, MGC3130, MGC3130Error

clients = set()
clients_lock = threading.Lock()


def broadcast(line):
    with clients_lock:
        targets = list(clients)
    for q in targets:
        try:
            q.put_nowait(line)
        except queue.Full:
            pass  # slow client: drop lines rather than block the serial reader


def serial_loop(port, baud):
    import serial  # lazy: only needed for the legacy ESP32 path
    while True:
        try:
            ser = serial.Serial()
            ser.port, ser.baudrate, ser.timeout = port, baud, 1
            ser.dtr = ser.rts = False  # keep ESP32 out of reset/boot mode
            ser.open()
            print(f"serial open: {port} @ {baud}", flush=True)
            broadcast(f"# bridge: serial open {port}")
            buf = b""
            while True:
                chunk = ser.read(ser.in_waiting or 1)
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    line = raw.decode(errors="replace").strip()
                    if line:
                        broadcast(line)
        except (serial.SerialException, OSError) as e:
            print(f"serial error: {e}; retry in 2s", flush=True)
            broadcast(f"# bridge: serial error {e}")
            time.sleep(2)


def i2c_loop(bus_num, addr, ts_pin=4, mclr_pin=17):
    """Read the MGC3130 over I2C and emit the same text lines the ESP32
    runtime firmware used to print on serial."""
    while True:
        try:
            g = MGC3130(ts_pin=ts_pin, mclr_pin=mclr_pin, addr=addr, bus_num=bus_num)
            try:
                g.begin()
                print(f"i2c open: MGC3130 ready (addr 0x{addr:02X}, "
                      f"frame {g.data_size} B)", flush=True)
                broadcast(f"# bridge: i2c open MGC3130 ready (addr 0x{addr:02X})")
                frames = 0
                last = time.monotonic()
                last_frames = 0
                last_xyz = (0, 0, 0)
                while True:
                    f = g.recv()
                    if f is None:
                        # No frame ready (TS high) or a dropped read: don't spin.
                        time.sleep(0.002)
                        continue
                    frames += 1
                    last_xyz = (f["x"], f["y"], f["z"])
                    if f["gesture"] in GESTURE_NAMES:
                        broadcast(GESTURE_NAMES[f["gesture"]])
                    if f["position_valid"]:
                        broadcast("X: %u   Y: %u   Z: %u"
                                  % (f["x"], f["y"], f["z"]))
                    now = time.monotonic()
                    if now - last >= 1.0:
                        s = f["system_info"]
                        broadcast("MGC stream: frames=%u (+%u/s), "
                                  "SystemInfo=0x%02X, DSP=%u, Clipping=%u, "
                                  "Noise=%u, PositionValid=%u, rawXYZ=%u/%u/%u"
                                  % (frames, frames - last_frames, s,
                                     bool(s & 0x80), bool(s & 0x20),
                                     bool(s & 0x10), bool(s & 0x01),
                                     *last_xyz))
                        last_frames = frames
                        last = now
            finally:
                g.close()
        except Exception as e:
            print(f"i2c error: {e}; retry in 2s", flush=True)
            broadcast(f"# bridge: i2c error {e}")
            time.sleep(2)


def run_backend(backend, args):
    if backend == "i2c":
        i2c_loop(args.bus, args.addr)
        return
    if backend == "serial":
        serial_loop(args.port, args.baud)
        return
    # auto: try i2c twice, fall back to serial (e.g. board rewired to ESP32)
    for attempt in range(2):
        try:
            g = MGC3130(addr=args.addr, bus_num=args.bus)
            try:
                g.begin()
                print("auto: i2c backend available", flush=True)
            finally:
                g.close()
            i2c_loop(args.bus, args.addr)
            return
        except Exception as e:
            print(f"auto: i2c attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(2)
    print("auto: falling back to serial backend", flush=True)
    serial_loop(args.port, args.baud)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/events":
            self.stream()
        elif path in ("/", "/index.html"):
            self.serve_index()
        else:
            self.send_error(404)

    def serve_index(self):
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
        if not os.path.exists(f):
            self.send_error(404)
            return
        with open(f, "rb") as fh:
            body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = queue.Queue(maxsize=2000)
        with clients_lock:
            clients.add(q)
        print(f"client +{self.client_address[0]} ({len(clients)})", flush=True)
        try:
            self.wfile.write(b": hello\n\n")
            self.wfile.flush()
            while True:
                try:
                    line = q.get(timeout=15)
                    lines = [line]
                    while len(lines) < 50:
                        try:
                            lines.append(q.get_nowait())
                        except queue.Empty:
                            break
                    payload = "".join(f"data: {l}\n\n" for l in lines)
                except queue.Empty:
                    payload = ": keepalive\n\n"
                self.wfile.write(payload.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with clients_lock:
                clients.discard(q)
            print(f"client -{self.client_address[0]} ({len(clients)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("auto", "i2c", "serial"), default="auto")
    ap.add_argument("--bus", type=int, default=1)
    ap.add_argument("--addr", type=lambda s: int(s, 0), default=0x42)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--http", type=int, default=8765)
    args = ap.parse_args()
    threading.Thread(target=run_backend, args=(args.backend, args), daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.http), Handler)
    srv.daemon_threads = True
    print(f"http://0.0.0.0:{args.http}/events", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
