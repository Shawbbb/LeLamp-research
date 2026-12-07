"""
Minimal camera preview for the Pi: MJPEG straight from picamera2, no OpenCV,
no MediaPipe. Use it to check that the camera works and to see its field of
view before running the hand-tracking demo.

Run on the Pi:  python3 stream_demo.py
Then open in a browser:  http://pi.local:8000
"""

import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

WIDTH, HEIGHT = 1280, 720
PORT = 8000


class Stream(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.cond = threading.Condition()

    def write(self, buf):
        with self.cond:
            self.frame = bytes(buf)
            self.cond.notify_all()
        return len(buf)

    def latest(self, timeout=2.0):
        with self.cond:
            self.cond.wait(timeout)
            return self.frame


stream = Stream()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                jpg = stream.latest()
                if jpg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": (WIDTH, HEIGHT), "format": "RGB888"}))
    cam.start_recording(MJPEGEncoder(), FileOutput(stream))
    # let exposure settle so the first frames are not black
    time.sleep(2)
    print(f"Open http://pi.local:{PORT} in a browser. Ctrl+C to stop.", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
