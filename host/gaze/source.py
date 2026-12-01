"""Gaze sources: real serial device, mouse-driven simulator, and CSV replay.

Every source is an iterator of GazeSample with a .info DeviceInfo, so every
mode (calibrate, mouse, keys, log) runs identically against hardware or sim.
"""

import csv
import glob
import math
import random
import time

from .protocol import DeviceInfo, GazeSample, parse_line

FRAME_W, FRAME_H = 240, 240  # firmware's default capture window (real size comes from the I line)


def auto_find_port():
    for pattern in ("/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/ttyACM*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return None


class SerialSource:
    """Reads protocol-v1 lines from the Nicla Vision over USB CDC."""

    def __init__(self, port=None, baud=115200, info_timeout_s=4.0):
        import serial  # deferred so sim mode works without pyserial installed

        if baud == 921600:
            # OpenMV 5.x treats 921600 as "this host speaks OpenMV Protocol V2" and stops
            # sending plain text. Any other rate gives the plain print() stream we parse.
            raise ValueError("baud 921600 switches OpenMV 5.x into Protocol V2; use 115200")
        self.port = port or auto_find_port()
        if not self.port:
            raise RuntimeError(
                "No serial port found. Is the Nicla Vision plugged in? "
                "(looked for /dev/tty.usbmodem*)"
            )
        self.ser = serial.Serial(self.port, baud, timeout=1.0)
        self.ser.reset_input_buffer()
        self.info = self._wait_for_info(info_timeout_s)

    def _wait_for_info(self, timeout_s):
        """The firmware re-sends its I line every ~2 s. Wait for one so frame size and
        labels are known before any mode starts; fall back to defaults with a warning."""
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            raw = self.ser.readline()
            msg = parse_line(raw.decode("utf-8", errors="ignore"), time.time()) if raw else None
            if isinstance(msg, DeviceInfo):
                return msg
        print(f"warning: no I line from {self.port} within {timeout_s:.0f} s; assuming "
              f"{FRAME_W}x{FRAME_H}. Is firmware/main.py running on the board?")
        return DeviceInfo(1, FRAME_W, FRAME_H, ["background", "iris"])

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            raw = self.ser.readline()
            if not raw:
                continue  # timeout; keep waiting
            msg = parse_line(raw.decode("utf-8", errors="ignore"), time.time())
            if isinstance(msg, DeviceInfo):
                self.info = msg
                continue
            if isinstance(msg, GazeSample):
                return msg
            # D-lines and garbage are ignored on the host

    def close(self):
        self.ser.close()


class SimSource:
    """Synthesizes gaze from the OS mouse position — develop everything without hardware.

    The screen maps into a small "eye box" inside the camera frame (a real pupil
    only travels a few dozen pixels), plus gaussian noise and occasional dropouts.
    Hold the `b` key to simulate a blink. Calibration run against the sim should
    recover this transform — which doubles as an end-to-end test of the math.
    """

    EYE_BOX = (60, 75, 120, 90)  # x, y, w, h of pupil excursion, centered in the 240x240 frame
    NOISE_PX = 0.8
    DROPOUT_P = 0.01

    def __init__(self, rate_hz=30.0):
        from pynput import keyboard, mouse

        self.mouse = mouse.Controller()
        self.period = 1.0 / rate_hz
        self.info = DeviceInfo(1, FRAME_W, FRAME_H, ["pupil", "iris"])
        self.t0 = time.time()
        self.blinking = False
        self.screen_w, self.screen_h = self._screen_size()
        self._missed = 0

        def on_press(key):
            if getattr(key, "char", None) == "b":
                self.blinking = True

        def on_release(key):
            if getattr(key, "char", None) == "b":
                self.blinking = False

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.daemon = True
        self.listener.start()

    @staticmethod
    def _screen_size():
        import pygame

        pygame.display.init()
        inf = pygame.display.Info()
        return inf.current_w, inf.current_h

    def true_eye_pos(self, sx, sy):
        """The sim's ground-truth screen→eye transform (what calibration must invert)."""
        bx, by, bw, bh = self.EYE_BOX
        ex = bx + (sx / max(self.screen_w, 1)) * bw
        ey = by + (sy / max(self.screen_h, 1)) * bh
        return ex, ey

    def __iter__(self):
        return self

    def __next__(self):
        time.sleep(self.period)
        t = time.time()
        sx, sy = self.mouse.position
        ex, ey = self.true_eye_pos(sx, sy)
        ex += random.gauss(0, self.NOISE_PX)
        ey += random.gauss(0, self.NOISE_PX)

        if self.blinking or random.random() < self.DROPOUT_P:
            self._missed += 1
            state = "B" if self._missed <= 12 else "L"
            conf = 0.0
        else:
            self._missed = 0
            state = "T"
            conf = random.uniform(0.75, 0.98)

        return GazeSample(
            t_host=t,
            t_ms=int((t - self.t0) * 1000),
            x=round(ex, 1),
            y=round(ey, 1),
            conf=conf,
            state=state,
        )

    def close(self):
        self.listener.stop()


class ReplaySource:
    """Replays a CSV written by `gaze log` (paced to the recorded timestamps)."""

    def __init__(self, path, speed=1.0):
        self.info = DeviceInfo(1, FRAME_W, FRAME_H, ["pupil", "iris"])
        self.rows = []
        with open(path) as f:
            for row in csv.reader(l for l in f if not l.startswith("#")):
                if row and row[0] == "E":
                    self.rows.append(row)
        if not self.rows:
            raise RuntimeError(f"No E rows in {path}")
        self.speed = speed
        self.i = 0
        self.wall0 = time.time()
        self.log0 = float(self.rows[0][1])

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= len(self.rows):
            raise StopIteration
        row = self.rows[self.i]
        self.i += 1
        t_log = float(row[1])
        due = self.wall0 + (t_log - self.log0) / self.speed
        delay = due - time.time()
        if delay > 0:
            time.sleep(delay)
        return GazeSample(
            t_host=t_log,
            t_ms=int(row[2]),
            x=float(row[3]),
            y=float(row[4]),
            conf=float(row[5]),
            state=row[6],
        )

    def close(self):
        pass


def make_source(spec, port=None):
    """spec: 'serial', 'sim', or 'replay:<csv-path>'."""
    if spec == "serial":
        return SerialSource(port=port)
    if spec == "sim":
        return SimSource()
    if spec.startswith("replay:"):
        return ReplaySource(spec.split(":", 1)[1])
    raise ValueError(f"Unknown source: {spec!r} (use serial, sim, or replay:PATH)")
