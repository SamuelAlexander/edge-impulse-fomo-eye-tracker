# Eye Tracker firmware — Arduino Nicla Vision (OpenMV)
#
# Runs an Edge Impulse FOMO model (classes: pupil and/or iris) on-device, stabilizes the
# eye position with a no-drift single-object tracker, and streams gaze samples over
# USB CDC using protocol v1 (see docs/protocol.md):
#
#   I,eye-tracker,1,<w>,<h>,<labels>          at boot and every INFO_PERIOD_MS
#   E,<t_ms>,<x>,<y>,<conf>,<state>           every frame  (state: T track / B hold / L lost)
#   D,<dir>                                   discrete mode only, on change
#
# Deploy: Edge Impulse Studio -> Deployment -> "OpenMV library". Copy ei-model.tflite and
# ei-model.txt onto the board's drive, then this file as main.py (or run it from the
# OpenMV IDE, which also shows the overlay).
#
# Written for OpenMV firmware 5.x (csi API). A small shim keeps it running on 4.5.x.
#
# License: Apache-2.0

import time

import ml
from ulab import numpy as np

# -------------------------
# CONFIG
# -------------------------
MODEL_PATH = "ei-model.tflite"   # labels come from the .txt with the same base name

# Capture: grayscale, cropped to a centered square window.
# - Square, because OpenMV >= 5 stretches non-square frames to the square model input.
# - Must match the window used when collecting the training images.
# - Smaller than full QVGA, because a full 320x240 capture halves the frame rate on the
#   Nicla (measured: 6.8 Hz at 320x240 vs 15.2 Hz with a 240 window).
# - A tighter window spends more of FOMO's 12x12 output grid on the eye = finer gaze.
WINDOW = (224, 224)              # (w, h) centered, or (x, y, w, h) inside the 320x240 frame
STARTUP_WAIT_MS = 1200

# Orientation: set so that in the IDE view, looking left moves the cross left and looking
# up moves it up. The camera faces the eye, so its raw view is mirrored left-right.
VFLIP = False
HMIRROR = True

# Output mode: "stream" (host-app protocol), "discrete" (standalone D-lines), or "both".
MODE = "stream"

MIN_CONFIDENCE = 0.4             # FOMO heatmap peak needed to count as a detection
NEIGHBOR_MIN = 0.05              # cells weaker than this are ignored in the sub-cell centroid

# Gaze is driven by the pupil; the iris stands in when the pupil drops out (they are
# near-concentric at this camera distance). A model with only one of them works too.
PRIMARY_LABEL = "pupil"
FALLBACK_LABEL = "iris"

# Tracker tuning (see archive/old-docs/openmv-code-explanation.md for the rationale)
ALPHA_POS = 0.7            # position smoothing, higher = more reactive
ALPHA_VEL = 0.5            # velocity smoothing
MAX_MISSED_FRAMES = 20     # frames held through a blink before the track resets (~1.2 s at
                           # 17 Hz, so a deliberate blink up to the host's blink_max_s stays B)
MAX_MATCH_DISTANCE = 50.0  # px; detections this close to the track are smoothed into it
MAX_MATCH_DISTANCE2 = MAX_MATCH_DISTANCE * MAX_MATCH_DISTANCE
REACQUIRE_DISTANCE = 15.0  # px; two farther detections this close together = a real saccade,
REACQUIRE_DISTANCE2 = REACQUIRE_DISTANCE * REACQUIRE_DISTANCE  # so the track jumps to them

INFO_PERIOD_MS = 2000      # re-send the I line so a host that connects late learns the frame size

# Discrete mode geometry (only used when MODE != "stream")
DEADZONE_X = 24
DEADZONE_Y = 24

# UI overlays (visible in the OpenMV IDE; no effect on the serial output)
DRAW_UI = True
COLOR_TRACK = (255, 255, 255)
COLOR_HOLD = (160, 160, 160)
COLOR_CENTER = (90, 90, 90)
COLOR_TEXT = (255, 255, 255)

# -------------------------
# Camera (csi on OpenMV >= 5, sensor on 4.5.x)
# -------------------------
try:
    import csi

    CSI_API = True
    _cam = csi.CSI()

    def camera_init():
        _cam.reset()
        _cam.pixformat(csi.GRAYSCALE)
        _cam.framesize(csi.QVGA)
        _cam.window(WINDOW)
        _cam.vflip(VFLIP)
        _cam.hmirror(HMIRROR)
        _cam.snapshot(time=STARTUP_WAIT_MS)

    snapshot = _cam.snapshot
except ImportError:
    import sensor

    CSI_API = False

    def camera_init():
        sensor.reset()
        sensor.set_pixformat(sensor.GRAYSCALE)
        sensor.set_framesize(sensor.QVGA)
        sensor.set_windowing(WINDOW)
        sensor.set_vflip(VFLIP)
        sensor.set_hmirror(HMIRROR)
        sensor.skip_frames(time=STARTUP_WAIT_MS)

    snapshot = sensor.snapshot

# -------------------------
# Model
# -------------------------
def load_model():
    model = ml.Model(MODEL_PATH)
    labels = getattr(model, "labels", None)
    if not labels:
        with open(MODEL_PATH.rsplit(".", 1)[0] + ".txt") as f:
            labels = [line.strip() for line in f if line.strip()]
    return model, labels

# -------------------------
# FOMO heatmap -> one sub-cell position per class
#
# FOMO outputs a coarse probability grid (12x12 for a 96x96 input), so a cell-center
# position moves in 20 px steps across a 240 px window. Weighting the 3x3 neighborhood
# of the peak cell by probability interpolates between cells, which is what makes a
# continuous gaze cursor possible. predict() without a postprocessor returns the
# dequantized float32 heatmap on both firmware generations.
# -------------------------
def locate(model, labels, img):
    out = model.predict([img])[0]            # shape (1, grid_h, grid_w, classes)
    _, gh, gw, nc = model.output_shape[0]
    cell_w = img.width() / gw
    cell_h = img.height() / gh
    found = {}
    for cls in range(1, nc):                 # channel 0 is background
        hm = out[0, :, :, cls]
        idx = int(np.argmax(hm))
        r, c = idx // gw, idx % gw
        peak = float(hm[r, c])
        if peak < MIN_CONFIDENCE:
            continue
        sw = sx = sy = 0.0
        for rr in range(max(0, r - 1), min(gh, r + 2)):
            for cc in range(max(0, c - 1), min(gw, c + 2)):
                w = float(hm[rr, cc])
                if w >= NEIGHBOR_MIN:
                    sw += w
                    sx += w * (cc + 0.5)
                    sy += w * (rr + 0.5)
        label = labels[cls] if cls < len(labels) else str(cls)
        found[label] = (sx / sw * cell_w, sy / sw * cell_h, peak)
    return found

def pick(found):
    if PRIMARY_LABEL in found:
        return found[PRIMARY_LABEL]
    return found.get(FALLBACK_LABEL)

# -------------------------
# Single-object no-drift tracker
# On a miss: freeze position, zero velocity — no prediction, no drift during blinks.
# Saccades: a detection far from the track is held back for one frame; if the next
# frame agrees, the eye really moved and the track jumps there (a stray false
# detection is a single frame, so it never moves the track).
# -------------------------
class SingleObjectTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.conf = 0.0
        self.has_track = False
        self.missed = 0
        self.pending = None   # last far-away detection, waiting for confirmation

    def _jump(self, det):
        self.x, self.y = float(det[0]), float(det[1])
        self.vx = self.vy = 0.0
        self.conf = float(det[2])
        self.has_track = True
        self.missed = 0
        self.pending = None

    def update(self, det):
        # det: (x, y, confidence) or None
        if not self.has_track:
            if det is not None:
                self._jump(det)
            return

        if det is not None:
            dx = det[0] - (self.x + self.vx)
            dy = det[1] - (self.y + self.vy)
            if dx * dx + dy * dy <= MAX_MATCH_DISTANCE2:
                ddx = det[0] - self.x
                ddy = det[1] - self.y
                self.vx = ALPHA_VEL * ddx + (1.0 - ALPHA_VEL) * self.vx
                self.vy = ALPHA_VEL * ddy + (1.0 - ALPHA_VEL) * self.vy
                self.x = ALPHA_POS * det[0] + (1.0 - ALPHA_POS) * self.x
                self.y = ALPHA_POS * det[1] + (1.0 - ALPHA_POS) * self.y
                self.conf = float(det[2])
                self.missed = 0
                self.pending = None
                return
            p = self.pending
            if p is not None:
                px, py = det[0] - p[0], det[1] - p[1]
                if px * px + py * py <= REACQUIRE_DISTANCE2:
                    self._jump(det)  # confirmed saccade
                    return
            self.pending = det
        # miss: no-drift hold
        self.vx = 0.0
        self.vy = 0.0
        self.missed += 1
        if self.missed > MAX_MISSED_FRAMES:
            self.has_track = False

    def state_char(self):
        if self.has_track:
            return "T" if self.missed == 0 else "B"
        return "L"

# -------------------------
# Discrete mode (standalone; e.g. pan-tilt with no host attached)
# -------------------------
_last_dir = None

def discrete_direction(x, y, cx, cy):
    h = "C"
    v = "C"
    if x < cx - DEADZONE_X:
        h = "W"
    elif x > cx + DEADZONE_X:
        h = "E"
    if y < cy - DEADZONE_Y:
        v = "N"
    elif y > cy + DEADZONE_Y:
        v = "S"
    if h == "C" and v == "C":
        return "C"
    if v == "C":
        return h
    if h == "C":
        return v
    return v + h  # NE, NW, SE, SW

def maybe_send_discrete(x, y, cx, cy, tracking):
    global _last_dir
    d = discrete_direction(x, y, cx, cy) if tracking else "C"
    if d != _last_dir:
        print("D,%s" % d)
        _last_dir = d

# -------------------------
# UI overlay (IDE only). OpenMV 5 takes coordinates as one tuple, 4.5.x as separate args.
# -------------------------
def ui_text(img, x, y, s, color):
    if CSI_API:
        img.draw_string((x, y), s, color=color)
    else:
        img.draw_string(x, y, s, color=color)

def ui_cross(img, x, y, color):
    if CSI_API:
        img.draw_cross((x, y), color=color, size=8)
    else:
        img.draw_cross(x, y, color=color, size=8)

def ui_circle(img, x, y, r, color):
    if CSI_API:
        img.draw_circle((x, y, r), color=color)
    else:
        img.draw_circle(x, y, r, color=color)

def ui_line(img, x0, y0, x1, y1, color):
    if CSI_API:
        img.draw_line((x0, y0, x1, y1), color=color)
    else:
        img.draw_line(x0, y0, x1, y1, color=color)

def draw_ui(img, tracker, fps, w, h):
    if tracker.has_track:
        xi, yi = int(tracker.x), int(tracker.y)
        if tracker.missed == 0:
            ui_cross(img, xi, yi, COLOR_TRACK)
            ui_text(img, xi + 10, yi - 10, "%.0f%%" % (tracker.conf * 100), COLOR_TRACK)
        else:
            ui_circle(img, xi, yi, 8, COLOR_HOLD)
            ui_text(img, xi + 10, yi - 10, "hold %d" % tracker.missed, COLOR_HOLD)
    if MODE != "stream":
        cx, cy = w // 2, h // 2
        ui_line(img, cx - DEADZONE_X, 0, cx - DEADZONE_X, h, COLOR_CENTER)
        ui_line(img, cx + DEADZONE_X, 0, cx + DEADZONE_X, h, COLOR_CENTER)
        ui_line(img, 0, cy - DEADZONE_Y, w, cy - DEADZONE_Y, COLOR_CENTER)
        ui_line(img, 0, cy + DEADZONE_Y, w, cy + DEADZONE_Y, COLOR_CENTER)
    ui_text(img, 2, h - 12, "%s %.1ffps" % (tracker.state_char(), fps), COLOR_TEXT)

# -------------------------
# MAIN
# -------------------------
def run():
    model, labels = load_model()   # model first: its tensor arena is the big RAM user
    camera_init()
    tracker = SingleObjectTracker()
    clock = time.clock()

    img = snapshot()
    w, h = img.width(), img.height()
    info = "I,eye-tracker,1,%d,%d,%s" % (w, h, "/".join(labels))
    print(info)
    t_info = time.ticks_ms()

    while True:
        clock.tick()
        img = snapshot()

        tracker.update(pick(locate(model, labels, img)))
        x, y = int(tracker.x), int(tracker.y)
        state = tracker.state_char()

        now = time.ticks_ms()
        if MODE in ("stream", "both"):
            print("E,%d,%d,%d,%.2f,%s" % (now, x, y, tracker.conf, state))
        if MODE in ("discrete", "both"):
            maybe_send_discrete(x, y, w // 2, h // 2, state == "T")
        if time.ticks_diff(now, t_info) >= INFO_PERIOD_MS:
            print(info)
            t_info = now

        if DRAW_UI:
            draw_ui(img, tracker, clock.fps(), w, h)

if __name__ == "__main__":
    run()
