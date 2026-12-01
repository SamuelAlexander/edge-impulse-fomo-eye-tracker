"""Gaze mouse: calibrated absolute cursor control with dwell/blink click.

Hand-off safety: if the physical mouse moves away from where we last placed the
cursor, gaze control pauses briefly so the user can always grab their machine back.
"""

import subprocess
import sys
import time

from pynput.mouse import Button, Controller

from .filters import BlinkDetector, DwellDetector, Ema

HANDOFF_PX = 80        # user-moved-the-mouse threshold
HANDOFF_PAUSE_S = 1.5


def _click_feedback():
    if sys.platform == "darwin":
        subprocess.Popen(
            ["afplay", "/System/Library/Sounds/Tink.aiff"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        print("\a", end="", flush=True)


def run_mouse(source, cfg, gmap, click_mode="both"):
    mouse = Controller()
    ema = Ema(cfg["ema_alpha"])
    dwell = DwellDetector(cfg["dwell_radius_px"], cfg["dwell_time_s"], cfg["dwell_cooldown_s"])
    blink = BlinkDetector(cfg["blink_min_s"], cfg["blink_max_s"])
    use_dwell = click_mode in ("dwell", "both")
    use_blink = click_mode in ("blink", "both")

    last_set = None
    paused_until = 0.0
    print(f"Gaze mouse running (click: {click_mode}). Ctrl-C to quit.")
    print("Move the physical mouse to pause gaze control for a moment.")

    try:
        for sample in source:
            now = time.time()

            # Hand-off: physical mouse moved since we last placed it?
            if last_set is not None:
                ax, ay = mouse.position
                if abs(ax - last_set[0]) > HANDOFF_PX or abs(ay - last_set[1]) > HANDOFF_PX:
                    paused_until = now + HANDOFF_PAUSE_S
                    last_set = None
                    dwell.interrupt()

            if use_blink and blink.feed(sample.t_host, sample.state):
                if now >= paused_until:
                    mouse.click(Button.left)
                    _click_feedback()
                    print("click (blink)")

            if sample.state != "T":
                # Blink/lost: cursor holds still; a dwell must not span the gap.
                if sample.state == "L":
                    dwell.interrupt()
                    ema.reset()
                continue

            if now < paused_until:
                continue

            sx, sy = gmap.map_clamped(sample.x, sample.y)
            sx, sy = ema.update(sx, sy)
            mouse.position = (int(sx), int(sy))
            last_set = (int(sx), int(sy))

            if use_dwell:
                progress, fired = dwell.feed(now, sx, sy)
                if fired:
                    mouse.click(Button.left)
                    _click_feedback()
                    print("click (dwell)")
    except KeyboardInterrupt:
        print("\nGaze mouse stopped.")
