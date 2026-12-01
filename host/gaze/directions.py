"""Direction calibration for keys mode.

Learns where your iris sits when you look at the screen center and at each screen
edge, so keys mode can put its thresholds where *your* eye actually goes. Without
it keys mode measures from the camera frame's center, which is rarely where your
neutral gaze lands, and the up/down axis is usually much shorter than left/right.

Flow: center, left, right, up, down, center again (same dot UI as `calibrate`).
The two center fixations are averaged so slow drift during the run cancels out.
Saves directions.json with the center and the eye position at each edge.
"""

import json
import statistics

import pygame

from .calibrate import _Aborted, _capture_point, hold_kw

# (name, x fraction, y fraction): edges pushed out so the eye travels as far as it can
TARGETS = [
    ("center", 0.50, 0.50),
    ("left", 0.04, 0.50),
    ("right", 0.96, 0.50),
    ("up", 0.50, 0.05),
    ("down", 0.50, 0.95),
    ("center", 0.50, 0.50),
]
MIN_RANGE_PX = 6.0   # less travel than this toward an edge = unreliable direction


def run_direction_calibration(source, cfg, out_path):
    pygame.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    w, h = screen.get_size()
    font = pygame.font.SysFont(None, 36)
    clock = pygame.time.Clock()
    settle_s = float(cfg["calib_settle_s"])
    capture_s = float(cfg["calib_capture_s"])
    src_iter = iter(source)

    got = {}  # name -> list of median eye positions
    try:
        todo = list(range(len(TARGETS)))
        for retry in (False, True):
            failed = []
            for k in todo:
                name, fx, fy = TARGETS[k]
                label = f"look {name}, {k + 1}/{len(TARGETS)}" + (", retry" if retry else "")
                eye, count = _capture_point(screen, font, clock, src_iter,
                                            (int(fx * w), int(fy * h)), label, [],
                                            settle_s, capture_s, **hold_kw(cfg))
                if eye is None:
                    print(f"  {name}: too few tracked samples ({count})"
                          + (", giving up" if retry else ", will retry at the end"))
                    failed.append(k)
                    continue
                got.setdefault(name, []).append(eye)
                print(f"  {name}: eye=({eye[0]:.1f},{eye[1]:.1f})")
            todo = failed
            if not todo:
                break
    except _Aborted as e:
        pygame.quit()
        print(f"Direction calibration aborted ({e}); nothing saved.")
        return None
    pygame.quit()

    missing = [n for n in ("center", "left", "right", "up", "down") if n not in got]
    if missing:
        print(f"No tracking when looking {', '.join(missing)}; nothing saved. Check in the "
              "OpenMV IDE that the iris is detected in that direction.")
        return None

    cx = statistics.mean(p[0] for p in got["center"])
    cy = statistics.mean(p[1] for p in got["center"])
    d = {
        "center": [cx, cy],
        "left": got["left"][0][0],
        "right": got["right"][0][0],
        "up": got["up"][0][1],
        "down": got["down"][0][1],
        "frame_size": [source.info.width, source.info.height],
    }
    with open(out_path, "w") as f:
        json.dump(d, f, indent=2)

    ranges = {
        "left": abs(cx - d["left"]), "right": abs(d["right"] - cx),
        "up": abs(cy - d["up"]), "down": abs(d["down"] - cy),
    }
    print(f"Saved {out_path}: center ({cx:.1f},{cy:.1f}); eye travel "
          + ", ".join(f"{k} {v:.0f} px" for k, v in ranges.items()))
    weak = [k for k, v in ranges.items() if v < MIN_RANGE_PX]
    if weak:
        print(f"warning: very little travel toward {', '.join(weak)} "
              f"(< {MIN_RANGE_PX:.0f} px), so that direction will be unreliable.")
    return d


def load_directions(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
