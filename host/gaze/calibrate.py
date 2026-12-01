"""Fullscreen N-point calibration: fixate dots, fit the eye→screen mapping.

Flow per dot: settle (samples discarded) → capture (median of tracked samples).
Dots that get too few tracked samples are shown once more at the end. If too few
dots succeed, nothing is saved and the previous calibration stays in place.
Otherwise: fit homography vs poly2 (best leave-one-out wins), back up the previous
file, save JSON, then a live validation view shows the mapped gaze until ESC.
"""

import math
import os
import shutil
import statistics
import time
from collections import deque

import numpy as np
import pygame

from .mapping import fit_best

BG = (16, 16, 20)
DOT = (0, 200, 255)
DONE_DOT = (60, 80, 60)
TEXT = (220, 220, 220)
MIN_SAMPLES = 5   # tracked samples a dot needs during its capture window


class _Aborted(Exception):
    pass


def _grid_points(n, w, h):
    xs = [0.08, 0.5, 0.92]
    ys = [0.10, 0.5, 0.90]
    if n == 5:
        rel = [(0.5, 0.5), (xs[0], ys[0]), (xs[2], ys[0]), (xs[0], ys[2]), (xs[2], ys[2])]
    else:
        rel = [(x, y) for y in ys for x in xs]
    return [(int(x * w), int(y * h)) for x, y in rel]


def _draw_dot(screen, pos, t_in_phase, capturing, progress=0.0):
    """A shrinking ring gives the eye something to lock onto; once recording starts,
    an arc fills up so you know how long to keep holding."""
    r_outer = max(14, int(46 - 36 * min(t_in_phase, 1.0)))
    pygame.draw.circle(screen, DOT, pos, r_outer, width=2)
    pygame.draw.circle(screen, DOT if capturing else TEXT, pos, 7)
    if capturing and progress > 0:
        r = r_outer + 8
        rect = pygame.Rect(pos[0] - r, pos[1] - r, 2 * r, 2 * r)
        pygame.draw.arc(screen, TEXT, rect, math.pi / 2, math.pi / 2 + 2 * math.pi * min(progress, 1.0), 4)


def hold_kw(cfg):
    """Fixation-wait settings for _capture_point, from the config."""
    return {"settle_max_s": float(cfg["calib_settle_max_s"]),
            "stable_px": float(cfg["calib_stable_px"])}


def _is_fixating(recent, window_s, max_spread_px):
    """True when the tracked samples of the last window_s seconds stay within max_spread_px."""
    if len(recent) < 4 or recent[-1][0] - recent[0][0] < window_s * 0.8:
        return False
    xs = [p[1] for p in recent]
    ys = [p[2] for p in recent]
    return max(xs) - min(xs) <= max_spread_px and max(ys) - min(ys) <= max_spread_px


def _capture_point(screen, font, clock, src_iter, pos, label, done_pts, settle_s, capture_s,
                   settle_max_s=None, stable_px=None, stable_window_s=0.4):
    """Show one dot: wait at least settle_s, then until the eye has stopped moving (or
    settle_max_s passes), then record capture_s seconds and take the median of the tracked
    samples (an average that ignores the odd stray frame).
    Returns (median eye position or None, tracked sample count)."""
    settle_max_s = settle_s if settle_max_s is None else max(settle_max_s, settle_s)
    phase_start = time.time()
    capture_start = None
    recent = deque()   # (t, x, y) of recent tracked samples, for fixation detection
    xs, ys = [], []
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                raise _Aborted("ESC pressed" if ev.type == pygame.KEYDOWN else "window closed")

        # Drain one sample per UI frame; sources are paced at device rate.
        sample = next(src_iter)
        now = time.time()
        elapsed = now - phase_start

        if capture_start is None:
            if sample.state == "T":
                recent.append((now, sample.x, sample.y))
            while recent and now - recent[0][0] > stable_window_s:
                recent.popleft()
            steady = stable_px is None or _is_fixating(recent, stable_window_s, stable_px)
            if elapsed >= settle_s and (steady or elapsed >= settle_max_s):
                capture_start = now
        capturing = capture_start is not None
        if capturing and sample.state == "T":
            xs.append(sample.x)
            ys.append(sample.y)

        progress = (now - capture_start) / max(capture_s, 0.01) if capturing else 0.0
        screen.fill(BG)
        for done in done_pts:
            pygame.draw.circle(screen, DONE_DOT, done, 5)
        _draw_dot(screen, pos, elapsed / max(settle_s, 0.01), capturing, progress)
        hint = "hold..." if capturing else "look at the dot"
        screen.blit(font.render(f"{hint}  ({label})    ESC aborts", True, TEXT), (24, 24))
        pygame.display.flip()
        clock.tick(60)

        if capturing and now - capture_start >= capture_s:
            break
    if len(xs) < MIN_SAMPLES:
        return None, len(xs)
    return (statistics.median(xs), statistics.median(ys)), len(xs)


def run_calibration(source, cfg, out_path):
    pygame.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    w, h = screen.get_size()
    font = pygame.font.SysFont(None, 36)
    clock = pygame.time.Clock()

    points = _grid_points(int(cfg["calib_points"]), w, h)
    n = len(points)
    settle_s = float(cfg["calib_settle_s"])
    capture_s = float(cfg["calib_capture_s"])
    min_points = max(5, n - 2)   # 7 of 9: a missing corner region wrecks the fit
    src_iter = iter(source)

    pairs = {}  # dot index -> median eye position
    try:
        # First pass over every dot, then one retry for each dot that failed
        # (a blink or a slow glance shouldn't cost a point).
        failed = []
        for retry, todo in ((False, range(n)), (True, failed)):
            for i in list(todo):
                done_pts = [points[j] for j in pairs]
                label = f"{i + 1}/{n}" + (", retry" if retry else "")
                eye, count = _capture_point(screen, font, clock, src_iter, points[i], label,
                                            done_pts, settle_s, capture_s, **hold_kw(cfg))
                tag = f"  point {i + 1}{' (retry)' if retry else ''}"
                if eye is None:
                    print(f"{tag}: too few tracked samples ({count}), "
                          f"{'giving up' if retry else 'will retry at the end'}")
                    if not retry:
                        failed.append(i)
                    continue
                pairs[i] = eye
                print(f"{tag}: eye=({eye[0]:.1f},{eye[1]:.1f}) -> screen={points[i]}")
    except _Aborted as e:
        pygame.quit()
        print(f"Calibration aborted ({e}); nothing saved, previous calibration kept.")
        return None

    if len(pairs) < min_points:
        pygame.quit()
        print(f"Only {len(pairs)}/{n} dots tracked (need {min_points}); calibration NOT saved, "
              "previous calibration kept. Check in the OpenMV IDE that the iris is detected "
              "when you look toward the skipped dots.")
        return None

    idx = sorted(pairs)
    gmap = fit_best(
        np.asarray([pairs[i] for i in idx]),
        np.asarray([points[i] for i in idx], dtype=float),
        frame_size=(source.info.width, source.info.height),
        screen_size=(w, h),
    )
    backup = None
    if os.path.exists(out_path):
        backup = os.path.splitext(out_path)[0] + ".prev.json"
        shutil.copyfile(out_path, backup)
    gmap.save(out_path)
    print(f"Saved {out_path}: {gmap.kind} from {len(pairs)}/{n} dots, median leave-one-out "
          f"error {gmap.loo_px:.0f} px on a {w}x{h} screen"
          + (f" (previous calibration backed up to {backup})" if backup else ""))

    _validation_view(screen, font, clock, src_iter, gmap)
    pygame.quit()
    return gmap


def _validation_view(screen, font, clock, src_iter, gmap):
    """Live mapped-gaze dot so the user can eyeball accuracy. ESC to finish."""
    w, h = screen.get_size()
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (
                ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE
            ):
                return
        sample = next(src_iter)
        screen.fill(BG)
        screen.blit(
            font.render("Validation: the dot should follow your gaze. ESC to finish.", True, TEXT),
            (24, 24),
        )
        if sample.state == "T":
            sx, sy = gmap.map_clamped(sample.x, sample.y)
            pygame.draw.circle(screen, DOT, (int(sx), int(sy)), 12, width=3)
        pygame.display.flip()
        clock.tick(60)
