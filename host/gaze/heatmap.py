"""Heatmap rendering: gaze splats over a screen recording or POV video.

Sync model: gaze rows carry host epoch time; the video's epoch offset comes from
one visible sync event (the logger's fullscreen flash, or a clap/light for POV)
whose video time the user supplies — or, for screen recordings, auto-detected as
the first global brightness spike. epoch = offset + video_time.
"""

import numpy as np

try:
    import cv2
except ImportError:  # allow the rest of the package to work without opencv
    cv2 = None

from .loglib import load_log
from .mapping import GazeMap, apply_homography


# -------------------------
# Sync
# -------------------------
def detect_flash(video_path, search_s=30.0):
    """Video time of the first global-brightness spike (the logger's sync flash)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    means = []
    while len(means) < int(search_s * fps):
        ok, frame = cap.read()
        if not ok:
            break
        means.append(frame.mean())
    cap.release()
    means = np.asarray(means)
    if len(means) < 10:
        raise RuntimeError("Video too short to detect a flash")
    base = np.median(means)
    spread = np.median(np.abs(means - base)) + 1e-6
    z = (means - base) / spread
    idx = int(np.argmax(z))
    if z[idx] < 8:
        raise RuntimeError(
            "No sync flash found in the first %.0fs — pass --sync-video-time" % search_s
        )
    return idx / fps


# -------------------------
# Splat rendering
# -------------------------
def _gaussian_kernel(sigma):
    r = int(3 * sigma)
    ax = np.arange(-r, r + 1)
    g = np.exp(-(ax**2) / (2 * sigma**2))
    k = np.outer(g, g)
    return k / k.max(), r


def _splat(acc, x, y, kernel, r):
    h, w = acc.shape
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - r), min(w, xi + r + 1)
    y0, y1 = max(0, yi - r), min(h, yi + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    kx0, ky0 = x0 - (xi - r), y0 - (yi - r)
    acc[y0:y1, x0:x1] += kernel[ky0:ky0 + (y1 - y0), kx0:kx0 + (x1 - x0)]


def _colorize_overlay(frame, acc, alpha):
    """Blend a TURBO-colored heat layer onto the frame where heat exists."""
    if acc.max() <= 0:
        return frame
    norm = np.clip(acc / acc.max(), 0, 1)
    heat_u8 = (norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    mask = (norm * alpha)[..., None]
    return (frame * (1 - mask) + color * mask).astype(np.uint8)


def _open_writer(path, fps, size):
    """Open a VideoWriter with the first codec this OpenCV build supports.

    macOS AVFoundation builds (opencv 5.x) accept avc1/H.264 but reject mp4v.
    """
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w
    path_avi = path.rsplit(".", 1)[0] + ".avi"
    w = cv2.VideoWriter(path_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if w.isOpened():
        print(f"note: falling back to MJPG -> {path_avi}")
        return w
    raise RuntimeError("No working video codec (tried avc1, mp4v, MJPG)")


def _render(video_path, points_at, cfg, out, summary, label):
    """Shared renderer. points_at(epoch t0, t1) -> list of (x, y) in video pixels."""
    if cv2 is None:
        raise RuntimeError("opencv-python is required for heatmap rendering")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = out or video_path.rsplit(".", 1)[0] + f"_{label}.mp4"
    writer = _open_writer(out, fps, (w, h))

    sigma = float(cfg["heat_sigma_px"])
    kernel, r = _gaussian_kernel(sigma)
    window_s = float(cfg["heat_window_s"])
    alpha = float(cfg["heat_alpha"])

    cumulative = np.zeros((h, w), dtype=np.float32)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        acc = np.zeros((h, w), dtype=np.float32)
        for x, y in points_at(t - window_s, t):
            _splat(acc, x, y, kernel, r)
            _splat(cumulative, x, y, kernel, r)
        writer.write(_colorize_overlay(frame, acc, alpha))
        i += 1
        if i % 150 == 0:
            print(f"  frame {i}/{n_frames}")
    cap.release()
    writer.release()
    print(f"Wrote {out} ({i} frames)")

    if summary:
        # Take the last frame as the background for the cumulative view
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(i - 1, 0))
        ok, bg = cap.read()
        cap.release()
        if ok:
            cv2.imwrite(summary, _colorize_overlay(bg, cumulative, alpha))
            print(f"Wrote {summary}")
    return 0


# -------------------------
# Entry points
# -------------------------
def render_screen_heatmap(video_path, log_path, cfg, out=None, summary=None,
                          sync_video_time=None):
    """Overlay gaze (screen coordinates from a calibrated log) on a screen recording."""
    log = load_log(log_path)
    t_flash = log.mark_time("flash")
    if t_flash is None:
        raise RuntimeError("Log has no flash mark — record with `gaze log --flash`")
    if sync_video_time is None:
        sync_video_time = detect_flash(video_path)
        print(f"Sync flash auto-detected at video t={sync_video_time:.2f}s")
    offset = t_flash - sync_video_time  # epoch = offset + video_time

    pts = [(s[0], s[5], s[6]) for s in log.samples if s[4] == "T" and s[5] is not None]
    if not pts:
        raise RuntimeError("Log has no screen coordinates — log with --calibration")
    times = np.asarray([p[0] for p in pts])
    xy = np.asarray([(p[1], p[2]) for p in pts])

    # Screen points → video pixels (a retina recording is 2x the point size)
    cap = cv2.VideoCapture(video_path)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    screen_size = _screen_size_from_log(log_path) or (vw, vh)
    sx_scale, sy_scale = vw / screen_size[0], vh / screen_size[1]

    def points_at(e0, e1):
        lo = np.searchsorted(times, offset + e0)
        hi = np.searchsorted(times, offset + e1)
        return [(x * sx_scale, y * sy_scale) for x, y in xy[lo:hi]]

    return _render(video_path, points_at, cfg, out, summary, "heatmap")


def _screen_size_from_log(log_path):
    with open(log_path) as f:
        for line in f:
            if line.startswith("# calibration:") and "screen (" in line:
                try:
                    tup = line.split("screen (")[1].split(")")[0]
                    w, h = (int(v.strip()) for v in tup.split(","))
                    return (w, h)
                except (ValueError, IndexError):
                    return None
            if not line.startswith("#"):
                return None
    return None


def render_pov_heatmap(video_path, log_path, cfg, out=None, summary=None,
                       sync_video_time=None):
    """Overlay gaze on POV video via the eye→POV homography from pov-calibrate."""
    log = load_log(log_path)
    t_sync = log.mark_time("manual")
    if t_sync is None:
        raise RuntimeError("Log needs one SPACE mark at the sync event (clap/flash)")
    offset = t_sync - sync_video_time

    pcal = GazeMap.load(cfg["pov_calibration_file"])
    pts = [(s[0], s[1], s[2]) for s in log.samples if s[4] == "T"]
    times = np.asarray([p[0] for p in pts])
    eye_xy = np.asarray([(p[1], p[2]) for p in pts])

    def points_at(e0, e1):
        lo = np.searchsorted(times, offset + e0)
        hi = np.searchsorted(times, offset + e1)
        return [pcal.map(x, y) for x, y in eye_xy[lo:hi]]

    return _render(video_path, points_at, cfg, out, summary, "pov_heatmap")
