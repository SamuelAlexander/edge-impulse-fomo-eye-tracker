"""Hardware-free smoke test for the host suite: run `python tests/smoke.py` from host/.

Covers: protocol parsing, homography/poly2 fitting and recovery, dwell/blink
detectors, log round-trip, and the full heatmap render on a synthetic video.
"""

import math
import os
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaze.protocol import parse_line, GazeSample, DeviceInfo          # noqa: E402
from gaze.mapping import fit_homography, apply_homography, fit_poly2, apply_poly2, fit_best, GazeMap  # noqa: E402
from gaze.filters import DwellDetector, BlinkDetector, Ema            # noqa: E402
from gaze.loglib import load_log                                      # noqa: E402

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  ok: {name}")


def test_protocol():
    print("protocol:")
    s = parse_line("E,12345,160,120,0.87,T", 1000.0)
    check("E line parses", isinstance(s, GazeSample) and s.x == 160 and s.state == "T")
    i = parse_line("I,eye-tracker,1,320,240,iris/pupil", 0)
    check("I line parses", isinstance(i, DeviceInfo) and i.labels == ["iris", "pupil"])
    check("D line parses", parse_line("D,NE", 0) == ("D", "NE"))
    check("garbage ignored", parse_line("E,nan,x,,", 0) is None)
    check("bad state ignored", parse_line("E,1,2,3,0.5,Q", 0) is None)


def test_mapping():
    print("mapping:")
    rng = random.Random(42)
    H_true = np.array([[11.0, 0.6, -900.0], [0.4, 12.5, -700.0], [1e-4, 2e-4, 1.0]])
    eye = [(rng.uniform(90, 230), rng.uniform(70, 170)) for _ in range(9)]
    screen = [apply_homography(H_true, x, y) for x, y in eye]

    H = fit_homography(eye, screen)
    errs = [math.hypot(*(np.subtract(apply_homography(H, x, y), s)))
            for (x, y), s in zip(eye, screen)]
    check(f"homography recovers exactly (max err {max(errs):.2e}px)", max(errs) < 1e-6)

    # With noise, leave-one-out error should stay modest on a 1512x982-ish screen
    noisy = [(x + rng.gauss(0, 1.0), y + rng.gauss(0, 1.0)) for x, y in eye]
    gmap = fit_best(np.asarray(noisy), np.asarray(screen), (320, 240), (1512, 982))
    check(f"fit_best noisy LOO err reasonable ({gmap.loo_px:.1f}px)", gmap.loo_px < 80)

    coef = fit_poly2(eye, screen)
    perrs = [math.hypot(*(np.subtract(apply_poly2(coef, x, y), s)))
             for (x, y), s in zip(eye, screen)]
    check(f"poly2 fits projective data closely (max {max(perrs):.1f}px)", max(perrs) < 15)

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cal.json")
        gmap.save(p)
        g2 = GazeMap.load(p)
        a, b = gmap.map(150, 100), g2.map(150, 100)
        check("GazeMap JSON round-trip", math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-9)
        cx, cy = g2.map_clamped(-1e5, 1e5)
        check("map_clamped clamps", 0 <= cx <= 1511 and 0 <= cy <= 981)


def test_filters():
    print("filters:")
    d = DwellDetector(radius_px=40, dwell_s=0.5, cooldown_s=1.0)
    fired = []
    t = 0.0
    for _ in range(40):  # 0.78s stationary at 50Hz
        t += 0.02
        _, f = d.feed(t, 500 + random.uniform(-5, 5), 400)
        fired.append(f)
    check("dwell fires once when stationary", sum(fired) == 1)
    _, f = d.feed(t + 0.05, 500, 400)
    check("dwell respects cooldown", not f)

    d2 = DwellDetector(radius_px=40, dwell_s=0.5, cooldown_s=1.0)
    t, moved_fired = 0.0, []
    for i in range(60):
        t += 0.02
        _, f = d2.feed(t, 500 + i * 10, 400)  # moving fast
        moved_fired.append(f)
    check("dwell never fires while moving", sum(moved_fired) == 0)

    b = BlinkDetector(min_s=0.25, max_s=1.2)
    t = 0.0

    def run(states, dt=0.033):
        nonlocal t
        hits = 0
        for st in states:
            t += dt
            hits += b.feed(t, st)
        return hits

    check("short natural blink ignored", run(["T"] * 5 + ["B"] * 3 + ["T"] * 5) == 0)
    check("deliberate blink fires", run(["T"] * 5 + ["B"] * 12 + ["T"] * 5) == 1)
    check("too-long hold ignored", run(["T"] * 5 + ["B"] * 45 + ["T"] * 5) == 0)
    check("run ending in L ignored", run(["T"] * 5 + ["B"] * 12 + ["L"] * 3 + ["T"] * 3) == 0)

    e = Ema(0.5)
    e.update(0, 0)
    x, y = e.update(10, 10)
    check("EMA smooths", 4.9 < x < 5.1 and 4.9 < y < 5.1)


def test_log_roundtrip():
    print("log round-trip:")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.csv")
        with open(p, "w") as f:
            f.write("# gaze log v1\n# calibration: homography, screen (1512, 982)\n")
            f.write("M,1000.000,flash\n")
            for i in range(50):
                f.write(f"E,{1001 + i * 0.033:.3f},{i * 33},{150 + i * 0.2:.1f},"
                        f"{110:.1f},0.90,T,{700 + i:.1f},{450:.1f}\n")
            f.write("M,1002.000,pair\n")
        log = load_log(p)
        check("50 samples read", len(log.samples) == 50)
        check("flash mark found", log.mark_time("flash") == 1000.0)
        check("pair mark found", log.mark_time("pair") == 1002.0)
        check("screen coords present", log.samples[0][5] is not None)
        n = len(log.samples_between(1001.0, 1001.5))
        check(f"samples_between windows ({n})", 10 <= n <= 20)

        from gaze.heatmap import _screen_size_from_log
        check("screen size parsed from header", _screen_size_from_log(p) == (1512, 982))


def test_heatmap_render():
    print("heatmap render (synthetic video):")
    import cv2
    from gaze.heatmap import render_screen_heatmap, detect_flash, _open_writer
    from gaze.config import DEFAULTS

    with tempfile.TemporaryDirectory() as d:
        vid = os.path.join(d, "rec.mp4")
        w, h, fps = 320, 240, 30
        writer = _open_writer(vid, fps, (w, h))
        for i in range(90):  # 3s: dark, with a white flash at t=1.0s
            frame = np.full((h, w, 3), 30, np.uint8)
            if 30 <= i < 36:
                frame[:] = 255
            writer.write(frame)
        writer.release()

        t_flash = detect_flash(vid)
        check(f"flash auto-detected at {t_flash:.2f}s", abs(t_flash - 1.05) < 0.15)

        log_p = os.path.join(d, "s.csv")
        epoch_flash = 5000.0
        with open(log_p, "w") as f:
            f.write("# gaze log v1\n# calibration: homography, screen (320, 240)\n")
            f.write(f"M,{epoch_flash:.3f},flash\n")
            # 2s of gaze parked at screen (80, 60), starting at the flash
            for i in range(60):
                f.write(f"E,{epoch_flash + i / 30:.3f},{i * 33},150.0,110.0,0.90,T,80.0,60.0\n")

        out = os.path.join(d, "out.mp4")
        png = os.path.join(d, "sum.png")
        cfg = dict(DEFAULTS)
        render_screen_heatmap(vid, log_p, cfg, out=out, summary=png, sync_video_time=None)
        check("overlay video written", os.path.getsize(out) > 1000)
        check("summary png written", os.path.getsize(png) > 500)

        cap = cv2.VideoCapture(out)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 45)  # t=1.5s: flash seen + gaze active
        ok, frame = cap.read()
        cap.release()
        check("read overlay frame", ok)
        hot = frame[40:80, 60:100].astype(int).sum()
        cold = frame[180:220, 240:280].astype(int).sum()
        check(f"heat concentrated at gaze point ({hot} vs {cold})", hot > cold * 1.5)


if __name__ == "__main__":
    random.seed(7)
    test_protocol()
    test_mapping()
    test_filters()
    test_log_roundtrip()
    test_heatmap_render()
    print(f"\nAll {PASS} checks passed.")
