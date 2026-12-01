"""Headless pre-flight for the interactive modes: calibrate, mouse, keys.

Runs each mode against a scripted fake eye, with a dummy SDL display and fake
pynput mouse/keyboard, so nothing touches the real screen, cursor, or keys.
Run from host/:  python tests/test_modes_headless.py
"""

import os
import random
import sys
import tempfile
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame  # noqa: E402

from gaze import calibrate as cal  # noqa: E402
from gaze import keys as keys_mod  # noqa: E402
from gaze import mouse as mouse_mod  # noqa: E402
from gaze.config import DEFAULTS  # noqa: E402
from gaze.mapping import GazeMap  # noqa: E402
from gaze.protocol import DeviceInfo, GazeSample  # noqa: E402

SCREEN = (1512, 982)
INFO = DeviceInfo(1, 240, 240, ["background", "iris"])
PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  ok: {name}")


def true_eye(sx, sy):
    """Ground truth screen -> eye, shaped like the real rig: iris travels ~50 x 30 px."""
    return 105 + 50 * sx / SCREEN[0], 115 + 30 * sy / SCREEN[1]


# ---------------------------------------------------------------- calibrate
def run_cal(out, fail_first=(), fail_always=(), func=None, eye_fn=None, lag_s=0.0, cfg_over=None):
    """Run calibrate (or another dot-UI routine via func) headless. Dots (grid indices) in
    fail_first lose tracking on their first showing only; dots in fail_always never track.
    lag_s > 0 makes the eye glide to each new dot over that long (a slow, drifting eye).
    Returns (result, validation frames)."""
    func = func or cal.run_calibration
    eye_fn = eye_fn or true_eye
    real_set_mode = pygame.display.set_mode
    pygame.display.set_mode = lambda size, flags=0: real_set_mode(SCREEN)  # dummy has no screen size
    grid = cal._grid_points(9, *SCREEN)

    target = {"pos": None, "t_switch": 0.0, "from": (0.0, 0.0)}
    showings = {}
    real_draw = cal._draw_dot

    def spy(screen, pos, t, capturing, *rest):
        if pos != target["pos"]:
            showings[pos] = showings.get(pos, 0) + 1
            target["from"] = eye_now()
            target["t_switch"] = time.time()
        target["pos"] = pos
        return real_draw(screen, pos, t, capturing, *rest)

    def eye_now():
        if target["pos"] is None:
            return (0.0, 0.0)
        gx, gy = eye_fn(*target["pos"])
        if lag_s <= 0:
            return gx, gy
        f = min(1.0, (time.time() - target["t_switch"]) / lag_s)
        fx, fy = target["from"]
        return fx + (gx - fx) * f, fy + (gy - fy) * f

    cal._draw_dot = spy
    validating = {"on": False, "n": 0}
    real_validation = cal._validation_view

    def validation(*a):
        validating["on"] = True
        return real_validation(*a)

    cal._validation_view = validation

    class EyeSource:
        info = INFO

        def __iter__(self):
            return self

        def __next__(self):
            time.sleep(1 / 120)
            if validating["on"]:
                validating["n"] += 1
                if validating["n"] == 20:  # end the validation view like a user pressing ESC
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            pos = target["pos"] or (0, 0)
            ex, ey = eye_now()
            dot = grid.index(pos) if pos in grid else -1
            lost = dot in fail_always or (dot in fail_first and showings.get(pos) == 1)
            return GazeSample(time.time(), 0, ex + random.gauss(0, 0.6), ey + random.gauss(0, 0.6),
                              0.0 if lost else 0.9, "L" if lost else "T")

    cfg = dict(DEFAULTS, calib_settle_s=0.15, calib_capture_s=0.25, **(cfg_over or {}))
    try:
        gmap = func(EyeSource(), cfg, out)
    finally:
        pygame.display.set_mode = real_set_mode
        cal._draw_dot = real_draw
        cal._validation_view = real_validation
    return gmap, validating["n"]


def test_calibrate(tmpdir):
    print("calibrate:")
    out = os.path.join(tmpdir, "calibration.json")
    gmap, n_val = run_cal(out)
    check("calibration returned a mapping", gmap is not None)
    check("calibration.json written", os.path.exists(out))
    check("validation view ran and exited on ESC", n_val >= 20)
    check(f"leave-one-out error small on clean data ({gmap.loo_px:.1f} px)", gmap.loo_px < 40)
    g = GazeMap.load(out)
    sx, sy = g.map(*true_eye(756, 491))
    err = ((sx - 756) ** 2 + (sy - 491) ** 2) ** 0.5
    check(f"maps eye back to screen center ({sx:.0f},{sy:.0f}, err {err:.1f} px)", err < 40)

    print("calibrate, a slow eye that drifts onto each dot over 0.8 s:")
    grid = cal._grid_points(9, *SCREEN)
    out_slow = os.path.join(tmpdir, "calibration_slow.json")
    gslow, _ = run_cal(out_slow, lag_s=0.8)
    data = __import__("json").load(open(out_slow))
    errs = []
    for sx, sy in grid:   # how far is each recorded eye point from where the eye ended up?
        ex, ey = true_eye(sx, sy)
        mx, my = GazeMap.load(out_slow).map(ex, ey)
        errs.append(((mx - sx) ** 2 + (my - sy) ** 2) ** 0.5)
    check(f"waits for the eye to settle: mapping still accurate (worst {max(errs):.0f} px)",
          gslow is not None and max(errs) < 60)
    gfixed, _ = run_cal(os.path.join(tmpdir, "c_fixed.json"), lag_s=0.8,
                        cfg_over={"calib_stable_px": 1e9, "calib_settle_max_s": 0.15})
    errs_fixed = []
    for sx, sy in grid:
        mx, my = gfixed.map(*true_eye(sx, sy))
        errs_fixed.append(((mx - sx) ** 2 + (my - sy) ** 2) ** 0.5)
    check(f"...while the old fixed-timer behaviour is visibly worse (worst {max(errs_fixed):.0f} px)",
          max(errs_fixed) > 2 * max(errs))
    del data

    print("calibrate, a dot that fails once:")
    gmap2, _ = run_cal(out, fail_first={3})
    check("middle-left recovered on retry, saved", gmap2 is not None)
    check("previous calibration backed up", os.path.exists(os.path.join(tmpdir, "calibration.prev.json")))

    print("calibrate, too many dots lost:")
    before = open(out).read()
    gmap3, _ = run_cal(out, fail_always={3, 7, 8})
    check("weak run (6/9) not saved", gmap3 is None)
    check("good calibration left untouched", open(out).read() == before)
    return g


# ---------------------------------------------------------------- mouse
class FakeMouse:
    def __init__(self):
        self._pos = (0, 0)
        self.sets = []
        self.clicks = []

    @property
    def position(self):
        return self._pos

    @position.setter
    def position(self, p):
        self._pos = p
        self.sets.append((time.time(), p))

    def click(self, button):
        self.clicks.append(time.time())


def scripted(steps, hz=60):
    """steps: list of (seconds, state, screen_xy or None). Yields GazeSamples."""
    for dur, state, xy in steps:
        t_end = time.time() + dur
        while time.time() < t_end:
            time.sleep(1 / hz)
            ex, ey = true_eye(*xy) if xy else (0.0, 0.0)
            yield GazeSample(time.time(), 0, ex, ey, 0.9 if state == "T" else 0.0, state)


class ListSource:
    info = INFO

    def __init__(self, gen):
        self.gen = gen

    def __iter__(self):
        return self.gen


def test_mouse(gmap):
    print("mouse:")
    fake = FakeMouse()
    mouse_mod.Controller = lambda: fake
    mouse_mod._click_feedback = lambda: None

    # 1) dwell: fixate 1.3 s -> one click   2) move away   3) deliberate blink 0.5 s -> one click
    steps = [
        (1.3, "T", (400, 300)),
        (0.4, "T", (1100, 700)),
        (0.5, "B", (1100, 700)),
        (0.3, "T", (1100, 700)),
    ]
    cfg = dict(DEFAULTS, dwell_time_s=0.9)
    mouse_mod.run_mouse(ListSource(scripted(steps)), cfg, gmap, click_mode="both")
    check(f"cursor moved ({len(fake.sets)} updates)", len(fake.sets) > 50)
    near = [p for _, p in fake.sets if abs(p[0] - 400) < 40 and abs(p[1] - 300) < 40]
    check(f"cursor settled on the fixation target ({len(near)} samples near it)", len(near) > 20)
    check(f"dwell + blink = 2 clicks (got {len(fake.clicks)})", len(fake.clicks) == 2)

    # hand-off: the physical mouse moves away -> gaze stops placing the cursor for a moment
    fake2 = FakeMouse()
    mouse_mod.Controller = lambda: fake2

    def handoff_gen():
        for i, s in enumerate(scripted([(1.0, "T", (700, 500))])):
            if i == 10:
                fake2._pos = (5, 5)  # user grabs the mouse
            yield s

    mouse_mod.run_mouse(ListSource(handoff_gen()), dict(DEFAULTS), gmap, click_mode="none")
    t_grab = fake2.sets[9][0] if len(fake2.sets) > 9 else None
    paused = [t for t, _ in fake2.sets if t_grab and 0.05 < t - t_grab < 0.9]
    check("gaze pauses after the physical mouse moves", t_grab is not None and not paused)


# ---------------------------------------------------------------- keys
class FakeKeyboard:
    def __init__(self):
        self.held = set()
        self.log = []

    def press(self, k):
        self.held.add(k)
        self.log.append(("down", k))

    def release(self, k):
        self.held.discard(k)
        self.log.append(("up", k))


def test_keys():
    print("keys:")
    fake = FakeKeyboard()
    keys_mod.Controller = lambda: fake
    Key = keys_mod.Key
    snaps = []

    def eye_gen():
        # eye x/y in the 240x240 frame: center, left, left+up, center, then lost
        seq = [(120, 120)] * 10 + [(70, 120)] * 10 + [(70, 70)] * 10 + [(120, 120)] * 10
        for x, y in seq:
            yield GazeSample(time.time(), 0, x, y, 0.9, "T")
            snaps.append(set(fake.held))
        yield GazeSample(time.time(), 0, 120, 120, 0.0, "L")

    keys_mod.run_keys(ListSource(eye_gen()), dict(DEFAULTS), keymap_name="arrows", momentary=False)
    check("center holds nothing", snaps[5] == set())
    check("looking left holds Left", snaps[15] == {Key.left})
    check("left+up holds Left and Up", snaps[25] == {Key.left, Key.up})
    check("back to center releases everything", snaps[35] == set())
    check("nothing left held at exit", fake.held == set())


def sam_like_eye(sx, sy):
    """Shaped like Sam's measured eye: center off the frame center, and looking down
    travels only ~5 px (the eyelid covers the iris) while looking up travels ~15 px."""
    x = 70 + 63 * sx / SCREEN[0]
    fy = sy / SCREEN[1]
    y = 110 + 30 * fy if fy <= 0.5 else 125 + 12 * (fy - 0.5)
    return x, y


def test_directions(tmpdir):
    print("calibrate-directions (eye shaped like Sam's):")
    from gaze import directions as dirs

    out = os.path.join(tmpdir, "directions.json")
    d, _ = run_cal(out, func=dirs.run_direction_calibration, eye_fn=sam_like_eye)
    check("directions.json written", d is not None and os.path.exists(out))
    cx, cy = d["center"]
    check(f"center found off the frame center ({cx:.0f},{cy:.0f} vs 120,120)",
          abs(cx - 101.5) < 2 and abs(cy - 125) < 2)
    check("edges ordered left < center < right and up < center < down",
          d["left"] < cx < d["right"] and d["up"] < cy < d["down"])
    check("directions.json loads back", dirs.load_directions(out) == d)

    fake = FakeKeyboard()
    keys_mod.Controller = lambda: fake
    Key = keys_mod.Key
    snaps = []

    def eye_gen():
        seq = ([(cx, cy)] * 10 + [(d["left"], cy)] * 10 + [(d["right"], cy)] * 10
               + [(cx, d["up"])] * 10 + [(cx, d["down"])] * 10 + [(cx, cy)] * 10)
        for x, y in seq:
            yield GazeSample(time.time(), 0, x, y, 0.9, "T")
            snaps.append(set(fake.held))

    keys_mod.run_keys(ListSource(eye_gen()), dict(DEFAULTS), keymap_name="arrows",
                      momentary=False, directions=d)
    check("your center holds nothing", snaps[5] == set())
    check("left edge holds Left", snaps[15] == {Key.left})
    check("right edge holds Right", snaps[25] == {Key.right})
    check("top edge holds Up", snaps[35] == {Key.up})
    check("bottom edge holds Down, despite only ~5 px of travel", snaps[45] == {Key.down})
    check("back to center releases everything", snaps[55] == set())


if __name__ == "__main__":
    random.seed(3)
    with tempfile.TemporaryDirectory() as d:
        g = test_calibrate(d)
        test_mouse(g)
        test_keys()
        test_directions(d)
    print(f"\nAll {PASS} checks passed.")
