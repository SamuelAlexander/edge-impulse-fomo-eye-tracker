"""Host-side smoothing and event detection on the gaze stream."""


class Ema:
    """Exponential moving average on a 2D point. alpha=1 → no smoothing."""

    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.pt = None

    def update(self, x, y):
        if self.pt is None:
            self.pt = (x, y)
        else:
            a = self.alpha
            self.pt = (a * x + (1 - a) * self.pt[0], a * y + (1 - a) * self.pt[1])
        return self.pt

    def reset(self):
        self.pt = None


class DwellDetector:
    """Fires when the point stays within `radius_px` for `dwell_s` seconds.

    feed() returns (progress 0..1, fired). After firing, a cooldown prevents
    immediate re-clicks at the same spot; leaving the radius resets everything.
    """

    def __init__(self, radius_px=45.0, dwell_s=0.9, cooldown_s=1.2):
        self.radius = radius_px
        self.dwell_s = dwell_s
        self.cooldown_s = cooldown_s
        self.anchor = None
        self.t_start = None
        self.t_fired = None

    def feed(self, t, x, y):
        if self.t_fired is not None and (t - self.t_fired) < self.cooldown_s:
            return 0.0, False
        if self.anchor is None:
            self.anchor, self.t_start = (x, y), t
            return 0.0, False
        dx, dy = x - self.anchor[0], y - self.anchor[1]
        if dx * dx + dy * dy > self.radius * self.radius:
            self.anchor, self.t_start = (x, y), t
            return 0.0, False
        progress = (t - self.t_start) / self.dwell_s
        if progress >= 1.0:
            self.t_fired = t
            self.anchor, self.t_start = None, None
            return 1.0, True
        return progress, False

    def interrupt(self):
        """Call when tracking is lost so a dwell doesn't span the gap."""
        self.anchor, self.t_start = None, None


class BlinkDetector:
    """Detects a deliberate blink: a contiguous run of 'B' samples lasting
    between min_s and max_s that recovers to 'T'. Runs that end in 'L'
    (track lost — eye left the camera) do not count.
    """

    def __init__(self, min_s=0.25, max_s=1.2):
        self.min_s = min_s
        self.max_s = max_s
        self.b_start = None

    def feed(self, t, state):
        fired = False
        if state == "B":
            if self.b_start is None:
                self.b_start = t
        elif state == "T":
            if self.b_start is not None:
                dur = t - self.b_start
                if self.min_s <= dur <= self.max_s:
                    fired = True
                self.b_start = None
        else:  # 'L'
            self.b_start = None
        return fired
