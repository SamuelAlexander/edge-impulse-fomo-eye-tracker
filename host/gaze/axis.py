"""Gaze-direction thresholds, shared by live keys mode and the hero-video pipeline.

Pure Python (no keyboard/mouse libraries), so the offline video renderer imports the
exact logic the live system uses.
"""


class Axis:
    """One axis with hysteresis. Each side has its own enter/exit threshold: entering
    a zone needs crossing `enter`, leaving it needs coming back past `exit` (closer to
    center), which prevents flicker at the edge. 'neg' = left/up, 'pos' = right/down."""

    def __init__(self, enter_neg, exit_neg, enter_pos, exit_pos, sign=1):
        self.enter_neg, self.exit_neg = enter_neg, exit_neg
        self.enter_pos, self.exit_pos = enter_pos, exit_pos
        self.sign = sign  # -1 when the camera orientation puts 'left' at larger values
        self.zone = "C"   # C / neg / pos

    @classmethod
    def symmetric(cls, center, deadzone, hyst):
        """Fallback without a direction calibration: a band around the frame center."""
        return cls(center - deadzone - hyst, center - deadzone + hyst,
                   center + deadzone + hyst, center + deadzone - hyst)

    @classmethod
    def from_range(cls, center, neg_edge, pos_edge, frac, hyst):
        """Thresholds a fraction of the way from the user's center toward each measured
        edge, so a short axis (looking down) gets a proportionally short threshold."""
        s = 1 if pos_edge >= neg_edge else -1
        c, n, p = center * s, neg_edge * s, pos_edge * s
        dn, dp = max(c - n, 1e-6), max(p - c, 1e-6)
        return cls(c - (frac + hyst) * dn, c - (frac - hyst) * dn,
                   c + (frac + hyst) * dp, c + (frac - hyst) * dp, s)

    def update(self, v):
        v *= self.sign
        if self.zone == "C":
            if v < self.enter_neg:
                self.zone = "neg"
            elif v > self.enter_pos:
                self.zone = "pos"
        elif self.zone == "neg" and v > self.exit_neg:
            self.zone = "C"
        elif self.zone == "pos" and v < self.exit_pos:
            self.zone = "C"
        return self.zone
