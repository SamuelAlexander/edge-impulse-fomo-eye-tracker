"""Runtime configuration: defaults + optional JSON override (gaze_config.json)."""

import json
import os

DEFAULTS = {
    # smoothing
    "ema_alpha": 0.35,
    # dwell click
    "dwell_radius_px": 45.0,
    "dwell_time_s": 0.9,
    "dwell_cooldown_s": 1.2,
    # blink click
    "blink_min_s": 0.25,
    "blink_max_s": 1.2,
    # keys mode with a direction calibration: a direction fires once the eye is this
    # fraction of the way from your center toward that edge (+/- hysteresis fraction)
    "keys_threshold_frac": 0.45,
    "keys_hysteresis_frac": 0.12,
    # keys mode fallback without one: deadzone/hysteresis as fractions of frame size
    "keys_deadzone": 0.12,
    "keys_hysteresis": 0.03,
    "keys_map": "arrows",           # 'arrows' or 'wasd'
    "keys_momentary": False,
    # calibration
    "calib_points": 9,              # 5 or 9
    "calib_settle_s": 0.6,       # minimum wait after a dot appears
    "calib_settle_max_s": 2.5,   # ...then until the eye holds still (or this much time passes)
    "calib_stable_px": 3.0,      # "holding still" = this little spread over 0.4 s
    "calib_capture_s": 1.5,      # then record this long and take the median
    # heatmap rendering
    "heat_sigma_px": 40.0,
    "heat_window_s": 1.5,           # trailing window for video overlay
    "heat_alpha": 0.55,
    # files
    "calibration_file": "calibration.json",
    "directions_file": "directions.json",
    "pov_calibration_file": "pov_calibration.json",
}


def load_config(path=None):
    cfg = dict(DEFAULTS)
    path = path or "gaze_config.json"
    if os.path.exists(path):
        with open(path) as f:
            user = json.load(f)
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        cfg.update(user)
    return cfg


def write_default_config(path="gaze_config.json"):
    with open(path, "w") as f:
        json.dump(DEFAULTS, f, indent=2)
    return path
