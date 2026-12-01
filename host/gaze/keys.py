"""Gaze → keyboard: deadzone + hysteresis per axis, hold or momentary.

Works uncalibrated: direction is the offset from the frame center, like the
device's standalone discrete mode but tunable live on the host. Diagonals hold
two keys at once, which is what games expect.
"""

import time

from pynput.keyboard import Controller, Key, KeyCode

from .axis import Axis as _Axis   # shared with the hero-video pipeline

KEYMAPS = {
    "wasd": {"W": KeyCode.from_char("a"), "E": KeyCode.from_char("d"),
             "N": KeyCode.from_char("w"), "S": KeyCode.from_char("s")},
    "arrows": {"W": Key.left, "E": Key.right, "N": Key.up, "S": Key.down},
}


def run_keys(source, cfg, keymap_name=None, momentary=None, directions=None):
    kbd = Controller()
    keymap = KEYMAPS[keymap_name or cfg["keys_map"]]
    momentary = cfg["keys_momentary"] if momentary is None else momentary

    if directions:
        frac, hyst = cfg["keys_threshold_frac"], cfg["keys_hysteresis_frac"]
        cx, cy = directions["center"]
        ax = _Axis.from_range(cx, directions["left"], directions["right"], frac, hyst)
        ay = _Axis.from_range(cy, directions["up"], directions["down"], frac, hyst)
        print(f"Using your direction calibration (center {cx:.0f},{cy:.0f}).")
    else:
        w, h = source.info.width, source.info.height
        ax = _Axis.symmetric(w / 2, cfg["keys_deadzone"] * w, cfg["keys_hysteresis"] * w)
        ay = _Axis.symmetric(h / 2, cfg["keys_deadzone"] * h, cfg["keys_hysteresis"] * h)
        print("No direction calibration found: measuring from the frame center. "
              "Run `gaze calibrate-directions` for thresholds fitted to your eye.")

    held = set()

    def want_keys(zx, zy):
        keys = set()
        if zx == "neg":
            keys.add(keymap["W"])
        elif zx == "pos":
            keys.add(keymap["E"])
        if zy == "neg":
            keys.add(keymap["N"])
        elif zy == "pos":
            keys.add(keymap["S"])
        return keys

    def release_all():
        for k in list(held):
            kbd.release(k)
        held.clear()

    print(f"Gaze keys running (map: {keymap_name or cfg['keys_map']}, "
          f"{'momentary' if momentary else 'hold'}). Ctrl-C to quit.")
    try:
        for sample in source:
            if sample.state == "L":
                release_all()
                continue
            if sample.state == "B":
                continue  # hold current keys through blinks

            zx = ax.update(sample.x)
            zy = ay.update(sample.y)
            target = want_keys(zx, zy)
            if target != held:
                names = {keymap["W"]: "LEFT", keymap["E"]: "RIGHT", keymap["N"]: "UP", keymap["S"]: "DOWN"}
                print("gaze:", "+".join(names[k] for k in target) or "center", flush=True)

            if momentary:
                for k in target - held:
                    kbd.press(k)
                    time.sleep(0.02)
                    kbd.release(k)
                held = target  # remember so we only tap on zone entry
                if not target:
                    held = set()
            else:
                for k in held - target:
                    kbd.release(k)
                for k in target - held:
                    kbd.press(k)
                held = set(target)
    except KeyboardInterrupt:
        pass
    finally:
        release_all()
        print("\nGaze keys stopped, all keys released.")
