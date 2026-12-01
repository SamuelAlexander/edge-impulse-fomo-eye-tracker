"""Gaze session logger: CSV with host timestamps, MARK rows, and a sync flash.

CSV columns:  E,<t_host>,<t_ms>,<x>,<y>,<conf>,<state>[,<sx>,<sy>]
Mark rows:    M,<t_host>,<label>
Comments:     lines starting with '#'

Sync: `--flash` shows a fullscreen white flash at start (any screen recorder
captures it) and writes `M,<t>,flash`. Press SPACE for `M,<t>,manual` marks and
`p` for `M,<t>,pair` marks (the POV-calibration fixation points).
"""

import queue
import time

from pynput import keyboard


def _sync_flash():
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    screen.fill((255, 255, 255))
    pygame.display.flip()
    t_flash = time.time()
    time.sleep(0.4)
    pygame.quit()
    return t_flash


def run_logger(source, cfg, out_path, gmap=None, flash=False):
    marks = queue.Queue()

    def on_press(key):
        if key == keyboard.Key.space:
            marks.put((time.time(), "manual"))
        elif getattr(key, "char", None) == "p":
            marks.put((time.time(), "pair"))

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()

    with open(out_path, "w") as f:
        f.write("# gaze log v1\n")
        f.write(f"# started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        if gmap is not None:
            f.write(f"# calibration: {gmap.kind}, screen {gmap.screen_size}\n")
        f.write("# E,t_host,t_ms,x,y,conf,state[,sx,sy]  M,t_host,label\n")

        if flash:
            t_flash = _sync_flash()
            f.write(f"M,{t_flash:.3f},flash\n")
            print(f"Sync flash at {t_flash:.3f}")

        print(f"Logging to {out_path}. SPACE = mark, p = POV pair mark, Ctrl-C to stop.")
        n = 0
        try:
            for sample in source:
                while not marks.empty():
                    t_m, label = marks.get()
                    f.write(f"M,{t_m:.3f},{label}\n")
                    print(f"mark: {label}")
                row = (
                    f"E,{sample.t_host:.3f},{sample.t_ms},{sample.x:.1f},"
                    f"{sample.y:.1f},{sample.conf:.2f},{sample.state}"
                )
                if gmap is not None and sample.state == "T":
                    sx, sy = gmap.map_clamped(sample.x, sample.y)
                    row += f",{sx:.1f},{sy:.1f}"
                f.write(row + "\n")
                n += 1
                if n % 300 == 0:
                    print(f"  {n} samples")
        except KeyboardInterrupt:
            pass
    listener.stop()
    print(f"\nLogged {n} samples to {out_path}")
