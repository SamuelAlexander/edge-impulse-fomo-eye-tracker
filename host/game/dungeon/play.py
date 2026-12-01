"""Play the dungeon live, driven by the arrow keys.

With `gaze keys` running, the arrow keys come from your eyes:

    gaze dungeon [--fps 15] [--scale 4] [--level D]

The game steps at the eye tracker's camera rate (15 steps a second) by default, the pace
the level and the monsters are tuned for. Keys: arrows move (hold to walk), R restarts,
ESC quits.
"""

import argparse
import time

import numpy as np
import pygame

from . import sfx
from .engine import Session
from .level import LEVELS


class LiveInput:
    """A held-direction sequence that reads the keyboard as the session consumes it."""

    def __init__(self):
        self.order = []          # most recently pressed direction wins

    def update(self, events):
        keys = {pygame.K_LEFT: "left", pygame.K_RIGHT: "right", pygame.K_UP: "up", pygame.K_DOWN: "down"}
        for ev in events:
            if ev.type == pygame.KEYDOWN and ev.key in keys:
                d = keys[ev.key]
                if d in self.order:
                    self.order.remove(d)
                self.order.append(d)
            elif ev.type == pygame.KEYUP and ev.key in keys:
                d = keys[ev.key]
                if d in self.order:
                    self.order.remove(d)

    def current(self):
        return self.order[-1] if self.order else None


class _Held:
    """Infinite list-like sequence for Session: index -> current held direction."""

    def __init__(self, live):
        self.live = live

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, i):
        return self.live.current()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="D")
    ap.add_argument("--theme", default="crypt")
    ap.add_argument("--light", default="dither")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=15, help="game steps per second (15 = camera rate)")
    a = ap.parse_args(argv)

    pygame.mixer.pre_init(sfx.SR, -16, 2, 512)
    pygame.init()
    sounds = {}
    for name, fn in sfx.EFFECTS.items():
        buf = fn() if fn else sfx.step()
        pcm = (np.clip(buf, -1, 1) * 32767).astype(np.int16)
        sounds[name] = pygame.mixer.Sound(buffer=np.stack([pcm, pcm], -1).tobytes())

    level = LEVELS[a.level]
    w, h = 176 * a.scale, 192 * a.scale
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("dungeon")
    clock = pygame.time.Clock()
    live = LiveInput()

    while True:
        sess = Session(level, [], a.theme, a.light)
        sess.held = _Held(live)
        it = iter(sess)
        heard = 0
        restart = False
        for frame in it:
            events = pygame.event.get()
            for ev in events:
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                    restart = True
            live.update(events)
            for _, name in sess.game.events[heard:]:
                sounds[name].play()
            heard = len(sess.game.events)
            surf = pygame.surfarray.make_surface(np.ascontiguousarray(frame.transpose(1, 0, 2)))
            screen.blit(pygame.transform.scale(surf, (w, h)), (0, 0))
            pygame.display.flip()
            clock.tick(a.fps)
            if restart:
                break
        if not restart:
            time.sleep(1.0)     # after the celebration, start a new run


if __name__ == "__main__":
    main()
