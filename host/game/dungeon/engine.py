"""The dungeon game: deterministic logic + pixel renderer.

Game: hold-to-walk on a tile grid. The explorer walks while a direction is held, stops at
walls (or on the next tile once the direction is released), collects gems by walking over
them, and exits through the gate once every gem is in its socket.

Renderer: composes the scene at native resolution (176x192 for an 11x11 level plus a
16 px HUD strip), then applies torch lighting: line-of-sight light from the explorer's
torch and the wall sconces, quantized into a few brightness bands (optionally Bayer
dithered) and colour-graded with the theme's hue shift. Emissive pixels (flames, gem
glints, daylight) are not darkened.
"""

import math

import numpy as np

from . import art
from .art import TILE
from .level import DIRS
from .monsters import EXIT_DRIFT, FLOOD_FRAMES, flood_radius, monster_sprite, encounter_for

HUD_H = 16
SPEED_PX = 2            # px per game step (8 steps per 16 px tile)
FPS = 30

BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   np.float32) + 0.5) / 16.0


# ================================================================== game logic
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


class Game:
    """Deterministic game state. step(held) advances one game step (15 per second when
    played live with the eye tracker, the speed of its camera).

    Walking: hold a direction to walk, the explorer stops at walls. Three things make gaze
    control forgiving:
      * buffered turns: if the held direction is blocked, the explorer keeps walking the
        way it was going and turns at the first opening (looking at the next direction a
        little early is harmless);
      * coasting: a released direction keeps it walking for COAST_FRAMES (a one- or
        two-frame dropout while the eye jumps between targets doesn't stop it);
      * debouncing: while a direction is held, a different one takes over only after
        DEBOUNCE frames in a row (DEBOUNCE_REV to turn back the way it came), so a short
        tracker blip can't send the explorer down a side passage or into a monster.
    Hearts: monsters hurt the explorer on contact (monsters.py calls hurt()); after a
    hit it flinches for STUN_FRAMES and can't be hurt again for INVULN_FRAMES.
    """

    GEM_FLY_FRAMES = 15          # gem flies from the floor to its HUD socket
    GATE_OPEN_FRAMES = 30        # portcullis rising
    EXIT_FRAMES = 18             # explorer walks into the light
    HEARTS = 3
    INVULN_FRAMES = 50
    STUN_FRAMES = 8
    COAST_FRAMES = 3
    DEBOUNCE = 3
    DEBOUNCE_REV = 5
    DEATH_FRAMES = 60

    def __init__(self, level):
        self.level = level
        self.r, self.c = level.start
        self.px = np.array([self.c * TILE, self.r * TILE], np.float32)   # x, y in maze px
        self.facing = "up"
        self.moving = None              # direction while between tiles
        self.target = None
        self.heading = None             # the direction last walked (buffered turns)
        self.held_last, self.released = None, 99
        self.cand, self.cand_n = None, 0  # a new direction waiting out the debounce
        self.walk_frames = 0            # frames spent walking (drives the walk cycle)
        self.gems_left = list(level.gems)
        self.collected = []             # (socket index, frame collected)
        self.flying = []                # [gem tile, socket index, start frame]
        self.gate = "closed"            # closed -> opening -> open (-> closing -> shut)
        self.gate_t = 0
        self.exit_t = None              # frames since stepping into the gate
        self.frame = 0
        self.events = []                # (frame, name) for sound effects
        self.monsters = []              # set by the encounter (monsters.py)
        self.gate_close_t = None        # portcullis slamming shut behind the explorer
        self.hearts = self.HEARTS
        self.invuln = 0
        self.stun = 0
        self.hits = []                  # (frame, monster kind)
        self.dead_t = None              # frames since the last heart was lost

    # -- helpers
    def _blocked(self, r, c):
        if (r, c) == self.level.gate:
            return self.gate != "open"
        return self.level.is_wall(r, c)

    def is_open(self, d, r=None, c=None):
        dr, dc = DIRS[d]
        r = self.r if r is None else r
        c = self.c if c is None else c
        return not self._blocked(r + dr, c + dc)

    def choose(self, want):
        """Direction to walk from the current tile for the held direction `want`."""
        if want is None:
            return None
        if self.is_open(want):
            return want
        if self.heading and self.heading != want and self.is_open(self.heading):
            return self.heading
        return None

    def _try_start(self, want):
        d = self.choose(want)
        if d is None:
            self.facing = want
            return False
        dr, dc = DIRS[d]
        self.facing = self.heading = d
        self.moving, self.target = d, (self.r + dr, self.c + dc)
        return True

    @property
    def done(self):
        if self.dead_t is not None:
            return self.dead_t >= self.DEATH_FRAMES
        return self.exit_t is not None and self.exit_t >= self.EXIT_FRAMES

    @property
    def tile(self):
        """The tile the explorer mostly stands on."""
        return (int(round(float(self.px[1]) / TILE)), int(round(float(self.px[0]) / TILE)))

    def hurt(self, kind):
        """A monster touched the explorer. Returns True if it cost a heart."""
        if self.invuln > 0 or self.exit_t is not None or self.dead_t is not None:
            return False
        self.hearts -= 1
        self.hits.append((self.frame, kind))
        self.events.append((self.frame, "hurt"))
        self.invuln, self.stun = self.INVULN_FRAMES, self.STUN_FRAMES
        if self.hearts <= 0:
            self.dead_t = 0
            self.events.append((self.frame, "death"))
        return True

    def _input(self, held):
        """Held direction after coasting and debouncing."""
        if held is None:
            self.released += 1
            self.cand, self.cand_n = None, 0
            if self.released > self.COAST_FRAMES:
                self.held_last = None
                return None
            return self.held_last
        self.released = 0
        if held == self.held_last:
            self.cand, self.cand_n = None, 0
        else:
            self.cand_n = self.cand_n + 1 if held == self.cand else 1
            self.cand = held
            back = self.heading is not None and held == OPPOSITE[self.heading]
            need = self.DEBOUNCE_REV if back else self.DEBOUNCE
            if self.held_last is None or self.cand_n >= need:
                self.held_last, self.cand, self.cand_n = held, None, 0
        return self.held_last

    def step(self, held):
        f = self.frame
        if self.exit_t is not None:
            self.exit_t += 1
        if self.dead_t is not None:
            self.dead_t += 1
        want = self._input(held)
        if self.invuln > 0:
            self.invuln -= 1
        # movement
        if self.dead_t is not None or self.stun > 0:
            self.stun = max(0, self.stun - 1)
            self.walk_frames = 0 if self.dead_t is not None else self.walk_frames
        else:
            if self.moving is None and want and self.exit_t is None:
                self._try_start(want)
            if self.moving:
                self.walk_frames += 1
                dr, dc = DIRS[self.moving]
                self.px += np.array([dc, dr], np.float32) * SPEED_PX
                tx, ty = self.target[1] * TILE, self.target[0] * TILE
                if abs(self.px[0] - tx) < 0.5 and abs(self.px[1] - ty) < 0.5:
                    self.px[:] = (tx, ty)
                    self.r, self.c = self.target
                    self.moving = None
                    self.events.append((f, "step"))
                    self._arrive()
                    if self.exit_t is None and want:
                        self._try_start(want)
            else:
                self.walk_frames = 0
        # gems flying to the HUD
        for g in list(self.flying):
            if f - g[2] >= self.GEM_FLY_FRAMES:
                self.flying.remove(g)
                self.collected.append((g[1], f))
                self.events.append((f, "socket"))
                if not self.gems_left and not self.flying and self.gate == "closed":
                    self.gate, self.gate_t = "opening", 0
                    self.events.append((f, "gate"))
        # gate
        if self.gate == "opening":
            self.gate_t += 1
            if self.gate_t >= self.GATE_OPEN_FRAMES:
                self.gate = "open"
                self.events.append((f, "gate_open"))
        self.frame += 1

    def _arrive(self):
        pos = (self.r, self.c)
        if pos in self.gems_left:
            self.gems_left.remove(pos)
            socket = len(self.collected) + len(self.flying)
            self.flying.append([pos, socket, self.frame])
            self.events.append((self.frame, "gem"))
        if pos == self.level.gate:
            self.exit_t = 0
            self.events.append((self.frame, "exit"))


# ================================================================== renderer
class Renderer:
    def __init__(self, level, theme="crypt", light="dither", seed=7, ambient=None):
        self.level = level
        self.theme = art.THEMES[theme] if isinstance(theme, str) else theme
        self.light_mode = light
        self.rng = np.random.default_rng(seed)
        self.W = level.w * TILE
        self.H = level.h * TILE + HUD_H
        self.ambient = self.theme.ambient if ambient is None else ambient
        self._build_static()
        self._build_occupancy()

    # ---------------------------------------------------------- static layers
    def _paste(self, dst_rgb, dst_emis, spr, x, y, alpha=1.0, tint=None):
        rgba, emis = spr.compile(self.theme)
        if tint is not None:
            rgba = rgba.copy()
            lum = rgba[..., :3].astype(np.float32).mean(-1, keepdims=True) / 255.0
            rgba[..., :3] = np.clip(np.array(tint, np.float32) * (0.55 + 0.45 * lum), 0, 255).astype(np.uint8)
        h, w = rgba.shape[:2]
        H, W = dst_rgb.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x0 >= x1 or y0 >= y1:
            return
        src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
        m = (src[..., 3] > 0)
        if alpha < 1.0:
            a = alpha
            region = dst_rgb[y0:y1, x0:x1]
            region[m] = (src[..., :3][m] * a + region[m] * (1 - a)).astype(np.uint8)
        else:
            dst_rgb[y0:y1, x0:x1][m] = src[..., :3][m]
        if dst_emis is not None:
            e = emis[y0 - y:y1 - y, x0 - x:x1 - x]
            dst_emis[y0:y1, x0:x1][m] = e[m]

    def _tile_xy(self, r, c):
        return c * TILE, HUD_H + r * TILE

    def _build_static(self):
        lv, th = self.level, self.theme
        rgb = np.zeros((self.H, self.W, 3), np.uint8)
        emis = np.zeros((self.H, self.W), bool)
        self.face_tiles = set()
        floor_choice = self.rng.choice(3, size=(lv.h, lv.w), p=[0.55, 0.2, 0.25])
        face_choice = self.rng.random((lv.h, lv.w))
        for r in range(lv.h):
            for c in range(lv.w):
                x, y = self._tile_xy(r, c)
                if (r, c) == lv.gate:
                    self._paste(rgb, emis, art.GATE_FRAME, x, y)
                    self.face_tiles.add((r, c))
                elif lv.is_wall(r, c):
                    if lv.is_floor(r + 1, c):
                        spr = art.WALL_FACE_B if face_choice[r, c] < 0.25 else art.WALL_FACE_A
                        if lv.rows[r][c] == "w":            # the warden's burial niche
                            spr = art.NICHE
                        self._paste(rgb, emis, spr, x, y)
                        self.face_tiles.add((r, c))
                    else:
                        self._paste(rgb, emis, art.WALL_TOP, x, y)
                else:
                    self._paste(rgb, emis, art.FLOORS[floor_choice[r, c]], x, y)
        for r, c in lv.carpet():
            x, y = self._tile_xy(r, c)
            self._paste(rgb, emis, art.CARPET, x, y)
        # edges and contact shadows
        st0 = np.array(th.rgb("st0"), np.uint8)
        st1 = np.array(th.rgb("st1"), np.uint8)
        f = rgb.astype(np.float32)
        for r in range(lv.h):
            for c in range(lv.w):
                x, y = self._tile_xy(r, c)
                wall = lv.is_wall(r, c) or (r, c) == lv.gate
                if wall:
                    if (r, c) not in self.face_tiles and lv.is_floor(r - 1, c):
                        rgb[y, x:x + TILE] = st0            # back edge of a wall top
                    if lv.is_floor(r, c - 1):
                        rgb[y:y + TILE, x] = st1
                    if lv.is_floor(r, c + 1):
                        rgb[y:y + TILE, x + TILE - 1] = st0
                else:
                    # contact shadows on the floor next to walls (light from top-left)
                    if lv.is_wall(r - 1, c) or (r - 1, c) == lv.gate:
                        for k, s in enumerate((0.42, 0.58, 0.78)):
                            f[y + k, x:x + TILE] *= s
                    if lv.is_wall(r, c - 1):
                        for k, s in enumerate((0.6, 0.82)):
                            f[y:y + TILE, x + k] *= s
                    if lv.is_wall(r, c + 1):
                        f[y:y + TILE, x + TILE - 1] *= 0.85
        floor_mask = np.zeros((self.H, self.W), bool)
        for r in range(lv.h):
            for c in range(lv.w):
                if lv.is_floor(r, c):
                    x, y = self._tile_xy(r, c)
                    floor_mask[y:y + TILE, x:x + TILE] = True
        rgb[floor_mask] = np.clip(f[floor_mask], 0, 255).astype(np.uint8)
        # sconce brackets
        self.sconces = [s for s in lv.sconces if s in self.face_tiles and s != lv.gate]
        for r, c in self.sconces:
            x, y = self._tile_xy(r, c)
            self._paste(rgb, emis, art.SCONCE, x, y)
        for r, c in lv.banners:
            if (r, c) in self.face_tiles:
                x, y = self._tile_xy(r, c)
                self._paste(rgb, emis, art.BANNER, x, y)
        # HUD strip: a carved stone lintel (wall-top texture, darkened)
        top_rgba, _ = art.WALL_TOP.compile(th)
        for c in range(lv.w):
            rgb[0:HUD_H, c * TILE:(c + 1) * TILE] = (top_rgba[..., :3] * 0.72).astype(np.uint8)
        rgb[HUD_H - 1, :] = st0
        self.base_rgb, self.base_emis = rgb, emis
        n = len(lv.gems)
        span = n * 16
        self.socket_xy = [((self.W - span) // 2 + i * 16 + 2, 2) for i in range(n)]
        self.heart_xy = [(4 + i * 11, 4) for i in range(Game.HEARTS)]

    def _build_occupancy(self):
        # 4 px cells: True where light is blocked
        self.cell = 4
        lv = self.level
        h, w = self.H // self.cell, self.W // self.cell
        occ = np.zeros((h, w), bool)
        k = TILE // self.cell
        for r in range(lv.h):
            for c in range(lv.w):
                if lv.is_wall(r, c) or (r, c) == lv.gate:
                    y0 = (HUD_H + r * TILE) // self.cell
                    occ[y0:y0 + k, c * k:(c + 1) * k] = True
        occ[:HUD_H // self.cell, :] = True
        self.occ = occ
        ys, xs = np.mgrid[0:h, 0:w]
        self.cell_centres = np.stack([xs * self.cell + 2.0, ys * self.cell + 2.0], -1).reshape(-1, 2)
        self.gate_cells = None
        if lv.gate:
            gr, gc = lv.gate
            y0 = (HUD_H + gr * TILE) // self.cell
            self.gate_cells = (slice(y0, y0 + k), slice(gc * k, (gc + 1) * k))

    # ---------------------------------------------------------- lighting
    def _visibility(self, lx, ly, occ, radius):
        """Line-of-sight from (lx, ly) to every 4 px cell centre (within radius)."""
        h, w = occ.shape
        cc = self.cell_centres
        d = np.hypot(cc[:, 0] - lx, cc[:, 1] - ly)
        vis = np.zeros(len(cc), np.float32)
        near = d < radius
        idx = np.nonzero(near)[0]
        if len(idx) == 0:
            return vis.reshape(h, w), d.reshape(h, w)
        tgt = cc[idx]
        n = 28
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)[None, :]
        # stop short of the target so lit wall faces aren't self-occluded
        stop = np.clip(1.0 - 5.0 / np.maximum(d[idx], 1e-3), 0.0, 1.0)[:, None]
        px = lx + (tgt[:, 0:1] - lx) * t * stop
        py = ly + (tgt[:, 1:2] - ly) * t * stop
        cx = np.clip((px // self.cell).astype(int), 0, w - 1)
        cy = np.clip((py // self.cell).astype(int), 0, h - 1)
        blocked = occ[cy, cx].any(axis=1)
        vis[idx] = (~blocked).astype(np.float32)
        return vis.reshape(h, w), d.reshape(h, w)

    BLEED = 0.3   # light reaching places a wall hides (keeps neighbouring corridors readable)

    def light_map(self, lights, occ):
        """lights: list of (x, y, radius, intensity). Returns per-pixel light in [0, ~1.2]."""
        acc = np.zeros(occ.shape, np.float32)
        for light in lights:
            lx, ly, rad, inten = light[:4]
            los = light[4] if len(light) > 4 else True
            if los:
                vis, d = self._visibility(lx, ly, occ, rad)
                vis = np.maximum(vis, self.BLEED)
            else:
                cc = self.cell_centres
                d = np.hypot(cc[:, 0] - lx, cc[:, 1] - ly).reshape(occ.shape)
                vis = 1.0
            fall = np.clip(1.0 - (d / rad) ** 2, 0.0, 1.0) ** 1.4
            acc += vis * fall * inten
        # smooth the 4 px grid a little, then upsample to pixels
        k = np.array([0.25, 0.5, 0.25], np.float32)
        acc = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, acc)
        acc = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, acc)
        up = np.repeat(np.repeat(acc, self.cell, 0), self.cell, 1)
        return up[:self.H, :self.W]

    def grade(self, rgb, emis, light, ambient):
        th = self.theme
        top = max(th.light_max, ambient + 1e-3)
        L = np.clip(ambient + light * (top - ambient), 0.0, top)
        if self.light_mode == "smooth":
            B = L
        else:
            n = 5
            v = (L - ambient) / max(1e-6, top - ambient) * (n - 1)
            if self.light_mode == "dither":
                h, w = L.shape
                thr = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
                q = np.floor(v + thr)
            else:
                q = np.round(v)
            q = np.clip(q, 0, n - 1)
            B = ambient + q / (n - 1) * (top - ambient)
        mix = np.clip((B - ambient) / max(1e-6, top - ambient), 0, 1)[..., None]
        tint = th.ambient_tint[None, None, :] * (1 - mix) + th.light_tint[None, None, :] * mix
        shadow = np.array(th.rgb("st0"), np.float32)[None, None, :]
        out = rgb.astype(np.float32) * B[..., None] * tint + shadow * np.maximum(1 - B[..., None], 0) * 0.5
        out = np.where(emis[..., None], rgb.astype(np.float32), out)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ---------------------------------------------------------- dynamic drawing
    def render(self, game, extra_ambient=0.0, confetti=None, shake=(0, 0), extra_lights=()):
        th, lv, f = self.theme, self.level, game.frame
        rgb = self.base_rgb.copy()
        emis = self.base_emis.copy()
        occ = self.occ.copy()
        lights = list(extra_lights)

        # sconce flames
        for i, (r, c) in enumerate(self.sconces):
            x, y = self._tile_xy(r, c)
            fr = art.SCONCE_FLAMES[((f // 4) + i * 2) % 3]
            self._paste(rgb, emis, fr, x, y)
            flick = 0.92 + 0.08 * math.sin(f * 0.9 + i * 1.7) + 0.04 * math.sin(f * 2.3 + i)
            lights.append((x + 8, y + 6, 58 * flick, 0.8))

        # gate: bars or daylight
        gr, gc = lv.gate
        gx, gy = self._tile_xy(gr, gc)
        if game.gate == "closed":
            lift = 0
        elif game.gate == "opening":
            lift = int(round(12 * _ease(game.gate_t / game.GATE_OPEN_FRAMES)))
        elif game.gate == "closing":            # slams down behind the explorer
            lift = int(round(12 * (1 - min(1.0, (game.gate_close_t or 0) / 3.0) ** 2)))
        elif game.gate == "shut":
            lift = 0
        else:
            lift = 12
        opening = art.GATE_OPENING
        if game.gate != "closed":
            t = _ease(game.gate_t / game.GATE_OPEN_FRAMES) if game.gate == "opening" else 1.0
            self._daylight(rgb, emis, gx, gy, t)
            lights.append((gx + 8, gy + 18, 30 + 70 * t, 0.9 * t))
            if t > 0.3:
                occ[self.gate_cells] = False
        bars_in_front = game.gate in ("closing", "shut")
        if not bars_in_front:
            self._gate_bars(rgb, gx, gy, lift, opening)

        # gems on the floor
        for i, (r, c) in enumerate(game.gems_left):
            x, y = self._tile_xy(r, c)
            bob = 1 if ((f + i * 11) // 18) % 2 else 0
            self._shadow(rgb, x + 8, y + 13, 4, 1)
            self._paste(rgb, emis, art.GEM, x, y - bob)
            self._sparkle(rgb, emis, x + 6, y + 4 - bob, f + i * 23)
            lights.append((x + 8, y + 8, 18, 0.35))

        # monsters and the explorer, back to front
        hero_y = float(game.px[1])
        mons = sorted(getattr(game, "monsters", ()), key=lambda m: m.y)
        for m in mons:
            if m.y < hero_y:
                self._monster(rgb, emis, m, f)
        if game.exit_t is None or game.exit_t < game.EXIT_FRAMES:
            self._explorer(rgb, emis, game, lights)
        hit = getattr(game, "hit_fx", None)
        for m in mons:
            if m.y >= hero_y:
                self._monster(rgb, emis, m, f)
        if True:
            # the arch stone stays in front of anything reaching into the gate tile
            # (the explorer walks out through the opening, the warden's hood under it)
            stone = ~art.GATE_OPENING
            rgb[gy:gy + TILE, gx:gx + TILE][stone] = self.base_rgb[gy:gy + TILE, gx:gx + TILE][stone]
            emis[gy:gy + TILE, gx:gx + TILE][stone] = self.base_emis[gy:gy + TILE, gx:gx + TILE][stone]
        if bars_in_front:
            self._gate_bars(rgb, gx, gy, lift, opening)
        # the explorer walks out through the arch: nothing is drawn over the lintel
        rgb[:HUD_H] = self.base_rgb[:HUD_H]
        emis[:HUD_H] = self.base_emis[:HUD_H]

        # the hit: a white-hot spark where the monster connected
        if hit is not None and 0 <= f - hit[0] < 9:
            self._hit_spark(rgb, emis, int(hit[1]), int(hit[2]) + HUD_H, f - hit[0])
        # pickup sparkles
        for g in game.flying:
            fr = f - g[2]
            if fr < 8:
                (r, c) = g[0]
                x, y = self._tile_xy(r, c)
                self._burst(rgb, emis, x + 8, y + 8, fr)

        lit = self.grade(rgb, emis, self.light_map(lights, occ), min(1.0, self.ambient + extra_ambient))

        for m in mons:
            if m.dissolve >= 0:
                self._embers(lit, m)
            if m.stars > 0 and m.alpha > 0.35:
                self._stars(lit, m)
        # flying gems and HUD are drawn unlit (they are UI)
        self._hud(lit, game)
        for g in game.flying:
            self._flying_gem(lit, g, f)
        if confetti is not None:
            confetti.draw(lit)
        if game.dead_t is not None:                     # the torch gutters out
            k = max(0.0, 1.0 - game.dead_t / game.DEATH_FRAMES)
            lit = (lit.astype(np.float32) * (0.15 + 0.85 * k)).astype(np.uint8)
        if shake != (0, 0):
            lit = np.roll(lit, shake, axis=(0, 1))
        return lit

    def _hit_spark(self, rgb, emis, x, y, fr):
        cols = [(255, 255, 255), (255, 232, 140), (255, 120, 90)]
        rr = 2 + fr * 1.8
        for k in range(10):
            a = k * math.pi / 5 + 0.2
            for j in (0, 1):
                xx = int(round(x + math.cos(a) * (rr - j * 2)))
                yy = int(round(y + math.sin(a) * (rr - j * 2)))
                if 0 <= yy < rgb.shape[0] and 0 <= xx < rgb.shape[1]:
                    rgb[yy, xx] = cols[min(2, (fr + j) // 3)]
                    emis[yy, xx] = True
        if fr < 3:
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= y + dy < rgb.shape[0] and 0 <= x + dx < rgb.shape[1]:
                    rgb[y + dy, x + dx] = (255, 255, 255)
                    emis[y + dy, x + dx] = True

    def _shadow(self, rgb, cx, cy, rx, ry):
        ys, xs = np.ogrid[-ry:ry + 1, -rx:rx + 1]
        m = (xs / max(rx, 1)) ** 2 + (ys / max(ry, 1)) ** 2 <= 1.0
        y0, x0 = cy - ry, cx - rx
        reg = rgb[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        reg[m[:reg.shape[0], :reg.shape[1]]] = (reg[m[:reg.shape[0], :reg.shape[1]]] * 0.45).astype(np.uint8)

    def _sparkle(self, rgb, emis, x, y, t):
        phase = t % 70
        if phase > 10:
            return
        size = (0, 1, 2, 2, 3, 3, 2, 2, 1, 1, 0)[phase]
        col = np.array(self.theme.rgb("gm4"), np.uint8)
        pts = [(0, 0)]
        for k in range(1, size + 1):
            pts += [(k, 0), (-k, 0), (0, k), (0, -k)]
        for dx, dy in pts:
            xx, yy = x + dx, y + dy
            if 0 <= yy < rgb.shape[0] and 0 <= xx < rgb.shape[1]:
                rgb[yy, xx] = col
                emis[yy, xx] = True

    def _burst(self, rgb, emis, x, y, fr):
        cols = [self.theme.rgb("gm4"), self.theme.rgb("gm3"), self.theme.rgb("fi3")]
        for k in range(8):
            a = k * math.pi / 4 + 0.3
            rr = 3 + fr * 1.6
            xx, yy = int(x + math.cos(a) * rr), int(y + math.sin(a) * rr)
            if 0 <= yy < rgb.shape[0] and 0 <= xx < rgb.shape[1]:
                rgb[yy, xx] = cols[(k + fr) % 3]
                emis[yy, xx] = True

    def _explorer(self, rgb, emis, game, lights):
        d = game.facing
        walking = game.moving is not None
        cycle = (0, 1, 0, 2)
        frame_i = cycle[(game.walk_frames // 4) % 4] if walking else 0
        x = int(game.px[0])
        y = int(game.px[1]) + HUD_H
        if game.exit_t is not None:
            y -= int(round(game.exit_t * EXIT_DRIFT))
        bob = -1 if walking and frame_i != 0 else 0
        alpha = 1.0
        if game.exit_t is not None:
            alpha = max(0.0, 1.0 - game.exit_t / game.EXIT_FRAMES)
        if game.dead_t is not None:
            alpha = max(0.0, 1.0 - game.dead_t / 30.0) * (1.0 if (game.dead_t // 2) % 2 else 0.5)
        visible = not (game.invuln > 0 and game.stun == 0 and (game.invuln // 3) % 2 == 1)
        tint = None
        if game.stun > 0 or (game.dead_t is not None and game.dead_t < 8):
            tint = (255, 255, 255) if game.stun > game.STUN_FRAMES - 3 else (235, 52, 52)
        self._shadow(rgb, x + 8, y + 15, 5, 1)
        spr = art.EXPLORER[d][frame_i]
        if visible:
            if d == "up":   # torch behind/left when walking away: draw torch first
                self._paste(rgb, emis, art.TORCH[d], x, y + bob, alpha)
                self._paste(rgb, emis, spr, x, y + bob, alpha, tint=tint)
            else:
                self._paste(rgb, emis, spr, x, y + bob, alpha, tint=tint)
                self._paste(rgb, emis, art.TORCH[d], x, y + bob, alpha)
        fx, fy = art.FLAME_ANCHOR[d]
        fl = art.HAND_FLAMES[(game.frame // 3) % 3]
        fh = len(fl.rows)
        self._paste(rgb, emis, fl, x + fx - 1, y + bob + fy - fh, alpha)
        flick = 1.0 + 0.05 * math.sin(game.frame * 1.3) + 0.03 * math.sin(game.frame * 3.1)
        lights.append((x + fx, y + fy - 2, 104 * flick * (0.4 + 0.6 * alpha), 1.05))

    def _monster(self, rgb, emis, m, f):
        if m.alpha <= 0.02:
            return
        spr, yoff = monster_sprite(m)
        x, y = int(round(m.x)), int(round(m.y)) + HUD_H
        in_stone = self.level.is_wall(int((m.y + 12) // TILE), int((m.x + 8) // TILE))
        if m.dissolve < 0 and not in_stone:
            self._shadow(rgb, x + 8, y + 15, 6, 1)
        self._paste(rgb, emis, spr, x, y + int(round(yoff)), m.alpha)

    def _stars(self, out, m):
        """Stun stars circling a bonked head, drawn on top (they're a cartoon effect)."""
        spr, yoff = monster_sprite(m)
        x, y = int(round(m.x)), int(round(m.y)) + HUD_H + int(round(yoff))
        for k in range(3):
            a = m.t * 0.3 + k * 2 * math.pi / 3
            sx = int(round(x + 7.5 + math.cos(a) * 8))
            sy = int(round(y - 1 + math.sin(a) * 2.5))
            self._paste(out, None, art.STAR, sx - 1, sy - 1)

    def _embers(self, out, m):
        """Daylight burns the monster away: its own pixels float up and fade."""
        spr, yoff = monster_sprite(m)
        rgba, _ = spr.compile(self.theme)
        ys, xs = np.nonzero(rgba[..., 3])
        if len(xs) == 0:
            return
        x0, y0 = m.x, m.y + HUD_H + yoff
        h, w = out.shape[:2]
        for k in range(0, min(m.dissolve, 30)):
            rng = np.random.default_rng(m.seed * 1000 + k)
            for _ in range(3):
                i = int(rng.integers(len(xs)))
                age = m.dissolve - k
                life = 14 + int(rng.integers(10))
                if age >= life:
                    continue
                px = x0 + xs[i] + rng.uniform(-0.4, 0.4) * age
                py = y0 + ys[i] - age * rng.uniform(0.6, 1.4)
                xi, yi = int(round(px)), int(round(py))
                if 0 <= xi < w and HUD_H <= yi < h:
                    col = rgba[ys[i], xs[i], :3].astype(np.float32)
                    hot = max(0.0, 1.0 - age / life)
                    out[yi, xi] = np.clip(col * (1 - hot) + np.array([255, 244, 214]) * hot, 0, 255).astype(np.uint8)

    def _gate_bars(self, rgb, gx, gy, lift, opening):
        iron = np.array(self.theme.rgb("ir2"), np.uint8)
        iron_d = np.array(self.theme.rgb("ir1"), np.uint8)
        iron_l = np.array(self.theme.rgb("ir3"), np.uint8)
        for yy in range(16):
            sy = yy + lift             # bar pixel that now sits at row yy
            if sy > 15:
                continue
            for xx in art.GATE_BAR_COLS:
                if opening[yy, xx]:
                    rgb[gy + yy, gx + xx] = iron_l if sy % 4 == 0 else iron
            if sy in art.GATE_CROSS_ROWS:
                for xx in range(16):
                    if opening[yy, xx]:
                        rgb[gy + yy, gx + xx] = iron_d
        # spikes at the bottom of the portcullis
        sy = 15 - lift
        if 0 <= sy <= 15:
            for xx in art.GATE_BAR_COLS:
                if opening[sy, xx]:
                    rgb[gy + sy, gx + xx] = iron_l

    def _daylight(self, rgb, emis, gx, gy, t):
        th = self.theme
        lt = [np.array(th.rgb(k), np.float32) for k in ("lt0", "lt1", "lt2")]
        void = np.array(th.rgb("void"), np.float32)
        op = art.GATE_OPENING
        for yy in range(16):
            for xx in range(16):
                if not op[yy, xx]:
                    continue
                # brightest at the centre of the arch, warmer at the edges
                cx = abs(xx - 7.5) / 4.5
                k = max(0.0, 1.0 - cx) * 0.6 + (1 - yy / 16) * 0.4
                col = lt[2] if k > 0.62 else lt[1] if k > 0.35 else lt[0]
                rgb[gy + yy, gx + xx] = (void * (1 - t) + col * t).astype(np.uint8)
                emis[gy + yy, gx + xx] = t > 0.4

    def _hud(self, out, game):
        lost = [f for f, _ in game.hits]
        for i, (x, y) in enumerate(self.heart_xy):
            k = Game.HEARTS - 1 - i                       # hearts are lost right to left
            if k >= len(lost):
                self._paste(out, None, art.HEART_FULL, x, y)
                continue
            t = game.frame - lost[k]
            if t < 6:                                     # flash, swell
                self._paste(out, None, art.HEART_FLASH, x, y - (1 if t < 3 else 0))
            else:
                self._paste(out, None, art.HEART_EMPTY, x, y)
                if t < 26:                                # the two halves tumble away
                    self._heart_halves(out, x, y, t - 6)
        filled = {s for s, _ in game.collected}
        for i, (x, y) in enumerate(self.socket_xy):
            self._paste(out, None, art.SOCKET, x, y)
            if i in filled:
                t = game.frame - dict(game.collected)[i]
                self._paste(out, None, art.GEM_MINI, x + 2, y + 2)
                if t < 10:      # landing flash
                    self._sparkle(out, np.zeros(out.shape[:2], bool), x + 4, y + 3, t)

    def _heart_halves(self, out, x, y, t):
        rgba, _ = art.HEART_FULL.compile(self.theme)
        a = max(0.0, 1.0 - t / 20.0)
        for half, dx in ((slice(0, 5), -1), (slice(5, 9), 1)):
            src = rgba[:, half]
            ox = x + (0 if dx < 0 else 5) + int(round(dx * t * 0.6))
            oy = y + int(round(0.05 * t * t))
            h, w = src.shape[:2]
            for yy in range(h):
                for xx in range(w):
                    if src[yy, xx, 3] and 0 <= oy + yy < out.shape[0] and 0 <= ox + xx < out.shape[1]:
                        out[oy + yy, ox + xx] = (src[yy, xx, :3] * a + out[oy + yy, ox + xx] * (1 - a)).astype(np.uint8)

    def _flying_gem(self, out, g, f):
        (r, c), socket, f0 = g
        t = (f - f0) / Game.GEM_FLY_FRAMES
        sx, sy = c * TILE + 4, HUD_H + r * TILE + 4
        tx, ty = self.socket_xy[socket][0] + 2, self.socket_xy[socket][1] + 2
        e = _ease(t)
        x = sx + (tx - sx) * e
        y = sy + (ty - sy) * e - math.sin(math.pi * t) * 18      # arc upwards
        self._paste(out, None, art.GEM_MINI, int(round(x)), int(round(y)))


def _ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Session:
    """Game + renderer + celebration, driven by a per-frame held-direction sequence.

    Iterating yields native RGB frames, one per game step. After iteration,
    `events` holds (frame, sound) pairs for sfx.mix_events, including the win fanfare.
    """

    # the celebration starts when the encounter says so (after the portcullis slams on the
    # warden; 6 frames into the exit without monsters) and runs FLOOD_FRAMES

    def __init__(self, level, held, theme="crypt", light="dither", ambient=None, monsters=True):
        self.level = level
        self.held = list(held)
        self.game = Game(level)
        self.rend = Renderer(level, theme, light, ambient=ambient)
        self.encounter = encounter_for(level, monsters)
        self.events = []
        self.won_at = None

    def __iter__(self):
        g, rend = self.game, self.rend
        confetti, t_cel = None, 0
        i = 0
        st = self.encounter
        while True:
            held = self.held[i] if i < len(self.held) else None
            g.step(held)
            st.step(g)
            extra, shake, flood = 0.0, (0, 0), ()
            if g.gate == "opening":
                shake = (0, (1 if (g.gate_t // 2) % 2 else -1) if g.gate_t < 20 else 0)
            if st.shake != (0, 0):
                shake = st.shake
            if st.celebrate_ok(g):
                gr, gc = self.level.gate
                if confetti is None:
                    confetti = Confetti(rend.theme, (gc * TILE + 8, HUD_H + gr * TILE + 14))
                    self.won_at = g.frame
                    g.events.append((g.frame, "win"))
                confetti.step()
                t_cel += 1
                # warm daylight floods in from the gate (no line-of-sight limit: it fills the
                # room) and burns away the monsters it reaches
                rad = flood_radius(t_cel)
                flood = [(gc * TILE + 8, HUD_H + gr * TILE + 12, rad, 1.1, False)]
                st.flood(g, (gc * TILE + 8, gr * TILE + 12), rad)
                extra = min(0.12, t_cel / 300)
            yield rend.render(g, extra_ambient=extra, confetti=confetti, shake=shake,
                              extra_lights=flood)
            i += 1
            if t_cel >= FLOOD_FRAMES:
                break
            if g.dead_t is not None and g.dead_t >= g.DEATH_FRAMES:
                break
            if i > len(self.held) + 600:      # safety: route never finished
                break
        self.events = list(g.events)

    @property
    def frames(self):
        return self.game.frame


class Confetti:
    """Celebration burst from the gate: gem-coloured and gold pixels with gravity."""

    def __init__(self, theme, origin, n=90, seed=3):
        rng = np.random.default_rng(seed)
        self.p = np.zeros((n, 2), np.float32) + origin
        ang = rng.uniform(-math.pi * 0.95, -math.pi * 0.05, n)
        sp = rng.uniform(1.2, 3.6, n)
        self.v = np.stack([np.cos(ang) * sp, np.sin(ang) * sp], -1).astype(np.float32)
        keys = ["gm2", "gm3", "gm4", "gd2", "gd3", "fi3"]
        self.col = np.array([theme.rgb(keys[i % len(keys)]) for i in range(n)], np.uint8)
        self.life = rng.integers(40, 80, n)
        self.t = 0

    def step(self):
        self.t += 1
        self.p += self.v
        self.v[:, 1] += 0.12
        self.v *= 0.985

    def draw(self, out):
        h, w = out.shape[:2]
        alive = self.t < self.life
        for (x, y), c in zip(self.p[alive], self.col[alive]):
            xi, yi = int(x), int(y)
            if 0 <= xi < w and 0 <= yi < h:
                out[yi, xi] = c
