"""Monsters that hunt the explorer for real.

Each frame they look at where the explorer is and act on simple, readable rules, and
their attacks really cost hearts:

  slime   wakes when the explorer starts moving nearby (or takes a gem), then hops after
          it along the corridors (shortest path to its tile). It is a little faster than
          the explorer on a straight but loses time skidding round corners. When the
          explorer is in line and close, it crouches and lunges. A lunge that misses
          splats into the wall or floor and leaves it recovering; one that connects
          costs a heart, and the slime gloats for a moment.
  warden  a hooded shadow asleep in a niche in the wall. Taking the gem it guards wakes
          it; it rises out of the stone and drifts straight at the explorer, through
          walls, at less than half its speed. Up close it rears up (a clear tell) and
          swipes at where the explorer was when it began, so moving on dodges it and
          walking into it doesn't.

Both are stopped by iron (the portcullis slams in their faces) and burnt by daylight.

The explorer survives by moving well: turning corners as lunges come, and running past
the warden while it winds up.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import art
from .art import TILE
from .level import DIRS

EXIT_DRIFT = 0.9        # px per frame the explorer drifts up into the light while exiting

# hitboxes in a sprite's 16x16 tile box (x0, y0, x1, y1): a little smaller than the art
HERO_HIT = (4, 3, 12, 16)
SLIME_HIT = (3, 8, 13, 16)
WRAITH_HIT = (3, -1, 13, 13)


@dataclass
class Monster:
    kind: str                   # "slime" | "warden"
    x: float                    # maze px, top-left of its 16x16 tile box
    y: float
    pose: str = "idle"
    alpha: float = 1.0
    t: int = 0                  # animation clock (frames)
    pose_t: int = 0             # frames in the current pose
    dy: float = 0.0             # extra draw offset (hops, rising)
    stars: int = 0              # frames of stun stars left
    dissolve: int = -1          # frames into dissolving (-1: not dissolving)
    seed: int = 0
    state: str = ""
    state_t: int = 0
    facing: str = "down"
    path: list = field(default_factory=list)
    memo: dict = field(default_factory=dict)

    @property
    def cx(self):
        return self.x + 8.0

    @property
    def cy(self):
        return self.y + 8.0

    def set_pose(self, pose):
        if pose != self.pose:
            self.pose, self.pose_t = pose, 0

    def go(self, state):
        self.state, self.state_t = state, 0


# ------------------------------------------------------------------ sprites and boxes
def monster_sprite(m):
    """(sprite, y offset) that the renderer draws for this monster right now."""
    if m.kind == "slime":
        if m.dissolve >= 0 or m.pose in ("splat", "bonk"):
            return art.SLIME["splat"][0], m.dy
        if m.pose == "crouch":
            return art.SLIME["crouch"][0], m.dy
        if m.pose == "lunge":
            return art.SLIME["lunge"][0], m.dy
        if m.pose == "gloat":
            return art.SLIME["gloat"][(m.t // 6) % 2], m.dy
        if m.pose == "move":
            return art.SLIME["hop"][(m.t // 4) % 2], m.dy
        if m.pose == "alert":
            return art.SLIME["alert"][0], m.dy
        if m.pose == "sleep":                       # eyes shut, slow breathing
            return art.SLIME["blink"][(m.t // 30) % 2], m.dy
        blink = (m.t + m.seed * 37) % 96 < 5
        return art.SLIME["blink" if blink else "idle"][(m.t // 14) % 2], m.dy
    breathe = 1 if (m.t // 24) % 2 else 0
    if m.pose in ("sleep", "peek"):
        return art.WARDEN[m.pose][0], -4 + breathe + m.dy
    if m.pose in ("windup", "lunge", "dazed"):
        return art.WARDEN[m.pose][0], -4 + m.dy
    return art.WARDEN["float"][(m.t // 8) % 2], -4 + int(round(math.sin(m.t * 0.21))) + m.dy


_BOX = {}


def opaque_box(spr):
    key = id(spr)
    if key not in _BOX:
        xs = [x for r in spr.rows for x, ch in enumerate(r) if ch != "."]
        ys = [y for y, r in enumerate(spr.rows) if any(ch != "." for ch in r)]
        _BOX[key] = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
    return _BOX[key]


def hero_xy(game):
    hx, hy = float(game.px[0]), float(game.px[1])
    if game.exit_t is not None:
        hy -= game.exit_t * EXIT_DRIFT
    return hx, hy


def hero_hitbox(game):
    hx, hy = hero_xy(game)
    x0, y0, x1, y1 = HERO_HIT
    return (hx + x0, hy + y0, hx + x1, hy + y1)


def monster_hitbox(m):
    x0, y0, x1, y1 = SLIME_HIT if m.kind == "slime" else WRAITH_HIT
    return (m.x + x0, m.y + y0, m.x + x1, m.y + y1)


def box_gap(a, b):
    """Empty pixels between two boxes along the separating axis (< 0: overlapping)."""
    return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])


def _centre(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


# pixel-accurate distance (for the stats: how close it looked)
_PTS = {}


def _points(spr):
    key = id(spr)
    if key not in _PTS:
        _PTS[key] = np.array([(x, y) for y, r in enumerate(spr.rows) for x, ch in enumerate(r) if ch != "."],
                             np.float32)
    return _PTS[key]


def _hero_points():
    out = {}
    for d in art.EXPLORER:
        pts = [_points(s) for s in art.EXPLORER[d]]
        p = np.concatenate(pts)
        out[d] = np.unique(np.concatenate([p, p - np.array([0, 1], np.float32)]), axis=0)
    return out


HERO_POINTS = _hero_points()


def pixel_gap(m, game):
    """Empty pixels between the monster's and the explorer's body pixels (Chebyshev)."""
    spr, yoff = monster_sprite(m)
    a = _points(spr) + np.array([round(m.x), round(m.y + yoff)], np.float32)
    hx, hy = hero_xy(game)
    b = HERO_POINTS[game.facing] + np.array([round(hx), round(hy)], np.float32)
    return float(np.abs(a[:, None, :] - b[None, :, :]).max(-1).min()) - 1.0


# ------------------------------------------------------------------ grid movement
def _tile_px(t):
    return float(t[1] * TILE), float(t[0] * TILE)


def bfs(level, start, goal, passable=None):
    """Shortest floor path from start (excluded) to goal, or None."""
    ok = passable or (lambda t: not level.is_wall(*t))
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            path = []
            while cur != start:
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for dr, dc in DIRS.values():
            n = (cur[0] + dr, cur[1] + dc)
            if n in prev or not ok(n):
                continue
            prev[n] = cur
            q.append(n)
    return None


def path_from(level, m, goal, gate_open=False):
    """Tile path from the monster's continuous position (it may be between two tiles)."""
    fr, fc = m.y / TILE, m.x / TILE
    cands = {(math.floor(fr + 1e-6), math.floor(fc + 1e-6)), (math.ceil(fr - 1e-6), math.ceil(fc - 1e-6))}
    passable = None
    if gate_open:
        passable = lambda t: t == level.gate or not level.is_wall(*t)
    best = None
    for t in cands:
        if level.is_wall(*t) and not (gate_open and t == level.gate):
            continue
        p = [] if t == goal else bfs(level, t, goal, passable)
        if p is None:
            continue
        tx, ty = _tile_px(t)
        cost = abs(tx - m.x) + abs(ty - m.y) + TILE * len(p)
        if best is None or cost < best[0]:
            best = (cost, [t] + p)
    return best[1] if best else []


def _dir_of(dx, dy):
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def path_len(level, a, b):
    p = bfs(level, a, b)
    return 0 if a == b else (len(p) if p is not None else 99)


# ------------------------------------------------------------------ the monsters' brains
class Slime:
    CHASE = 2.3             # px/frame (the explorer walks 2.0)
    TURN = 3                # frames lost skidding round a corner
    NOTICE = 6              # tiles (path distance) within which it hears the explorer move
    ALERT = 10              # frames of "!" before the chase
    RANGE = 18              # px (hitbox gap, in line) at which it lunges
    CROUCH = 3              # telegraph frames before a lunge
    LUNGE_SPEED, LUNGE_FRAMES = 5.0, 6
    RECOVER = 14            # frames after a miss
    GLOAT = 30              # frames after landing a hit
    PATROL = 0.5            # px/frame while unaware
    SPRING, SPRING_FRAMES = 3.2, 12     # the first hops after waking

    def __init__(self, enc, start, patrol=None):
        self.enc, self.level = enc, enc.level
        self.m = Monster("slime", *_tile_px(start), seed=1)
        self.m.go("patrol" if patrol else "idle")
        self.patrol = [start, patrol] if patrol else None
        self.m.memo["leg"] = 1

    # -- helpers
    def _move_path(self, speed):
        """Advance along m.path; skid (lose TURN frames) when the direction changes."""
        m = self.m
        moved = 0.0
        while moved < speed - 1e-9 and m.path:
            tx, ty = _tile_px(m.path[0])
            dx, dy = tx - m.x, ty - m.y
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                m.x, m.y = tx, ty
                m.path.pop(0)
                continue
            d = _dir_of(dx, dy)
            if d != m.facing:
                turning = DIRS[d] != tuple(-v for v in DIRS[m.facing])
                m.facing = d
                if turning and moved == 0.0 and m.memo.get("skid", 0) == 0:
                    m.memo["skid"] = self.TURN
            if m.memo.get("skid", 0) > 0:
                m.memo["skid"] -= 1
                return moved
            s = min(speed - moved, abs(dx) + abs(dy))
            if abs(dx) > 1e-6:
                m.x += math.copysign(min(s, abs(dx)), dx)
            else:
                m.y += math.copysign(min(s, abs(dy)), dy)
            moved += s
        return moved

    def _in_line(self, game):
        """Gap (px) to the explorer if it is straight ahead in the facing direction with no
        wall between, else None."""
        m = self.m
        a, b = monster_hitbox(m), hero_hitbox(game)
        dr, dc = DIRS[m.facing]
        if dc:
            if min(a[3], b[3]) - max(a[1], b[1]) < 4:      # not overlapping vertically
                return None
            gap = (b[0] - a[2]) if dc > 0 else (a[0] - b[2])
        else:
            if min(a[2], b[2]) - max(a[0], b[0]) < 4:
                return None
            gap = (b[1] - a[3]) if dr > 0 else (a[1] - b[3])
        if gap < -6:
            return None
        # clear line of floor between the two
        r0, c0 = int(round(m.y / TILE)), int(round(m.x / TILE))
        hr, hc = game.tile
        steps = abs(hr - r0) + abs(hc - c0)
        for k in range(1, steps):
            if self.level.is_wall(r0 + dr * k, c0 + dc * k):
                return None
        return gap

    def _lunge_blocked(self, nx, ny, game):
        """Would the slime's leading edge enter a wall (the gate counts as open while the
        explorer walks through it)?"""
        m = self.m
        dr, dc = DIRS[m.facing]
        probe = (ny + 8 + dr * 8.01, nx + 8 + dc * 8.01)
        r, c = int(probe[0] // TILE), int(probe[1] // TILE)
        if (r, c) == self.level.gate:
            return game.gate not in ("open",)
        return self.level.is_wall(r, c)

    # -- per frame
    def step(self, game):
        m = self.m
        st = m.state
        enc = self.enc
        if m.dissolve >= 0 or st == "bonked":
            if st == "bonked":
                m.set_pose("bonk")
            return
        hero = game.tile
        if st in ("idle", "patrol"):
            m.set_pose("sleep" if st == "idle" else "idle")
            if st == "patrol":
                tgt = self.patrol[m.memo["leg"]]
                if not m.path:
                    m.path = path_from(self.level, m, tgt)
                if self._move_path(self.PATROL) == 0.0 and not m.path:
                    m.memo["leg"] ^= 1
                m.set_pose("move" if m.path else "idle")
            if m.t % 90 == 12:
                enc.emit(game, "blub")
            heard = game.moving is not None and path_len(self.level, self._tile(), hero) <= self.NOTICE
            if heard or game.collected or game.flying:
                m.go("alert")
                m.path = []
                m.facing = _dir_of(game.px[0] - m.x, game.px[1] - m.y)
                enc.emit(game, "squelch")
                enc.beat(game, "slime spots the explorer")
        elif st == "alert":
            m.set_pose("alert")
            m.dy = -3.0 * math.sin(math.pi * min(1.0, m.state_t / 6.0)) if m.state_t < 6 else 0.0
            if m.state_t >= self.ALERT:
                m.dy = 0.0
                m.go("chase")
                m.memo["spring"] = self.SPRING_FRAMES
        elif st == "done":
            m.set_pose("idle")
        elif st == "chase":
            if game.exit_t is not None and game.gate in ("closing", "shut"):
                m.go("done")
                return
            gap = self._in_line(game)
            if gap is not None and gap <= self.RANGE and game.dead_t is None and game.invuln == 0:
                m.go("crouch")
                m.set_pose("crouch")
                enc.emit(game, "crouch")
                return
            m.path = path_from(self.level, m, hero, game.gate == "open")
            speed = self.CHASE
            if m.memo.get("spring", 0) > 0:          # springs after the explorer on waking
                m.memo["spring"] -= 1
                speed = self.SPRING
            if game.invuln > 0:                       # can't hurt it now: presses close, no overlap
                gap = box_gap(monster_hitbox(m), hero_hitbox(game))
                speed = min(speed, max(0.0, gap - 2.0))
            moved = self._move_path(speed)
            m.set_pose("move" if moved > 0 or m.memo.get("skid", 0) else "idle")
            if moved > 0 and int(m.t) % 16 == 0:
                enc.emit(game, "hop")
        elif st == "crouch":
            m.set_pose("crouch")
            if m.state_t >= self.CROUCH:
                m.go("lunge")
                m.memo["lunge"] = enc.attack(game, "slime", m.facing)
                enc.emit(game, "lunge")
        elif st == "lunge":
            m.set_pose("lunge")
            dr, dc = DIRS[m.facing]
            nx, ny = m.x + dc * self.LUNGE_SPEED, m.y + dr * self.LUNGE_SPEED
            if self._lunge_blocked(nx, ny, game):
                # snap to the tile boundary and splat
                if dc:
                    m.x = round(m.x / TILE) * TILE if dc > 0 else math.floor(m.x / TILE + 1e-6) * TILE
                else:
                    m.y = round(m.y / TILE) * TILE if dr > 0 else math.floor(m.y / TILE + 1e-6) * TILE
                enc.emit(game, "splat")
                enc.resolve(game, m.memo.pop("lunge"), "miss", wall=True)
                m.go("recover")
                m.set_pose("splat")
                return
            m.x, m.y = nx, ny
            if enc.touch(game, m):
                enc.resolve(game, m.memo.pop("lunge"), "hit")
                m.go("gloat")
                return
            if m.state_t >= self.LUNGE_FRAMES:
                enc.resolve(game, m.memo.pop("lunge"), "miss")
                m.go("recover")
                m.set_pose("splat")
        elif st == "recover":
            m.set_pose("splat" if m.state_t < self.RECOVER - 4 else "idle")
            if m.state_t >= self.RECOVER:
                m.go("chase")
        elif st == "gloat":
            m.set_pose("gloat")
            m.dy = -2.0 * abs(math.sin(m.state_t * 0.5)) if m.state_t < 16 else 0.0
            if m.state_t >= self.GLOAT:
                m.dy = 0.0
                m.go("chase")

    def _tile(self):
        m = self.m
        return (int(round(m.y / TILE)), int(round(m.x / TILE)))


class Warden:
    SPEED = 0.8             # px/frame, straight through walls
    WOBBLE = 0.35
    WAKE = 14               # eyes open, shiver
    RISE = 10
    RANGE = 12              # px (hitbox gap) at which it winds up
    WINDUP = 7
    AIM_LAG = 7             # it swipes at where the explorer was this many frames ago
    SWIPE_SPEED, SWIPE_FRAMES = 3.6, 7
    RECOVER = 22

    def __init__(self, enc, start, wake_gem):
        self.enc, self.level = enc, enc.level
        x, y = _tile_px(start)
        self.m = Monster("warden", x, y, pose="sleep", seed=2)
        self.m.go("sleep")
        self.wake_gem = wake_gem
        self.trail = deque(maxlen=16)       # recent explorer centres (for the aim)

    def _clamp(self):
        m, lv = self.m, self.level
        m.x = min(max(m.x, 4.0), (lv.w - 1) * TILE - 12.0)
        m.y = min(max(m.y, TILE - 2.0), (lv.h - 1) * TILE - 10.0)

    def step(self, game):
        m = self.m
        st = m.state
        enc = self.enc
        self.trail.append(_centre(hero_hitbox(game)))
        if m.dissolve >= 0 or st == "repelled":
            if st == "repelled":
                m.set_pose("dazed")
                m.y = min(m.y + 0.6, m.memo.get("repel_y", m.y))
            return
        if st == "sleep":
            m.set_pose("sleep")
            if m.t % 78 == 50:
                enc.emit(game, "snore")
            taken = self.wake_gem is not None and self.wake_gem not in game.gems_left
            if taken:
                m.go("wake")
                m.set_pose("peek")
                enc.emit(game, "growl")
                enc.beat(game, "warden wakes")
                enc.heartbeat_from(game)
        elif st == "wake":
            m.set_pose("peek")
            if m.state_t >= self.WAKE:
                m.go("rise")
        elif st == "rise":
            m.set_pose("float")
            m.dy = 4.0 * max(0.0, 1.0 - m.state_t / self.RISE)
            if m.state_t >= self.RISE:
                m.dy = 0.0
                m.go("hunt")
        elif st == "hunt":
            m.set_pose("float")
            if game.exit_t is not None and game.gate in ("closing", "shut"):
                m.go("idle")
                return
            hb, mb = hero_hitbox(game), monster_hitbox(m)
            if box_gap(mb, hb) <= self.RANGE and game.dead_t is None and game.invuln == 0:
                m.go("windup")
                enc.emit(game, "screech")
                return
            self._drift(game, self.SPEED)
        elif st == "windup":
            m.set_pose("windup")
            if m.state_t >= self.WINDUP:
                hc = self.trail[max(0, len(self.trail) - 1 - self.AIM_LAG)]
                mc = _centre(monster_hitbox(m))
                d = math.hypot(hc[0] - mc[0], hc[1] - mc[1]) or 1.0
                m.memo["v"] = ((hc[0] - mc[0]) / d * self.SWIPE_SPEED, (hc[1] - mc[1]) / d * self.SWIPE_SPEED)
                m.memo["swipe"] = enc.attack(game, "warden", None)
                m.go("swipe")
        elif st == "swipe":
            m.set_pose("lunge")
            vx, vy = m.memo["v"]
            m.x += vx
            m.y += vy
            self._clamp()
            if enc.touch(game, m):
                enc.resolve(game, m.memo.pop("swipe"), "hit")
                m.go("recover")
                return
            if m.state_t >= self.SWIPE_FRAMES:
                enc.resolve(game, m.memo.pop("swipe"), "miss")
                m.go("recover")
        elif st == "recover":
            m.set_pose("float")
            self._drift(game, self.SPEED * 0.35)
            if m.state_t >= self.RECOVER:
                m.go("hunt")
        elif st == "idle":
            m.set_pose("float")

    def _drift(self, game, speed):
        m = self.m
        hc, mc = _centre(hero_hitbox(game)), _centre(monster_hitbox(m))
        dx, dy = hc[0] - mc[0], hc[1] - mc[1]
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        w = self.WOBBLE * math.sin(m.t * 0.13)
        m.x += ux * speed - uy * w
        m.y += uy * speed + ux * w
        self._clamp()

    def in_wall(self):
        m = self.m
        return self.level.is_wall(int((m.y + 8) // TILE), int((m.x + 8) // TILE))


# ------------------------------------------------------------------ encounter
class Encounter:
    """The monsters of a level, stepped after the explorer each frame."""

    SLAM_AT = 10                          # exit frame the portcullis starts to drop

    def __init__(self, level, monsters=True):
        self.level = level
        self.brains = []
        if monsters and getattr(level, "slime", None):
            self.brains.append(Slime(self, level.slime, getattr(level, "slime_patrol", None)))
        if monsters and getattr(level, "wraith", None):
            self.brains.append(Warden(self, level.wraith, getattr(level, "wraith_gem", None)))
        self.monsters = [b.m for b in self.brains]
        self.shake = (0, 0)
        self.heart = None
        self.bonk_at = None
        self.gate_close_t = None
        self.hit_t = None
        self.stats = {"beats": [], "attacks": [], "hits": [], "gaps": [], "frames": []}

    # -- bookkeeping used by the brains
    def emit(self, game, name):
        game.events.append((game.frame, name))

    def beat(self, game, name):
        self.stats["beats"].append((game.frame, name))

    def attack(self, game, kind, facing):
        a = {"kind": kind, "frame": game.frame, "min_gap": 99.0, "outcome": None}
        self.stats["attacks"].append(a)
        return a

    def resolve(self, game, a, outcome, wall=False):
        if outcome == "miss" and a["min_gap"] >= 98:
            outcome = "blocked"                       # e.g. lunged into the shutting gate
        a["outcome"] = outcome
        a["end"] = game.frame
        a["wall"] = wall
        if outcome == "miss":
            self.beat(game, f"{a['kind']} misses by {a['min_gap']:.0f} px")

    def touch(self, game, m):
        """Contact: a lunge or swipe that reaches the explorer's body hurts it."""
        g = box_gap(monster_hitbox(m), hero_hitbox(game))
        for a in self.stats["attacks"]:
            if a["outcome"] is None and a["kind"] == m.kind:
                a["min_gap"] = min(a["min_gap"], g)
        if g < 0 and game.hurt(m.kind):
            self.stats["hits"].append((game.frame, m.kind))
            self.beat(game, f"{m.kind} hits the explorer")
            hc, mc = _centre(hero_hitbox(game)), _centre(monster_hitbox(m))
            game.hit_fx = (game.frame, (hc[0] + mc[0]) / 2, (hc[1] + mc[1]) / 2)
            self.hit_t = 0
            return True
        return False

    def heartbeat_from(self, game):
        if self.heart is None:
            self.heart = [game.frame, game.frame + 6]

    # -- per frame
    def step(self, game):
        game.monsters = self.monsters
        for b in self.brains:
            b.step(game)
        self._step_gate(game)
        self._step_heart(game)
        hb = hero_hitbox(game)
        gaps = {}
        for b in self.brains:
            m = b.m
            m.t += 1
            m.pose_t += 1
            m.state_t += 1
            if m.stars > 0:
                m.stars -= 1
            if m.dissolve >= 0:
                m.dissolve += 1
                m.alpha = max(0.0, 1.0 - m.dissolve / 26.0)
                continue
            if isinstance(b, Warden):
                if m.state in ("sleep", "wake"):
                    target = 0.9                       # asleep in its niche: easy to spot
                else:
                    target = 0.62 if b.in_wall() else 1.0
                m.alpha += (target - m.alpha) * 0.25
            gaps[m.kind] = box_gap(monster_hitbox(m), hb)
        self.stats["gaps"].append(gaps)
        self.stats["frames"].append({b.m.kind: (round(b.m.x, 1), round(b.m.y, 1), b.m.pose)
                                     for b in self.brains if b.m.dissolve < 0})
        if self.hit_t is not None:                     # the hit jolts the screen
            if self.hit_t < 7 and self.shake == (0, 0):
                k = 2 if self.hit_t < 4 else 1
                self.shake = ((k if self.hit_t % 2 else -k), (-k if self.hit_t % 2 else k))
            self.hit_t += 1
            if self.hit_t >= 7:
                self.hit_t = None

    def _step_gate(self, game):
        self.shake = (0, 0)
        if game.exit_t is not None and game.exit_t >= self.SLAM_AT and game.gate == "open":
            game.gate = "closing"
            self.gate_close_t = 0
            self.emit(game, "slam")
            self.heart = None
            self.beat(game, "portcullis slams")
        elif game.gate == "closing":
            self.gate_close_t += 1
            if self.gate_close_t >= 3:
                game.gate = "shut"
                self._iron(game)
        elif self.gate_close_t is not None:
            self.gate_close_t += 1
        if self.gate_close_t is not None and self.gate_close_t < 7:
            self.shake = (0, 2 if self.gate_close_t % 2 else -2)
        game.gate_close_t = self.gate_close_t

    def _iron(self, game):
        """The portcullis is down: anything right under it gets bonked back."""
        gr, gc = self.level.gate
        gx, gy = _tile_px((gr, gc))
        for b in self.brains:
            m = b.m
            if m.dissolve >= 0:
                continue
            near = abs(m.x - gx) < 14 and m.y < gy + TILE + 14
            if near:
                if m.kind == "slime":
                    m.go("bonked")
                    m.y = max(m.y, gy + TILE + 2.0)
                    m.x = gx
                else:
                    m.go("repelled")
                    m.memo["repel_y"] = m.y + 6
                m.stars = 60
                self.bonk_at = game.frame
                self.emit(game, "bonk")
                self.beat(game, f"portcullis slams on the {m.kind}")

    def _step_heart(self, game):
        """Heartbeat once the warden is up: speeds up as monsters get close."""
        if not self.heart:
            return
        start, nxt = self.heart
        if game.frame >= nxt:
            self.emit(game, "heartbeat")
            hb = hero_hitbox(game)
            near = min([box_gap(monster_hitbox(b.m), hb) for b in self.brains if b.m.dissolve < 0] or [99])
            k = min(1.0, max(0.0, (64 - near) / 56.0))
            self.heart[1] = game.frame + int(round(24 - 12 * k))

    def celebrate_ok(self, game):
        if game.exit_t is None:
            return False
        if self.bonk_at is not None:
            return game.frame - self.bonk_at >= 8
        return game.exit_t >= 24

    def flood(self, game, origin, radius):
        ox, oy = origin
        for b in self.brains:
            m = b.m
            if m.dissolve < 0 and math.hypot(m.cx - ox, m.cy - oy) < radius:
                m.dissolve = 0
                self.emit(game, "sizzle")
                self.beat(game, f"{m.kind} dissolves in daylight")


def encounter_for(level, monsters=True):
    """The level's encounter (its monsters and the celebration timing), for the renderer."""
    return Encounter(level, monsters)


FLOOD_FRAMES = 75


def flood_radius(t_cel):
    return 40 + 6.5 * t_cel


def run_logic(level, held, monsters=True, tail=600):
    """Headless game + monsters (no rendering), same order as dungeon.Session."""
    from .engine import Game
    g = Game(level)
    s = encounter_for(level, monsters)
    t_cel = 0
    gr, gc = level.gate
    for i in range(len(held) + tail):
        g.step(held[i] if i < len(held) else None)
        s.step(g)
        if g.dead_t is not None and g.dead_t >= g.DEATH_FRAMES:
            break
        if s.celebrate_ok(g):
            t_cel += 1
            s.flood(g, (gc * TILE + 8, gr * TILE + 12), flood_radius(t_cel))
            if t_cel >= FLOOD_FRAMES:
                break
    return g, s


Wraith = Warden      # earlier name
