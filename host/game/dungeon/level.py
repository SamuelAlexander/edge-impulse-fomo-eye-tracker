"""Dungeon level data and the route solver.

Movement in the game is "hold to walk": the explorer keeps walking while a direction is
held and stops at a wall. A route in which every move ends against a wall is forgiving
for gaze control: holding a direction a little too long is harmless.
The solver finds the shortest such route that collects every gem and then exits
through the gate (which only opens once all gems are collected).
"""

from collections import deque
from dataclasses import dataclass, field

DIRS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


@dataclass
class Level:
    rows: list                      # '#' wall, '.' floor, 'G' gem, 'S' start, 'X' gate (outer wall)
                                    # monsters: 'm' slime (floor), 'w' the warden asleep in a
                                    # wall (it drifts through walls once awake)
    sconces: list = field(default_factory=list)   # (r, c) wall-face tiles with a torch
    banners: list = field(default_factory=list)   # (r, c) wall-face tiles with a banner
    route: list = None              # designed route: the direction of each wall-to-wall run
    slime_patrol: tuple = None      # the slime paces between its spawn and this tile
    wraith_gem: tuple = None        # taking this gem wakes the warden (default: nearest)

    def __post_init__(self):
        self.h, self.w = len(self.rows), len(self.rows[0])
        assert all(len(r) == self.w for r in self.rows), "ragged level"
        self.gems, self.start, self.gate = [], None, None
        self.slime = self.wraith = None
        for r, row in enumerate(self.rows):
            for c, ch in enumerate(row):
                if ch == "G":
                    self.gems.append((r, c))
                elif ch == "S":
                    self.start = (r, c)
                elif ch == "X":
                    self.gate = (r, c)
                elif ch == "m":
                    self.slime = (r, c)
                elif ch in "Ww":
                    self.wraith = (r, c)
        assert self.start and self.gate, "level needs S and X"
        if self.wraith and self.wraith_gem is None and self.gems:
            self.wraith_gem = min(self.gems, key=lambda g: abs(g[0] - self.wraith[0]) + abs(g[1] - self.wraith[1]))
        if not self.sconces:
            self.sconces = auto_sconces(self)
        if not self.banners:
            self.banners = auto_banners(self)

    def carpet(self, max_len=4):
        """Floor tiles of the straight approach below the gate (stops before a gem)."""
        gr, gc = self.gate
        tiles = []
        r = gr + 1
        while len(tiles) < max_len and self.is_floor(r, gc) and (r, gc) not in self.gems:
            tiles.append((r, gc))
            r += 1
        return tiles

    def is_wall(self, r, c):
        if not (0 <= r < self.h and 0 <= c < self.w):
            return True
        return self.rows[r][c] in "#Xw"

    def is_floor(self, r, c):
        return not self.is_wall(r, c)


def auto_sconces(level, extra=2):
    """Wall torches: two flanking the gate on the back wall, plus `extra` spread over
    interior wall faces (a wall tile with floor directly south), far from each other."""
    gr, gc = level.gate
    faces = [(r, c) for r in range(level.h) for c in range(level.w)
             if level.rows[r][c] == "#" and level.is_floor(r + 1, c)]
    picks = [p for p in ((gr, gc - 2), (gr, gc + 2)) if p in faces]
    if getattr(level, "sconce_pool", None):
        pool = [p for p in level.sconce_pool if p in faces]
        return picks + pool[:extra]
    pool = [p for p in faces if p[0] >= 3]
    for _ in range(extra):
        if not pool:
            break
        best = max(pool, key=lambda p: min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for q in picks + [level.gate]))
        picks.append(best)
        pool.remove(best)
    return picks


def auto_banners(level, n=2):
    """Banners on wall faces without a torch, spread away from torches and the gate."""
    faces = [(r, c) for r in range(level.h) for c in range(level.w)
             if level.rows[r][c] == "#" and level.is_floor(r + 1, c)
             and (r, c) not in level.sconces]
    taken = list(level.sconces) + [level.gate]
    picks = []
    for _ in range(n):
        pool = [p for p in faces if p not in picks and p[0] >= 1]
        if not pool:
            break
        best = max(pool, key=lambda p: min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for q in taken + picks))
        picks.append(best)
    return picks


def slide(level, pos, d, gate_open=False):
    """Walk from pos in direction d until the next tile is a wall. Returns the path
    (list of tiles entered) and whether it walked into the open gate."""
    dr, dc = DIRS[d]
    r, c = pos
    path = []
    while True:
        nr, nc = r + dr, c + dc
        if (nr, nc) == level.gate and gate_open:
            path.append((nr, nc))
            return path, True
        if level.is_wall(nr, nc):
            return path, False
        r, c = nr, nc
        path.append((r, c))


def solve(level, max_moves=40):
    """Shortest wall-to-wall route collecting all gems, then exiting through the gate.
    Returns a list of (direction, path) or None."""
    gem_index = {g: i for i, g in enumerate(level.gems)}
    full = (1 << len(level.gems)) - 1
    start = (level.start, 0)
    prev = {start: None}
    q = deque([start])
    while q:
        pos, mask = q.popleft()
        for d in DIRS:
            path, exited = slide(level, pos, d, gate_open=(mask == full))
            if not path:
                continue
            if exited:
                moves = [(d, path)]
                state = (pos, mask)
                while prev[state] is not None:
                    pstate, pd, ppath = prev[state]
                    moves.append((pd, ppath))
                    state = pstate
                return moves[::-1]
            m = mask
            for t in path:
                if t in gem_index:
                    m |= 1 << gem_index[t]
            nstate = (path[-1], m)
            if nstate not in prev:
                prev[nstate] = ((pos, mask), d, path)
                q.append(nstate)
    return None


def route_moves(level, route=None):
    """The (direction, path) runs of a designed route (default: the level's own), or the
    solver's shortest route when the level has none. The gate counts as open on the last
    run (the explorer waits under it if it is still rising)."""
    route = route if route is not None else level.route
    if not route:
        return solve(level)
    pos, moves = level.start, []
    for k, d in enumerate(route):
        path, exited = slide(level, pos, d, gate_open=(k == len(route) - 1))
        assert path, f"run {k} ({d}) from {pos} goes nowhere"
        moves.append((d, path))
        pos = path[-1]
    return moves


def describe(level, moves):
    tiles = sum(len(p) for _, p in moves)
    used = sorted({d for d, _ in moves})
    return f"{len(moves)} moves, {tiles} tiles walked, directions used: {', '.join(used)}"


def render_ascii(level, moves=None):
    grid = [list(r) for r in level.rows]
    if moves:
        arrow = {"up": "^", "down": "v", "left": "<", "right": ">"}
        for d, path in moves:
            for (r, c) in path:
                if grid[r][c] in ".":
                    grid[r][c] = arrow[d]
    return "\n".join("".join(r) for r in grid)


# D is the level from the demo video: a climb through long corridors with no loops, so
# the slime has to follow the explorer's trail, a dead-end trap halfway, and the warden
# asleep in the wall between the trap and the top corridor. A-C are plain mazes without
# monsters.
LEVELS = {
    "D": Level(rows=[
        "#####X#####",
        "#...#.....#",
        "###.#####.#",
        "#...G....G#",
        "#.#w#######",
        "#.......G##",
        "#####.#####",
        "#.....#####",
        "#.#########",
        "#G......Sm#",
        "###########",
    ], route=["left", "up", "right", "up", "right", "left", "up", "right", "up", "left", "up"],
        wraith_gem=(5, 8)),
    "A": Level(rows=[
        "#####X#####",
        "#...#....G#",
        "#.#.#.#..##",
        "#.#.#G#...#",
        "#.#######.#",
        "#.#G......#",
        "#.#.#.#.#.#",
        "#...#.#.#.#",
        "#####.#.#.#",
        "#G.S....#G#",
        "###########",
    ]),
    "B": Level(rows=[
        "#####X#####",
        "#...#.G...#",
        "#.#.#.#.#.#",
        "#...#G#.#.#",
        "#.#####...#",
        "#.#G....#.#",
        "#.###.###.#",
        "#...#..G#.#",
        "##..#.#.#.#",
        "#G....#S..#",
        "###########",
    ]),
    "C": Level(rows=[
        "#####X#####",
        "#G....#...#",
        "###.###...#",
        "#...#...#.#",
        "#.#.#.###.#",
        "#.#G#...#.#",
        "#.#####.#.#",
        "#...#.....#",
        "#.#.#.##.##",
        "#G#S..G..G#",
        "###########",
    ]),
}
HERO = LEVELS["D"]
