"""Original 16-bit dungeon art, authored as text grids.

Every sprite is a list of 16-char rows; each character is a key mapped (per sprite) to a
semantic colour name, and the active Theme maps semantic names to RGB. So the same art
renders in several palettes. Light comes from the top-left: highlights on top/left
edges, shadows bottom/right, and colour ramps are hue-shifted (shadows cool, highlights
warm). Outlines use a dark shade of the object's own colour, not black.
"""

import numpy as np

TILE = 16


# ---------------------------------------------------------------- themes
def _hex(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


class Theme:
    def __init__(self, name, colors, ambient_tint, light_tint, ambient=0.32, light_max=1.0):
        self.name = name
        self.light_max = light_max          # torchlight may overdrive base colours (glow)
        self.colors = {k: _hex(v) for k, v in colors.items()}
        self.ambient_tint = np.array(ambient_tint, dtype=np.float32)  # colour of darkness
        self.light_tint = np.array(light_tint, dtype=np.float32)      # colour of torchlight
        self.ambient = ambient

    def rgb(self, name):
        return self.colors[name]


# Shared character + fire + iron + wood colours (the explorer looks the same everywhere)
_COMMON = {
    # explorer
    "ol": "#1d1318", "hat0": "#6e4520", "hat1": "#b07434", "hat2": "#e0a65e",
    "hair": "#3a2216", "skin0": "#c07a55", "skin1": "#f2b78e", "eye": "#1d1318",
    "scarf0": "#9a1e26", "scarf1": "#e8403a",
    "tun0": "#2a6338", "tun1": "#3f8f4f", "tun2": "#78c96d",
    "belt": "#5a3620", "pant0": "#3a3650", "pant1": "#565170", "boot": "#4a2e1c",
    # fire (emissive)
    "fi0": "#7a1f14", "fi1": "#cc4a1c", "fi2": "#f08c26", "fi3": "#ffd35c", "fi4": "#fff6cf",
    # iron + wood
    "ir0": "#17181e", "ir1": "#30323b", "ir2": "#525663", "ir3": "#8c91a0",
    "wd0": "#2c190f", "wd1": "#4d2f1c", "wd2": "#74492a",
    # gold (HUD rims)
    "gd0": "#3f2c12", "gd1": "#7d5a22", "gd2": "#c4953c", "gd3": "#f0cf7a",
    # daylight beyond the gate (emissive)
    "lt0": "#e8a94e", "lt1": "#ffd789", "lt2": "#fff3d1",
    "void": "#07050a",
    "cl0": "#9a1e26", "cl1": "#e8403a",
}

THEMES = {
    # Cool violet-grey crypt, warm torch, teal gems: highest contrast (recommended)
    "crypt": Theme("crypt", dict(_COMMON, **{
        "st0": "#272b40", "st1": "#3a405e", "st2": "#50577a", "st3": "#6b7398",
        "st4": "#8b93b6", "st5": "#b4bad6",
        "fl0": "#463a35", "fl1": "#6a584f", "fl2": "#8a7465", "fl3": "#a78f7e",
        "fl4": "#c4ab97",
        "gm0": "#053a40", "gm1": "#08807b", "gm2": "#10c9b0", "gm3": "#73f7d6",
        "gm4": "#f2fffb",
    }), ambient_tint=(0.80, 0.86, 1.00), light_tint=(1.00, 0.92, 0.76), ambient=0.82, light_max=1.18),

    # Warm sandstone tomb, ruby gems
    "tomb": Theme("tomb", dict(_COMMON, **{
        "st0": "#1a110b", "st1": "#2b1d13", "st2": "#402c1d", "st3": "#5a3f28",
        "st4": "#7a5836", "st5": "#9e7a4c",
        "fl0": "#261a12", "fl1": "#3b2a1d", "fl2": "#4f3a28", "fl3": "#654b34",
        "fl4": "#7e5e42",
        "gm0": "#2e0712", "gm1": "#6b1024", "gm2": "#b51f3a", "gm3": "#f0596b",
        "gm4": "#ffe4e7",
        "cl0": "#1b2c66", "cl1": "#3355a6",
    }), ambient_tint=(0.84, 0.74, 0.92), light_tint=(1.00, 0.86, 0.66), ambient=0.52),

    # Mossy green-grey ruins, amethyst gems
    "ruins": Theme("ruins", dict(_COMMON, **{
        "st0": "#0e120f", "st1": "#182019", "st2": "#243026", "st3": "#334335",
        "st4": "#465a46", "st5": "#5f775c",
        "fl0": "#1c1e18", "fl1": "#2d3026", "fl2": "#3e4234", "fl3": "#515645",
        "fl4": "#686e59",
        "gm0": "#200d2c", "gm1": "#46195f", "gm2": "#7a37a3", "gm3": "#b57ade",
        "gm4": "#f3e5ff",
        "cl0": "#7a4f16", "cl1": "#c08a2c",
    }), ambient_tint=(0.74, 0.82, 0.98), light_tint=(1.00, 0.89, 0.70), ambient=0.52),
}


# ---------------------------------------------------------------- sprite compile
class Sprite:
    """Compiled sprite: rgba uint8 (H, W, 4) per theme, plus an emissive mask."""

    def __init__(self, rows, keymap, emissive=()):
        assert all(len(r) <= TILE * 2 for r in rows), rows
        w = max(len(r) for r in rows)
        self.rows = [r.ljust(w, ".") for r in rows]
        self.keymap = keymap
        self.emissive_keys = set(emissive)
        self._cache = {}

    @property
    def size(self):
        return len(self.rows[0]), len(self.rows)

    def compile(self, theme):
        if theme.name in self._cache:
            return self._cache[theme.name]
        w, h = self.size
        rgba = np.zeros((h, w, 4), np.uint8)
        emis = np.zeros((h, w), bool)
        for y, row in enumerate(self.rows):
            for x, ch in enumerate(row):
                if ch == "." or ch == " ":
                    continue
                name = self.keymap[ch]
                rgba[y, x, :3] = theme.rgb(name)
                rgba[y, x, 3] = 255
                emis[y, x] = ch in self.emissive_keys
        self._cache[theme.name] = (rgba, emis)
        return rgba, emis

    def flipped(self):
        return Sprite([r[::-1] for r in self.rows], self.keymap, self.emissive_keys)


def _check(rows, n=TILE, name=""):
    for i, r in enumerate(rows):
        assert len(r) == n, f"{name} row {i} has {len(r)} chars: {r!r}"
    return rows


# ---------------------------------------------------------------- floor tiles
FLOOR_KEYS = {"0": "fl0", "1": "fl1", "2": "fl2", "3": "fl3", "4": "fl4"}

FLOOR_A = Sprite(_check([
    "0000000000000000",
    "0333333333033333",
    "0322222221032221",
    "0322212221032221",
    "0322222221032121",
    "0321222221032221",
    "0322222221032221",
    "0111111111011111",
    "0000000000000000",
    "0333303333333333",
    "0322103222222221",
    "0322103222122221",
    "0322103222222221",
    "0321103221222221",
    "0322103222222221",
    "0111101111111111",
], name="FLOOR_A"), FLOOR_KEYS)

FLOOR_B = Sprite(_check([
    "0000000000000000",
    "0333330333303333",
    "0322210322103221",
    "0322210321103221",
    "0321210322103221",
    "0322210322103121",
    "0111110111101111",
    "0000000000000000",
    "0333333333333333",
    "0322222222222221",
    "0322220222222221",
    "0322222022222221",
    "0322222202212221",
    "0322122220222221",
    "0322222222222221",
    "0111111111111111",
], name="FLOOR_B"), FLOOR_KEYS)

FLOOR_C = Sprite(_check([
    "0000000000000000",
    "0333333333333333",
    "0322222222222221",
    "0322222222222221",
    "0322221222222221",
    "0322222222242221",
    "0322222222222221",
    "0322222222222221",
    "0322222212222221",
    "0322422222222221",
    "0322222222222221",
    "0322222222212221",
    "0322222222222221",
    "0321222222222221",
    "0322222222222221",
    "0111111111111111",
], name="FLOOR_C"), FLOOR_KEYS)

FLOORS = [FLOOR_A, FLOOR_B, FLOOR_C]

# ---------------------------------------------------------------- wall tiles
WALL_KEYS = {"a": "st0", "b": "st2", "c": "st3", "d": "st4", "e": "st5"}

# Front face: cap (rows 0-3) + three brick courses
WALL_FACE_A = Sprite(_check([
    "eeeeeeeeeeeeeeee",
    "dddddddddddddddd",
    "dcddddddcdddddcd",
    "bbbbbbbbbbbbbbbb",
    "aaaaaaaaaaaaaaaa",
    "dddddddaddddddda",
    "dcccccbadcccccba",
    "bbbbbbbabbbbbbba",
    "aaaaaaaaaaaaaaaa",
    "dddadddddddadddd",
    "ccbadcccccbadccc",
    "bbbabbbbbbbabbbb",
    "aaaaaaaaaaaaaaaa",
    "dddddddaddddddda",
    "dcccccbadcccccba",
    "bbbbbbbabbbbbbba",
], name="WALL_FACE_A"), WALL_KEYS)

# variant: a cracked brick
WALL_FACE_B = Sprite(_check([
    "eeeeeeeeeeeeeeee",
    "dddddddddddddddd",
    "ddddcddddddddcdd",
    "bbbbbbbbbbbbbbbb",
    "aaaaaaaaaaaaaaaa",
    "dddddddaddddddda",
    "dccacbbadcccccba",
    "bbbabbbabbbbbbba",
    "aaaaaaaaaaaaaaaa",
    "dddadddddddadddd",
    "ccbadccccabadccc",
    "bbbabbbbbabababb",
    "aaaaaaaaaaaaaaaa",
    "dddddddaddddddda",
    "dcccccbadccacbba",
    "bbbbbbbabbbbabba",
], name="WALL_FACE_B"), WALL_KEYS)

# Top of a wall mass (no floor directly south): dark irregular pavers, so corridors
# (mid-tone floor) and lit brick faces read clearly against them.
WALL_TOP_KEYS = {"a": "st0", "b": "st0", "c": "st0", "d": "st1"}
WALL_TOP = Sprite(_check([
    "dddddddcbddddddd",
    "dcccccccbdcccccc",
    "dccccccbbdcccccc",
    "dccccccbadcccccc",
    "bbbbbbbaadcccccc",
    "ddddddddadcccccc",
    "dccccccccbbbbbbb",
    "dccccccccbdddddd",
    "dccccccccbdccccc",
    "dcccccccbbdccccc",
    "bbbbbbbbadcccccc",
    "dddddddbadcccccc",
    "dccccccbadcccccc",
    "dccccccbbbbbbbbb",
    "dccccccbdddddddd",
    "dccccccbdccccccc",
], name="WALL_TOP"), WALL_TOP_KEYS)

# ---------------------------------------------------------------- wall sconce
SCONCE_KEYS = {"I": "ir1", "i": "ir2", "j": "ir3"}
SCONCE = Sprite(_check([
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "......jiij......",
    "......IiiI......",
    ".......II.......",
    ".......II.......",
    "......IjjI......",
    "......IIII......",
    "................",
    "................",
    "................",
], name="SCONCE"), SCONCE_KEYS)

FLAME_KEYS = {"k": "fi0", "h": "fi1", "g": "fi2", "F": "fi3", "f": "fi4"}
_FLAME_EMIS = "khgFf"
SCONCE_FLAMES = [Sprite(_check(rows, name="SCONCE_FLAME"), FLAME_KEYS, _FLAME_EMIS) for rows in (
    [
        "................",
        "................",
        "........k.......",
        ".......hg.......",
        "......hgFg......",
        "......gFfF......",
        "......hFfg......",
        ".......gF.......",
        "................", "................", "................", "................",
        "................", "................", "................", "................",
    ],
    [
        "................",
        "................",
        ".......k........",
        "......hgh.......",
        "......gFgk......",
        "......gfFg......",
        "......hFfg......",
        ".......gF.......",
        "................", "................", "................", "................",
        "................", "................", "................", "................",
    ],
    [
        "................",
        "................",
        "................",
        ".......gk.......",
        "......hgFh......",
        "......gFfF......",
        "......gffg......",
        ".......FF.......",
        "................", "................", "................", "................",
        "................", "................", "................", "................",
    ],
)]

# ---------------------------------------------------------------- gem
GEM_KEYS = {"q": "gm0", "r": "gm1", "s": "gm2", "t": "gm3", "u": "gm4"}
GEM = Sprite(_check([
    "................",
    "................",
    "................",
    "......qqqq......",
    ".....qutttq.....",
    "....qutsttsq....",
    "...qrrrrrrrrq...",
    "...qtssssssrq...",
    "....qtsssssq....",
    ".....qtssrq.....",
    "......qtrq......",
    ".......qq.......",
    "................",
    "................",
    "................",
    "................",
], name="GEM"), GEM_KEYS, emissive="u")

GEM_MINI = Sprite(_check([
    "..qqqq..",
    ".qutttq.",
    "qutsttsq",
    "qrrrrrrq",
    ".qtssrq.",
    "..qtrq..",
    "...qq...",
    "........",
], n=8, name="GEM_MINI"), GEM_KEYS, emissive="u")

# ---------------------------------------------------------------- HUD socket (inset)
SOCKET_KEYS = {"a": "st0", "b": "st1", "c": "st2", "d": "st4", "e": "st5"}
SOCKET = Sprite(_check([
    "...aaaaaa...",
    "..abbbbbbd..",
    ".abbccccccd.",
    "abbcccccccce",
    "abccccccccce",
    "abccccccccce",
    "abccccccccce",
    "abccccccccce",
    "abccccccccce",
    ".acccccccce.",
    "..dcccccce..",
    "...eeeeee...",
], n=12, name="SOCKET"), SOCKET_KEYS)

# ---------------------------------------------------------------- explorer
EXP_KEYS = {
    "o": "ol", "k": "hat1", "K": "hat2", "j": "hat0", "h": "hair",
    "s": "skin1", "S": "skin0", "e": "eye", "r": "scarf1", "R": "scarf0",
    "t": "tun1", "T": "tun0", "u": "tun2", "b": "belt", "p": "pant1", "P": "pant0",
    "B": "boot", "w": "wd2", "W": "wd0",
}

_DOWN_TOP = [
    "................",
    ".....oooooo.....",
    "....oKKkkkko....",
    "....oKkkkkko....",
    "...ojjjjjjjjo...",
    "..okkkkkkkkkko..",
    "...ohssssssho...",
    "...ohsessesho...",
    "....oSssssSo....",
    "....orrrrrro....",
    "...ottrRRrtto...",
    "..osutttttTso...",
    "...obbbbbbbbo...",
]
_UP_TOP = [
    "................",
    ".....oooooo.....",
    "....oKKkkkko....",
    "....oKkkkkko....",
    "...ojjjjjjjjo...",
    "..okkkkkkkkkko..",
    "...ohhhhhhhho...",
    "...ohhhhhhhho...",
    "....ohhhhhho....",
    "....orrrrrro....",
    "...otttttttTo...",
    "..osutttttTso...",
    "...obbbbbbbbo...",
]
_FRONT_LEGS = [
    [  # idle
        "....oppPPppo....",
        "....oppooppo....",
        "....oBBooBBo....",
    ],
    [  # step: left foot lifted
        "....oppPPppo....",
        "....oBBooppo....",
        ".....oo.oBBo....",
    ],
    [  # step: right foot lifted
        "....oppPPppo....",
        "....oppooBBo....",
        "....oBBo.oo.....",
    ],
]
_LEFT_TOP = [
    "................",
    ".......oooooo...",
    "......oKKkkkko..",
    "......oKkkkkko..",
    ".....ojjjjjjjo..",
    "...okkkkkkkkko..",
    ".....osssshhho..",
    ".....oesssshho..",
    "......oSsshho...",
    "......orrrrro...",
    ".....ottttTTo...",
    "....osuttTTo....",
    ".....obbbbbo....",
]
_SIDE_LEGS = [
    [
        "......oppPo.....",
        "......opPPo.....",
        "......oBBBo.....",
    ],
    [
        ".....oppPPo.....",
        "....opPo.oPo....",
        "....oBBo.oBo....",
    ],
    [
        "......oppPo.....",
        ".....opooPPo....",
        ".....oBo.oBBo...",
    ],
]


def _frames(top, legs):
    return [Sprite(_check(top + l, name="EXPLORER"), EXP_KEYS) for l in legs]


EXPLORER = {
    "down": _frames(_DOWN_TOP, _FRONT_LEGS),
    "up": _frames(_UP_TOP, _FRONT_LEGS),
    "left": _frames(_LEFT_TOP, _SIDE_LEGS),
}
EXPLORER["right"] = [s.flipped() for s in EXPLORER["left"]]

# Torch held by the explorer: handle + head per facing; flame anchor (x, y) per facing
TORCH_KEYS = {"w": "wd2", "W": "wd0", "s": "skin1"}
_TORCH_DOWN = [
    "................", "................", "................", "................",
    "................", "................", "................",
    ".............WWW",
    "..............w.",
    "..............w.",
    ".............sw.",
    "..............w.",
    "................", "................", "................", "................",
]
_TORCH_LEFT = [
    "................", "................", "................", "................",
    "................", "................", "................",
    "..WWW...........",
    "...w............",
    "...w............",
    "....w...........",
    "....s...........",
    "................", "................", "................", "................",
]
_TORCH_UP = [r[::-1] for r in _TORCH_DOWN]
TORCH = {
    "down": Sprite(_check(_TORCH_DOWN, name="TORCH"), TORCH_KEYS),
    "up": Sprite(_check(_TORCH_UP, name="TORCH"), TORCH_KEYS),
    "left": Sprite(_check(_TORCH_LEFT, name="TORCH"), TORCH_KEYS),
}
TORCH["right"] = TORCH["left"].flipped()
# where the flame sits (centre x, base y) in sprite coordinates, per facing
FLAME_ANCHOR = {"down": (14, 6), "up": (1, 6), "left": (3, 6), "right": (12, 6)}

# small hand-torch flame frames (3 wide, 4 tall), emissive
HAND_FLAMES = [Sprite(rows, FLAME_KEYS, _FLAME_EMIS) for rows in (
    [".k.", "hgh", "gFg", "gfg"],
    ["k..", "hg.", "gFh", "gfg"],
    [".h.", "gFk", "gfg", "hfg"],
)]

# ---------------------------------------------------------------- monsters
# Two enemies: a slime that hunts the explorer through the corridors and the hooded warden,
# a shadow that sleeps in the wall and drifts through stone once awake. They need to pop off
# the stone at thumbnail size: the slime is saturated acid green with a dark outline; the
# warden keeps its shadow colours but gets a lifted violet ramp and a cold rim light on its
# top-left edges (moonlight), so it separates from dark walls. Eyes are emissive.
MONSTER_PALETTES = {
    #            outline    shadow     body       highlight  eye        glint      rim
    "acid":     ("#0f240e", "#2e7a1b", "#6cc62b", "#cdf35f", "#ff2b2b", "#ffe8dc", None),
    "crimson":  ("#2a0711", "#7a1530", "#d32f3f", "#ff8f6e", "#ffe03a", "#fffbe6", None),
    # the original shadow warden (2026-11-28)
    "shadow":   ("#0c0a14", "#1b1530", "#2c2349", "#4a3b70", "#ff3030", "#ffe2d6", None),
    # same character, lifted: brighter, more saturated violet ramp
    "shadow_lift": ("#0b0814", "#291d50", "#41307a", "#6f55b8", "#ff3b30", "#fff0e2", None),
    # lifted + rim light: a pale violet edge on the top/left outline
    "shadow_rim": ("#0b0814", "#291d50", "#41307a", "#6f55b8", "#ff3b30", "#fff0e2", "#b9a4ff"),
}
# look -> (slime palette, warden palette)
MONSTER_LOOKS = {"acid": ("acid", "acid"), "crimson": ("crimson", "crimson"),
                 "mixed": ("acid", "crimson"), "shadow": ("acid", "shadow"),
                 "shadow_lift": ("acid", "shadow_lift"), "shadow_rim": ("acid", "shadow_rim")}
MONSTER_LOOK = "shadow_rim"


def _monster_colors(look):
    sl, wa = MONSTER_LOOKS[look]
    out = {"bone": "#e8dfc8", "slm": "#5c0d18"}
    for prefix, pal in (("sl", MONSTER_PALETTES[sl]), ("wa", MONSTER_PALETTES[wa])):
        for i, v in enumerate(pal[:4]):
            out[f"{prefix}{i}"] = v
        out[f"{prefix}e0"], out[f"{prefix}e1"] = pal[4], pal[5]
        out[f"{prefix}rim"] = pal[6] or pal[0]
    return out


for _theme in THEMES.values():
    _theme.colors.update({k: _hex(v) for k, v in _monster_colors(MONSTER_LOOK).items()})


def with_monster_look(theme, look):
    """Copy of `theme` with another monster look (own name, so sprite caches don't mix)."""
    import copy
    t = copy.copy(theme)
    t.colors = dict(theme.colors)
    t.colors.update({k: _hex(v) for k, v in _monster_colors(look).items()})
    t.name = f"{theme.name}+{look}"
    return t


SLIME_KEYS = {"o": "sl0", "d": "sl1", "m": "sl2", "h": "sl3", "R": "sle0", "w": "sle1",
              "c": "slm", "V": "bone"}
# the warden's face is a dark cavity ("f") so its eyes read from far away; "r" is the rim
WARDEN_KEYS = {"o": "wa0", "f": "wa0", "d": "wa1", "m": "wa2", "h": "wa3",
               "R": "wae0", "w": "wae1", "c": "bone", "r": "warim"}
_EYES = "Rw"


def _blink(rows):
    """Closed-eye copy: upper eye pixels become body, lower ones a dark lid line."""
    out, seen = [], False
    for r in rows:
        if "R" in r or "w" in r:
            r = r.replace("w", "m" if not seen else "o").replace("R", "m" if not seen else "o")
            seen = True
        out.append(r)
    return out


def _rim(rows):
    """Outline pixels lit from the top-left (transparent above or to the left) -> 'r'."""
    g = [list(r) for r in rows]
    h, w = len(g), len(g[0])
    out = [r[:] for r in g]
    for y in range(h):
        for x in range(w):
            if g[y][x] == "o":
                up = y == 0 or g[y - 1][x] == "."
                left = x == 0 or g[y][x - 1] == "."
                if up or left:
                    out[y][x] = "r"
    return ["".join(r) for r in out]


_SLIME_IDLE_A = [
    "................", "................", "................", "................",
    "................", "................",
    "......oooo......",
    "....oommmmoo....",
    "...ommhhmmmmo...",
    "..ommhmmmmmmmo..",
    "..omwRmmmmwRmo..",
    "..omRRmmmmRRmo..",
    ".odmmmmmmmmmmdo.",
    ".oddmmmmmmmmddo.",
    "..oddddddddddo..",
    "...oooooooooo...",
]
_SLIME_IDLE_B = [
    "................", "................", "................", "................",
    "................", "................", "................",
    "......oooo......",
    "....oommmmoo....",
    "...ommhhmmmmo...",
    "..omwRmmmmwRmo..",
    ".oomRRmmmmRRmoo.",
    ".odmmmmmmmmmmdo.",
    "oddmmmmmmmmmmddo",
    "oddddddddddddddo",
    ".oooooooooooooo.",
]
_BLANK = "................"


def _slime(rows, name):
    return Sprite(_check(rows, name=name), SLIME_KEYS, _EYES)


SLIME = {
    "idle": [_slime(_SLIME_IDLE_A, "SLIME_A"), _slime(_SLIME_IDLE_B, "SLIME_B")],
    "blink": [Sprite(_blink(_SLIME_IDLE_A), SLIME_KEYS, _EYES), Sprite(_blink(_SLIME_IDLE_B), SLIME_KEYS, _EYES)],
    # woken: stretched tall, eyes wide
    "alert": [_slime([_BLANK] * 4 + [
        "......oooo......",
        ".....ommmmo.....",
        "....ommhhmmo....",
        "...ommhmmmmmo...",
        "...omwwmmwwmo...",
        "...omwRmmwRmo...",
        "...omRRmmRRmo...",
        "...ommmmmmmmo...",
        "..odmmmmmmmmdo..",
        "..oddmmmmmmddo..",
        "...oddddddddo...",
        "....oooooooo....",
    ], "SLIME_ALERT")],
    # hunting: a hop cycle (stretch, squash) with a frown
    "hop": [
        _slime([_BLANK] * 4 + [
            "......oooo......",
            ".....ommmmo.....",
            "....ommhhmmo....",
            "....omommomo....",
            "...omwRmmwRmo...",
            "...omRRmmRRmo...",
            "...ommmmmmmmo...",
            "...odmmmmmmdo...",
            "..odmmmmmmmmdo..",
            "..oddmmmmmmddo..",
            "...oddddddddo...",
            "....oooooooo....",
        ], "SLIME_HOP_A"),
        _slime([_BLANK] * 7 + [
            "......oooo......",
            "....oommmmoo....",
            "...omohhmmomo...",
            "..omwRmmmmwRmo..",
            ".oomRRmmmmRRmoo.",
            ".odmmmmmmmmmmdo.",
            "oddmmmmmmmmmmddo",
            "oddddddddddddddo",
            ".oooooooooooooo.",
        ], "SLIME_HOP_B"),
    ],
    # about to pounce: flattened, eyes narrowed
    "crouch": [_slime([_BLANK] * 10 + [
        ".....oooooo.....",
        "...oommhhmmoo...",
        "..omoRmmmmRomo..",
        ".odmRRmmmmRRmdo.",
        "oddmmmmmmmmmmddo",
        ".oooooooooooooo.",
    ], "SLIME_CROUCH")],
    # the pounce: mouth open, fangs out
    "lunge": [_slime([_BLANK] * 4 + [
        "......oooo......",
        "....oommmmoo....",
        "...omohhmmomo...",
        "..omwRmmmmwRmo..",
        "..omRRmmmmRRmo..",
        ".ommoooooooommo.",
        ".omocVccccVcomo.",
        ".omoccccccccomo.",
        ".odmoVccccVomdo.",
        ".oddmoooooomddo.",
        "..oddddddddddo..",
        "...oooooooooo...",
    ], "SLIME_LUNGE")],
    # missed: splatted flat, droplets around
    "splat": [_slime([_BLANK] * 10 + [
        "...m.........m..",
        ".m............m.",
        ".....oooooo.....",
        "..ooommhhmmooo..",
        ".odmwRmmmmwRmdo.",
        "oooooooooooooooo",
    ], "SLIME_SPLAT")],
    # landed a hit: a smug little bounce, eyes shut in a grin
    "gloat": [
        _slime([_BLANK] * 5 + [
            "......oooo......",
            "....oommmmoo....",
            "...ommhhmmmmo...",
            "..ommRmmmmRmmo..",
            "..omRmRmmRmRmo..",
            ".odmmmmmmmmmmdo.",
            ".odmmmoooommmdo.",
            ".oddmmmmmmmmddo.",
            "..oddddddddddo..",
            "...oooooooooo...",
            _BLANK,
        ], "SLIME_GLOAT_A"),
        _slime([_BLANK] * 7 + [
            "......oooo......",
            "....oommmmoo....",
            "...ommhhmmmmo...",
            "..ommRmmmmRmmo..",
            ".oomRmRmmRmRmoo.",
            ".odmmmoooommmdo.",
            "oddmmmmmmmmmmddo",
            "oddddddddddddddo",
            ".oooooooooooooo.",
        ], "SLIME_GLOAT_B"),
    ],
}
SLIME["move"] = SLIME["hop"]          # old name

# The warden: a tall hooded shadow (16x20, drawn 4 px above its tile).
_WARDEN_TOP = [
    "......oooo......",
    ".....ommmmo.....",
    "....ommhhmmo....",
    "...ommhmmmmmo...",
    "...omffffffmo...",
    "..omfwRffwRfmo..",
    "..omfRRffRRfmo..",
    "..omffffffffmo..",
    ".ommmffffffmmmo.",
    "ommmmmmmmmmmmmmo",
]
_WARDEN_BODY = [
    "omhmmmmmmmmmmhmo",
    "ommmmmmmmmmmmmmo",
    "ocmmmmmmmmmmmmco",
    ".ommmmmmmmmmmmo.",
    ".ommmmmmmmmmmmo.",
    ".odmmmmmmmmmmdo.",
    ".oddmmmmmmmmddo.",
]
_HEM_A = ["..oddmdddmddo...", "..od.oddo.odo...", "...o..oo...o...."]
_HEM_B = ["..odddmddmddo...", "...odo.oddo.o...", "....o...oo......"]


def _warden(rows, name, emissive=_EYES):
    return Sprite(_check(_rim(rows), name=name), WARDEN_KEYS, emissive)


_WARDEN_SLEEP = [
    "................", "................", "................", "................",
    "................", "................",
    "......oooo......",
    ".....ommmmo.....",
    "....ommhhmmo....",
    "...ommffffmmo...",
    "..omfddffddfmo..",
    ".ommmffffffmmmo.",
    "omhmmmmmmmmmmhmo",
    "ommmmmmmmmmmmmmo",
    "odmmmmmmmmmmmmdo",
    "oddmmmmmmmmmmddo",
    ".oddddddddddddo.",
    "..oooooooooooo..",
    "................", "................",
]
WARDEN = {
    "float": [_warden(_WARDEN_TOP + _WARDEN_BODY + _HEM_A, "WARDEN_A"),
              _warden(_WARDEN_TOP + _WARDEN_BODY + _HEM_B, "WARDEN_B")],
    # rearing up, claws raised: the tell before a swipe
    "windup": [_warden([
        "......oooo......",
        ".....ommmmo.....",
        "....ommhhmmo....",
        "cc.ommhmmmmmo.cc",
        "cc.omffffffmo.cc",
        ".comwRRffwRRmoc.",
        ".comRRRffRRRmoc.",
        "..omffffffffmo..",
        ".ommmffffffmmmo.",
        "ommmmmmmmmmmmmmo",
        "omhmmmmmmmmmmhmo",
        "ommmmmmmmmmmmmmo",
        ".ommmmmmmmmmmmo.",
        ".ommmmmmmmmmmmo.",
        ".ommmmmmmmmmmmo.",
        ".odmmmmmmmmmmdo.",
        ".oddmmmmmmmmddo.",
    ] + _HEM_A, "WARDEN_WINDUP")],
    "lunge": [_warden(_WARDEN_TOP[:5] + [
        "..omwRRffwRRmo..",
        "..omRRRffRRRmo..",
    ] + _WARDEN_TOP[7:] + [
        "comhmmmmmmmmhmoc",
        "ccmmmmmmmmmmmmcc",
    ] + _WARDEN_BODY[2:] + _HEM_A, "WARDEN_LUNGE")],
    "dazed": [_warden(_WARDEN_TOP[:5] + [
        "..omfwffffwfmo..",
        "..omffffffffmo..",
    ] + _WARDEN_TOP[7:] + _WARDEN_BODY + _HEM_B, "WARDEN_DAZED", "w")],
    # asleep in its wall niche: hunched, hood bowed, eyes shut
    "sleep": [_warden(_WARDEN_SLEEP, "WARDEN_SLEEP", "")],
}
# awake but still hunched (eyes snap open when its gem is taken)
WARDEN["peek"] = [_warden([r.replace("omfddffddfmo", "omfwRffwRfmo") for r in _WARDEN_SLEEP], "WARDEN_PEEK")]
# stun stars circling a bonked head (emissive, gold)
STAR = Sprite(_check([".k.", "kKk", ".k."], n=3, name="STAR"), {"k": "gd2", "K": "gd3"}, "kK")

# ---------------------------------------------------------------- hearts (HUD)
HEART_KEYS = {"o": "ht0", "r": "ht1", "h": "ht2", "e": "ht3", "f": "ht4"}
_HEART = [
    ".ooo.ooo.",
    "ohhrorrro",
    "ohrrrrrro",
    "orrrrrrro",
    ".orrrrro.",
    "..orrro..",
    "...oro...",
    "....o....",
]
HEART_FULL = Sprite(_check(_HEART, n=9, name="HEART"), HEART_KEYS)
HEART_EMPTY = Sprite([r.replace("r", "e").replace("h", "f") for r in _HEART], HEART_KEYS)
HEART_FLASH = Sprite([r.replace("r", "h") for r in _HEART], HEART_KEYS)
for _theme in THEMES.values():
    _theme.colors.update({k: _hex(v) for k, v in {
        "ht0": "#2a0710", "ht1": "#ec3a3a", "ht2": "#ffc4b6", "ht3": "#3c2232", "ht4": "#55323f"}.items()})

# ---------------------------------------------------------------- the warden's wall niche
def _niche(face_rows):
    """A wall face with an arched burial niche (void) where the warden sleeps."""
    g = [list(r) for r in face_rows]
    for y in range(5, 16):
        if y == 5:
            xs = range(6, 10)
        elif y == 6:
            xs = range(5, 11)
        else:
            xs = range(4, 12)
        for x in xs:
            g[y][x] = "v"
    # rim of the arch: dark stone on the left/top, lit stone on the right
    for y in range(4, 16):
        for x in range(16):
            if g[y][x] != "v" and any(0 <= y + dy < 16 and 0 <= x + dx < 16 and g[y + dy][x + dx] == "v"
                                       for dy, dx in ((1, 0), (0, 1), (0, -1))):
                g[y][x] = "a" if x < 8 else "d"
    return ["".join(r) for r in g]


NICHE = Sprite(_niche(WALL_FACE_A.rows), dict(WALL_KEYS, v="void"))

# ---------------------------------------------------------------- decorations
# Hanging banner on a wall face: deep red cloth, gold rod and emblem (a stylised gem)
BANNER_KEYS = {"w": "wd1", "g": "gd2", "G": "gd3", "r": "cl1", "R": "cl0", "o": "ol",
               "q": "gm1", "t": "gm3"}
BANNER = Sprite(_check([
    "................",
    "................",
    "................",
    "................",
    "...gwwwwwwwwg...",
    "....orrrrrRo....",
    "....orrrrrRo....",
    "....orrqqrRo....",
    "....orqttqRo....",
    "....orrqqrRo....",
    "....orrrrrRo....",
    "....orrrrrRo....",
    "....oRrrrRRo....",
    "....oRo..oRo....",
    "................",
    "................",
], name="BANNER"), BANNER_KEYS)

# Carpet runner tile (vertical), leading to the gate
CARPET_KEYS = {"o": "cl0", "r": "cl1", "g": "gd1", "G": "gd2"}
CARPET = Sprite(_check([
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrGGrrgo...",
    "...ogrGrrGrgo...",
    "...ogrrGGrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrGGrrgo...",
    "...ogrGrrGrgo...",
    "...ogrrGGrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
    "...ogrrrrrrgo...",
], name="CARPET"), CARPET_KEYS)

# ---------------------------------------------------------------- gate (on a face tile)
GATE_KEYS = {"a": "st0", "b": "st2", "c": "st3", "d": "st4", "e": "st5", "v": "void"}
# Arch opening = 'v'. Rows 0-3 are the same cap as a wall face.
GATE_FRAME = Sprite(_check([
    "eeeeeeeeeeeeeeee",
    "dddddddddddddddd",
    "dcddddddcdddddcd",
    "bbbbbbbbbbbbbbbb",
    "aaaaaeeeeeeaaaaa",
    "dddeevvvvvveeddd",
    "dcdevvvvvvvvedba",
    "bbbevvvvvvvvebba",
    "aaaevvvvvvvveaaa",
    "dddevvvvvvvvedda",
    "ccbevvvvvvvvebcc",
    "bbbevvvvvvvvebbb",
    "aaaevvvvvvvveaaa",
    "dddevvvvvvvvedda",
    "dccevvvvvvvvecba",
    "bbbevvvvvvvvebba",
], name="GATE_FRAME"), GATE_KEYS)
GATE_OPENING = np.array([[c == "v" for c in r] for r in GATE_FRAME.rows])
GATE_BAR_COLS = (5, 7, 8, 10)     # x of vertical bars inside the arch
GATE_CROSS_ROWS = (8, 12)        # y of horizontal crossbars (closed position)
