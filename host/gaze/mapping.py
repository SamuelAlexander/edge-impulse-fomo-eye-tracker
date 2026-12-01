"""Eye-frame → screen mapping: homography (DLT) with a quadratic-polynomial fallback.

A homography is the standard projective model and works well when the eye-to-screen
relation is close to planar-projective. Eye rotation isn't perfectly projective, so
when its residuals are poor a 2nd-order polynomial per axis (the classic eye-tracking
regression) usually does better. `fit_best` picks by leave-one-out error.
"""

import json

import numpy as np


def _normalize(pts):
    """Hartley normalization: similarity transform to mean 0, mean distance sqrt(2)."""
    pts = np.asarray(pts, dtype=float)
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / max(d, 1e-9)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return T


def fit_homography(src, dst):
    """DLT homography from Nx2 src to Nx2 dst (N >= 4). Returns 3x3 H."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if len(src) < 4:
        raise ValueError("Homography needs at least 4 point pairs")
    Ts, Td = _normalize(src), _normalize(dst)
    sh = (Ts @ np.c_[src, np.ones(len(src))].T).T
    dh = (Td @ np.c_[dst, np.ones(len(dst))].T).T

    rows = []
    for (x, y, _), (u, v, _) in zip(sh, dh):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(rows)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def _poly_features(x, y):
    return np.array([1.0, x, y, x * x, x * y, y * y])


def fit_poly2(src, dst):
    """Per-axis 2nd-order polynomial least squares. Returns (6,2) coefficient matrix."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if len(src) < 6:
        raise ValueError("Quadratic fit needs at least 6 point pairs")
    A = np.stack([_poly_features(x, y) for x, y in src])
    coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return coef


def apply_poly2(coef, x, y):
    p = _poly_features(x, y) @ coef
    return p[0], p[1]


def _loo_error(fit, apply_fn, src, dst, min_n):
    """Median leave-one-out error in destination units."""
    n = len(src)
    if n <= min_n:
        return np.inf
    errs = []
    idx = np.arange(n)
    for i in range(n):
        keep = idx != i
        try:
            model = fit(np.asarray(src)[keep], np.asarray(dst)[keep])
        except (ValueError, np.linalg.LinAlgError):
            return np.inf
        px, py = apply_fn(model, src[i][0], src[i][1])
        errs.append(np.hypot(px - dst[i][0], py - dst[i][1]))
    return float(np.median(errs))


class GazeMap:
    """A fitted eye→screen mapping, serializable to JSON."""

    def __init__(self, kind, params, frame_size, screen_size, loo_px=None):
        self.kind = kind              # 'homography' | 'poly2'
        self.params = np.asarray(params, dtype=float)
        self.frame_size = tuple(frame_size)
        self.screen_size = tuple(screen_size)
        self.loo_px = loo_px          # median leave-one-out error, screen px

    def map(self, x, y):
        if self.kind == "homography":
            return apply_homography(self.params, x, y)
        return apply_poly2(self.params, x, y)

    def map_clamped(self, x, y):
        sx, sy = self.map(x, y)
        w, h = self.screen_size
        return min(max(sx, 0.0), w - 1.0), min(max(sy, 0.0), h - 1.0)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(
                {
                    "kind": self.kind,
                    "params": self.params.tolist(),
                    "frame_size": list(self.frame_size),
                    "screen_size": list(self.screen_size),
                    "loo_px": self.loo_px,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["kind"], d["params"], d["frame_size"], d["screen_size"], d.get("loo_px"))


def fit_best(eye_pts, screen_pts, frame_size, screen_size):
    """Fit both models, pick the better by leave-one-out error."""
    e_h = _loo_error(fit_homography, apply_homography, eye_pts, screen_pts, min_n=4)
    e_p = _loo_error(fit_poly2, apply_poly2, eye_pts, screen_pts, min_n=6)
    if e_p < e_h:
        return GazeMap("poly2", fit_poly2(eye_pts, screen_pts), frame_size, screen_size, e_p)
    return GazeMap("homography", fit_homography(eye_pts, screen_pts), frame_size, screen_size, e_h)
