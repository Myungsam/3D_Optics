"""Verifier p0-v-gpu, E5 reference: mpmath sag and slope for the four lenses, written before reading the lane's code.

Plan row E5 (line 409), AC-27 (line 771). Nothing here imports ``optray``, ``proto`` or the shaders: the ZMX values come
from a small parser below, and the formulas are written out from the standard definitions and checked against numeric
differentiation at 40 digits:

- conic part ``c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2))``,
- EVENASPH adds ``sum alpha_i r^(2 i)``, ODDASPHE adds ``sum beta_i r^i``,
- TOROIDAL with PARM 1 = 0 is a cylinder in y: the same conic in y only, no x dependence.

Re-run: ``uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e5_ref.py``. Writes the reference points to
``%LOCALAPPDATA%/optray/bench_p0/verify/p0-v-gpu/e5_ref.npz`` and prints the self checks, including planted defects.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mpmath as mp
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ZMX = REPO / "tests" / "data" / "zmx"
OUT = Path(os.environ["LOCALAPPDATA"]) / "optray" / "bench_p0" / "verify" / "p0-v-gpu"
mp.mp.dps = 40


@dataclass(frozen=True)
class Surf:
    """One sag surface. ``kind`` is STANDARD, EVENASPH, ODDASPHE or TOROIDAL; values are exact decimal strings."""

    lens: str
    index: int
    kind: str
    curv: str
    conic: str
    parm: tuple[tuple[int, str], ...]
    semi_x: float
    semi_y: float

    @property
    def name(self) -> str:
        return f"{self.lens}_s{self.index}"


def _decode(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] == b"\xff\xfe":
        return raw.decode("utf-16-le")
    return raw.decode("latin-1")


def parse_surfaces(file_name: str) -> list[Surf]:
    """Curvature, conic, PARM and aperture of each non-object, non-image, non-trivial surface of a ZMX file."""
    text = _decode(ZMX / file_name).lstrip("﻿")
    lens = file_name.rsplit(".", 1)[0]
    blocks: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "SURF" and len(parts) == 2:
            current = {"index": int(parts[1]), "type": "STANDARD", "curv": "0", "conic": "0", "parm": [], "ap": None}
            blocks.append(current)
        elif parts[0] in ("BLNK", "TOL"):
            current = None
        elif current is not None:
            if parts[0] == "TYPE":
                current["type"] = parts[1]
            elif parts[0] == "CURV":
                current["curv"] = parts[1]
            elif parts[0] == "CONI":
                current["conic"] = parts[1]
            elif parts[0] == "PARM":
                current["parm"].append((int(parts[1]), parts[2]))
            elif parts[0] == "DIAM":
                current["diam"] = float(parts[1])
            elif parts[0] == "FLAP":
                current["ap"] = (float(parts[2]), float(parts[2]))
            elif parts[0] == "SQAP":
                current["ap"] = (float(parts[1]), float(parts[2]))
    out = []
    for block in blocks[1:-1]:  # drop the object and the image surface
        semi = block["ap"] if block["ap"] is not None else (block["diam"], block["diam"])
        out.append(
            Surf(lens, block["index"], block["type"], block["curv"], block["conic"], tuple(block["parm"]), *semi)
        )
    return out


def all_surfaces() -> list[Surf]:
    return [s for name in ("LA1131.zmx", "AL100200G.zmx", "AX2510-A.zmx", "45-940.zmx") for s in parse_surfaces(name)]


def _conic_part(c: mp.mpf, k: mp.mpf, rho2: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """Returns z and (dz/drho)/rho for the conic. Raises ValueError past the conic limit."""
    arg = 1 - (1 + k) * c * c * rho2
    if arg < 0:
        raise ValueError("past the conic limit")
    root = mp.sqrt(arg)
    z = c * rho2 / (1 + root)
    return z, (c / root) if arg > 0 else mp.inf * mp.sign(c) if c != 0 else mp.mpf(0)


def sag_slope(surf: Surf, x: float, y: float) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Exact-to-40-digits z, dz/dx, dz/dy at exact inputs x, y. Raises ValueError past the conic limit."""
    xx, yy = mp.mpf(x), mp.mpf(y)
    c, k = mp.mpf(surf.curv), mp.mpf(surf.conic)
    parm = {i: mp.mpf(v) for i, v in surf.parm}
    if surf.kind == "TOROIDAL":
        if parm.get(1, mp.mpf(0)) != 0:
            raise NotImplementedError("only the cylinder PARM 1 = 0 is in the four lenses")
        z, over_rho = _conic_part(c, k, yy * yy)
        return z, mp.mpf(0), over_rho * yy if yy != 0 else mp.mpf(0)
    rho2 = xx * xx + yy * yy
    z, over_rho = _conic_part(c, k, rho2)
    if surf.kind == "EVENASPH":
        extra = mp.mpf(0)
        for i, v in parm.items():
            z += v * rho2**i
            extra += 2 * i * v * rho2 ** (i - 1)
        over_rho += extra
    elif surf.kind == "ODDASPHE":
        rho = mp.sqrt(rho2)
        extra = mp.mpf(0)
        for i, v in parm.items():
            z += v * rho**i
            if rho == 0:
                # the cone tip: the slope is undefined; report the limit along +x, callers treat r = 0 separately
                extra = mp.mpf(0)
            else:
                extra += i * v * rho ** (i - 2)
        over_rho += extra
    elif surf.kind != "STANDARD":
        raise NotImplementedError(surf.kind)
    return z, over_rho * xx, over_rho * yy


def normal_of(gx: mp.mpf, gy: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    norm = mp.sqrt(1 + gx * gx + gy * gy)
    return -gx / norm, -gy / norm, 1 / norm


def _f32(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def _rim_ladder(semi: float) -> np.ndarray:
    gaps = np.concatenate(([0.0], np.logspace(-8, -0.3, 120)))
    near = semi * (1.0 - gaps)
    ulps = np.array(
        [np.nextafter(np.float32(semi), np.float32(0)) if i == 1 else np.float32(semi) for i in range(2)],
        dtype=np.float64,
    )
    step = np.float32(semi)
    walk = []
    for _ in range(64):
        step = np.nextafter(step, np.float32(0))
        walk.append(float(step))
    return np.concatenate((near, ulps, walk))


def points_for(surf: Surf, rng: np.random.Generator, n_uniform: int) -> dict[str, np.ndarray]:
    """Point sets in the surface's local frame, every coordinate an exact f32 value."""
    sets: dict[str, np.ndarray] = {}
    if surf.kind == "TOROIDAL":
        x = rng.uniform(-surf.semi_x, surf.semi_x, n_uniform)
        y = rng.uniform(-surf.semi_y, surf.semi_y, n_uniform)
        sets["uniform"] = np.stack((x, y), axis=1)
        ladder = _rim_ladder(surf.semi_y)
        sets["rim"] = np.stack((rng.uniform(-surf.semi_x, surf.semi_x, ladder.size), ladder), axis=1)
        sets["rim_neg"] = np.stack((rng.uniform(-surf.semi_x, surf.semi_x, ladder.size), -ladder), axis=1)
    else:
        rho = surf.semi_x * np.sqrt(rng.uniform(0, 1, n_uniform))
        phi = rng.uniform(0, 2 * np.pi, n_uniform)
        sets["uniform"] = np.stack((rho * np.cos(phi), rho * np.sin(phi)), axis=1)
        ladder = _rim_ladder(surf.semi_x)
        phi = rng.uniform(0, 2 * np.pi, ladder.size)
        sets["rim"] = np.stack((ladder, np.zeros_like(ladder)), axis=1)
        sets["rim_diag"] = np.stack((ladder * np.cos(phi), ladder * np.sin(phi)), axis=1)
    small = np.concatenate(([0.0], np.logspace(-44, 0, 177)))
    sets["centre"] = np.stack((small, np.zeros_like(small)), axis=1)
    sets["centre_y"] = np.stack((np.zeros_like(small), small), axis=1)
    sets["centre_diag"] = np.stack((small, small), axis=1)
    return {name: _f32(values) for name, values in sets.items()}


def conic_limit_points(surf: Surf) -> np.ndarray:
    """Coordinates approaching the conic limit (1 + k) c^2 r^2 = 1 from both sides, or an empty array if it has none."""
    c, k = float(surf.curv), float(surf.conic)
    if c == 0.0 or 1.0 + k <= 0.0:
        return np.empty((0, 2))
    limit = 1.0 / (abs(c) * np.sqrt(1.0 + k))
    gaps = np.concatenate(([0.0], np.logspace(-8, -1, 60)))
    near = np.concatenate((limit * (1.0 - gaps), limit * (1.0 + gaps[1:])))
    step_down = np.float32(limit)
    step_up = np.float32(limit)
    walk = [float(step_down)]
    for _ in range(8):
        step_down = np.nextafter(step_down, np.float32(0))
        step_up = np.nextafter(step_up, np.float32(np.inf))
        walk += [float(step_down), float(step_up)]
    coord = _f32(np.concatenate((near, walk)))
    if surf.kind == "TOROIDAL":
        return np.stack((np.zeros_like(coord), coord), axis=1)
    return np.stack((coord, np.zeros_like(coord)), axis=1)


def evaluate(surf: Surf, pts: np.ndarray) -> dict[str, np.ndarray]:
    """z, gx, gy as f64 of the 40-digit values, plus ``valid`` (False past the conic limit)."""
    n = len(pts)
    z, gx, gy = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        try:
            zi, gxi, gyi = sag_slope(surf, float(pts[i, 0]), float(pts[i, 1]))
        except ValueError:
            continue
        z[i], gx[i], gy[i] = float(zi), float(gxi), float(gyi)
        valid[i] = True
    return {"z": z, "gx": gx, "gy": gy, "valid": valid}


def _check_formulas(surfaces: list[Surf], rng: np.random.Generator) -> dict[str, float]:
    """Closed-form slope against mp.diff of the sag at 40 digits, and sag against the implicit sphere and cone."""
    worst: dict[str, float] = {}
    for surf in surfaces:
        err = mp.mpf(0)
        for _ in range(40):
            u, v = rng.uniform(-0.98, 0.98, 2)
            x, y = u * surf.semi_x * 0.7, v * surf.semi_y * 0.7
            if x == 0 and y == 0:
                continue
            z, gx, gy = sag_slope(surf, x, y)
            dzdx = mp.diff(lambda t, y=y, surf=surf: sag_slope(surf, t, y)[0], x, h=mp.mpf("1e-10"))
            dzdy = mp.diff(lambda t, x=x, surf=surf: sag_slope(surf, x, t)[0], y, h=mp.mpf("1e-10"))
            err = max(err, abs(dzdx - gx), abs(dzdy - gy))
        worst[surf.name] = float(err)
    # independent closed forms: the sphere (x^2 + y^2 + (z - R)^2 = R^2), the cone, the cylinder
    la1131 = [s for s in surfaces if s.name == "LA1131_s1"][0]
    radius = 1 / mp.mpf(la1131.curv)
    z, _, _ = sag_slope(la1131, 7.0, -3.0)
    worst["implicit_sphere"] = float(abs(49 + 9 + (z - radius) ** 2 - radius**2))
    cone = [s for s in surfaces if s.name == "AX2510-A_s2"][0]
    z, gx, gy = sag_slope(cone, 3.0, 4.0)
    worst["implicit_cone"] = float(
        abs(z - mp.mpf("-0.1763269807085") * 5) + abs(mp.sqrt(gx**2 + gy**2) - mp.mpf("0.1763269807085"))
    )
    rod = [s for s in surfaces if s.name == "45-940_s1"][0]
    radius = 1 / mp.mpf(rod.curv)
    z, _, gy = sag_slope(rod, 3.0, 1.0)
    worst["implicit_cylinder"] = float(abs(1 + (z - radius) ** 2 - radius**2) + abs(gy - 1 / mp.sqrt(radius**2 - 1)))
    return worst


def _planted(surfaces: list[Surf], rng: np.random.Generator) -> list[dict]:
    """A comparison that cannot fail is worthless: plant defects in a copy of the formula and show they trip 1e-4."""
    out = []
    asphere = [s for s in surfaces if s.name == "AL100200G_s1"][0]
    pts = np.stack((asphere.semi_x * np.sqrt(rng.uniform(0, 1, 200)), np.zeros(200)), axis=1)
    good = evaluate(asphere, pts)
    no_a6 = Surf(asphere.lens, asphere.index, asphere.kind, asphere.curv, asphere.conic, asphere.parm[:2], 50.0, 50.0)
    bad = evaluate(no_a6, pts)
    out.append(
        {"name": "AL100200G without alpha_3", "z_err": float(np.max(np.abs(bad["z"] - good["z"]))), "trips": 1e-4}
    )
    wrong_k = Surf(asphere.lens, asphere.index, asphere.kind, asphere.curv, "-0.99", asphere.parm, 50.0, 50.0)
    bad = evaluate(wrong_k, pts)
    out.append(
        {"name": "AL100200G conic -0.99 for -1", "z_err": float(np.max(np.abs(bad["z"] - good["z"]))), "trips": 1e-4}
    )
    rod = [s for s in surfaces if s.name == "45-940_s1"][0]
    pts = np.stack((np.zeros(200), rod.semi_y * rng.uniform(0, 0.9, 200)), axis=1)
    good = evaluate(rod, pts)
    wrong_c = Surf(rod.lens, rod.index, rod.kind, "0.667", rod.conic, rod.parm, rod.semi_x, rod.semi_y)
    bad = evaluate(wrong_c, pts)
    out.append(
        {"name": "45-940 curvature 0.667 for 2/3", "z_err": float(np.max(np.abs(bad["z"] - good["z"]))), "trips": 1e-4}
    )
    return out


def main() -> None:
    surfaces = all_surfaces()
    for surf in surfaces:
        print(surf.name, surf.kind, surf.curv, surf.conic, surf.parm, surf.semi_x, surf.semi_y)
    rng = np.random.default_rng(20261105)
    formula = _check_formulas(surfaces, rng)
    print("closed form vs numeric differentiation and implicit forms:", json.dumps(formula, indent=1))
    if max(formula.values()) > 1e-20:
        print("FORMULA CHECK FAILED", file=sys.stderr)
    planted = _planted(surfaces, rng)
    for item in planted:
        print("planted:", item, "TRIPS" if item["z_err"] > item["trips"] else "does not trip")
    payload: dict[str, np.ndarray] = {}
    n_uniform = 20000
    start = time.perf_counter()
    for surf in surfaces:
        sets = points_for(surf, rng, n_uniform)
        limit = conic_limit_points(surf)
        if limit.size:
            sets["limit"] = limit
        for set_name, pts in sets.items():
            res = evaluate(surf, pts)
            key = f"{surf.name}/{set_name}"
            payload[key + "/pts"] = pts
            for field, values in res.items():
                payload[f"{key}/{field}"] = values
    print(f"reference evaluated in {time.perf_counter() - start:.1f} s, {len(payload)} arrays")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "e5_ref.npz", **payload)
    print("wrote", OUT / "e5_ref.npz")


if __name__ == "__main__":
    main()
