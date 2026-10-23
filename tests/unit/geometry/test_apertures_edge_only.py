"""aperture_mask runs its sub-grid on edge pixels only (W6 perf-cache): bit-identical to the full sub-grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import Aperture, make_surface
from optray.geometry import apertures
from optray.geometry.apertures import _mask_subgrid, aperture_mask

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"
SUPERSAMPLES = (1, 2, 3, 4, 5, 8)  # odd and even sub-grids


def _reference(surface, x, y, dx, dy, s):
    xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if not surface.apertures:
        return np.ones(xb.shape)
    return _mask_subgrid(surface, xb, yb, dx, dy, s)


def _random_aperture(rng):
    kind = rng.choice(["circ", "rect"])
    a = float(rng.uniform(0.02, 3.0))
    b = float(rng.uniform(0.02, 3.0)) if kind == "rect" else a
    r_min = float(rng.uniform(0.0, 0.8) * a) if kind == "circ" and rng.random() < 0.3 else 0.0
    return Aperture(
        kind, r_min, a, b, float(rng.normal(0.0, 0.5)), float(rng.normal(0.0, 0.5)), bool(rng.random() < 0.25)
    )


def _edge_points(ap, dx, dy, s, rng, n=64):
    """Points whose sub-samples land exactly on the aperture's edges, and ±1 ulp of that."""
    offsets = (np.arange(s) + 0.5) / s - 0.5
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    radii = [ap.a] + ([ap.r_min] if ap.r_min else [])
    xs, ys = [], []
    for r in radii:
        ex, ey = ap.dx + r * np.cos(phi), ap.dy + r * np.sin(phi)
        if ap.kind == "rect":
            ex = ap.dx + np.where(rng.random(n) < 0.5, ap.a, -ap.a)
            ey = ap.dy + rng.uniform(-ap.b, ap.b, n)
        o = rng.choice(offsets, (2, n))
        cx, cy = ex - o[0] * dx, ey - o[1] * dy  # a sub-sample centre on the edge
        for px, py in ((cx, cy), (np.nextafter(cx, np.inf), cy), (np.nextafter(cx, -np.inf), np.nextafter(cy, np.inf))):
            xs.append(px)
            ys.append(py)
    return np.concatenate(xs), np.concatenate(ys)


def test_edge_only_mask_equals_the_full_subgrid_on_random_apertures():
    """Randomized property: circ (with and without r_min) and rect apertures, decentred, obscurations, one or two per
    surface, sizes near the pitch, pitches 0.5-5 px of the edge scale, odd and even sub-grids, random points and
    points whose sub-samples sit exactly on an edge ±1 ulp: np.array_equal with the full sub-grid."""
    rng = np.random.default_rng(20261023)
    checked = 0
    for _ in range(300):
        aps = tuple(_random_aperture(rng) for _ in range(int(rng.integers(1, 3))))
        surface = make_surface(1, apertures=aps)
        scale = min(min(ap.a, ap.b) for ap in aps)
        px = scale / float(rng.uniform(0.5, 5.0))  # 0.5-5 pixels across the edge scale
        dx, dy = px, px * float(rng.choice([1.0, rng.uniform(0.5, 2.0)]))
        s = int(rng.choice(SUPERSAMPLES))
        x = rng.uniform(-4.0, 4.0, 400)
        y = rng.uniform(-4.0, 4.0, 400)
        for ap in aps:
            ex, ey = _edge_points(ap, dx, dy, s, rng)
            x, y = np.concatenate([x, ex]), np.concatenate([y, ey])
        got = aperture_mask(surface, x, y, dx, dy, s)
        want = _reference(surface, x, y, dx, dy, s)
        np.testing.assert_array_equal(got, want, err_msg=f"{aps} dx={dx} dy={dy} s={s}")
        checked += int(np.count_nonzero((want > 0.0) & (want < 1.0)))
    assert checked > 1000  # premise: many edge pixels were exercised


def test_edge_only_mask_on_grids_broadcast_axes_and_negative_pitch():
    """Regular grids (broadcast axes) and a negative pitch take the same values as the full sub-grid."""
    surface = make_surface(
        1,
        apertures=(
            Aperture("circ", 0.3, 1.25, 1.25, 0.1, -0.05, False),
            Aperture("rect", 0.0, 0.2, 2.0, 0.0, 0.0, True),
        ),
    )
    c = (np.arange(256) - 128) * 0.0117
    for x, y, dx in ((c[None, :], c[:, None], 0.0117), (c[None, :], c[:, None], -0.0117)):
        np.testing.assert_array_equal(aperture_mask(surface, x, y, dx, dx), _reference(surface, x, y, dx, dx, 4))


def test_other_kinds_and_nan_take_the_full_subgrid():
    """An ellipse on the surface runs the full sub-grid everywhere; NaN centres are edge pixels (same values)."""
    ell = make_surface(1, apertures=(Aperture("ellip", 0.0, 1.0, 0.5, 0.0, 0.0, False),))
    x, y = np.random.default_rng(1).uniform(-1.5, 1.5, (2, 500))
    np.testing.assert_array_equal(aperture_mask(ell, x, y, 0.05, 0.05), _reference(ell, x, y, 0.05, 0.05, 4))
    circ = make_surface(1, apertures=(Aperture("circ", 0.0, 1.0, 1.0, 0.0, 0.0, False),))
    x = np.array([np.nan, 0.0, 2.0])
    np.testing.assert_array_equal(
        aperture_mask(circ, x, 0.0 * x, 0.05, 0.05), _reference(circ, x, 0.0 * x, 0.05, 0.05, 4)
    )


@pytest.mark.parametrize("preview", [True, False])
def test_45_089_cache_fields_are_bit_identical_with_and_without_the_edge_only_mask(preview, monkeypatch):
    """45-089 (r = 1.25 mm apertures on all three faces clip the AC-18 beam): the wave pipeline's fields on planes
    before, in and after the doublet equal those of the full sub-grid mask bit for bit."""
    from optray.glass.catalog import default_glass_provider
    from optray.wave import pipeline as pl
    from optray.wave.surface_op import inverse_aim, thin

    module, attr = ENTRYPOINTS["load_zmx"].split(":")
    system = getattr(__import__(module, fromlist=[attr]), attr)(DATA / "45-089.zmx").system
    glass = default_glass_provider()
    source = LaserSource(0.6328, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=256, preview_n=128, auto_promote=False)
    planes = (-10.0, 0.0, 1.0, 2.5, 3.0, 4.0, 20.0)

    def fields():
        cache = pl.WavePipeline(system, glass, source, grid, "ray").build_cache(preview=preview)
        return [np.asarray(cache.at(s).u).copy() for s in planes]

    fast = fields()

    def full(surface, x, y, dx, dy, supersample=apertures.APERTURE_SUPERSAMPLE):
        return _reference(surface, x, y, dx, dy, supersample)

    for module_ in (inverse_aim, thin):
        monkeypatch.setattr(module_, "aperture_mask", full)
    for s, a, b in zip(planes, fast, fields(), strict=True):
        np.testing.assert_array_equal(a, b, err_msg=f"s = {s}")
    assert any(0.0 < float(np.abs(a).max()) for a in fast)
