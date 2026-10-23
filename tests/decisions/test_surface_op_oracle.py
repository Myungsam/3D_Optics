"""Decision (a): the a2 surface operator against an exact traced wavefront (K1, R14).

Plan §2.3(a) l.76-101 and R14 l.835; I0 decisions D14 (factory planes) and D18 (phase = −k0·OPL,
thin element ``exp(+i·k0·(n′ − n)·sag)``). Test-first: implementations are loaded lazily through
``ENTRYPOINTS``; the tests were ``wip`` until the hybrid operator landed (released at I4, lead D2).
Tolerances come from ``[operator]`` in ``tests/data/ac_constants.toml``.

Oracle
------
A collimated beam along +z meets the surface at (h, sag(h)). The oracle refracts it with vector
Snell in the meridional plane and carries it back (virtually, since sag > 0) to the output tangent
plane z = 0. That gives the landing height x(h) and OPL(h) = n·sag + n′·t (t < 0), so the exact
wavefront on the output plane is φ(x(h)) = −k0·OPL(h). The surfaces are rotationally symmetric, so
this 1-D radial oracle covers the 2-D field. Sag and slope use the plain conic + even-polynomial
formula written here, not the geometry module.

To leading order in c·h the remap term is T = (n′ − 1)²c³h⁴/(4n′) (Critic, K1). With the D18 sign
the thin element is a1 = true + k0·T, and applying the OPD at the input height without remapping
gives true + 2·k0·T. ``test_oracle_reproduces_remap_term`` pins the oracle to that result.

Phase errors are compared wrapped, after removing the intensity-weighted piston. A wrapped RMS is
a lower bound of the true RMS, which is conservative for the negative control; an operator that is
wrong by many waves still shows a wrapped RMS near 0.29 waves, far above λ/20.
"""

from __future__ import annotations

import tomllib

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import INTERSECT_TOL_MM, RayBundle
from optray.contracts.wave_types import (
    ENERGY_LOSS_WARN_REL,
    GRID_N_DEFAULT,
    GRID_N_PREVIEW,
    INDEX_MATCH_TOL,
    ISOTROPY_TOL,
    Field,
    pilot_from_waist,
)
from optray.contracts.zmx_types import make_surface

pytestmark = [pytest.mark.ac("AC-11")]


def _load_operator_constants() -> dict:
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))["operator"]


OP = _load_operator_constants()

TAPER_FRACTION = 0.1  # cos² roll-off outside the filled radius, as a fraction of it
WINDOW_MARGIN = 1.25  # grid half-width over the outer edge of the roll-off
GAUSS_WINDOW_W = 4.0  # weak case: grid half-width in beam radii
GAUSS_ORACLE_W = 3.0  # oracle self-check height in beam radii
FD_STEP_MM = 1e-6  # oracle Newton: central-difference step of the landing map
ORACLE_MAX_ITER = 50

# LA1131 SURF 1 (tests/data/zmx/LA1131.zmx CURV) and N-BK7 nd, for the implementation-free check.
LA1131_S1_CURV = 3.883495145631069700e-002
NBK7_ND = 1.5168
SIGN_TEST_F_MM = 100.0  # lead sign rule: a converging f = 100 mm element focuses at +100 mm


# --- independent oracle (plain numpy) -------------------------------------------------------


def _oracle_sag(surface, r):
    """Sag z(r) and slope dz/dr of a STANDARD or EVENASPH surface: conic + Σ α_i r^(2i)."""
    assert surface.kind in ("STANDARD", "EVENASPH"), f"oracle has no sag for {surface.kind}"
    c, k = surface.curv, surface.conic
    root = np.sqrt(1.0 - (1.0 + k) * c * c * r * r)
    z = c * r * r / (1.0 + root)
    slope = c * r / root
    if surface.kind == "EVENASPH":
        for i, alpha in surface.parm:
            if 1 <= i <= 8:
                z = z + alpha * r ** (2 * i)
                slope = slope + 2 * i * alpha * r ** (2 * i - 1)
    return z, slope


def _oracle_land(surface, n1, n2, h):
    """Collimated ray at height h: landing height on the output plane z = 0 and OPL from z = 0."""
    z, slope = _oracle_sag(surface, h)
    norm = np.sqrt(1.0 + slope * slope)
    nx, nz = -slope / norm, 1.0 / norm  # unit normal pointing to +z
    mu = n1 / n2
    cos_i = nz  # incoming direction is (0, 1)
    cos_t = np.sqrt(1.0 - mu * mu * (1.0 - cos_i * cos_i))
    g = cos_t - mu * cos_i
    dir_x, dir_z = g * nx, mu + g * nz
    t = -z / dir_z  # negative: the path back to z = 0 is virtual
    return h + t * dir_x, n1 * z + n2 * t


def _oracle_phase(surface, n1, n2, wl_um, r):
    """Exact phase −k0·OPL at output radius r, inverting the landing map by Newton."""
    r = np.asarray(r, dtype=float)
    h = r.copy()
    for _ in range(ORACLE_MAX_ITER):
        x, _ = _oracle_land(surface, n1, n2, h)
        x_hi, _ = _oracle_land(surface, n1, n2, h + FD_STEP_MM)
        x_lo, _ = _oracle_land(surface, n1, n2, h - FD_STEP_MM)
        step = (x - r) / ((x_hi - x_lo) / (2.0 * FD_STEP_MM))
        h = h - step
        if np.max(np.abs(step), initial=0.0) <= INTERSECT_TOL_MM:
            break
    else:
        raise AssertionError("oracle landing-map inversion did not converge")
    k0 = 2.0 * np.pi / (wl_um * 1e-3)
    return -k0 * _oracle_land(surface, n1, n2, h)[1]


def _remap_term_mm(surface, n2, h):
    """Critic K1 leading-order remap OPL T = (n − 1)²c³h⁴/(4n), air on the input side."""
    return (n2 - 1.0) ** 2 * surface.curv**3 * h**4 / (4.0 * n2)


def _fixture_surface(part, index):
    """(Surface, GLAS name) of SURF ``index`` built from the fixture text (CURV, CONI, PARM), without the loader."""
    from pathlib import Path

    raw = (Path(__file__).resolve().parents[1] / "data" / "zmx" / f"{part}.zmx").read_bytes()
    text = raw.decode("utf-16") if raw[:2] == b"\xff\xfe" else raw.decode("ascii")
    fields = {"kind": "STANDARD", "curv": 0.0, "conic": 0.0, "parm": [], "glas": None}
    current = None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "SURF":
            current = int(f[1])
        elif current == index and f[0] == "TYPE":
            fields["kind"] = f[1]
        elif current == index and f[0] in ("CURV", "CONI"):
            fields["curv" if f[0] == "CURV" else "conic"] = float(f[1])
        elif current == index and f[0] == "PARM":
            fields["parm"].append((int(f[1]), float(f[2])))
        elif current == index and f[0] == "GLAS":
            fields["glas"] = f[1]
    surface = make_surface(
        index, fields["kind"], curv=fields["curv"], conic=fields["conic"], parm=tuple(sorted(fields["parm"]))
    )
    return surface, fields["glas"]


def _n_fixture_glass(name, wl_um):
    """Sellmeier (formula 2: n² = 1 + c0 + Σ Bᵢλ²/(λ² − Cᵢ)) of the ``tests/data/glass_fixture.json`` record."""
    import json
    from pathlib import Path

    records = json.loads((Path(__file__).resolve().parents[1] / "data" / "glass_fixture.json").read_text("utf-8"))
    rec = next(r["record"] for r in records if r["record"]["name"] == name)
    assert rec["formula"] == "formula 2", rec["formula"]
    c = rec["coefficients"]
    l2 = wl_um * wl_um
    return float(np.sqrt(1.0 + c[0] + sum(c[i] * l2 / (l2 - c[i + 1]) for i in (1, 3, 5))))


# --- helpers ----------------------------------------------------------------------------------


def _entry(key):
    import importlib

    module, _, name = ENTRYPOINTS[key].partition(":")
    return getattr(importlib.import_module(module), name)


def _fixture_path(part):
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "data" / "zmx" / f"{part}.zmx"


def _grid(n, dx):
    c = (np.arange(n) - n // 2) * dx
    return np.meshgrid(c, c)  # x[iy, ix], y[iy, ix]; chief ray at (n//2, n//2)


def _total_field(field):
    """``u · exp(i·φ_ref)`` on the field's own grid (Field docstring, D10, D18)."""
    ny, nx = field.u.shape
    x, y = np.meshgrid((np.arange(nx) - nx // 2) * field.dx, (np.arange(ny) - ny // 2) * field.dy)
    k0, rep = field.k0_per_mm, field.representation
    if rep == "plane":
        ref = np.zeros_like(x)
    elif rep == "sphere_quad":
        q = np.linalg.inv(field.ref_Q).real
        ref = -0.5 * k0 * (q[0, 0] * x * x + (q[0, 1] + q[1, 0]) * x * y + q[1, 1] * y * y)
    elif rep == "sphere_exact":
        rx, ry = field.ref_R
        if np.isinf(rx) or np.isinf(ry):
            isotropic = rx == ry
        else:
            isotropic = abs(rx - ry) <= ISOTROPY_TOL * max(abs(rx), abs(ry))
        assert isotropic, f"rotationally symmetric case needs equal ref_R, got {field.ref_R}"
        if np.isinf(rx):
            ref = np.zeros_like(x)
        else:
            ref = -k0 * field.n * np.sign(rx) * (np.sqrt(x * x + y * y + rx * rx) - abs(rx))
    else:
        pytest.fail(f"surface operator returned a {rep!r} field; expected a plane-sampled field")
    return x, y, field.u.astype(np.complex128) * np.exp(1j * ref)


def _rms_waves(err_rad, weight):
    """Weighted RMS (waves) of a wrapped phase error after removing the weighted piston."""
    w = weight / weight.sum()
    piston = np.angle(np.sum(w * np.exp(1j * err_rad)))
    e = np.angle(np.exp(1j * (err_rad - piston)))
    return float(np.sqrt(np.sum(w * e * e)) / (2.0 * np.pi))


class _Case:
    """A fixture lens surface with its axial chief ray and an input field on the input plane."""

    def __init__(self, part, surface_index, wl_um):
        result = _entry("load_zmx")(_fixture_path(part))
        assert result.ok, f"{part}: {result.message}"
        self.system = result.system
        self.glass = _entry("default_glass_provider")()
        self.index = surface_index
        self.surface = self.system.surfaces[surface_index]
        self.wl_um = wl_um
        n = self.glass.indices(self.system, wl_um)
        self.n1, self.n2 = n[surface_index - 1], n[surface_index]
        self.frame = _entry("surface_frames")(self.system)[surface_index]
        m = np.asarray(self.frame.matrix, dtype=float)
        origin, axis = m[:3, 3], m[:3, 2]
        bundle = RayBundle(pos=(origin - axis)[None, :], dir=axis[None, :], wl_um=wl_um, surface_index=surface_index)
        self.chief = _entry("trace")(self.system, bundle, self.glass, start_surface=surface_index)
        assert self.chief.valid.all(), "axial chief ray failed"
        self.field = None
        self.pilot = None
        self.r_land_max = None

    def set_input(self, amplitude, dx, w0_mm):
        # Surface 1 vertex is s = 0 (D19); the beam is collimated with its waist on the input plane.
        self.field = Field(
            u=amplitude.astype(np.complex64),
            dx=dx,
            dy=dx,
            wl0_um=self.wl_um,
            n=self.n1,
            s_mm=0.0,
            representation="plane",
            ref_Q=None,
            ref_R=None,
            frame=self.frame,
        )
        self.pilot = pilot_from_waist((w0_mm, w0_mm), (0.0, 0.0), 0.0, self.n1, self.wl_um, self.frame)

    def operate(self, key, **kwargs):
        factory = _entry(key)
        op = factory(self.system, self.glass, self.chief, self.index, self.wl_um, n_rays=OP["n_rays_grid"], **kwargs)
        return op, op(self.field, self.pilot)

    def parabasal_seed(self):
        mats = _entry("parabasal_matrices")(self.system, self.chief, self.wl_um, self.glass)

        def seed(i):
            return np.asarray(mats[i - self.chief.start_surface], dtype=float)

        return seed

    def error_vs_oracle_waves(self, field):
        """Wrapped RMS phase error against the oracle inside the filled pupil."""
        x, y, total = _total_field(field)
        r = np.hypot(x, y)
        inside = r <= self.r_land_max
        assert np.all(np.abs(field.u[inside]) > 0), "operator left holes inside the filled pupil"
        phi = _oracle_phase(self.surface, self.n1, self.n2, self.wl_um, r[inside])
        err = np.angle(total[inside] * np.exp(-1j * phi))
        return _rms_waves(err, np.abs(total[inside]) ** 2)


_CASES: dict = {}


def _filled_case(cfg):
    """Flat top-hat over ``fill_diameter_mm`` (cos² roll-off outside it) on ``surface`` of ``part``."""
    wl_um = OP["a2_vs_traced"]["lambda_um"]
    key = (cfg["part"], cfg["surface"], cfg["fill_diameter_mm"], wl_um)
    if key not in _CASES:
        case = _Case(cfg["part"], cfg["surface"], wl_um)
        radius = 0.5 * cfg["fill_diameter_mm"]
        taper = TAPER_FRACTION * radius
        dx = 2.0 * WINDOW_MARGIN * (radius + taper) / GRID_N_DEFAULT
        x, y = _grid(GRID_N_DEFAULT, dx)
        edge = np.clip((np.hypot(x, y) - radius) / taper, 0.0, 1.0)
        case.set_input(np.cos(0.5 * np.pi * edge) ** 2, dx, radius)
        # Compare where the input is flat: rays from h ≤ radius land at r ≤ x(radius).
        case.r_land_max = float(_oracle_land(case.surface, case.n1, case.n2, np.array(radius))[0])
        _CASES[key] = case
    return _CASES[key]


def _gaussian_case(cfg):
    """Collimated Gaussian of 1/e² radius ``w_mm`` on ``surface`` of ``part``, primary wavelength."""
    key = (cfg["part"], cfg["surface"], cfg["w_mm"])
    if key not in _CASES:
        result = _entry("load_zmx")(_fixture_path(cfg["part"]))
        assert result.ok, f"{cfg['part']}: {result.message}"
        wl_um = result.system.wavelengths_um[result.system.primary_wl_index]
        case = _Case(cfg["part"], cfg["surface"], wl_um)
        w = cfg["w_mm"]
        dx = 2.0 * GAUSS_WINDOW_W * w / GRID_N_PREVIEW
        x, y = _grid(GRID_N_PREVIEW, dx)
        case.set_input(np.exp(-(x * x + y * y) / (w * w)), dx, w)
        _CASES[key] = case
    return _CASES[key]


# --- oracle self-checks -------------------------------------------------------------------------


def test_oracle_sign_converging_surface_focuses_downstream():
    """D18: near the axis the oracle wavefront of a surface with f′ = +100 mm (in glass) is the
    converging exact sphere R = −f′, centred at s = +100 mm."""
    cfg = OP["weak_surface"]
    wl_um = OP["a2_vs_traced"]["lambda_um"]
    f_mm = SIGN_TEST_F_MM
    surface = make_surface(1, "STANDARD", curv=NBK7_ND / ((NBK7_ND - 1.0) * f_mm))
    r = np.array([cfg["w_mm"]])
    k0 = 2.0 * np.pi / (wl_um * 1e-3)
    radius = -f_mm
    sphere = -k0 * NBK7_ND * np.sign(radius) * (np.sqrt(r * r + radius * radius) - abs(radius))
    exact = _oracle_phase(surface, 1.0, NBK7_ND, wl_um, r)
    np.testing.assert_allclose((exact - sphere) / (2.0 * np.pi), 0.0, rtol=0, atol=cfg["tol_rms_waves"])


def test_oracle_reproduces_remap_term():
    """Thin-element phase minus the exact traced phase equals +k0·T at leading order."""
    cfg = OP["weak_surface"]
    surface = make_surface(1, "STANDARD", curv=LA1131_S1_CURV)
    wl_um = OP["a2_vs_traced"]["lambda_um"]
    r = np.array([GAUSS_ORACLE_W * cfg["w_mm"]])
    k0 = 2.0 * np.pi / (wl_um * 1e-3)
    exact = _oracle_phase(surface, 1.0, NBK7_ND, wl_um, r)
    thin = k0 * (NBK7_ND - 1.0) * _oracle_sag(surface, r)[0]
    remap_waves = _remap_term_mm(surface, NBK7_ND, r) / (wl_um * 1e-3)
    assert remap_waves[0] > cfg["tol_rms_waves"]
    np.testing.assert_allclose((thin - exact) / (2.0 * np.pi), remap_waves, rtol=0, atol=cfg["tol_rms_waves"])


@pytest.mark.parametrize(
    ("operator", "key"), [("a1", "a1_error_waves_at_42p5mm"), ("no_remap", "no_remap_error_waves_at_42p5mm")]
)
def test_oracle_error_at_the_fill_edge_matches_frozen_value(operator, key):
    """[operator.a1_negative_control]: (φ_op − φ_exact)/2π at output r = fill_diameter/2 on AL100200G S1 with the
    D18 sign. a1 = thin element k0·(n′ − 1)·sag(r); no_remap = −k0·OPL(h) applied at the input height h = r."""
    cfg = OP["a1_negative_control"]
    surface, glass = _fixture_surface(cfg["part"], cfg["surface"])
    assert surface.kind == "EVENASPH"
    wl_um = OP["a2_vs_traced"]["lambda_um"]
    n2 = _n_fixture_glass(glass, wl_um)
    r = np.array([0.5 * cfg["fill_diameter_mm"]])
    k0 = 2.0 * np.pi / (wl_um * 1e-3)
    exact = _oracle_phase(surface, 1.0, n2, wl_um, r)
    if operator == "a1":
        phase = k0 * (n2 - 1.0) * _oracle_sag(surface, r)[0]
    else:
        phase = -k0 * _oracle_land(surface, 1.0, n2, r)[1]
    np.testing.assert_allclose((phase - exact) / (2.0 * np.pi), cfg[key], rtol=cfg["tol_rel_error_waves"])


def test_oracle_sag_matches_entrypoint_evenasph_sag():
    """The in-test sag formula and ``sag.EVENASPH`` describe the same AL100200G SURF 1 (from the fixture text)."""
    cfg = OP["a2_vs_traced"]
    surface, _ = _fixture_surface(cfg["part"], cfg["surface"])
    assert surface.kind == "EVENASPH"
    r = np.linspace(0.0, 0.5 * cfg["fill_diameter_mm"], 257)
    z, dzdx, dzdy = _entry("sag.EVENASPH")(surface, r, np.zeros_like(r))
    z_oracle, slope_oracle = _oracle_sag(surface, r)
    np.testing.assert_allclose(z, z_oracle, rtol=0, atol=INTERSECT_TOL_MM)
    np.testing.assert_allclose(dzdx, slope_oracle, rtol=0, atol=INTERSECT_TOL_MM)
    np.testing.assert_allclose(dzdy, 0.0, rtol=0, atol=INTERSECT_TOL_MM)


# --- decision (a) -------------------------------------------------------------------------------


def test_a2_vs_traced_wavefront():
    """a2 (M3b-seeded) matches the exact traced virtual wavefront on AL100200G S1 to ≤ λ/20 RMS."""
    cfg = OP["a2_vs_traced"]
    case = _filled_case(cfg)
    _, result = case.operate("surface_op.ray", jacobian_seed=case.parabasal_seed())
    assert case.error_vs_oracle_waves(result.field) <= cfg["tol_rms_waves"]
    # I3 V2: the filled beam passes S1 unclipped, so the operator must keep its power.
    assert abs(result.diagnostics["energy_ratio"] - 1.0) <= ENERGY_LOSS_WARN_REL


def test_a1_negative_control():
    """The a1 thin element misses the traced wavefront on AL100200G S1 by ≥ λ/10 RMS."""
    cfg = OP["a1_negative_control"]
    case = _filled_case(cfg)
    _, result = case.operate("surface_op.thin")
    assert case.error_vs_oracle_waves(result.field) >= cfg["min_rms_waves"]


def test_hybrid_selects_ray_model_on_strong_surface():
    """a3 measures a1 against a2 on AL100200G S1 and picks the ray operator."""
    case = _filled_case(OP["a1_negative_control"])
    op, _ = case.operate("surface_op.hybrid")
    assert op.model == "ray"
    assert op.probe_rms_waves >= OP["a1_negative_control"]["min_rms_waves"]


def test_weak_surface_agreement():
    """On LA1131 S1 with w = 1 mm, a1 and a2 phases agree to ≤ λ/50 RMS (intensity weighted)."""
    cfg = OP["weak_surface"]
    case = _gaussian_case(cfg)
    _, ray = case.operate("surface_op.ray")
    _, thin = case.operate("surface_op.thin")
    f2, f1 = ray.field, thin.field
    assert (f2.u.shape, f2.dx, f2.dy) == (f1.u.shape, f1.dx, f1.dy), "a1 and a2 must share the output grid"
    _, _, t2 = _total_field(f2)
    _, _, t1 = _total_field(f1)
    assert _rms_waves(np.angle(t2 * np.conj(t1)), np.abs(t2) ** 2) <= cfg["tol_rms_waves"]


def test_factory_self_seeds_without_jacobian_seed():
    """``jacobian_seed=None`` is accepted; the self-seeded a2 still meets λ/20 on AL100200G S1."""
    cfg = OP["a2_vs_traced"]
    case = _filled_case(cfg)
    op, result = case.operate("surface_op.ray", jacobian_seed=None)
    assert op.model == "ray"
    assert case.error_vs_oracle_waves(result.field) <= cfg["tol_rms_waves"]


def test_a2_output_plane_is_surface_tangent_plane():
    """D14: a single-surface a2 lands on the S1 output tangent plane (s = 0 on axis, in the glass)."""
    case = _filled_case(OP["a2_vs_traced"])
    _, result = case.operate("surface_op.ray")
    assert abs(result.field.s_mm) <= OP["newton_tol_mm"]
    assert abs(result.pilot.s_mm) <= OP["newton_tol_mm"]
    assert abs(result.field.n - case.n2) <= INDEX_MATCH_TOL
