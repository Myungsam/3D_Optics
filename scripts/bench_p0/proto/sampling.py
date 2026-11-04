"""Sampling rules of the two-arm sum: plan §3.3 lines 237-262, checked ranges F15-F17b, F28-F33 (lane sheet p0-compose).

Pure numpy, no ``optray`` import. Units here: wavelength, OPD and group OPD in µm, wavenumber ``sigma = 1/λ`` in 1/µm.
Emitter coordinates and sizes only meet through ratios, so ``u`` needs ``a`` and the slope in matching units.

Spectrum (Gaussian in wavelength, the only shape the rules cover, plan line 246)
    ``Band(center_um, fwhm_um)`` gives ``sigma0``, ``delta_sigma``, ``s_sigma``, ``delta_fwhm_um``, ``sigma_lo``,
    ``sigma_hi`` (``sigma0 ± 4.5 s_sigma``) and ``lam_min_um``. ``fwhm_um = 0`` is monochromatic: one node, no window.
    ``n_sigma(band, d_max_um)`` is ``⌈9·s_σ·(D_max + 3Δ_FWHM)⌉ + 1``. ``spectrum_nodes(band, n=...)`` or
    ``spectrum_nodes(band, d_max_um=...)`` returns ``SpectralNodes(sigma, weight, truncated)``: a uniform trapezoid with
    ``weight ∝ S_λ(1/σ)·λ²`` summing to 1. ``lam_range_um=(lo, hi)`` cuts the band to a glass's valid range and
    renormalizes (``truncated=True``, warning ``spectrum_truncated``); ``n_sigma`` then uses the cut span.
    ``gamma_rule(nodes, D_um, opl_um=None, window_um=None)`` is the sum ``Σ w exp(−i2πσ(D + OPL(σ)))``.

Group OPD and window
    Every number below is per frame (one scan point), maximized over pixels, emitters and σ; never use the frame centre
    alone (plan line 240, F17: a ``D_max`` of ``spread + 6Δ_FWHM`` breaks at L = 10 mm with error 0.2).
    ``frame_d_max(band, group_um, delta_min_um, delta_max_um)`` takes the arm-pair group OPD
    ``G(σ) = d/dσ[σ·OPL_ab(σ)]`` on σ samples and the pixel range of ``Δ_ab`` and returns ``FrameDMax``: ``d_max_um``
    (capped by the window at ``2·D_spread + 6Δ_FWHM``, F32), ``raw_um``, ``d_g_um`` (``G(σ0)``), ``d_spread_um`` (one
    side) and ``window_um``. ``window_half_width(band, d_spread_um)`` is ``D_spread + 6Δ_FWHM`` (``inf`` for a laser).
    ``window_mask(group_at_sigma0_um, band, d_spread_um)`` is ``True`` where the interference term is kept; apply it per
    emitter and per pixel with ``group_at_sigma0_um = Δ_ab(P) + D_g`` (F33: a window from the centre emitter is wrong).

Emitter rule (one axis at a time)
    ``m_rule(u, s_over_w=0, local_over_w=0, m_cap=161)`` implements plan lines 250-259 and returns ``AxisRule``: ``m``
    (points to use), ``m_required``, the parts ``m_quad``, ``m_coherence``, ``m_shift``, ``m_local``, and the cap
    outcome ``zero_mutual`` (coherence needs more than the cap: set this axis's interference term to 0, warning
    ``coherence_undersampled``) and ``intensity_untrusted`` (shift or imaging needs more than the cap: intensity is
    wrong, warning ``emitter_undersampled``, badge). Definitions: ``u = a·max|∂Δ_ab/∂x_e|/λ_min`` (``u_from_slope``;
    slope at the edge, not the edge difference, F30; single path: 0), ``s_over_w`` = S/w with S the full position
    difference of the two edge emitters at the detector and w the detector beam radius, ``local_over_w =
    2·a·max|∂ξ_det/∂x_e|/w_local``. ``emitter_grid(rule_x, rule_y, emitter_cap=4096)`` applies the product cap and
    returns ``EmitterGrid``. ``emitter_points(a, m)`` is the midpoint rule on ``[−a/2, a/2]``.

Chief-ray OPL
    ``fit_chebyshev_opl(fn, sigma_lo, sigma_hi, start=6, max_k=24, tol_rad=1e-3)`` traces ``fn(sigma) -> OPL_um`` at K
    Chebyshev nodes, checks the phase error at the midpoints between them and doubles K until it holds. It returns
    ``ChebyshevOPL``: callable, ``.group(sigma)`` for ``G(σ)``, ``k``, ``max_phase_err_rad``, ``converged``,
    ``n_evals``. Not converged means warning ``opl_chebyshev`` and the caller must not trust it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike, NDArray

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
COHERENCE_CONST = 4.0 * math.log(2.0) / math.pi  # Δ_FWHM = COHERENCE_CONST / Δσ
BAND_HALF_WIDTH_S = 4.5  # the band is σ0 ± 4.5 s_σ (plan line 239)
ALIAS_MARGIN_FWHM = 3.0  # δσ ≤ 1/(D_max + 3Δ_FWHM) keeps the nearest alias 3Δ_FWHM away
WINDOW_FWHM = 6.0  # |group OPD| > D_spread + 6Δ_FWHM: the interference term is set to 0 (plan line 244)
M_CAP = 161  # [ac38].m_cap, per axis: u = 80, |sinc| envelope ≤ 0.004
EMITTER_CAP = 4096  # [ac38].emitter_cap, per emitter grid
CHEB_START = 6
CHEB_MAX = 24
CHEB_TOL_RAD = 1e-3


@dataclass(frozen=True)
class Band:
    """A Gaussian spectrum in wavelength as the GUI enters it (``contracts.source_imaging_types.Spectrum``)."""

    center_um: float
    fwhm_um: float = 0.0

    def __post_init__(self) -> None:
        if not (self.center_um > 0.0 and self.fwhm_um >= 0.0 and self.fwhm_um < 2.0 * self.center_um):
            raise ValueError(f"invalid spectrum: center {self.center_um} um, FWHM {self.fwhm_um} um")

    @property
    def monochromatic(self) -> bool:
        return self.fwhm_um == 0.0

    @property
    def sigma0(self) -> float:
        return 1.0 / self.center_um

    @property
    def delta_sigma(self) -> float:
        half = 0.5 * self.fwhm_um
        return 1.0 / (self.center_um - half) - 1.0 / (self.center_um + half)

    @property
    def s_sigma(self) -> float:
        return self.delta_sigma / FWHM_PER_SIGMA

    @property
    def delta_fwhm_um(self) -> float:
        """Closed-form FWHM of |γ(D)| (0 for a laser is ``inf``); the wavelength Gaussian differs by order (Δλ/λ)²."""
        return COHERENCE_CONST / self.delta_sigma if not self.monochromatic else math.inf

    @property
    def sigma_lo(self) -> float:
        return self.sigma0 - BAND_HALF_WIDTH_S * self.s_sigma

    @property
    def sigma_hi(self) -> float:
        return self.sigma0 + BAND_HALF_WIDTH_S * self.s_sigma

    @property
    def lam_min_um(self) -> float:
        return 1.0 / self.sigma_hi

    def density(self, sigma: ArrayLike) -> NDArray[np.float64]:
        """``S_λ(1/σ)·λ²``, the spectrum per unit σ (not normalized)."""
        lam = 1.0 / np.asarray(sigma, dtype=np.float64)
        s_lam = self.fwhm_um / FWHM_PER_SIGMA
        return np.exp(-0.5 * ((lam - self.center_um) / s_lam) ** 2) * lam * lam


@dataclass(frozen=True, eq=False)
class SpectralNodes:
    """Uniform σ nodes and normalized trapezoid weights."""

    sigma: NDArray[np.float64]
    weight: NDArray[np.float64]
    truncated: bool = False

    @property
    def n(self) -> int:
        return self.sigma.size


def _cut_band(band: Band, lam_range_um: tuple[float, float] | None) -> tuple[float, float, bool]:
    lo, hi = band.sigma_lo, band.sigma_hi
    if lam_range_um is None:
        return lo, hi, False
    lam_lo, lam_hi = lam_range_um
    cut_lo, cut_hi = max(lo, 1.0 / lam_hi), min(hi, 1.0 / lam_lo)
    if cut_hi <= cut_lo:
        raise ValueError(f"the band {band} lies outside the valid range {lam_range_um}")
    return cut_lo, cut_hi, cut_lo > lo or cut_hi < hi


def n_sigma(band: Band, d_max_um: float, lam_range_um: tuple[float, float] | None = None) -> int:
    """``⌈span·(D_max + 3Δ_FWHM)⌉ + 1``, span = 9·s_σ unless cut; 1 for a laser (plan line 241)."""
    if band.monochromatic:
        return 1
    lo, hi, _ = _cut_band(band, lam_range_um)
    return math.ceil((hi - lo) * (abs(d_max_um) + ALIAS_MARGIN_FWHM * band.delta_fwhm_um)) + 1


def spectrum_nodes(
    band: Band,
    *,
    n: int | None = None,
    d_max_um: float | None = None,
    lam_range_um: tuple[float, float] | None = None,
) -> SpectralNodes:
    """The σ nodes of ``n`` points, or of the rule for ``d_max_um``. Exactly one of them must be given."""
    if (n is None) == (d_max_um is None):
        raise ValueError("spectrum_nodes takes exactly one of n and d_max_um")
    if band.monochromatic:
        return SpectralNodes(np.array([band.sigma0]), np.array([1.0]))
    count = n_sigma(band, d_max_um, lam_range_um) if n is None else n
    if count < 2:
        raise ValueError(f"a trapezoid needs at least 2 nodes, got {count}")
    lo, hi, truncated = _cut_band(band, lam_range_um)
    sigma = np.linspace(lo, hi, count)
    weight = band.density(sigma)
    weight[0] *= 0.5
    weight[-1] *= 0.5
    return SpectralNodes(sigma, weight / weight.sum(), truncated)


def gamma_rule(
    nodes: SpectralNodes,
    d_um: ArrayLike,
    opl_um: ArrayLike | None = None,
    window_um: float | None = None,
) -> NDArray[np.complex128]:
    """``Σ w exp(−i2πσ(D + OPL(σ)))`` for the OPDs ``d_um``; 0 where ``|D| > window_um`` (group OPD at σ0 is the
    caller's)."""
    d = np.asarray(d_um, dtype=np.float64)
    weight = nodes.weight if opl_um is None else nodes.weight * np.exp(-2j * np.pi * nodes.sigma * np.asarray(opl_um))
    flat = d.ravel()
    out = np.empty(flat.size, np.complex128)
    for start in range(0, flat.size, 4096):  # a few MB at a time
        chunk = flat[start : start + 4096]
        out[start : start + 4096] = np.exp(-2j * np.pi * np.outer(chunk, nodes.sigma)) @ weight
    if window_um is not None:
        out[np.abs(flat) > window_um] = 0.0
    return out.reshape(d.shape)


def window_half_width(band: Band, d_spread_um: float = 0.0) -> float:
    """``D_spread + 6Δ_FWHM``; a laser has no window."""
    return math.inf if band.monochromatic else abs(d_spread_um) + WINDOW_FWHM * band.delta_fwhm_um


def window_mask(group_at_sigma0_um: ArrayLike, band: Band, d_spread_um: float = 0.0) -> NDArray[np.bool_]:
    """``True`` where the interference term is kept. Call it per emitter and per pixel (plan line 244, F33)."""
    return np.abs(np.asarray(group_at_sigma0_um, dtype=np.float64)) <= window_half_width(band, d_spread_um)


@dataclass(frozen=True)
class FrameDMax:
    d_max_um: float
    raw_um: float
    d_g_um: float
    d_spread_um: float
    window_um: float


def frame_d_max(
    band: Band,
    group_um: ArrayLike,
    delta_min_um: float,
    delta_max_um: float,
    *,
    sigma: ArrayLike | None = None,
) -> FrameDMax:
    """``D_max`` of one frame from ``G(σ)`` on σ samples (``sigma``, default a uniform band grid) and the pixel range of
    ``Δ_ab``. With no σ dependence pass a scalar ``group_um``. See the module docstring."""
    group = np.atleast_1d(np.asarray(group_um, dtype=np.float64))
    if group.size == 1:
        d_g = float(group[0])
    else:
        grid = np.linspace(band.sigma_lo, band.sigma_hi, group.size) if sigma is None else np.asarray(sigma)
        d_g = float(np.interp(band.sigma0, grid, group))
    spread = float(np.max(np.abs(group - d_g)))
    raw = max(abs(float(group.max()) + delta_max_um), abs(float(group.min()) + delta_min_um))
    window = window_half_width(band, spread)
    return FrameDMax(min(raw, spread + window), raw, d_g, spread, window)


def u_from_slope(a: float, slope: float, lam_min_um: float) -> float:
    """``u = a·max|∂Δ_ab/∂x_e|/λ_min``; ``a·slope`` must come out in µm."""
    return abs(a * slope) / lam_min_um


def u_shear_opd(a_mm: float, f_mm: float, d_um: float, opd_um: float, lam_min_um: float) -> float:
    """``u`` of ``Δ(x_e) = OPD·cos α + d·sin α``, ``α = x_e/f``, at the edge emitter (plan §6.4a, F30)."""
    alpha = 0.5 * a_mm / f_mm
    return a_mm / f_mm * (abs(d_um * math.cos(alpha)) + abs(opd_um) * math.sin(alpha)) / lam_min_um


def m_quad(u: float, s_over_w: float) -> int:
    """The floor of the rule: 3, 5 or 15 (plan lines 252-254)."""
    if u <= 0.05 and s_over_w <= 0.2:
        return 3
    if u <= 0.2 and s_over_w <= 0.5:
        return 5
    return 15


@dataclass(frozen=True)
class AxisRule:
    m: int
    m_required: int
    m_quad: int
    m_coherence: int
    m_shift: int
    m_local: int
    u: float
    s_over_w: float
    zero_mutual: bool
    intensity_untrusted: bool

    @property
    def m_intensity(self) -> int:
        """Points the intensity alone needs: what is left when the interference term is 0."""
        return max(self.m_quad, self.m_shift, self.m_local)

    @property
    def warnings(self) -> tuple[str, ...]:
        out = []
        if self.zero_mutual:
            out.append("coherence_undersampled")
        if self.intensity_untrusted:
            out.append("emitter_undersampled")
        return tuple(out)


def m_rule(u: float, s_over_w: float = 0.0, local_over_w: float = 0.0, *, m_cap: int = M_CAP) -> AxisRule:
    """The emitter rule of plan lines 250-259 for one axis, with the per-axis cap of line 262."""
    if u < 0.0 or s_over_w < 0.0 or local_over_w < 0.0:
        raise ValueError(f"u, S/w and the imaging ratio must be >= 0, got {u}, {s_over_w}, {local_over_w}")
    floor = m_quad(u, s_over_w)
    coherence = max(math.ceil(18.0 * math.sqrt(u)), math.ceil(2.0 * u) + 1) if u > 0.2 else 0
    shift = math.ceil(3.0 * s_over_w) if s_over_w > 0.5 else 0
    local = math.ceil(local_over_w)
    required = max(floor, coherence, shift, local)
    zero_mutual = coherence > m_cap
    untrusted = max(shift, local) > m_cap
    m = max(floor, shift, local) if zero_mutual else required
    return AxisRule(min(m, m_cap), required, floor, coherence, shift, local, u, s_over_w, zero_mutual, untrusted)


@dataclass(frozen=True)
class EmitterGrid:
    mx: int
    my: int
    zero_mutual: bool
    intensity_untrusted: bool

    @property
    def warnings(self) -> tuple[str, ...]:
        out = []
        if self.zero_mutual:
            out.append("coherence_undersampled")
        if self.intensity_untrusted:
            out.append("emitter_undersampled")
        return tuple(out)


def emitter_grid(rule_x: AxisRule, rule_y: AxisRule, emitter_cap: int = EMITTER_CAP) -> EmitterGrid:
    """Both axes under the product cap. A cap that only the coherence conditions break zeroes the interference term
    (the true V is below the tolerance there, ``test_sampling``); one that the intensity conditions break shrinks the
    larger axis and marks the intensity untrusted."""
    zero = rule_x.zero_mutual or rule_y.zero_mutual
    untrusted = rule_x.intensity_untrusted or rule_y.intensity_untrusted
    mx, my = rule_x.m, rule_y.m
    if mx * my > emitter_cap and not zero:
        zero = True
        mx, my = min(rule_x.m_intensity, mx), min(rule_y.m_intensity, my)
    if mx * my > emitter_cap:
        untrusted = True
        if mx >= my:
            mx = max(1, emitter_cap // my)
        else:
            my = max(1, emitter_cap // mx)
    return EmitterGrid(mx, my, zero, untrusted)


def emitter_points(a: float, m: int) -> NDArray[np.float64]:
    """Midpoints of ``m`` equal cells on ``[−a/2, a/2]``; each carries weight ``1/m``."""
    return ((np.arange(m) + 0.5) / m - 0.5) * a


@dataclass(frozen=True, eq=False)
class ChebyshevOPL:
    """Interpolant of a chief-ray OPL over a σ band (see the module docstring)."""

    sigma_lo: float
    sigma_hi: float
    coeffs: NDArray[np.float64]
    k: int
    max_phase_err_rad: float
    converged: bool
    n_evals: int

    def _x(self, sigma: ArrayLike) -> NDArray[np.float64]:
        return (2.0 * np.asarray(sigma, dtype=np.float64) - self.sigma_lo - self.sigma_hi) / (
            self.sigma_hi - self.sigma_lo
        )

    def __call__(self, sigma: ArrayLike) -> NDArray[np.float64]:
        return chebyshev.chebval(self._x(sigma), self.coeffs)

    def derivative(self, sigma: ArrayLike) -> NDArray[np.float64]:
        scale = 2.0 / (self.sigma_hi - self.sigma_lo)
        return scale * chebyshev.chebval(self._x(sigma), chebyshev.chebder(self.coeffs))

    def group(self, sigma: ArrayLike) -> NDArray[np.float64]:
        """``G(σ) = d/dσ[σ·OPL(σ)] = OPL + σ·OPL′``."""
        sigma = np.asarray(sigma, dtype=np.float64)
        return self(sigma) + sigma * self.derivative(sigma)


def _cheb_try(fn: Callable[[float], float], lo: float, hi: float, k: int) -> tuple[NDArray[np.float64], float, int]:
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    nodes_x = np.cos(np.pi * (np.arange(k) + 0.5) / k)
    values = np.array([fn(float(mid + half * x)) for x in nodes_x], dtype=np.float64)
    coeffs = chebyshev.chebfit(nodes_x, values, k - 1)
    check_x = np.cos(np.pi * np.arange(k + 1) / k)  # the midpoints between the nodes, band edges included
    check_sigma = mid + half * check_x
    exact = np.array([fn(float(s)) for s in check_sigma], dtype=np.float64)
    err = 2.0 * np.pi * check_sigma * np.abs(chebyshev.chebval(check_x, coeffs) - exact)
    return coeffs, float(err.max()), 2 * k + 1


def fit_chebyshev_opl(
    fn: Callable[[float], float],
    sigma_lo: float,
    sigma_hi: float,
    *,
    start: int = CHEB_START,
    max_k: int = CHEB_MAX,
    tol_rad: float = CHEB_TOL_RAD,
) -> ChebyshevOPL:
    """Plan line 242. ``fn(sigma)`` traces one wavelength and returns OPL in µm; ``start`` doubles up to ``max_k``."""
    if not sigma_hi > sigma_lo:
        raise ValueError(f"empty band: {sigma_lo} .. {sigma_hi}")
    k = start
    total = 0
    while True:
        coeffs, err, evals = _cheb_try(fn, sigma_lo, sigma_hi, k)
        total += evals
        if err <= tol_rad or k >= max_k:
            return ChebyshevOPL(sigma_lo, sigma_hi, coeffs, k, err, err <= tol_rad, total)
        k = min(2 * k, max_k)


def lut_nodes_decision(excursion_rad: float, n_nodes: int, n_sigma_points: int, *, limit_rad: float = 0.05) -> str:
    """L3's choice (plan line 284): ``"ok"`` when ``2πσ·|Δ(P;σ) − Δ(P;σ_K)|`` stays within 0.05 rad; otherwise
    ``"more_nodes"``, or ``"direct"`` (L3 off) once the nodes reach N_σ/2."""
    if excursion_rad <= limit_rad:
        return "ok"
    return "direct" if 2 * n_nodes >= n_sigma_points else "more_nodes"
