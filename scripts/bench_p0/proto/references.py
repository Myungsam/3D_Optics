"""Dense reference integrals of plan §6 (lines 641-698); lane sheet row p0-samples.

Independent of the job on purpose: this module imports neither ``optray`` nor ``proto.bridge``, ``proto.compose``,
``proto.sampling``, ``proto.metrics``. It reads only the numbers of a ``tests/data/bench_scenes.py`` scene, and its
quadrature is dense and shares nothing with the job's. Units: µm for wavelength and OPD, mm on the bench, 1/µm for
``sigma``.

Spectrum (§6.3)
    ``dense_spectrum(center_um, fwhm_um, n=4001, half_width_s=7.0)``: ``S_λ(1/σ)·λ²``, the real wavelength Gaussian on a
    uniform trapezoid in σ, normalized. ``gamma(d_um, center_um, fwhm_um, glass=...)``: ``Σ w exp(−i2πσ(D + OPL(σ)))``,
    the §6.3 FT, with the OPL of ``GlassPath`` when a plate is in the path (§6.5). ``coherence_fwhm(...)``: FWHM of
    ``|γ|`` from a dense scan; the closed form ``(4 ln 2/π)/Δσ`` is ``closed_form_fwhm`` and stays a cross-check.

Sellmeier (§6.5)
    ``nbk7(lam_um)`` holds the catalog's coefficients as a separate copy. ``GlassPath(thickness_mm, glass="N-BK7")``.
    ``dispersion_reference(thickness_mm, center_um, fwhm_um)``: ``Δ_peak``, ``W``, ``V_peak`` from the dense FT, with
    the closed forms beside them in ``DispersionRef``.

Spatial (§6.4, §6.4b)
    ``v_shear(d_um, opd_um, a_mm, f_mm, center_um, fwhm_um=0.0)``: the 1-D integrals of §6.4 and §6.4b,
    ``|(1/a)∫ exp(i2π(Δ cos α + d sin α)/λ) dx_e|`` and its spectral average. ``v_sinc(u)``: ``|sinc(u)|``.

The unfolded model (every mirror scene with an ideal collimator)
    ``UnfoldedScene(scene, detector_id=None)``: each arm's mirrors reflect a detector point back into the straight space
    of the source, so the path difference of emitter ``e`` at P is ``d(e)·(P′_a − P′_b)`` with
    ``d(e) ∝ (−x_e, −y_e, f)`` behind the ideal lens, plus any glass. The beam of ``e`` is a Gaussian about the ray that
    left the emitter along the source axis, ``c_e = x_e(1 − L/f)`` (F41, ``sources/led.py:49-52``), waist on the lens:
    each arm's ``(1/ζ)·exp(−ρ²/(w²ζ))``, ``ζ = 1 − iL/z_R``, so a short ``z_R`` (S-EV′: 948 mm) keeps its width and
    curvature (G21).
    - ``.arms``: ``UnfoldedArm`` (``coeff``, ``length_mm``, ``glass_mm``, ``to_source(points)``).
    - ``.opd_um(points, x_e, y_e)``: ``Δ_ab`` without glass, the first pair. ``.shear_opd_um()``: ``(d, Δ)`` of §6.4.
    - ``.pixel_maps(n_px, mx=None, my=None)`` gives ``ReferenceMaps`` on the detector grid (pixel ``i`` at
      ``(i − n//2)·d``): ``arm_intensity``, ``mutual``, ``intensity``, ``v_map``. Emitter counts default to dense values
      from the scene; a smaller ``mx`` is for the planted-defect comparisons of the tests.

Scope of the model: the emitter lies on the collimator's front focal plane, every scene it is used for (checked by
``UnfoldedScene``, ``ValueError`` otherwise); the beam is paraxial, its spread small against the grid. Lens arms have
``scene.targets["v_ray"]`` from the scene module's own ray kernel instead. Imaging (S-LI): ``rect_gauss_image(...)`` is
the analytic ``rect ⊗ exp(−2r²/w²)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]

_K = 2.0 * math.sqrt(2.0 * math.log(2.0))
_NBK7_B = (1.03961212, 0.231792344, 1.01046945)
_NBK7_C = (0.00600069867, 0.0200179144, 103.560653)
_TABLE_PER_FWHM = 64  # samples of the carrier-free γ per coherence length; linear interpolation is 1e-4 at worst
_EMITTER_CELLS_PER_U = 40
_EMITTER_MIN = 81


def nbk7(lam_um: ArrayLike) -> F64:
    """N-BK7 index (Sellmeier)."""
    l2 = np.asarray(lam_um, dtype=np.float64) ** 2
    return np.sqrt(1.0 + sum(b * l2 / (l2 - c) for b, c in zip(_NBK7_B, _NBK7_C, strict=True)))


GLASS_INDEX: dict[str, Callable[[ArrayLike], F64]] = {"N-BK7": nbk7}


@dataclass(frozen=True)
class GlassPath:
    """Normal-incidence thickness of glass in one arm relative to the other (sign: extra path of the first arm)."""

    thickness_mm: float
    glass: str = "N-BK7"

    def opl_um(self, sigma: ArrayLike) -> F64:
        """``(n − 1)·t``: what the plate adds to the air path it replaces."""
        return (GLASS_INDEX[self.glass](1.0 / np.asarray(sigma, dtype=np.float64)) - 1.0) * self.thickness_mm * 1e3


def closed_form_fwhm(center_um: float, fwhm_um: float) -> float:
    """``(4 ln 2/π)/Δσ``, 8.264 µm at 530/30 nm."""
    half = 0.5 * fwhm_um
    delta_sigma = 1.0 / (center_um - half) - 1.0 / (center_um + half)
    return 4.0 * math.log(2.0) / math.pi / delta_sigma


def _s_sigma(center_um: float, fwhm_um: float) -> float:
    half = 0.5 * fwhm_um
    return (1.0 / (center_um - half) - 1.0 / (center_um + half)) / _K


def dense_spectrum(center_um: float, fwhm_um: float, n: int = 4001, half_width_s: float = 7.0) -> tuple[F64, F64]:
    """``(σ, weight)``: the wavelength Gaussian on a uniform σ trapezoid over ``σ₀ ± half_width_s·s_σ``."""
    if fwhm_um == 0.0:
        return np.array([1.0 / center_um]), np.array([1.0])
    s = _s_sigma(center_um, fwhm_um)
    sigma = np.linspace(1.0 / center_um - half_width_s * s, 1.0 / center_um + half_width_s * s, n)
    lam = 1.0 / sigma
    weight = np.exp(-0.5 * ((lam - center_um) / (fwhm_um / _K)) ** 2) * lam * lam
    weight[0] *= 0.5
    weight[-1] *= 0.5
    return sigma, weight / weight.sum()


def _dense_n(center_um: float, fwhm_um: float, d_um: float, half_width_s: float = 7.0) -> int:
    """Nodes for a trapezoid whose alias stays well outside ``|D| ≤ d_um``: four periods per the largest delay."""
    span = 2.0 * half_width_s * _s_sigma(center_um, fwhm_um)
    return max(4001, math.ceil(span * 4.0 * (abs(d_um) + 12.0 * closed_form_fwhm(center_um, fwhm_um))) + 1)


def gamma(d_um: ArrayLike, center_um: float, fwhm_um: float, glass: GlassPath | None = None) -> C128:
    """``Σ w exp(−i2πσ(D + OPL(σ)))`` for the path differences ``d_um``."""
    d = np.asarray(d_um, dtype=np.float64)
    reach = float(np.max(np.abs(d))) if d.size else 0.0
    if glass is not None:
        reach += abs(float(glass.opl_um(1.0 / center_um)))
    sigma, weight = dense_spectrum(center_um, fwhm_um, _dense_n(center_um, fwhm_um, reach) if fwhm_um else 1)
    spectral = weight if glass is None else weight * np.exp(-2j * np.pi * sigma * glass.opl_um(sigma))
    flat = d.ravel()
    out = np.empty(flat.size, np.complex128)
    for start in range(0, flat.size, 1024):
        chunk = flat[start : start + 1024]
        out[start : start + 1024] = np.exp(-2j * np.pi * np.outer(chunk, sigma)) @ spectral
    return out.reshape(d.shape)


def _gamma_table(
    d_min_um: float, d_max_um: float, center_um: float, fwhm_um: float, glass: GlassPath | None
) -> Callable[[F64], C128]:
    """``γ(D)`` by linear interpolation of the carrier-free part, for a large number of ``D`` in a known range."""
    sigma0 = 1.0 / center_um
    if fwhm_um == 0.0:
        offset = 0.0 if glass is None else float(glass.opl_um(sigma0))

        def mono(d: F64) -> C128:
            return np.exp(-2j * np.pi * sigma0 * (d + offset))

        return mono
    step = closed_form_fwhm(center_um, fwhm_um) / _TABLE_PER_FWHM
    grid = np.arange(d_min_um - 2.0 * step, d_max_um + 3.0 * step, step)
    reach = max(abs(d_min_um), abs(d_max_um)) + (0.0 if glass is None else abs(float(glass.opl_um(sigma0))))
    sigma, weight = dense_spectrum(center_um, fwhm_um, _dense_n(center_um, fwhm_um, reach))
    spectral = weight if glass is None else weight * np.exp(-2j * np.pi * sigma * glass.opl_um(sigma))
    table = np.empty(grid.size, np.complex128)
    for start in range(0, grid.size, 256):
        chunk = grid[start : start + 256]
        table[start : start + 256] = np.exp(-2j * np.pi * np.outer(chunk, sigma - sigma0)) @ spectral

    def lookup(d: F64) -> C128:
        env = np.interp(d, grid, table.real) + 1j * np.interp(d, grid, table.imag)
        return env * np.exp(-2j * np.pi * sigma0 * d)

    return lookup


def _fwhm(x: F64, y: F64) -> float:
    peak = int(np.argmax(y))
    half = 0.5 * float(y[peak])
    right = peak
    while right < y.size - 1 and y[right] > half:
        right += 1
    left = peak
    while left > 0 and y[left] > half:
        left -= 1
    if y[right] > half or y[left] > half:
        raise ValueError("the scan does not reach half maximum on both sides")
    x_right = x[right - 1] + (half - y[right - 1]) / (y[right] - y[right - 1]) * (x[right] - x[right - 1])
    x_left = x[left] + (half - y[left]) / (y[left + 1] - y[left]) * (x[left + 1] - x[left])
    return float(x_right - x_left)


def coherence_fwhm(center_um: float, fwhm_um: float) -> float:
    """FWHM of ``|γ(D)|`` by the dense FT of the real spectrum: AC-33's reference."""
    closed = closed_form_fwhm(center_um, fwhm_um)
    d = np.linspace(-2.0 * closed, 2.0 * closed, 8001)
    return _fwhm(d, np.abs(gamma(d, center_um, fwhm_um)))


@dataclass(frozen=True)
class DispersionRef:
    """§6.5 from the dense FT, with the closed forms for the cross-check."""

    delta_peak_um: float  # OPD of the air path at the envelope's peak, positive
    width_um: float
    v_peak: float
    width_ratio: float
    delta_peak_closed_um: float
    width_ratio_closed: float
    v_peak_closed: float
    group_index: float


def dispersion_reference(thickness_mm: float, center_um: float, fwhm_um: float, glass: str = "N-BK7") -> DispersionRef:
    """Single pass through ``thickness_mm`` (a Michelson's effective round trip L). The peak is where the air path
    balances the glass, ``D = −Δ_peak`` in the sign of ``gamma``'s ``D + OPL(σ)``."""
    path = GlassPath(thickness_mm, glass)
    index = GLASS_INDEX[glass]
    sigma0 = 1.0 / center_um
    h = 1e-3
    group = float(((sigma0 + h) * index(1.0 / (sigma0 + h)) - (sigma0 - h) * index(1.0 / (sigma0 - h))) / (2.0 * h))
    peak0 = (group - 1.0) * thickness_mm * 1e3
    closed = closed_form_fwhm(center_um, fwhm_um)
    h_lam = 1e-3
    d2n = float(
        (index(center_um + h_lam) - 2.0 * index(center_um) + index(center_um - h_lam)) / (h_lam * h_lam)
    )  # µm⁻²
    beta = 2.0 * math.pi * thickness_mm * 1e3 * center_um**3 * d2n
    s = _s_sigma(center_um, fwhm_um)
    bs2 = beta * s * s
    reach = (2.0 * abs(bs2) * closed + 8.0 * closed) * 1.5
    d = np.linspace(-peak0 - reach, -peak0 + reach, 12001)
    values = np.abs(gamma(d, center_um, fwhm_um, path))
    top = int(np.argmax(values))
    return DispersionRef(
        -float(d[top]),
        _fwhm(d, values),
        float(values[top]),
        _fwhm(d, values) / coherence_fwhm(center_um, fwhm_um),
        peak0,
        math.sqrt(1.0 + bs2 * bs2),
        (1.0 + bs2 * bs2) ** -0.25,
        group,
    )


def v_sinc(u: ArrayLike) -> F64:
    """``|sinc(u)|``, ``sinc(u) = sin(πu)/(πu)``."""
    return np.abs(np.sinc(np.asarray(u, dtype=np.float64)))


def v_shear(
    d_um: float,
    opd_um: float,
    a_mm: float,
    f_mm: float,
    center_um: float,
    fwhm_um: float = 0.0,
    *,
    n: int | None = None,
) -> float:
    """§6.4 and §6.4b: ``|∫S(λ) (1/a)∫exp(i2π(Δ cos α + d sin α)/λ) dx_e dλ|``, ``α = x_e/f``."""
    lam_min = center_um - 2.0 * fwhm_um if fwhm_um else center_um
    u = a_mm / f_mm * abs(d_um) / lam_min
    count = max(2001, math.ceil(40.0 * u) + 2001) if n is None else n
    alpha = ((np.arange(count) + 0.5) / count - 0.5) * a_mm / f_mm
    path = opd_um * np.cos(alpha) + d_um * np.sin(alpha)
    if fwhm_um == 0.0:
        return abs(complex(np.mean(np.exp(2j * np.pi * path / center_um))))
    sigma, weight = dense_spectrum(center_um, fwhm_um, _dense_n(center_um, fwhm_um, float(np.max(np.abs(path)))))
    total = 0.0 + 0.0j
    for start in range(0, count, 512):
        total += complex(np.sum(np.exp(2j * np.pi * np.outer(path[start : start + 512], sigma)) @ weight))
    return abs(total) / count


# --- the unfolded model --------------------------------------------------------------------------------------------


def _reflect(points: F64, centre: F64, normal: F64) -> F64:
    return points - 2.0 * ((points - centre) @ normal)[..., None] * normal


@dataclass(frozen=True, eq=False)
class UnfoldedArm:
    """One arm in the straight space of the source (module docstring)."""

    mirrors: tuple[tuple[F64, F64], ...]  # (point, unit normal) in path order
    coeff: complex
    length_mm: float  # collimator to detector along the chief
    glass_mm: float  # glass crossed, all passes

    def to_source(self, points: ArrayLike) -> F64:
        out = np.asarray(points, dtype=np.float64)
        for centre, normal in reversed(self.mirrors):
            out = _reflect(out, centre, normal)
        return out


@dataclass(frozen=True, eq=False)
class ReferenceMaps:
    """Dense maps on the detector grid, ``(ny, nx)``; scale: an emitter's on-axis beam is 1 at its centre."""

    arm_intensity: tuple[F64, ...]
    mutual: C128
    dx_mm: float

    @property
    def intensity(self) -> F64:
        return self.arm_intensity[0] + self.arm_intensity[1] + 2.0 * self.mutual.real

    @property
    def v_map(self) -> F64:
        total = self.arm_intensity[0] + self.arm_intensity[1]
        positive = total > 0.0
        return np.where(positive, 2.0 * np.abs(self.mutual) / np.where(positive, total, 1.0), 0.0)

    @property
    def v_area(self) -> float:
        return 2.0 * abs(complex(np.sum(self.mutual))) / float(np.sum(self.arm_intensity[0] + self.arm_intensity[1]))


class UnfoldedScene:
    """See the module docstring. ``scene`` must have an ideal collimator first on the path, emitter in its focal plane,
    and only mirrors, splitters and plates after it."""

    def __init__(self, scene, detector_id: str | None = None) -> None:
        self.scene = scene
        src = scene.source
        self.detector = next(d for d in scene.detectors if d.id == (detector_id or scene.detector.id))
        self.z = np.asarray(src.direction, dtype=np.float64)
        self.x = np.asarray(src.x_axis, dtype=np.float64)
        self.y = np.cross(self.z, self.x)
        self.arms = tuple(self._unfold(arm) for arm in scene.arms if arm.detector == self.detector.id)
        if len(self.arms) != 2:
            raise ValueError(f"the reference covers two arms at a detector, found {len(self.arms)}")
        first = scene.part(next(a for a in scene.arms if a.detector == self.detector.id).path[0].split(":")[0])
        if first.kind != "lens_ideal":
            raise ValueError(f"{scene.name}: no ideal collimator first on the path")
        self.f_mm = float(first.params["f_mm"])
        self.lens_at = np.asarray(first.position, dtype=np.float64)
        distance = float((self.lens_at - np.asarray(src.position, dtype=np.float64)) @ self.z)
        if abs(distance - self.f_mm) > 1e-9:
            raise ValueError(f"{scene.name}: emitter {distance} mm before a lens of f = {self.f_mm} mm")
        self.emitter = src.emitter_mm or (0.0, 0.0)
        self.w_mm = float(src.theta_rad) * self.f_mm
        self.center_um = float(src.wl_um)
        self.fwhm_um = float(src.fwhm_um)

    def _unfold(self, arm) -> UnfoldedArm:
        """Follow the chief with a small kernel of its own: plane hits and reflections; lenses and plates pass."""
        scene = self.scene
        here = np.asarray(scene.source.position, dtype=np.float64)
        heading = self.z
        mirrors: list[tuple[F64, F64]] = []
        coeff = 1.0 + 0.0j
        length = 0.0
        glass = 0.0
        lens_seen = False
        for token in arm.path[:-1]:
            part_id, _, event = token.partition(":")
            part = scene.part(part_id)
            centre = np.asarray(part.position, dtype=np.float64)
            normal = np.asarray(part.normal, dtype=np.float64)
            normal = normal / np.linalg.norm(normal)
            t = float((centre - here) @ normal / (heading @ normal))
            here = here + t * heading
            if lens_seen:
                length += t
            lens_seen = lens_seen or part.kind == "lens_ideal"
            if part.kind == "plate":
                glass += float(part.params["thickness_mm"])
            if event == "R":
                heading = heading - 2.0 * (heading @ normal) * normal
                mirrors.append((centre, normal))
            if part.kind == "splitter":
                reflect = float(part.params.get("R", 0.5))
                coeff *= 1j * math.sqrt(reflect) if event == "R" else math.sqrt(1.0 - reflect)
        detector = next(d for d in scene.detectors if d.id == arm.detector)
        normal = np.asarray(detector.normal, dtype=np.float64)
        length += float((np.asarray(detector.position, dtype=np.float64) - here) @ normal / (heading @ normal))
        return UnfoldedArm(tuple(mirrors), coeff, length, glass)

    def glass_difference(self) -> GlassPath | None:
        """Glass of the second arm counts negative in ``Δ_ab``."""
        difference = self.arms[0].glass_mm - self.arms[1].glass_mm
        return GlassPath(difference) if difference != 0.0 else None

    def detector_points(self, n_px: int) -> tuple[F64, float]:
        """Bench points of the detector grid, ``(ny, nx, 3)``, and the pitch."""
        d = self.detector
        z = np.asarray(d.normal, dtype=np.float64)
        u = np.asarray(d.u_axis, dtype=np.float64)
        v = np.cross(z, u)
        pitch = 2.0 * d.half_width_mm / n_px
        axis = (np.arange(n_px) - n_px // 2) * pitch
        return (
            np.asarray(d.position, dtype=np.float64)
            + axis[None, :, None] * u[None, None, :]
            + axis[:, None, None] * v[None, None, :]
        ), pitch

    def _direction(self, x_e: float, y_e: float) -> F64:
        return (self.z * self.f_mm - self.x * x_e - self.y * y_e) / math.sqrt(self.f_mm**2 + x_e**2 + y_e**2)

    def opd_um(self, points: F64, x_e: float = 0.0, y_e: float = 0.0) -> F64:
        """``Δ_ab`` in µm without glass, first arm minus second."""
        direction = self._direction(x_e, y_e)
        return ((self.arms[0].to_source(points) - self.arms[1].to_source(points)) @ direction) * 1e3

    def shear_opd_um(self) -> tuple[float, float]:
        """``(d, Δ)`` of §6.4 at the detector centre: the arms' offset along the emitter's long axis, and along the
        source axis. The sign does not matter to ``v_shear``."""
        centre = np.asarray(self.detector.position, dtype=np.float64)
        diff = self.arms[0].to_source(centre) - self.arms[1].to_source(centre)
        axis = self.x if self.emitter[0] >= self.emitter[1] else self.y
        return float(diff @ axis) * 1e3, float(diff @ self.z) * 1e3

    def default_counts(self) -> tuple[int, int]:
        """Dense emitter counts: well above any rule of §3.3 for this frame."""
        lam = self.center_um - 2.0 * self.fwhm_um
        pts, _ = self.detector_points(5)
        diff = self.arms[0].to_source(pts) - self.arms[1].to_source(pts)
        along = float(np.max(np.abs(diff @ self.z)))
        counts = []
        for size, axis in ((self.emitter[0], self.x), (self.emitter[1], self.y)):
            if size == 0.0:
                counts.append(1)
                continue
            shear = float(np.max(np.abs(diff @ axis)))
            u = size / self.f_mm * (shear + along * size / (2.0 * self.f_mm)) * 1e3 / lam
            counts.append(max(_EMITTER_MIN, math.ceil(_EMITTER_CELLS_PER_U * u) + 1))
        return counts[0], counts[1]

    def pixel_maps(self, n_px: int, mx: int | None = None, my: int | None = None) -> ReferenceMaps:
        """``Σ_e`` of the Gaussian beams and the pair term, emitter by emitter (module docstring)."""
        default_x, default_y = self.default_counts()
        mx = default_x if mx is None else mx
        my = default_y if my is None else my
        points, pitch = self.detector_points(n_px)
        first, second = self.arms
        pa = first.to_source(points)
        pb = second.to_source(points)
        rel_a = pa - self.lens_at
        rel_b = pb - self.lens_at
        glass = self.glass_difference()
        table = None
        d_all = (pa - pb) @ self.z * 1e3
        margin = (np.max(np.abs((pa - pb) @ self.x)) + np.max(np.abs((pa - pb) @ self.y))) * 1e3
        tilt = max(self.emitter) / 2.0 / self.f_mm
        table = _gamma_table(
            float(d_all.min()) - margin * tilt - 1.0,
            float(d_all.max()) + margin * tilt + 1.0,
            self.center_um,
            self.fwhm_um,
            glass,
        )
        xs = ((np.arange(mx) + 0.5) / mx - 0.5) * self.emitter[0]
        ys = ((np.arange(my) + 0.5) / my - 0.5) * self.emitter[1]
        ax_a, ay_a, az_a = rel_a @ self.x, rel_a @ self.y, rel_a @ self.z
        ax_b, ay_b, az_b = rel_b @ self.x, rel_b @ self.y, rel_b @ self.z
        diff = pa - pb
        dx, dy, dz = diff @ self.x, diff @ self.y, diff @ self.z
        z_r = math.pi * self.w_mm * self.w_mm / (self.center_um * 1e-3)
        zeta_a, zeta_b = 1.0 - 1j * az_a / z_r, 1.0 - 1j * az_b / z_r
        over_a, over_b = 1.0 / (self.w_mm * self.w_mm * zeta_a), 1.0 / (self.w_mm * self.w_mm * zeta_b)
        ca, cb = 1.0 - az_a / self.f_mm, 1.0 - az_b / self.f_mm
        ia = np.zeros(ax_a.shape)
        ib = np.zeros(ax_a.shape)
        mutual = np.zeros(ax_a.shape, np.complex128)
        coeff = first.coeff * np.conj(second.coeff)
        for x_e in xs:
            for y_e in ys:
                ua = np.exp(-over_a * ((ax_a - x_e * ca) ** 2 + (ay_a - y_e * ca) ** 2)) / zeta_a
                ub = np.exp(-over_b * ((ax_b - x_e * cb) ** 2 + (ay_b - y_e * cb) ** 2)) / zeta_b
                norm = math.sqrt(self.f_mm**2 + x_e**2 + y_e**2)
                path = (dz * self.f_mm - dx * x_e - dy * y_e) / norm * 1e3
                ia += ua.real * ua.real + ua.imag * ua.imag
                ib += ub.real * ub.real + ub.imag * ub.imag
                mutual += ua * np.conj(ub) * table(path)
        count = mx * my
        return ReferenceMaps(
            (abs(first.coeff) ** 2 * ia / count, abs(second.coeff) ** 2 * ib / count), coeff * mutual / count, pitch
        )


def rect_gauss_image(x_mm: ArrayLike, y_mm: ArrayLike, a_mm: float, w_local_mm: float) -> F64:
    """``rect(x/a)·rect(y/a) ⊗ exp(−2r²/w²)`` normalized to its peak (S-LI; AC-36)."""
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    scale = math.sqrt(2.0) / w_local_mm

    def axis(v: F64) -> F64:
        return special.erf((v + 0.5 * a_mm) * scale) - special.erf((v - 0.5 * a_mm) * scale)

    out = axis(x)[None, :] * axis(y)[:, None] if x.ndim == 1 else axis(x) * axis(y)
    return out / float(out.max())
