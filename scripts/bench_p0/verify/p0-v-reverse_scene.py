"""Scene builders and field comparison of verifier p0-v-reverse (E1f, plan line 402).

The scenes are rebuilt here from the ZMX constants of LA1131 and the plan row, through ``make_surface`` and
``build_system`` only. Nothing comes from ``scripts/bench_p0/proto``, ``tests/data/bench_scenes.py`` or an experiment
script. ``optray`` is imported because v1.1 is what the round trip tests.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.ndimage import map_coordinates

from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec, sphere_exact_phase
from optray.contracts.zmx_types import Aperture, LensSystem, build_system, make_surface
from optray.glass.catalog import default_glass_provider
from optray.wave.pipeline import WavePipeline

LA1131_CURV = 3.883495145631069700e-002
LA1131_CT = 5.34
LENS_SD = 12.7
WL = 0.6328

GLASS = default_glass_provider()


FLAP = (Aperture("circ", 0.0, LENS_SD, LENS_SD, 0.0, 0.0, False),)  # the file's FLAP 0 12.7, on both of its surfaces


def _lens(i: int, curv: float, t: float, glass: str | None, **kw) -> object:
    return make_surface(
        i,
        curv=curv,
        thickness=t,
        glass_name=glass,
        semi_diameter=LENS_SD,
        semi_diameter_auto=False,
        apertures=FLAP,
        **kw,
    )


def folded_la1131(d: float, t_out: float, flat_first: bool = False) -> LensSystem:
    """LA1131, flat mirror ``d`` past the lens, back through the lens, image ``t_out`` past its entry vertex."""
    c, ct = LA1131_CURV, LA1131_CT
    obj = make_surface(0, thickness=math.inf)
    if flat_first:  # plano side first: the lens vertex order swaps, the sphere's centre is on the -z side
        s = [obj, _lens(1, 0.0, ct, "N-BK7", is_stop=True), _lens(2, -c, d, None)]
        s += [make_surface(3, thickness=-d, is_mirror=True, semi_diameter=25.0, semi_diameter_auto=False)]
        s += [_lens(4, -c, -ct, "N-BK7"), _lens(5, 0.0, -t_out, None), make_surface(6)]
    else:
        s = [obj, _lens(1, c, ct, "N-BK7", is_stop=True), _lens(2, 0.0, d, None)]
        s += [make_surface(3, thickness=-d, is_mirror=True, semi_diameter=25.0, semi_diameter_auto=False)]
        s += [_lens(4, 0.0, -ct, "N-BK7"), _lens(5, c, -t_out, None), make_surface(6)]
    return build_system(s, name="folded", wavelengths_um=(WL,), stop_index=1)


def unfolded_la1131(d: float, t_out: float, flat_first: bool = False) -> LensSystem:
    """The same path with the mirror replaced by nothing: the second lens is the first one's mirror image."""
    c, ct = LA1131_CURV, LA1131_CT
    obj = make_surface(0, thickness=math.inf)
    if flat_first:
        s = [obj, _lens(1, 0.0, ct, "N-BK7", is_stop=True), _lens(2, -c, 2.0 * d, None)]
        s += [_lens(3, c, ct, "N-BK7"), _lens(4, 0.0, t_out, None), make_surface(5)]
    else:
        s = [obj, _lens(1, c, ct, "N-BK7", is_stop=True), _lens(2, 0.0, 2.0 * d, None)]
        s += [_lens(3, 0.0, ct, "N-BK7"), _lens(4, -c, t_out, None), make_surface(5)]
    return build_system(s, name="unfolded", wavelengths_um=(WL,), stop_index=1)


def bfl_la1131(wl_um: float = WL) -> float:
    """Paraxial BFL (curved side first) from the v1.1 glass index, the one the pipeline uses."""
    sys_probe = folded_la1131(40.0, 10.0)
    n = float(GLASS.indices(sys_probe, wl_um)[1])
    return 1.0 / ((n - 1.0) * LA1131_CURV) - LA1131_CT / n


def efl_la1131(wl_um: float = WL) -> float:
    """Flat side first the focus is one EFL past the convex vertex, the lens's last surface."""
    sys_probe = folded_la1131(40.0, 10.0)
    n = float(GLASS.indices(sys_probe, wl_um)[1])
    return 1.0 / ((n - 1.0) * LA1131_CURV)


def laser(w0: float, waist_s: float = -20.0, wl_um: float = WL) -> LaserSource:
    return LaserSource(wl_um, (w0, w0), waist_s, (1.0, 1.0))


def build(system: LensSystem, w0: float, n: int = 512, n_max: int = 2048, model: str = "ray", waist_s: float = -20.0):
    grid = GridSpec(n=n, preview_n=min(n, 256), n_max=n_max)
    return WavePipeline(system, GLASS, laser(w0, waist_s), grid, surface_model=model).build_cache()


def intensity(field) -> np.ndarray:
    u = np.asarray(field.u)
    return u.real.astype(np.float64) ** 2 + u.imag.astype(np.float64) ** 2


def coords(field) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = field.u.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    return x, y


def power(field) -> float:
    return float(intensity(field).sum() * field.dx * field.dy)


def stats(field) -> dict[str, float]:
    """Power, centroid and second-moment radius (D4sigma/2 along x, y) on the field's own grid."""
    i = intensity(field)
    x, y = coords(field)
    tot = float(i.sum())
    if tot <= 0.0:
        return {"power": 0.0, "cx": math.nan, "cy": math.nan, "wx": math.nan, "wy": math.nan, "peak": 0.0}
    px, py = i.sum(axis=0) / tot, i.sum(axis=1) / tot
    cx, cy = float(px @ x), float(py @ y)
    wx = 2.0 * math.sqrt(float(px @ (x - cx) ** 2))
    wy = 2.0 * math.sqrt(float(py @ (y - cy) ** 2))
    return {
        "power": tot * field.dx * field.dy,
        "cx": cx,
        "cy": cy,
        "wx": wx,
        "wy": wy,
        "peak": float(i.max()),
        "shape": int(field.u.shape[1]),
        "dx_um": field.dx * 1e3,
        "half_mm": 0.5 * field.u.shape[1] * field.dx,
    }


def compare_fields(a, b) -> dict[str, float]:
    """rel L2 of |u|^2 of ``a`` against ``b`` on the finer grid of the two, cubic in the intensity (no band limit
    needed:
    |u|^2 of these beams is smooth on either grid when it is right). Power ratio on each field's own grid."""
    fine, coarse = (a, b) if a.dx <= b.dx else (b, a)
    xf, yf = coords(fine)
    xc, yc = coords(coarse)
    ic = intensity(coarse)
    gx, gy = np.meshgrid(xf, yf)
    cols = (gx - xc[0]) / coarse.dx
    rows = (gy - yc[0]) / coarse.dy
    mapped = map_coordinates(ic, [rows, cols], order=3, mode="constant", cval=0.0)
    ifine = intensity(fine)
    ia, ib = (ifine, mapped) if a.dx <= b.dx else (mapped, ifine)
    den = float(np.sqrt(np.sum(ib * ib)))
    return {
        "rel_l2": float(np.sqrt(np.sum((ia - ib) ** 2))) / den if den > 0.0 else math.inf,
        "power_a": power(a),
        "power_b": power(b),
    }


def compare_to_radial(field, r: np.ndarray, u_ref: np.ndarray) -> dict[str, float]:
    """rel L2 of the field's |u|^2 against a radial reference ``|u_ref(r)|^2`` on the field's grid, both at face
    value."""
    x, y = coords(field)
    rho = np.hypot(*np.meshgrid(x, y))
    prof = CubicSpline(r, np.abs(u_ref) ** 2)
    iref = np.where(rho <= r[-1], np.maximum(prof(np.minimum(rho, r[-1])), 0.0), 0.0)
    ifield = intensity(field)
    return {
        "rel_l2": float(np.sqrt(np.sum((ifield - iref) ** 2) / np.sum(iref * iref))),
        "power_field": float(ifield.sum() * field.dx * field.dy),
        "power_ref_on_grid": float(iref.sum() * field.dx * field.dy),
    }


def full_u(field) -> np.ndarray:
    """The whole field on its own grid: residual times its reference (contract wave_types), complex128."""
    u = np.asarray(field.u, dtype=np.complex128)
    if field.representation == "plane":
        return u
    x, y = coords(field)
    xx, yy = np.meshgrid(x, y)
    k0 = field.k0_per_mm
    if field.representation == "sphere_quad":
        c = np.linalg.inv(np.asarray(field.ref_Q)).real
        phase = -0.5 * k0 * (c[0, 0] * xx * xx + (c[0, 1] + c[1, 0]) * xx * yy + c[1, 1] * yy * yy)
    elif field.representation == "sphere_exact":
        phase = sphere_exact_phase(xx, yy, field.ref_R, k0, field.n)
    else:
        raise ValueError(field.representation)
    return u * np.exp(1j * phase)


def complex_to_radial(field, r: np.ndarray, u_ref: np.ndarray) -> dict[str, float]:
    """Complex rel L2 against the radial reference after a free piston, and the |u|^2-weighted phase RMS, over the
    pixels
    where the reference is lit (|u|^2 >= 1e-3 of its peak). The kit's reference carries no piston, so the piston is
    free."""
    x, y = coords(field)
    rho = np.hypot(*np.meshgrid(x, y))
    re, im = CubicSpline(r, u_ref.real), CubicSpline(r, u_ref.imag)
    inside = rho <= r[-1]
    ur = np.zeros_like(rho, dtype=np.complex128)
    ur[inside] = re(rho[inside]) + 1j * im(rho[inside])
    uf = full_u(field)
    ir = np.abs(ur) ** 2
    lit = ir >= 1e-3 * ir.max()
    z = complex(np.sum(uf[lit] * np.conj(ur[lit])))
    unit = z / abs(z) if abs(z) > 0.0 else 1.0 + 0.0j
    rel = float(np.linalg.norm(uf[lit] * np.conj(unit) - ur[lit]) / np.linalg.norm(ur[lit]))
    ph = np.angle(uf[lit] * np.conj(unit) * np.conj(ur[lit]))
    wgt = np.abs(ur[lit]) ** 2
    return {
        "rel_c": rel,
        "phase_rms": float(np.sqrt(np.sum(wgt * ph * ph) / np.sum(wgt))),
        "piston": float(np.angle(unit)),
    }


def warn_codes(cache, s: float) -> list[str]:
    return sorted({code for code, _ in cache.warnings_at(s)})


__all__ = [
    "GLASS",
    "RegularGridInterpolator",
    "bfl_la1131",
    "build",
    "compare_fields",
    "compare_to_radial",
    "complex_to_radial",
    "full_u",
    "coords",
    "efl_la1131",
    "folded_la1131",
    "intensity",
    "laser",
    "power",
    "stats",
    "unfolded_la1131",
    "warn_codes",
]
