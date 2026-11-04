"""Verifier p0-v-time: own wave reference of S-T and S-D, from the plan's coordinates (plan 744-756, 6.3, 6.5).

Numpy and scipy only. No `optray`, no `proto.*`. The mirrors go by exact reflection of the detector point into the
straight space of the source. One FFT per wavenumber carries the lens-plane field to the detector distance, with the
sign of D18 (exp(-i k OPL), ASM H = exp(-i k_z z)); `sign_test` is the test the preamble asks for.

Two models of the lens-plane field:
  gauss    exp(-r^2/w^2), flat phase: what `references.py` assumes
  sphere   the point emitter's exact sphere times the paraxial lens exp(+i k r^2 / 2f), amplitude and 3 theta cone as
           led_section.point_field documents them: what the job builds

Importable by the other p0-v-time scripts through `load`. Run alone it prints the sign test and one frame.

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_wave.py
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import fft as sp_fft
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent


def load(name: str):
    """Another script of this lane, whose file name has hyphens."""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load("p0-v-time_refs")

F_MM = 100.0
THETA = 0.02
HALF_DET_MM = 6.0
FIELD_N = 512
FIELD_HALF_MM = 12.0
CONE_THETAS = 3.0
CONE_TAPER_FRAC = 0.2


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _reflect(p: np.ndarray, centre, normal) -> np.ndarray:
    n = _unit(normal)
    return p - 2.0 * ((p - np.asarray(centre, dtype=np.float64)) @ n)[..., None] * n


@dataclass(frozen=True)
class Frame:
    """One S-T or S-D frame. `offset_um` moves M1 along +y, so OPD = 2 offset; `plate_l_mm` is the round trip L."""

    alpha_mrad: float = 0.0
    offset_um: float = 0.0
    plate_l_mm: float = 0.0
    det_half_mm: float = HALF_DET_MM


def unfolded(frame: Frame, n_det: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pa, pb, axis): detector points in the straight space of the source, arm M1 and arm M2, (ny, nx, 3).

    Detector D(0,-50,0), normal +y, u = +x, v = n x u = -z; pixel i at (i - n//2)*d (the repo's convention)."""
    a = frame.alpha_mrad * 1e-3
    m1 = (0.0, 100.0 + frame.offset_um * 1e-3, 0.0)
    m1_n = (0.0, -math.cos(a), -math.sin(a))  # a rotation of (0,-1,0) about +x, as the scene module's sign
    bs_n = (0.0, -1.0, 1.0)
    pitch = 2.0 * frame.det_half_mm / n_det
    axis = (np.arange(n_det) - n_det // 2) * pitch
    u, v = np.meshgrid(axis, axis)
    p = np.stack([u, np.full(u.shape, -50.0), -v], axis=-1)
    pa = _reflect(_reflect(p, m1, m1_n), (0.0, 0.0, 0.0), bs_n)
    pb = _reflect(_reflect(p, (0.0, 0.0, 0.0), bs_n), (0.0, 0.0, 100.0), (0.0, 0.0, -1.0))
    return pa, pb, axis


def opd_um(frame: Frame, n_det: int) -> np.ndarray:
    """Air-path OPD arm M1 minus arm M2 for the on-axis plane wave, um. The glass term is apart."""
    pa, pb, _ = unfolded(frame, n_det)
    return (pa[..., 2] - pb[..., 2]) * 1e3


def lens_plane(sigma_um: float, model: str, f_mm: float = F_MM, theta: float = THETA, *, n=FIELD_N, half=FIELD_HALF_MM):
    """The field just after the lens on the grid (i - n//2)*dx, and dx."""
    dx = 2.0 * half / n
    x = (np.arange(n) - n // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    if model == "gauss":
        return np.exp(-r2 / (theta * f_mm) ** 2).astype(np.complex128), dx
    rho = f_mm * np.sqrt(1.0 + r2 / f_mm**2)
    w_mm = r2 / (rho + f_mm) - r2 / (2.0 * f_mm)  # (rho - f) - r^2/2f without cancellation
    ang = np.arctan(np.sqrt(r2) / f_mm)
    amp = np.exp(-(ang**2) / theta**2) / (1.0 + r2 / f_mm**2) ** 0.75
    a = f_mm * math.tan(CONE_THETAS * theta)
    t = (np.sqrt(r2) - a) / (CONE_TAPER_FRAC * a)
    amp = amp * np.where(t <= 0.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0))))
    return amp * np.exp(-2j * np.pi * sigma_um * 1e3 * w_mm), dx


def _kz_minus_k(s_mm: float, f2: np.ndarray) -> np.ndarray:
    """k_z - k in rad/mm for a wavenumber s_mm (1/mm) and spatial frequency squared f2, no cancellation."""
    return -2.0 * np.pi * f2 / (s_mm + np.sqrt(np.maximum(s_mm * s_mm - f2, 0.0)))


def profile(spec: np.ndarray, dx: float, sigma_um: float, z_air_mm: float, l_glass_mm: float) -> CubicSpline:
    """The radial profile at the distance, envelope only (the carrier is the caller's), as a spline in r. A complex64
    `spec` keeps the whole route in single precision, which is what a `Field` holds."""
    n = spec.shape[0]
    fx = np.fft.fftfreq(n, dx)
    f2 = fx[None, :] ** 2 + fx[:, None] ** 2
    s_mm = sigma_um * 1e3
    phase = _kz_minus_k(s_mm, f2) * z_air_mm
    if l_glass_mm > 0.0:
        phase = phase + _kz_minus_k(float(R.n_bk7(1.0 / sigma_um)) * s_mm, f2) * l_glass_mm
    kernel = np.exp(-1j * phase).astype(spec.dtype)
    field = np.fft.fftshift(sp_fft.ifft2(spec * kernel))
    x = (np.arange(n) - n // 2) * dx
    return CubicSpline(x, field[n // 2, :], extrapolate=False)


@dataclass(frozen=True, eq=False)
class OwnMaps:
    ia: np.ndarray
    ib: np.ndarray
    mutual: np.ndarray
    opd_um: np.ndarray
    n_sigma: int

    @property
    def intensity(self) -> np.ndarray:
        return self.ia + self.ib + 2.0 * self.mutual.real

    @property
    def v_map(self) -> np.ndarray:
        total = self.ia + self.ib
        return np.where(total > 0.0, 2.0 * np.abs(self.mutual) / np.where(total > 0.0, total, 1.0), 0.0)


def sigma_nodes(frame: Frame, n_det: int, half_s: float = 6.0, n: int | None = None):
    """Dense trapezoid for this frame: alias past the frame's whole group range plus 6 coherence lengths, twice over."""
    sig0, _, ss, dfwhm = R.band()
    sig = np.array([sig0 - half_s * ss, sig0 + half_s * ss])
    if n is None:
        d = opd_um(frame, 9)
        group = R.glass_group(sig, frame.plate_l_mm * 1e3) if frame.plate_l_mm else np.zeros(2)
        reach = max(abs(d.max() - group.min()), abs(d.min() - group.max()))
        n = max(65, 2 * math.ceil(2.0 * half_s * ss * (reach + 6.0 * dfwhm)) + 1)
    sig = np.linspace(sig[0], sig[1], n)
    w = R.s_sigma(sig)
    w[0] *= 0.5
    w[-1] *= 0.5
    return sig, w / w.sum()


def own_maps(
    frame: Frame,
    n_det: int,
    model: str = "sphere",
    *,
    f_mm: float = F_MM,
    sigmas: tuple[np.ndarray, np.ndarray] | None = None,
    envelope_at_sigma0: bool = False,
    single: bool = False,
) -> OwnMaps:
    """I_a, I_b and the mutual term on the detector grid. coefficients: BS r = i sqrt(R), t = sqrt(T), R = T = 1/2, so
    both arms carry 1/2 and their product is real and 1/4. `envelope_at_sigma0`: one build, for a look at L1's error.
    `single`: the sphere model's field in complex64 through the FFT, for a look at the rounding of a `Field`."""
    sig, w = sigma_nodes(frame, n_det) if sigmas is None else sigmas
    pa, pb, _ = unfolded(frame, n_det)
    za, zb = pa[..., 2] + 50.0, pb[..., 2] + 50.0
    ra = np.hypot(pa[..., 0], pa[..., 1])
    rb = np.hypot(pb[..., 0], pb[..., 1])
    d_um = (za - zb) * 1e3
    l_um = frame.plate_l_mm * 1e3
    z_a = float(za[n_det // 2, n_det // 2])
    z_b = float(zb[n_det // 2, n_det // 2])
    ia = np.zeros(d_um.shape)
    ib = np.zeros(d_um.shape)
    mutual = np.zeros(d_um.shape, np.complex128)
    sig0 = 1.0 / R.LAM0_UM
    cached = None
    for s, weight in zip(sig, w, strict=True):
        if cached is None or not envelope_at_sigma0:
            sk = sig0 if envelope_at_sigma0 else float(s)
            if model == "gauss":
                # The same Gaussian in closed form: (1/z) exp(-r^2 / (w^2 z)), z = 1 - i L / z_R (the FFT route agrees).
                w2 = (THETA * F_MM) ** 2
                z_r = np.pi * w2 * sk * 1e3
                length_b = z_b - frame.plate_l_mm + frame.plate_l_mm / float(R.n_bk7(1.0 / sk))
                zeta_a, zeta_b = 1.0 - 1j * z_a / z_r, 1.0 - 1j * length_b / z_r
                ba = np.exp(-(ra**2) / (w2 * zeta_a)) / zeta_a
                bb = np.exp(-(rb**2) / (w2 * zeta_b)) / zeta_b
            else:
                u0, dx = lens_plane(sk, model, f_mm, THETA * F_MM / f_mm)  # the beam stays theta f = 2 mm
                spec = sp_fft.fft2(np.fft.ifftshift(u0.astype(np.complex64) if single else u0))
                ba = profile(spec, dx, sk, z_a, 0.0)(ra)
                bb = profile(spec, dx, sk, z_b - frame.plate_l_mm, frame.plate_l_mm)(rb)
                ba, bb = np.nan_to_num(ba), np.nan_to_num(bb)
            aa, ab = np.abs(ba) ** 2, np.abs(bb) ** 2
            prod = ba * np.conj(bb)
            cached = (aa, ab, prod)
        aa, ab, prod = cached
        ia += weight * 0.25 * aa
        ib += weight * 0.25 * ab
        opl = d_um
        if l_um:
            opl = d_um - float(R.n_bk7(1.0 / s) - 1.0) * l_um
        mutual += weight * 0.25 * prod * np.exp(-2j * np.pi * s * opl)
    return OwnMaps(ia, ib, mutual, d_um, sig.size)


def usage_table(v, v_ref, i_ref, fracs=(0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)) -> list[dict[str, float]]:
    """Largest |V - V_ref| and its share of 0.02 max(V_ref, 0.2) over I >= frac max I, per threshold."""
    rows = []
    top = float(i_ref.max())
    err = np.abs(v - v_ref)
    use = err / (0.02 * np.maximum(v_ref, 0.2))
    for frac in fracs:
        lit = i_ref >= frac * top
        k = int(np.argmax(np.where(lit, use, -1.0)))
        rows.append(
            {
                "frac": frac,
                "n": int(lit.sum()),
                "usage": float(use.flat[k]),
                "err": float(err.flat[k]),
                "v": float(v.flat[k]),
                "v_ref": float(v_ref.flat[k]),
                "i": float(i_ref.flat[k] / top),
            }
        )
    return rows


def sign_test() -> tuple[float, float, float]:
    """A converging f = 100 mm lens focuses at +100 mm under this module's ASM: peak on axis at 90, 100, 110 mm."""
    sigma = 1.0 / R.LAM0_UM
    dx = 2.0 * FIELD_HALF_MM / 1024
    x = (np.arange(1024) - 512) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    u0 = np.exp(-r2 / 2.0**2) * np.exp(+1j * 2.0 * np.pi * sigma * 1e3 * r2 / (2.0 * F_MM))
    spec = np.fft.fft2(np.fft.ifftshift(u0))
    fx = np.fft.fftfreq(1024, dx)
    f2 = fx[None, :] ** 2 + fx[:, None] ** 2
    out = []
    for z in (90.0, 100.0, 110.0):
        field = np.fft.ifft2(spec * np.exp(-1j * _kz_minus_k(sigma * 1e3, f2) * z))
        out.append(float(np.abs(field[0, 0]) ** 2))
    return tuple(out)


def main() -> None:
    i90, i100, i110 = sign_test()
    print(f"sign test: axial intensity at z = 90, 100, 110 mm behind f = 100: {i90:.1f} {i100:.1f} {i110:.1f}")
    assert i100 > i90 and i100 > i110
    sigma = 1.0 / R.LAM0_UM
    u0, dx = lens_plane(sigma, "gauss")
    spline = profile(np.fft.fft2(np.fft.ifftshift(u0)), dx, sigma, 300.0, 0.0)
    r = np.linspace(0.0, 6.0, 61)
    zeta = 1.0 - 1j * 300.0 / (np.pi * (THETA * F_MM) ** 2 * sigma * 1e3)
    closed = np.exp(-(r**2) / ((THETA * F_MM) ** 2 * zeta)) / zeta
    print(
        "gauss model: FFT route against the closed form, 300 mm, r <= 6 mm: largest difference"
        f" {np.abs(spline(r) - closed).max():.1e}"
    )
    frame = Frame(2.0, 6.0)
    d = opd_um(frame, 512)
    print(f"frame alpha 2, offset 6: OPD {d.min():.3f} .. {d.max():.3f}, centre pixel {d[256, 256]:.4f}")
    for model in ("gauss", "sphere"):
        m = own_maps(frame, 128, model)
        print(f"{model}: N {m.n_sigma} peak I {m.intensity.max():.4f} max V {m.v_map.max():.4f}")


if __name__ == "__main__":
    main()
