"""E2.S-L-B, what the driver has no row for in this scene (plan lines 760, 780, 284, 406); lane sheet p0-e2-slb.

``e2_samples.py --scene S-L-B`` runs the protocol, its negative control, brute force, the direct measurements and the
envelope's FWHM against brute force, and judges against the base and brute force because §6 has no reference for a lens
arm. This script adds a reference that shares nothing with the job, the final combination's envelope and pixels against
it, the test of plan line 284 per N_env with L3 on and off, and planted defects. Run the driver first: this script reads
the final combination and the brute-force scan from ``results/E2.S-L-B.detail.json``.

    uv run python scripts/bench_p0/e2_scene_S-L-B.py --reference   # the ray reference and its own checks (seconds)
    uv run python scripts/bench_p0/e2_scene_S-L-B.py --f26         # plan line 284's test per N_env; L3 on against off
    uv run python scripts/bench_p0/e2_scene_S-L-B.py --envelope    # the final combination over the scan, every pixel
    uv run python scripts/bench_p0/e2_scene_S-L-B.py --controls    # planted defects against the ray reference
    uv run python scripts/bench_p0/e2_scene_S-L-B.py --merge       # results/E2.S-L-B.envelope.json, then into E2.S-L-B

The ray reference
    ``RayReference`` traces the scene with the ray kernel of ``tests/unit/infra/test_bench_scenes.py`` (no ``optray``,
    no ``proto``), per wavelength: each ray leaves the point emitter at slope ``r/f``, so it is parallel at radius ``r``
    after the collimator. The lens arm maps ``r`` to ``ρ(r; σ)`` with phase ``−2πσ·OPL_a(r; σ)``; the free arm stays at
    ``ρ = r``. Energy along the rays gives ``I_a(ρ; σ)``. Then ``M(ρ) = Σ w(σ) √(I_a I_b) exp(−i2πσ(OPL_a − OPL_b))`` on
    ``proto.references.dense_spectrum``. It is the broadband form of ``mutual_v_estimate``, the V reference of the lens
    arms (``targets["v_ray"]``). Each arm also carries the paraxial Gaussian beam's factor over its unfolded distance
    (``fresnel=True``): small alone (``z_R ≈ 5.9 m``), but on the beam it times the spherical aberration and moves
    ``V_area`` by 0.36 %. ``fresnel=False`` is the rays alone. **It is not a §6 reference**: the plan names none for a
    lens arm. Its on-axis limit is checked against §6.5's plate (``dispersion_reference`` of the same 10.68 mm of
    N-BK7).

Reading the result
    ``E2.S-L-B.envelope.json`` carries this script's criteria; ``--merge`` adds them to ``E2.S-L-B.json``, where
    ``--timed`` keeps them. A re-run of the driver drops them from that file, so run ``--merge`` after it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from typing import Any

import common
import e2_samples as drv
import numpy as np
from numpy.polynomial import chebyshev as cheb
from proto import accel
from proto import compose as cmp
from proto import fringe_job as job
from proto import metrics as mt
from proto import references as rf
from proto.fringe_job import JobConfig, plan_job, run_scene
from proto.scene_path import resolved

from tests.data import bench_scenes as bs
from tests.unit.infra import test_bench_scenes as kernel

EXP = "E2.S-L-B"
SIDE = "E2.S-L-B.envelope"
REV = "slb-1"
DELTA_T_MM = 2.933
GLASS_MM = 2.0 * kernel.read_singlet(bs.LA1131).thickness_mm  # both lenses, on axis
N_R = 129  # rays per wavelength, r = 0 .. R_MAX_W·w
R_MAX_W = 3.6  # past RHO_MAX_W: the band's edge has ρ/r about 7 % off 1
RHO_MAX_W = 3.2  # as mutual_v_estimate
FIT_DEG_R = 10  # polynomial degree in r²
K_SIGMA = 25  # Chebyshev nodes in σ for the ray tables
N_RHO = 240  # Gauss-Legendre nodes in ρ² for the area integrals
N_SIGMA_DENSE = 8001
SCAN_POINTS = 41
HALF_SCAN_W = 1.5  # scan half width in envelope FWHM, as the driver's S-D scan
FAR_X_UM = (-200.0, -160.0, -120.0, 120.0, 160.0, 200.0)  # the tails and the window's edge: the frame's window is ±157
LIMIT_FWHM = 0.02
LIMIT_V = 0.02
F26_LIMIT_RAD = 0.05  # plan line 284
F26_POINTS = 29  # σ across the band where the excursion is read
F26_ENVS = (1, 2, 3, 5, 9, 13, 17, 21)  # and N_σ/2, the rule's own end
L3_ENVS = (2, 3, 5, 9, 13, 17, 21)  # and N_σ/2
DET_CHECK = (512, 256, 128, 64)
NOT_6 = "§6 아님"
BRUTE_TITLE = "브루트포스"  # the two titles of the driver's --scans on this scene
RULE_TITLE = "규칙"
AXIS_6_5 = "§6.5의 평판을 축 위 픽셀에만 적용, 축에서 렌즈는 유리 경로일 뿐이다"


# --- the ray reference ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RayTable:
    sigma: np.ndarray  # (K,)
    g: np.ndarray  # (K, deg + 1): ρ/r as a Chebyshev series in t = (r/r_max)²
    opl_a_um: np.ndarray  # (K, deg + 1): OPL_a(r) as a series in t
    opl_b_um: np.ndarray  # (deg + 1,): OPL_b(r), the free arm, the same at every σ
    fit_max_err_um: float


def _rays(scene, wl_um: float, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``ρ_a(r)`` and the two arms' OPL in mm along the rays that are parallel at radius ``r``."""
    surfs = kernel.build_surfaces(scene, wl_um, unbounded_detector=True)
    arm_a, arm_b = scene.arms_at("D1")
    ex, _, ez = kernel.source_frame(scene.source)
    f = scene.part("COL").params["f_mm"]
    det = scene.detector.position
    rho, opl_a, opl_b = [], [], []
    for r in radii:
        direction = kernel._hat(kernel._step(ez, float(r) / f, ex))
        leaves = kernel.trace(surfs, scene.source.position, direction)
        a = next(x for x in leaves if x.path == arm_a.path)
        b = next(x for x in leaves if x.path == arm_b.path)
        rho.append(kernel._dist(a.q, det))
        opl_a.append(a.opl)
        opl_b.append(b.opl)
    return np.array(rho), np.array(opl_a), np.array(opl_b)


def unfolded_distances(scene) -> tuple[float, float]:
    """``|B|`` of each arm from the collimator to the detector at the centre wavelength: a ray through the collimator's
    centre at a small slope lands at ``B·slope``. On the lens arm that is the path less the 4f."""
    surfs = kernel.build_surfaces(scene, scene.source.wl_um, unbounded_detector=True)
    arm_a, arm_b = scene.arms_at("D1")
    ex, _, ez = kernel.source_frame(scene.source)
    slope = 1e-5
    start = scene.part("COL").position
    det = scene.detector.position
    leaves = kernel.trace(surfs, start, kernel._hat(kernel._step(ez, slope, ex)))  # starts on the collimator: not hit
    a = next(x for x in leaves if x.path == arm_a.path[1:])
    b = next(x for x in leaves if x.path == arm_b.path[1:])
    return kernel._dist(a.q, det) / slope, kernel._dist(b.q, det) / slope


class RayReference:
    """Broadband ``M(ρ)``, ``I_a(ρ)``, ``I_b(ρ)`` of the lens arm against the free arm; ``x_um`` is added B path."""

    def __init__(
        self, scene=None, *, k_sigma: int = K_SIGMA, n_sigma: int = N_SIGMA_DENSE, fresnel: bool = True
    ) -> None:
        self.scene = kernel.resolved(bs.s_l_b(delta_t_mm=DELTA_T_MM)) if scene is None else scene
        self.fresnel = fresnel
        self._radial: tuple[np.ndarray, ...] | None = None
        self.z_a_mm, self.z_b_mm = unfolded_distances(self.scene)
        src = self.scene.source
        self.w = src.w_mm
        self.r_max = R_MAX_W * self.w
        self.sigma, self.weight = rf.dense_spectrum(src.wl_um, src.fwhm_um, n_sigma)
        self.lo, self.hi = float(self.sigma[0]), float(self.sigma[-1])
        self.k = k_sigma
        nodes = np.cos(np.pi * (np.arange(k_sigma) + 0.5) / k_sigma)
        self.x_nodes = nodes
        sigma_nodes = 0.5 * (self.lo + self.hi) + 0.5 * (self.hi - self.lo) * nodes
        radii = np.linspace(0.0, 1.0, N_R) * self.r_max
        radii[0] = 1e-6 * self.w
        t = (radii / self.r_max) ** 2
        tt = 2.0 * t - 1.0
        g = np.empty((k_sigma, FIT_DEG_R + 1))
        opl = np.empty((k_sigma, FIT_DEG_R + 1))
        worst = 0.0
        opl_b = np.zeros(N_R)
        for j, s in enumerate(sigma_nodes):
            rho, opl_a, opl_b = _rays(self.scene, 1.0 / s, radii)
            g[j] = cheb.chebfit(tt, rho / radii, FIT_DEG_R)
            opl[j] = cheb.chebfit(tt, 1e3 * opl_a, FIT_DEG_R)
            worst = max(worst, float(np.max(np.abs(cheb.chebval(tt, opl[j]) - 1e3 * opl_a))))
        self.table = RayTable(sigma_nodes, g, opl, cheb.chebfit(tt, 1e3 * opl_b, FIT_DEG_R), worst)

    def _x(self, sigma: np.ndarray) -> np.ndarray:
        return (2.0 * np.asarray(sigma) - self.lo - self.hi) / (self.hi - self.lo)

    def at_radius(self, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(I_a, OPL_ab µm)`` of shape ``(K, n_ρ)`` at the σ nodes, through ``r(ρ; σ)`` by Newton."""
        rho = np.asarray(rho, dtype=np.float64)
        i_a = np.empty((self.k, rho.size))
        opl = np.empty((self.k, rho.size))
        opl_b = cheb.chebval(2.0 * (rho / self.r_max) ** 2 - 1.0, self.table.opl_b_um)
        for j in range(self.k):
            coeff_g = self.table.g[j]
            d_g = cheb.chebder(coeff_g)
            r = rho.copy()
            for _ in range(12):
                t = (r / self.r_max) ** 2
                tt = 2.0 * t - 1.0
                g_val = cheb.chebval(tt, coeff_g)
                dg_dt = 2.0 * cheb.chebval(tt, d_g)
                slope = g_val + r * dg_dt * 2.0 * r / self.r_max**2
                r = r - (r * g_val - rho) / slope
            t = (r / self.r_max) ** 2
            tt = 2.0 * t - 1.0
            g_val = cheb.chebval(tt, coeff_g)
            dg_dt = 2.0 * cheb.chebval(tt, d_g)
            slope = g_val + r * dg_dt * 2.0 * r / self.r_max**2
            i_a[j] = np.exp(-2.0 * r * r / self.w**2) / (g_val * slope)
            opl[j] = cheb.chebval(tt, self.table.opl_a_um[j]) - opl_b
        return i_a, opl

    def _beam_factor(self, rho2: np.ndarray, z_mm: float) -> np.ndarray:
        """The paraxial Gaussian beam at ``z_mm`` from its waist against its geometric limit, shape ``(n_σ, n_ρ)``:
        ``(1/ζ)·exp(−ρ²/(w²ζ) + ρ²/w²)``, ``ζ = 1 − iz/z_R``, ``z_R = πw²σ`` (Siegman, phase ``−kρ²/2R``)."""
        zeta = 1.0 - 1j * z_mm / (math.pi * self.w**2 * self.sigma[:, None] * 1e3)
        return np.exp(-rho2[None, :] / (self.w**2 * zeta) + rho2[None, :] / self.w**2) / zeta

    def fields(self, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(M_σ, I_a, I_b)``, each ``(n_σ, n_ρ)`` on the dense σ: ``M_σ = U_a U_b*`` with the rays' amplitude and
        ``exp(−i2πσ OPL_ab)``, and with ``fresnel`` each arm's ``_beam_factor`` over its unfolded distance."""
        rho = np.asarray(rho, dtype=np.float64)
        i_a_k, opl_k = self.at_radius(rho)
        x_dense = self._x(self.sigma)
        amp_fit = cheb.chebfit(self.x_nodes, np.sqrt(i_a_k), self.k - 1)
        opl_fit = cheb.chebfit(self.x_nodes, opl_k, self.k - 1)
        amp = cheb.chebval(x_dense, amp_fit, tensor=True).T  # (n_σ, n_ρ)
        opl = cheb.chebval(x_dense, opl_fit, tensor=True).T
        rho2 = rho * rho
        u_a = amp * np.exp(-2j * np.pi * self.sigma[:, None] * opl)
        u_b = np.broadcast_to(np.exp(-rho2 / self.w**2)[None, :], u_a.shape).astype(np.complex128)
        if self.fresnel:
            u_a = u_a * self._beam_factor(rho2, self.z_a_mm)
            u_b = u_b * self._beam_factor(rho2, self.z_b_mm)
        return u_a * np.conj(u_b), np.abs(u_a) ** 2, np.abs(u_b) ** 2

    def radial(self, x_um: float = 0.0) -> dict[str, np.ndarray]:
        """Band-summed ``M``, ``I_a``, ``I_b``, ``V`` on 641 radii up to ``RHO_MAX_W``; keeps the fields for a scan."""
        if self._radial is None:
            rho = np.linspace(0.0, RHO_MAX_W * self.w, 641)
            rho[0] = 1e-6
            m, i_a, i_b = self.fields(rho)
            self._radial = (rho, m, self.weight @ i_a, self.weight @ i_b)
        rho, m, ia, ib = self._radial
        mutual = (self.weight * np.exp(2j * np.pi * self.sigma * x_um)) @ m
        return {"rho": rho, "mutual": mutual, "ia": ia, "ib": ib, "v": 2.0 * np.abs(mutual) / (ia + ib)}

    def area_scan(self, x_um: np.ndarray) -> np.ndarray:
        """``2⟨U_a U_b*⟩/(⟨I_a⟩ + ⟨I_b⟩)`` over the beam, complex, by Gauss-Legendre in ρ²: ``|·|`` is ``V_area(x)``."""
        nodes, wts = np.polynomial.legendre.leggauss(N_RHO)
        top = (RHO_MAX_W * self.w) ** 2
        rho2 = 0.5 * top * (nodes + 1.0)
        area = 0.5 * top * wts
        m, i_a, i_b = self.fields(np.sqrt(rho2))
        spectral = m @ area  # (n_σ,)
        norm = float(self.weight @ (i_a @ area) + self.weight @ (i_b @ area))
        weights = self.weight * spectral
        x = np.asarray(x_um, dtype=np.float64)
        out = np.empty(x.size, np.complex128)
        for start in range(0, x.size, 256):
            chunk = x[start : start + 256]
            out[start : start + 256] = np.exp(2j * np.pi * np.outer(chunk, self.sigma)) @ weights
        return 2.0 * out / norm

    def phase_residual_rad(self) -> float:
        """``2πσ·|OPL_ab fit − OPL_ab traced|`` at σ between the nodes, r up to 2.5 w: the table's own error."""
        worst = 0.0
        radii = np.array([0.5, 1.0, 1.5, 2.0, 2.5]) * self.w
        between = 0.5 * (self.table.sigma[3:-3:4] + self.table.sigma[4:-2:4])
        for s in between:
            rho, opl_a, _ = _rays(self.scene, 1.0 / float(s), radii)
            _, opl_k = self.at_radius(rho)
            fit = cheb.chebfit(self.x_nodes, opl_k, self.k - 1)
            at_s = cheb.chebval(self._x(np.array([float(s)])), fit, tensor=True)[:, 0]
            traced = 1e3 * opl_a - cheb.chebval(2.0 * (rho / self.r_max) ** 2 - 1.0, self.table.opl_b_um)
            worst = max(worst, float(np.max(np.abs(2.0 * np.pi * s * (at_s - traced)))))
        return worst


def _detector_rho(n: int, half_mm: float) -> np.ndarray:
    d = 2.0 * half_mm / n
    axis = (np.arange(n) - n // 2) * d
    return np.hypot(axis[None, :], axis[:, None])


def reference_maps(ref: RayReference, n: int, half_mm: float, x_um: float = 0.0) -> dict[str, np.ndarray]:
    """The radial reference on the detector grid; constant past ``RHO_MAX_W``, far below any lit pixel."""
    radial = ref.radial(x_um)
    grid, rho = radial["rho"], _detector_rho(n, half_mm)
    out = {name: np.interp(rho, grid, radial[name]) for name in ("ia", "ib", "v")}
    out["mutual"] = np.interp(rho, grid, radial["mutual"].real) + 1j * np.interp(rho, grid, radial["mutual"].imag)
    return out


def sign_test() -> dict[str, float]:
    """The binding sign test: the kernel's ideal lens has OPL ``−h²/2f``, so ``phase = −k·OPL`` focuses at ``+f``."""
    f = 100.0
    surf = kernel.Surf("L", "ideal", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, f=f)
    h = 1.0
    direction, extra = kernel._ideal(surf, (h, 0.0, 0.0), (0.0, 0.0, 1.0))
    t = f / direction[2]
    x_at_f = h + t * direction[0]
    planted = abs(+h * h / (2.0 * f) + math.hypot(f, h) - f)
    return {"x_at_plus_f_mm": x_at_f, "opl_flatness_mm": abs(extra + math.hypot(f, h) - f), "planted_sign_mm": planted}


def reference_checks(ref: RayReference) -> dict[str, Any]:
    """The reference against the closed forms it must reduce to, each one able to fail."""
    plate = rf.dispersion_reference(GLASS_MM, 0.53, 0.03)
    balance_um = 2.0 * DELTA_T_MM * 1e3
    x = np.linspace(-1.5 * plate.width_um, 1.5 * plate.width_um, 2401)
    m0, _, _ = RayReference(ref.scene, k_sigma=ref.k, fresnel=False).fields(np.array([1e-6]))
    env = np.abs(np.exp(2j * np.pi * np.outer(x, ref.sigma)) @ (ref.weight * m0[:, 0]))
    gamma_ref = np.abs(rf.gamma(-balance_um - x, 0.53, 0.03, rf.GlassPath(GLASS_MM)))
    area = np.abs(ref.area_scan(x))
    rays_only = np.abs(RayReference(ref.scene, k_sigma=ref.k, fresnel=False).area_scan(x))
    no_glass = rf.coherence_fwhm(0.53, 0.03)
    # The scan's x is the trombone's: added B path, and nothing else moves. The job's lens places are the kernel's.
    shift_um = 25.0
    a0 = _rays(ref.scene, 0.53, np.array([1e-6]))
    a1 = _rays(kernel.resolved(scene_at(shift_um)), 0.53, np.array([1e-6]))
    job_scene = resolved(bs.s_l_b())
    lens_mm = max(kernel._dist(job_scene.part(pid).position, ref.scene.part(pid).position) for pid in ("L1", "L2"))
    return {
        "trombone_step_err_um": abs(1e3 * float((a1[2] - a1[1])[0] - (a0[2] - a0[1])[0]) - shift_um),
        "lens_place_job_vs_kernel_mm": lens_mm,
        "glass_mm": GLASS_MM,
        "plate_width_um": plate.width_um,
        "plate_v_peak": plate.v_peak,
        "plate_delta_peak_um": plate.delta_peak_um,
        "no_glass_fwhm_um": no_glass,
        "axis_width_um": mt.fwhm(x, env),
        "axis_v_peak": float(env.max()),
        "axis_peak_x_um": float(x[int(np.argmax(env))]),
        "axis_vs_gamma_max": float(np.max(np.abs(env - gamma_ref))),
        "area_width_um": mt.fwhm(x, area),
        "area_v_peak": float(area.max()),
        "area_peak_x_um": float(x[int(np.argmax(area))]),
        "rays_only_width_um": mt.fwhm(x, rays_only),
        "rays_only_v_peak": float(rays_only.max()),
        "z_a_mm": ref.z_a_mm,
        "z_b_mm": ref.z_b_mm,
        "fit_max_err_um": ref.table.fit_max_err_um,
        "phase_residual_rad": ref.phase_residual_rad(),
        "sign": sign_test(),
    }


# --- what the job gives ---------------------------------------------------------------------------------------------


def _final_config() -> tuple[JobConfig, dict[str, Any]]:
    detail = drv.load_detail("S-L-B")
    if not detail["cases"]:
        raise SystemExit("S-L-B: no final combination yet: run e2_samples.py --scene S-L-B --accuracy first")
    case = detail["cases"][0]
    return drv.config_from(case["final"]), case


def scene_at(x_um: float, **kwargs: Any):
    """S-L-B with ``x_um`` of extra B path. The trombone moves ``x/2``."""
    return bs.s_l_b(delta_t_mm=DELTA_T_MM + 0.5e-3 * x_um, **kwargs)


def job_row(scene, config: JobConfig, ref: RayReference | None, half_mm: float, x_um: float = 0.0) -> dict[str, Any]:
    result = run_scene(scene, config)
    maps = drv.Maps.of(result)
    i_map = maps.intensity
    lit = i_map >= 0.1 * float(i_map.max())
    n = maps.n
    row: dict[str, Any] = {
        "v_area": mt.v_mutual(maps.mutual, maps.ia, maps.ib),
        "phase_rad": float(np.angle(np.sum(maps.mutual))),
        "v_axis": float(maps.v_map[n // 2, n // 2]),
        "v_lit_max": float(maps.v_map[lit].max()),
        "v_lit_min": float(maps.v_map[lit].min()),
        "wall_s": result.seconds["total"],
        "n_sigma": result.n_sigma,
        "n_nodes": result.n_nodes,
        "n_builds": result.n_builds,
        "d_max": result.d_max,
        "warnings": result.warnings,
        "defects": list(result.defects),
        "seconds": result.seconds,
    }
    if ref is not None:
        row.update(against_reference(maps, ref, half_mm, x_um))
    return row


def against_reference(maps: drv.Maps, ref: RayReference, half_mm: float, x_um: float = 0.0) -> dict[str, Any]:
    """Pixel V, the arms' intensities and the mutual map against the reference at the same frame. The arms' scale and
    one constant phase are taken out of the mutual map: the rays have no Gouy phase through the 4f's focus."""
    pix = reference_maps(ref, maps.n, half_mm, x_um)
    compare = mt.compare_v_pixels(maps.v_map, pix["v"], maps.ia + maps.ib)
    dim = mt.compare_v_pixels(maps.v_map, pix["v"], maps.ia + maps.ib, frac=drv.DIM_FRAC)
    scale_a = float(maps.ia.sum() / pix["ia"].sum())
    scale_b = float(maps.ib.sum() / pix["ib"].sum())
    overlap = complex(np.sum(maps.mutual * np.conj(pix["mutual"])))
    constant = overlap / abs(overlap) if abs(overlap) > 0.0 else 1.0  # 0: every pixel outside the coherence window
    fitted = pix["mutual"] * math.sqrt(scale_a * scale_b) * constant
    i_ref = pix["ia"] * scale_a + pix["ib"] * scale_b + 2.0 * fitted.real
    return {
        "i_rel_l2_ray": mt.rel_l2(i_ref, maps.intensity),
        "v_ray_usage": compare.max_usage,
        "v_ray_max_err": compare.max_abs_err,
        "v_ray_pixels": compare.n_pixels,
        "v_ray_usage_dim": dim.max_usage,
        "ia_rel_l2_ray": mt.rel_l2(pix["ia"] * scale_a, maps.ia),
        "ib_rel_l2_ray": mt.rel_l2(pix["ib"] * scale_b, maps.ib),
        "mutual_rel_l2_ray": mt.rel_l2(maps.mutual, fitted),
        "mutual_phase_offset_rad": float(np.angle(overlap)),
    }


# --- F26: plan line 284 ------------------------------------------------------------------------------------------


def f26_table(config: JobConfig, ckpt: common.Checkpoint) -> dict[str, Any]:
    """``2πσ·|Δ_ab(P; σ) − Δ_ab(P; σ_K)|`` per N_env (plan line 284), each σ and node a wave build of both arms.

    ``excursion_rad`` over the whole band and the plan's lit pixels, as the rule reads it. ``excursion_fwhm_rad`` over
    ``σ₀ ± Δσ/2`` only, ``excursion_lit10_rad`` over the pixels with ``I ≥ 10 %``: how much of it is far from the
    weight. ``rule`` is ``accel.lut_decision``, what ``JobConfig.l3_rule`` runs: ``Δ`` linear in σ from the band's
    edges."""
    scene = bs.s_l_b()
    key = {"rev": REV, "f26": config.key()}
    found = ckpt.get(key)
    if found is not None:
        return found
    plan = plan_job(scene, replace(config, levels=drv.BRUTE_LEVELS, n_env=None))
    band = plan.band
    centre_at = [
        cmp.evaluate_arm(cmp.Arm(b.field, b.opl_mm, a.coeff), plan.det, order=config.order, cache=None)
        for a, b in zip(plan.arms, plan.centre_arms, strict=True)
    ]
    ia, ib = centre_at[0].intensity(), centre_at[1].intensity()
    lit = (ia >= 1e-3 * float(ia.max())) & (ib >= 1e-3 * float(ib.max()))
    lit_10 = ia + ib >= 0.1 * float((ia + ib).max())
    cache: dict[float, np.ndarray] = {}

    def delta_at(s: float) -> np.ndarray:
        s = float(s)
        if s not in cache:
            built = [job._build_arm(arm, plan.grid, plan.led, plan.na, 1.0 / s) for arm in plan.arms]
            at = [
                cmp.evaluate_arm(cmp.Arm(b.field, b.opl_mm, a.coeff), plan.det, order=config.order, cache=None)
                for a, b in zip(plan.arms, built, strict=True)
            ]
            cache[s] = 1e3 * cmp.opd_map(at[0], at[1])
        return cache[s]

    grid_sigma = np.linspace(band.sigma_lo, band.sigma_hi, F26_POINTS)
    half_fwhm = 0.5 * (1.0 / (band.center_um - 0.5 * band.fwhm_um) - 1.0 / (band.center_um + 0.5 * band.fwhm_um))
    sigma_max = band.sigma_hi
    to_rad = 2.0 * math.pi * sigma_max
    rows = []
    for n_env in (*F26_ENVS, max(1, plan.spectrum.n // 2)):
        nodes = accel.envelope_nodes(band, n_env)
        worst = worst_10 = worst_fwhm = 0.0
        for s in grid_sigma:
            diff = np.abs(delta_at(s) - delta_at(nodes[int(np.argmin(np.abs(nodes - s)))]))
            worst = max(worst, to_rad * float(diff[lit].max()))
            worst_10 = max(worst_10, to_rad * float(diff[lit_10].max()))
            if abs(s - band.sigma0) <= half_fwhm:
                worst_fwhm = max(worst_fwhm, to_rad * float(diff[lit].max()))
        rule = accel.lut_decision(band, delta_at(band.sigma_lo), delta_at(band.sigma_hi), lit, n_env, plan.spectrum.n)
        rows.append(
            {
                "n_env": n_env,
                "excursion_rad": worst,
                "excursion_fwhm_rad": worst_fwhm,
                "excursion_lit10_rad": worst_10,
                "decision": accel.lut_nodes_decision(worst, n_env, plan.spectrum.n, limit_rad=F26_LIMIT_RAD),
                "rule": rule,
            }
        )
        print(f"  F26 N_env={n_env}: {worst:.3f} rad, FWHM band {worst_fwhm:.3f}, I ≥ 10 % {worst_10:.3f}", flush=True)
    span = max(float(np.max(np.abs(delta_at(s)[lit] - delta_at(band.sigma0)[lit]))) for s in grid_sigma)
    return ckpt.put(
        key,
        {
            "rows": rows,
            "n_sigma": plan.spectrum.n,
            "delta_span_um": span,
            "lit_pixels": int(lit.sum()),
            "lit10_pixels": int(lit_10.sum()),
        },
    )


def l3_rule_job(config: JobConfig, ckpt: common.Checkpoint) -> dict[str, Any]:
    """The final combination's grid under plan line 284 as the job runs it: L1 + L3 at one node with ``l3_rule``, what
    the rule then did (``lut_rule``), and how that sum differs from the final combination's, bit for bit."""
    asked = replace(config, levels=drv.LEVELS_POINT, n_env=1, l3_rule=True)
    key = {"rev": REV, "l3_rule_job": asked.key(), "final": config.key()}
    found = ckpt.get(key)
    if found is not None:
        return found
    scene = bs.s_l_b()
    ruled, plain = run_scene(scene, asked), run_scene(scene, config)
    a, b = drv.Maps.of(ruled), drv.Maps.of(plain)
    same = all(np.array_equal(x, y) for x, y in ((a.ia, b.ia), (a.ib, b.ib), (a.mutual, b.mutual)))
    row = {
        "asked": asked.key(),
        "final": config.key(),
        "lut_rule": ruled.lut_rule,
        "n_nodes": ruled.n_nodes,
        "n_builds": ruled.n_builds,
        "n_nodes_final": plain.n_nodes,
        "n_builds_final": plain.n_builds,
        "bit_identical": same,
        "wall_s": ruled.seconds["total"],
        "wall_s_final": plain.seconds["total"],
        "seconds": ruled.seconds,
        "seconds_final": plain.seconds,
        **drv.change_from(a, b),
    }
    print(f"  L3 rule on the final's grid: {ruled.lut_rule}, identical to the final: {same}", flush=True)
    return ckpt.put(key, row)


def l3_on_off(config: JobConfig, base_maps: drv.Maps, ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """L1 with L3 and without it, at N_env ∈ ladder + N_σ/2 (plan line 284: the rule's own end), against the base."""
    scene = bs.s_l_b()
    plan = plan_job(scene, replace(config, levels=drv.BRUTE_LEVELS, n_env=None))
    half = plan.spectrum.n // 2
    rows = []
    for n_env in (*L3_ENVS, half):
        for lut in (True, False):
            levels = drv.LEVELS_POINT if lut else frozenset(drv.LEVELS_POINT - {"L3"})
            cfg = replace(config, levels=levels, n_env=n_env)
            key = {"rev": REV, "l3": lut, "config": cfg.key()}
            found = ckpt.get(key)
            if found is None:
                result = run_scene(scene, cfg)
                change = drv.change_from(drv.Maps.of(result), base_maps)
                found = ckpt.put(
                    key,
                    {
                        "n_env": n_env,
                        "l3": lut,
                        "wall_s": result.seconds["total"],
                        "seconds": result.seconds,
                        "n_builds": result.n_builds,
                        **change,
                    },
                )
            rows.append(found)
            print(
                f"  N_env={n_env} L3={'on' if lut else 'off'}: dI={found['i_rel_l2']:.2e} dV={found['v_usage']:.3f} "
                f"wall={found['wall_s']:.1f}s",
                flush=True,
            )
    return rows


# --- the envelope: AC-36 --------------------------------------------------------------------------------------------


def envelope(config: JobConfig, ref: RayReference, ckpt: common.Checkpoint, title: str) -> dict[str, Any]:
    """V over the scan with ``config``, each frame by its own rules, against the ray reference."""
    x_dense = np.linspace(-200.0, 200.0, 8001)
    v_dense = np.abs(ref.area_scan(x_dense))
    width_ref = mt.fwhm(x_dense, v_dense)
    half = HALF_SCAN_W * width_ref
    points = 11 if common.quick() else SCAN_POINTS
    offsets = np.linspace(-half, half, points)
    half_mm = bs.s_l_b().detector.half_width_mm

    def frame(x: float) -> dict[str, Any]:
        key = {"rev": REV, "envelope": title, "x": round(x, 6), "config": config.key()}
        found = ckpt.get(key)
        if found is None:
            found = ckpt.put(key, {"x_um": x, **job_row(scene_at(x), config, ref, half_mm, x)})
            print(f"  {title} x={x:+.1f} µm: V={found['v_area']:.5f} wall={found['wall_s']:.1f}s", flush=True)
        return found

    rows = [frame(float(x)) for x in offsets]
    values = np.array([r["v_area"] for r in rows])
    axis = np.array([r["v_axis"] for r in rows])
    v_ref_scan = np.abs(ref.area_scan(offsets))
    width = mt.fwhm(offsets, values)
    width_scan = mt.fwhm(offsets, v_ref_scan)
    # §6.5's plate, its dense FT, is what the axis pixel sees: the same glass on the chief, in the same air path.
    plate = np.abs(rf.gamma(-2e3 * DELTA_T_MM - offsets, bs.LED_UM, bs.LED_FWHM_UM, rf.GlassPath(GLASS_MM)))
    width_axis, width_plate = mt.fwhm(offsets, axis), mt.fwhm(offsets, plate)
    far = [frame(x) for x in (() if common.quick() else FAR_X_UM)]
    far_ref = np.abs(ref.area_scan(np.array(FAR_X_UM))) if far else np.zeros(0)
    return {
        "title": title,
        "config": config.key(),
        "x_um": offsets.tolist(),
        "v": values.tolist(),
        "v_ray": v_ref_scan.tolist(),
        "fwhm_um": width,
        "fwhm_ray_um": width_ref,
        "fwhm_ray_same_points_um": width_scan,
        "fwhm_dev": abs(width - width_scan) / width_scan,
        "v_peak": float(values.max()),
        "v_peak_ray": float(v_dense.max()),
        "v_peak_dev": abs(float(values.max()) - float(v_ref_scan.max())) / float(v_ref_scan.max()),
        "v_max_abs_err": float(np.max(np.abs(values - v_ref_scan))),
        "v_ray_usage_max": max(r["v_ray_usage"] for r in [*rows, *far]),
        "v_ray_usage": [r["v_ray_usage"] for r in rows],
        "i_rel_l2_ray_max": max(r["i_rel_l2_ray"] for r in rows),
        "mutual_rel_l2_ray": [r["mutual_rel_l2_ray"] for r in rows],
        "n_sigma": [r["n_sigma"] for r in rows],
        "v_axis": axis.tolist(),
        "v_plate": plate.tolist(),
        "fwhm_axis_um": width_axis,
        "fwhm_plate_um": width_plate,
        "fwhm_axis_dev": abs(width_axis - width_plate) / width_plate,
        "v_axis_peak": float(axis.max()),
        "v_plate_peak": float(plate.max()),
        "v_axis_peak_dev": abs(float(axis.max()) - float(plate.max())) / float(plate.max()),
        "far": [
            {"x_um": x, "v": r["v_area"], "v_ray": float(v), "n_sigma": r["n_sigma"], "wall_s": r["wall_s"]}
            for x, r, v in zip(FAR_X_UM, far, far_ref, strict=False)
        ],
        "far_max_abs_err": max((abs(r["v_area"] - float(v)) for r, v in zip(far, far_ref, strict=True)), default=0.0),
        "wall_s_sum": float(sum(r["wall_s"] for r in rows)),
        "wall_s_max": float(max(r["wall_s"] for r in rows)),
        "warnings": sorted({w for r in rows for w in r["warnings"]}),
        "defects": sorted({w for r in rows for w in r["defects"]}),
    }


# --- planted defects against the ray reference ------------------------------------------------------------------------


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def controls(
    config: JobConfig, ref: RayReference, ckpt: common.Checkpoint
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """What each planted defect does to V against the reference, and the frame's own row with the sign test."""
    half_mm = bs.s_l_b().detector.half_width_mm
    v_ref = float(np.abs(ref.area_scan(np.zeros(1)))[0])

    def row(tag: str, scene, cfg: JobConfig) -> dict[str, Any]:
        key = {"rev": REV, "control": tag, "config": cfg.key(), "scan": scene.scan}
        found = ckpt.get(key)
        if found is None:
            found = ckpt.put(key, job_row(scene, cfg, ref, half_mm))
            print(f"  {tag}: V={found['v_area']:.5f} usage={found['v_ray_usage']:.3f}", flush=True)
        return found

    frame = row("final", scene_at(0.0), config)
    step_um = bs.LED_UM / 8.0
    moved = row("final, λ/8 B", scene_at(step_um), config)
    job_step = _wrapped(moved["phase_rad"] - frame["phase_rad"])
    ray = ref.area_scan(np.array([0.0, step_um]))
    ray_step = _wrapped(float(np.angle(ray[1] / ray[0])))
    own = {
        "frame": frame,
        "v_ref": v_ref,
        "v_area_dev": abs(frame["v_area"] - v_ref) / v_ref,
        "phase_step_job_rad": job_step,
        "phase_step_ray_rad": ray_step,
        "phase_step_expected_rad": 2.0 * math.pi * step_um / bs.LED_UM,
        "sign": sign_test(),
    }

    plain = replace(config, levels=drv.BRUTE_LEVELS, n_env=None)
    out: list[dict[str, Any]] = []

    def judged(title: str, expected: str, tag: str, scene, cfg: JobConfig) -> None:
        got = row(tag, scene, cfg)
        dev = abs(got["v_area"] - v_ref) / v_ref
        usage = got["v_ray_usage"]
        observed = f"V = {got['v_area']:.4f}, 광선 기준 {v_ref:.4f} (편차 {dev:.1%}), 픽셀 V 사용률 {usage:.2f}"
        out.append({"name": title, "expected": expected, "observed": observed, "ok": dev > LIMIT_V or usage > 1.0})
        print(f"  negative: {out[-1]}", flush=True)

    judged(
        "L3, N_env = 1 (렌즈 팔의 G_a, û를 σ₀로 고정, F26)",
        "광선 기준 V 또는 픽셀 V에서 탈락",
        "n_env_1",
        scene_at(0.0),
        replace(config, levels=drv.LEVELS_POINT, n_env=1),
    )
    judged(
        "N_σ = 12 고정, 창 끔 (균형 프레임)",
        "가짜 V: 분산 퍼짐 ±130 µm가 접힌다 (F17a)",
        "n_sigma_12",
        scene_at(0.0),
        replace(plain, n_sigma=12, defect="no_window"),
    )
    judged(
        "렌즈 팔에 얇은 렌즈 모델",
        "S-L과 같은 시험: 광선 기준 V에서 2 % 넘게 벗어남 (S-L-B에서는 측정 전)",
        "thin",
        scene_at(0.0),
        replace(plain, surface_model="thin"),
    )
    judged(
        "트롬본 15 µm 어긋남 (OPD 30 µm)",
        "프레임 기준 V(0)와 달라 탈락: 이 기준은 프레임을 가른다",
        "wrong_frame",
        scene_at(30.0),
        config,
    )
    return out, own


# --- the result ------------------------------------------------------------------------------------------------------


def _load() -> dict[str, Any]:
    path = common.results_dir() / f"{SIDE}.detail.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _store(**parts: Any) -> None:
    detail = _load()
    detail.update(parts)
    common.write_detail(SIDE, detail)


def _base_maps(case: dict[str, Any]) -> drv.Maps:
    config = drv.config_from(case["base"])
    return drv._base_run(common.checkpoint(EXP), "S-L-B", drv.scene_cases("S-L-B")[0], config, None)[1]


def run_reference() -> None:
    ref = RayReference()
    checks = reference_checks(ref)
    print(checks, flush=True)
    _store(reference=checks)


def run_f26() -> None:
    config, case = _final_config()
    ckpt = common.checkpoint(SIDE)
    with common.cpu_slots(1):
        table = f26_table(config, ckpt)
        base = _base_maps(case)
        rows = l3_on_off(config, base, ckpt)
        rule_job = l3_rule_job(config, ckpt)
    full = mt.v_mutual(base.mutual, base.ia, base.ib)
    grids = []
    for n in DET_CHECK:
        if base.n % n == 0:
            coarse = base.at(n)
            grids.append(
                {"det_n": n, "v_area_dev": abs(mt.v_mutual(coarse.mutual, coarse.ia, coarse.ib) - full) / full}
            )
    half_mm = bs.s_l_b().detector.half_width_mm
    versus = against_reference(base, RayReference(), half_mm)
    _store(f26=table, l3=rows, l3_rule_job=rule_job, base_vs_ray=versus, det_area=grids)


def run_envelope() -> None:
    config, _ = _final_config()
    ckpt = common.checkpoint(SIDE)
    ref = RayReference()
    with common.cpu_slots(1):
        final = envelope(config, ref, ckpt, "final")
    scans = {r["title"]: r for r in drv.load_detail("S-L-B")["scans"] if r["kind"] == "s_l_b_envelope"}
    brute = scans.get(BRUTE_TITLE)
    if brute is not None:
        # The driver's brute force: its own grids (field 256²) and points. The rays at those points.
        x = np.array(brute["opd_offset_um"])
        ray = mt.fwhm(x, np.abs(ref.area_scan(x)))
        final["brute_fwhm_um"] = brute["fwhm_um"]
        final["fwhm_dev_vs_brute"] = abs(final["fwhm_um"] - brute["fwhm_um"]) / brute["fwhm_um"]
        final["brute_fwhm_ray_um"] = ray
        final["brute_fwhm_dev_vs_ray"] = abs(brute["fwhm_um"] - ray) / ray
    rule = scans.get(RULE_TITLE)
    if brute is not None and rule is not None:
        final["rule_row_equals_brute"] = bool(np.array_equal(np.array(rule["v"]), np.array(brute["v"])))
    _store(envelope_final=final)


def run_controls() -> None:
    config, _ = _final_config()
    ref = RayReference()
    with common.cpu_slots(1):
        out, own = controls(config, ref, common.checkpoint(SIDE))
    _store(negatives=out, frame=own)


def side_criteria(detail: dict[str, Any], final_n_env: int | None) -> list[common.Criterion]:
    out: list[common.Criterion] = []
    env = detail.get("envelope_final")
    if env is not None:
        rows = []
        if "fwhm_dev_vs_brute" in env:
            rows.append(
                ("포락선 FWHM 편차 (최종 vs 브루트포스, 필드 256²)", env["fwhm_dev_vs_brute"], LIMIT_FWHM, "AC-36")
            )
            rows.append(("포락선 FWHM 편차 (브루트포스 vs 광선 기준)", env["brute_fwhm_dev_vs_ray"], LIMIT_FWHM, NOT_6))
        for title, value, limit, note in (
            *rows,
            ("포락선 FWHM 편차 (최종 vs 광선 기준)", env["fwhm_dev"], LIMIT_FWHM, NOT_6),
            ("V_peak 편차 (최종 vs 광선 기준)", env["v_peak_dev"], LIMIT_V, NOT_6),
            ("스캔 전체 픽셀 V 사용률 (최종 vs 광선 기준)", env["v_ray_usage_max"], 1.0, NOT_6),
            ("축 픽셀 FWHM 편차 (최종 vs §6.5 평판 10.68 mm)", env["fwhm_axis_dev"], LIMIT_FWHM, AXIS_6_5),
            ("축 픽셀 V_peak 편차 (최종 vs §6.5 평판 10.68 mm)", env["v_axis_peak_dev"], LIMIT_V, AXIS_6_5),
            ("창 가장자리·꼬리 V 절대 오차 (최종 vs 광선 기준)", env["far_max_abs_err"], 0.02 * 0.2, NOT_6),
        ):
            out.append(common.Criterion(title, value, limit, "<=", note=note))
    frame = detail.get("frame")
    if frame is not None:
        for title, value, limit in (
            ("V_area 편차 (최종 vs 광선 기준)", frame["v_area_dev"], LIMIT_V),
            ("픽셀 V 사용률 (최종 vs 광선 기준)", frame["frame"]["v_ray_usage"], 1.0),
        ):
            out.append(common.Criterion(title, value, limit, "<=", note=NOT_6))
        out.append(
            common.Criterion(
                "세기 rel L2 (최종 vs 광선 기준)",
                frame["frame"]["i_rel_l2_ray"],
                5e-3,
                "<=",
                note=f"{NOT_6}, 팔 배율과 위상 상수 하나는 맞춘 값",
            )
        )
        out.append(
            common.Criterion(
                "위상 부호 (λ/8 이동, job − 광선)",
                abs(_wrapped(frame["phase_step_job_rad"] - frame["phase_step_ray_rad"])),
                0.05,
                "<=",
                unit="rad",
            )
        )
    table = detail.get("f26")
    if table is not None and final_n_env is not None:
        row = min(table["rows"], key=lambda r: abs(r["n_env"] - final_n_env))
        out.append(
            common.Criterion(
                "L3 시험 2πσ|Δ(P;σ) − Δ(P;σ_K)| (계획 284)",
                row["excursion_rad"],
                F26_LIMIT_RAD,
                "<=",
                case=f"N_env={row['n_env']}",
                unit="rad",
                note=f"계획 규칙의 결정: {row['decision']}",
            )
        )
    return out


def reference_controls(checks: dict[str, Any]) -> list[dict[str, Any]]:
    """The reference's own planted defects: it has to be able to tell these apart."""
    if not checks:
        return []
    width, none = checks["area_width_um"], checks["no_glass_fwhm_um"]
    sign = checks["sign"]
    return [
        {
            "name": "광선 기준: 유리 분산 없음",
            "expected": "FWHM이 8.26 µm로 줄어 2 % 시험에 걸린다",
            "observed": f"분산 없음 {none:.2f} µm, 광선 기준 {width:.2f} µm",
            "ok": abs(none - width) / width > LIMIT_FWHM,
        },
        {
            "name": "광선 기준: 렌즈 위상 부호 반전",
            "expected": "f = 100 mm의 +100 mm에서 OPL이 평탄하지 않다",
            "observed": f"정상 {sign['opl_flatness_mm']:.1e} mm, 반전 {sign['planted_sign_mm']:.1e} mm (h = 1 mm)",
            "ok": sign["planted_sign_mm"] > 1e3 * sign["opl_flatness_mm"] and abs(sign["x_at_plus_f_mm"]) < 1e-9,
        },
    ]


def run_merge() -> None:
    """The side file, then this script's criteria and negative controls added to the driver's result."""
    detail = _load()
    prior = common.read_result(EXP)
    if prior is None:
        raise SystemExit("S-L-B: run the driver first")
    _, case = _final_config()
    final_row = case["final_row"]
    final_n_env = final_row["n_nodes"] if "L1" in case["final"]["levels"] else None
    criteria = side_criteria(detail, final_n_env)
    negatives = [*detail.get("negatives", []), *reference_controls(detail.get("reference", {}))]
    detail_range = {
        "x_um": [*detail.get("envelope_final", {}).get("x_um", []), *FAR_X_UM],
        "n_env": [*F26_ENVS, detail.get("f26", {}).get("n_sigma", 0) // 2],
        "field_n": [128, 256, 512],
        "det_n": [256, 512, 1024],
        "delta_sigma_div": [2.0, 1.0, 0.75, 0.5],
        "not_checked": NOT_CHECKED,
    }
    common.write_result(
        SIDE,
        "미완료",
        "S-L-B 전용: 광선 기준(§6 아님), 포락선 FWHM(AC-36), L3 시험(F26). 판정은 lead",
        criteria,
        negative_controls=negatives,
        checked_range=detail_range,
        timing={"official": False, "note": "시간 측정 아님"},
        params={
            "rev": REV,
            "reference": detail.get("reference", {}),
            "base_vs_ray": detail.get("base_vs_ray", {}),
            "det_area": detail.get("det_area", []),
            "f26_rows": detail.get("f26", {}).get("rows", []),
            "l3_rule_job": detail.get("l3_rule_job", {}),
            "l3_rows": [
                {k: r[k] for k in ("n_env", "l3", "i_rel_l2", "v_usage", "wall_s")} for r in detail.get("l3", [])
            ],
            "frame": detail.get("frame", {}),
        },
        notes_ko=[
            "광선 기준은 계획 §6의 기준이 아니다. 렌즈 팔에 §6 기준이 없어 test_bench_scenes의 광선 kernel에 근축 "
            "Gaussian 빔 항을 더해 만든 독립 비교다.",
        ],
    )
    names = {c.name for c in criteria}
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    kept = [common.Criterion(**{k: c[k] for k in fields}) for c in prior["criteria"] if c["name"] not in names]
    have = {n["name"] for n in negatives}
    common.write_result(
        EXP,
        prior["verdict"],
        prior["summary_ko"],
        [*kept, *criteria],
        recovery=prior.get("recovery", []),
        proposals=prior.get("proposals", {}),
        negative_controls=[*[n for n in prior.get("negative_controls", []) if n["name"] not in have], *negatives],
        checked_range={**prior.get("checked_range", {}), **detail_range},
        timing=prior.get("timing"),
        params=prior.get("params", {}),
        notes_ko=[*prior.get("notes_ko", []), *[n for n in notes_of(case) if n not in prior.get("notes_ko", [])]],
    )


NOT_CHECKED = "M_B 기움, 렌즈 쌍 위치와 평면 마주봄 변형, 다른 렌즈와 유리, 530/30 nm 밖, w ≠ 1 mm, 면 발광"


def notes_of(case: dict[str, Any]) -> list[str]:
    """What a reader of ``E2.S-L-B.json`` must know, from this run's numbers."""
    out = [
        "렌즈 팔에는 §6 기준이 없다. 세기의 합격은 기준점과 --brute 대비이고, '광선 기준'은 e2_scene_S-L-B.py의 "
        "독립 비교(광선 + 근축 Gaussian 빔 항)다. §6으로 확인된 수치가 아니다.",
        "AC-36 포락선 FWHM: --scans가 필드 256²에서 브루트포스를 재고, e2_scene_S-L-B.py --envelope가 최종 조합을 재어 "
        "그 브루트포스, 광선 기준, 축 위 §6.5 평판과 비교한다.",
    ]
    if "L1" not in case["final"]["levels"]:
        stop = next(row for row in case["table"] if row["factor"] == "n_env")
        out.append(
            f"최종 조합은 L0(N_σ = {case['final_row']['n_sigma']} 전부 빌드)이다. L1 + L3는 "
            f"N_env = {stop['value']}에서 ¼ 규칙을 넘어(V 사용률 {stop['change']['v_usage']:.3f}) 사다리가 끝났다. "
            "L1, L3를 쓰지 않으므로 계획 284의 L3 규칙은 이 조합에 영향이 없다. 시험값과 L3 켬·끔 비교는 "
            "E2.S-L-B.envelope.json에 있다."
        )
    out.append(
        "검출 격자 사다리의 변화가 정확히 0인 것은 같은 픽셀을 다시 읽기 때문이다. 이 사다리는 |I|와 V로는 실패할 수 "
        f"없고, {case['final_row']['det_n']}²의 근거는 "
        f"Nyquist({case['rule']['nyquist_px_per_fringe']:.1f} px/무늬, 하한 4)와 "
        "면적 V 합의 수렴(E2.S-L-B.envelope.json의 params.det_area)이다."
    )
    rule_job = _load().get("l3_rule_job")
    if rule_job and rule_job.get("lut_rule"):
        rule = rule_job["lut_rule"]
        off = rule["decision"] == "direct"
        change = (
            "값이 비트까지 같아 바뀐 것이 없다"
            if rule_job["bit_identical"]
            else f"|I| rel L2 {rule_job['i_rel_l2']:.2e} 차이"
        )
        out.append(
            "L3 규칙(계획 284, 4215b1f): 최종 조합은 L0라 L3가 처음부터 없고 규칙도 걸리지 않는다. 같은 격자에서 "
            f"L1 + L3, N_env = 1로 규칙을 켜면 {rule['excursion_given_rad']:.2f} rad(한도 {F26_LIMIT_RAD})으로 결정은 "
            f"{rule['decision']}이고, L3는 {'꺼져 모든 σ를 빌드한다' if off else '켜져 있다'}"
            f"(노드 {rule_job['n_nodes']}, 빌드 {rule_job['n_builds']}, 최종은 노드 {rule_job['n_nodes_final']}, "
            f"빌드 {rule_job['n_builds_final']}). 최종과 비교하면 {change}."
        )
    if _load().get("envelope_final", {}).get("rule_row_equals_brute"):
        out.append(
            "--scans의 '규칙' 행은 '브루트포스'와 값이 같다. 계획 284의 L3 규칙이 이 장면에서 L3를 끄고 모든 σ를 "
            "빌드하므로 둘은 같은 계산이고, 그 FWHM 편차 0은 시험이 아니다. 최종 조합의 편차는 이 파일의 "
            "'최종 vs 브루트포스'가 잰다."
        )
    direct = drv.load_detail("S-L-B")["direct"]
    if direct:
        replays = max(row["n_replays"] for row in direct)
        out.append(
            "--direct의 225×3×2, 45×21×2는 점 광원에서 발광점이 1개라 실제로는 1×3×2, 1×21×2이고 "
            f"replay는 최대 {replays}회다. 표본 수 시험이 아니라 노드당 빌드 시간 측정이다."
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--f26", action="store_true")
    parser.add_argument("--envelope", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    if args.reference:
        run_reference()
    if args.f26:
        run_f26()
    if args.envelope:
        run_envelope()
    if args.controls:
        run_controls()
    if args.merge:
        run_merge()
    return 0


if __name__ == "__main__":
    sys.exit(main())
