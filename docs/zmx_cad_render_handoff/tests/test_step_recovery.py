"""ZMX 없는 렌즈 STEP → 처방 복원 (v0.7 플랜 §3.4, §5 M2 `test_step_recovery`, AC-5).

구면·평면 렌즈는 해석 값 그대로 1e-9 mm로, B-spline 비구면은 `geometry/asphere_fit.py` 피팅 sag 잔차 ≤ 임계값으로 복원한다.
"""

import math

import numpy as np
import pytest

import lens_steps as L

pytestmark = pytest.mark.analytic

E = L.EDMUND_32299
ASPHERE = {"curvature": 1.0 / 20.0, "conic": -0.8, "coeffs": (0.0, 2e-5, -3e-8), "rim": 6.0, "thickness": 4.0}


def _read(shape, path):
    from zmx_optics3d.io.step_reader import read_step

    return read_step(L.write_step(shape, path), check_walls=False)


def _matches(rx, radii, thicknesses) -> bool:
    optical = rx.surfaces[1:-1]
    got_r = [math.inf if s.curvature == 0.0 else 1.0 / s.curvature for s in optical]
    got_t = [s.thickness for s in optical[:-1]]
    return all(
        (math.isinf(a) and math.isinf(b)) or abs(a - b) <= 1e-9 for a, b in zip(got_r, radii)
    ) and all(abs(a - b) <= 1e-9 for a, b in zip(got_t, thicknesses))


@pytest.mark.parametrize("seed", [4, 5])
def test_spherical_doublet_is_recovered_to_1e_9(ocp, tmp_path, seed):
    """임의 자세의 접합 렌즈 STEP → R·두께·재질 배치가 1e-9 mm로 복원된다(방향은 STEP 축 기준이라 정·역 중 하나)."""
    from zmx_optics3d.scene.step_align import recover_prescription

    body = _read(L.posed_by(L.lens(E["radii"], E["thicknesses"], E["rim"]), L.random_pose(seed)), tmp_path / "d.step")
    recovery = recover_prescription(body, ["N-BAF10", "N-SF10"], name="rec")
    rx = recovery.prescription
    forward = _matches(rx, E["radii"], E["thicknesses"])
    backward = _matches(rx, [-r for r in E["radii"][::-1]], E["thicknesses"][::-1])
    assert forward or backward
    glasses = [s.glass.name if s.glass else None for s in rx.surfaces]
    assert glasses == [None, "N-BAF10", "N-SF10", None, None]
    assert all(s.mechanical_semi_diameter == pytest.approx(E["rim"], abs=1e-12) for s in rx.surfaces[1:-1])
    assert rx.surfaces[1].semi_diameter == pytest.approx(E["rim"], abs=1e-6)  # 면 끝 = 림(베벨 없음)
    assert recovery.notes == ()


def test_direction_argument_and_component_geometry(ocp, tmp_path):
    """`direction`으로 광축을 고를 수 있고, 복원 처방은 원래 처방과 같은 부품 face(곡률·정점 위치)를 만든다."""
    from zmx_optics3d.scene.seq_to_3d import prescription_to_component
    from zmx_optics3d.scene.step_align import recover_prescription

    body = _read(L.lens(E["radii"], E["thicknesses"], E["rim"]), tmp_path / "d.step")
    forward = recover_prescription(body, ["N-BAF10", "N-SF10"], direction=+1.0)
    backward = recover_prescription(body, ["N-SF10", "N-BAF10"], direction=-1.0)
    assert _matches(forward.prescription, E["radii"], E["thicknesses"])
    assert _matches(backward.prescription, [-r for r in E["radii"][::-1]], E["thicknesses"][::-1])
    assert forward.alignment.transform == pytest.approx(np.eye(4), abs=1e-12)

    original = prescription_to_component(L.prescription(E["radii"], E["thicknesses"], E["glasses"], E["rim"], E["rim"]))
    recovered = prescription_to_component(forward.prescription)
    optical = lambda c: [f for f in c.faces if f.name.startswith("S")]  # noqa: E731
    assert len(optical(recovered)) == len(optical(original)) == 3
    for a, b in zip(optical(recovered), optical(original)):
        assert a.face.curvature == pytest.approx(b.face.curvature, abs=1e-12)
        assert a.z_offset == pytest.approx(b.z_offset, abs=1e-9)
        assert (a.minus_medium, a.plus_medium) == (b.minus_medium, b.plus_medium)


def test_plano_convex_singlet_recovers_a_plane(ocp, tmp_path):
    from zmx_optics3d.scene.step_align import recover_prescription

    body = _read(L.lens((25.0, math.inf), (5.0,), 8.0), tmp_path / "pcx.step")
    rx = recover_prescription(body, "N-BK7", direction=+1.0).prescription
    assert [s.type for s in rx.surfaces] == ["STANDARD"] * 4
    assert rx.surfaces[1].curvature == pytest.approx(1.0 / 25.0, abs=1e-15) and rx.surfaces[2].curvature == 0.0
    assert rx.surfaces[1].thickness == pytest.approx(5.0, abs=1e-9)
    assert rx.surfaces[1].glass.name == "N-BK7" and rx.surfaces[2].glass is None


def test_material_count_must_match_the_elements(ocp, tmp_path):
    from zmx_optics3d.scene.step_align import recover_prescription

    body = _read(L.lens(E["radii"], E["thicknesses"], E["rim"]), tmp_path / "d.step")
    with pytest.raises(ValueError, match="재질 수"):
        recover_prescription(body, ["N-BAF10"])


def test_even_asphere_bspline_is_fitted_within_the_residual_threshold(ocp, tmp_path):
    """알려진 짝수 비구면을 보간한 B-spline 면 → EVENASPH 복원, 표본 sag 잔차 ≤ 0.5 µm, 촘촘한 격자에서도 원래 sag와 ≤ 0.5 µm."""
    from zmx_optics3d.geometry.asphere_fit import even_asphere_sag
    from zmx_optics3d.scene.step_align import recover_prescription

    a = ASPHERE
    body = _read(L.asphere_lens(a["curvature"], a["conic"], a["coeffs"], a["rim"], a["thickness"]), tmp_path / "asph.step")
    assert {face.kind for face in body.solids[0].faces} == {"bspline", "cylinder", "plane"}
    recovery = recover_prescription(body, "N-BK7", direction=+1.0)
    front = recovery.alignment.surfaces[0]
    assert front.kind == "asphere" and front.fit.ok and front.fit.max_residual_um <= 0.5
    assert recovery.notes == ()
    s1 = recovery.prescription.surfaces[1]
    assert s1.type == "EVENASPH" and s1.thickness == pytest.approx(a["thickness"], abs=1e-6)
    assert s1.curvature == pytest.approx(a["curvature"], rel=1e-6)  # 정점 곡률은 k·A4와 섞이지 않는다
    r = np.linspace(0.0, a["rim"], 400)
    fitted = even_asphere_sag(r, s1.curvature, s1.conic, tuple(s1.parm(n) for n in range(1, 9)))
    assert np.abs(fitted - even_asphere_sag(r, a["curvature"], a["conic"], a["coeffs"])).max() * 1e3 <= 0.5


def test_asphere_threshold_is_an_argument(ocp, tmp_path):
    """임계값을 잔차보다 작게 주면 판정이 뒤집혀 복원 안내에 남는다(처방은 그래도 만든다)."""
    from zmx_optics3d.scene.step_align import recover_prescription

    a = ASPHERE
    body = _read(L.asphere_lens(a["curvature"], a["conic"], a["coeffs"], a["rim"], a["thickness"]), tmp_path / "asph.step")
    strict = recover_prescription(body, "N-BK7", direction=+1.0, max_sag_residual_um=1e-9)
    assert not strict.alignment.surfaces[0].fit.ok
    assert len(strict.notes) == 1 and "임계값" in strict.notes[0]
    assert strict.prescription.surfaces[1].type == "EVENASPH"


def test_asphere_step_is_cross_checked_by_sag(ocp, tmp_path):
    """ZMX EVENASPH + B-spline STEP 교차검증: sag 편차 항목이 허용(µm) 안이면 ok, 계수를 바꾸면 그 항목만 경고."""
    from zmx_optics3d.scene.prescription import GlassSpec, Prescription, Surface
    from zmx_optics3d.scene.step_align import STATUS_OK, STATUS_WARN, align_and_compare

    a = ASPHERE
    body = _read(L.asphere_lens(a["curvature"], a["conic"], a["coeffs"], a["rim"], a["thickness"]), tmp_path / "asph.step")

    def rx(a4):
        front = Surface(1, "EVENASPH", a["curvature"], a["conic"], a["thickness"], a["rim"], GlassSpec("N-BK7"), mechanical_semi_diameter=a["rim"])
        front.parms = {1: 0.0, 2: a4, 3: a["coeffs"][2]}
        return Prescription("asph", "MM", 1.0, [Surface(0), front, Surface(2, thickness=5.0), Surface(3)])

    good = align_and_compare(rx(a["coeffs"][1]), body)
    assert good.status == STATUS_OK, good.warnings()
    assert [d.item for d in good.deltas if d.unit == "µm"] == ["sag1(S1)"]
    bad = align_and_compare(rx(a["coeffs"][1] * 1.05), body)  # r⁴ 계수 +5 % → 가장자리(r 6) sag +1.3 µm
    assert bad.status == STATUS_WARN and [d.item for d in bad.failed] == ["sag1(S1)"]


def test_fit_even_asphere_on_analytic_samples():
    from zmx_optics3d.geometry.asphere_fit import even_asphere_sag, fit_even_asphere

    r = np.linspace(0.0, 5.0, 200)
    coeffs = (0.0, 1e-4, -2e-6)
    fit = fit_even_asphere(r, 0.7 + even_asphere_sag(r, -0.05, -1.2, coeffs))
    assert fit.ok and fit.max_residual_um < 1e-3 and fit.samples == 200
    assert fit.z0 == pytest.approx(0.7, abs=1e-9) and fit.curvature == pytest.approx(-0.05, rel=1e-7)
    fixed = fit_even_asphere(r, even_asphere_sag(r, 0.02, 0.0), fit_vertex=False, z0=0.0)
    assert fixed.z0 == 0.0 and fixed.radius == pytest.approx(50.0, rel=1e-9)
    with pytest.raises(ValueError, match="표본"):
        fit_even_asphere(r[:5], r[:5])


def test_fit_keeps_conic_fixed_so_noise_cannot_trade_it_against_a4():
    """k와 A4는 r⁴에서 겹친다(코닉 급수 첫 항 k·c³·r⁴/8). 기본 피팅은 k = 0 고정이라 1e-7 mm 잡음에도 계수가 안정하다.

    옛 피팅(k·A4 동시)은 같은 잡음 네 벌에서 k가 −1.8…+1.9로 튀었다.
    """
    from zmx_optics3d.geometry.asphere_fit import even_asphere_sag, fit_even_asphere

    a = ASPHERE
    r = np.linspace(0.0, a["rim"], 200)
    z = even_asphere_sag(r, a["curvature"], a["conic"], a["coeffs"])
    a4_equivalent = a["coeffs"][1] + a["conic"] * a["curvature"] ** 3 / 8.0  # 코닉 몫이 A4로 옮겨 간다
    dense = np.linspace(0.0, a["rim"], 400)
    for seed in range(4):
        fit = fit_even_asphere(r, z + np.random.default_rng(seed).normal(scale=1e-7, size=r.size))
        assert fit.ok and fit.converged and not fit.conic_fitted
        assert fit.conic == 0.0 and fit.coeffs[0] == 0.0
        assert fit.curvature == pytest.approx(a["curvature"], rel=1e-5)
        assert fit.coeffs[1] == pytest.approx(a4_equivalent, rel=1e-2), seed
        fitted = even_asphere_sag(dense, fit.curvature, fit.conic, fit.coeffs)
        assert np.abs(fitted - even_asphere_sag(dense, a["curvature"], a["conic"], a["coeffs"])).max() * 1e3 <= 0.01

    given = fit_even_asphere(r, z, conic=a["conic"])  # 사용자가 준 코닉으로 고정하면 원래 계수가 나온다
    assert given.conic == a["conic"] and given.coeffs[1] == pytest.approx(a["coeffs"][1], rel=1e-6)


def test_fit_conic_on_request_drops_a4():
    from zmx_optics3d.geometry.asphere_fit import even_asphere_sag, fit_even_asphere

    r = np.linspace(0.0, 6.0, 200)
    fit = fit_even_asphere(r, even_asphere_sag(r, 0.05, -0.8, (0.0, 0.0, -3e-8)), fit_conic=True)
    assert fit.ok and fit.conic_fitted and fit.coeffs[1] == 0.0
    assert fit.conic == pytest.approx(-0.8, abs=1e-6) and fit.coeffs[2] == pytest.approx(-3e-8, rel=1e-4)


def test_non_converged_fit_is_reported_not_ok():
    from zmx_optics3d.geometry.asphere_fit import AsphereFitWarning, even_asphere_sag, fit_even_asphere

    r = np.linspace(0.0, 6.0, 200)
    z = even_asphere_sag(r, 0.05, -0.8, (0.0, 2e-5, -3e-8))
    with pytest.warns(AsphereFitWarning, match="수렴하지 않았다"):
        fit = fit_even_asphere(r, z, max_nfev=3)
    assert not fit.converged and not fit.ok and "status 0" in fit.message
    with pytest.raises(ValueError, match="유한"):
        fit_even_asphere(r, np.where(r > 3.0, np.nan, z))
