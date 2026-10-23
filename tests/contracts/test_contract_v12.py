"""Contract v1.2 additions (I1 CCR batch): behaviour of the new helpers and keys."""

from __future__ import annotations

import importlib
import math
import tomllib
import typing
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import engine_api as ea
from optray.contracts import wave_types as wt
from optray.contracts.optics_types import IDENTITY_FRAME, Frame

ROOT = Path(__file__).resolve().parents[2]


def _tilted_frame() -> Frame:
    c, s = math.cos(0.3), math.sin(0.3)
    return Frame(((c, 0.0, s, 1.0), (0.0, 1.0, 0.0, -2.0), (-s, 0.0, c, 5.0), (0.0, 0.0, 0.0, 1.0)))


@pytest.mark.parametrize("ds", [12.5, -3.0, 0.0])
def test_translated_along_z_moves_origin_along_local_z(ds):
    frame = _tilted_frame()
    moved = frame.translated_along_z(ds)
    m0, m1 = np.array(frame.matrix), np.array(moved.matrix)
    assert isinstance(moved, Frame) and moved is not frame
    np.testing.assert_array_equal(m1[:, :3], m0[:, :3])
    np.testing.assert_allclose(m1[:3, 3], m0[:3, 3] + ds * m0[:3, 2], rtol=0, atol=1e-15)
    assert all(isinstance(v, float) for row in moved.matrix for v in row)
    hash(moved)


def test_translated_along_z_round_trip_and_identity():
    assert IDENTITY_FRAME.translated_along_z(0.0) == IDENTITY_FRAME
    assert IDENTITY_FRAME.translated_along_z(7.0).matrix[2][3] == 7.0
    frame = _tilted_frame()
    back = np.array(frame.translated_along_z(4.0).translated_along_z(-4.0).matrix)
    np.testing.assert_allclose(back, np.array(frame.matrix), rtol=0, atol=1e-14)


def test_new_warning_codes():
    codes = typing.get_args(wt.WarningCode)
    assert {"energy_loss", "pop_case_mismatch"} <= set(codes)
    assert len(codes) == len(set(codes))


def _field() -> wt.Field:
    u = np.ones((4, 4), dtype=wt.FIELD_DTYPE)
    return wt.Field(u, 0.1, 0.1, 0.6328, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)


def test_prop_result_pop_case_is_optional_and_typed():
    pilot = wt.pilot_from_waist((1.0, 1.0), (0.0, 0.0), 0.0, 1.0, 0.6328, IDENTITY_FRAME)
    legacy = wt.PropResult(_field(), pilot, {}, {"pop_case": 0.0}, ())  # v1.1b positional call
    assert legacy.pop_case is None
    typed = wt.PropResult(_field(), pilot, pop_case="out_in")
    assert typed.pop_case in typing.get_args(wt.PopCase)
    hints = typing.get_type_hints(wt.PropResult)
    assert set(typing.get_args(hints["pop_case"])) == {wt.PopCase, type(None)}


@pytest.mark.parametrize("radius", [50.0, -187.5])
def test_sphere_exact_phase_isotropic_is_d18(radius):
    x = np.linspace(-20.0, 20.0, 41)[None, :]
    y = np.linspace(-15.0, 15.0, 31)[:, None]
    k0, n = 2.0 * math.pi / 0.532e-3, 1.5
    r2 = x**2 + y**2
    d18 = -k0 * n * math.copysign(1.0, radius) * (np.sqrt(r2 + radius**2) - abs(radius))
    got = wt.sphere_exact_phase(x, y, (radius, radius), k0, n)
    assert got.shape == (31, 41)
    np.testing.assert_allclose(got, d18, rtol=1e-12, atol=1e-9)


def test_sphere_exact_phase_anamorphic_axes_and_quadratic_limit():
    k0, n, rx, ry = 2.0 * math.pi / 0.6328e-3, 1.0, 400.0, -900.0
    t = np.linspace(-30.0, 30.0, 61)
    # On each frame axis the phase is the exact sphere of that axis' radius.
    for r, phase in (
        (rx, wt.sphere_exact_phase(t, 0.0, (rx, ry), k0, n)),
        (ry, wt.sphere_exact_phase(0.0, t, (rx, ry), k0, n)),
    ):
        exact = -k0 * n * math.copysign(1.0, r) * (np.sqrt(t**2 + r**2) - abs(r))
        np.testing.assert_allclose(phase, exact, rtol=1e-12, atol=1e-9)
    # Small-aperture limit: −k0·n·(x²/Rx + y²/Ry)/2.
    x, y = 1e-2, -2e-2
    quad = -k0 * n * 0.5 * (x * x / rx + y * y / ry)
    assert float(wt.sphere_exact_phase(x, y, (rx, ry), k0, n)) == pytest.approx(quad, rel=1e-8)


def test_sphere_exact_phase_concentric_step_is_ds_times_g():
    # F(R + ds) − F(R) = ds·G(t) at points with the same t = (x/Rx, y/Ry) (exact along rays).
    rx, ry, ds = 120.0, 80.0, -30.0
    tx, ty = np.meshgrid(np.linspace(-0.3, 0.3, 7), np.linspace(-0.2, 0.2, 5))
    k0n = 1.0  # phase = −F
    f1 = -wt.sphere_exact_phase(tx * rx, ty * ry, (rx, ry), k0n, 1.0)
    f2 = -wt.sphere_exact_phase(tx * (rx + ds), ty * (ry + ds), (rx + ds, ry + ds), k0n, 1.0)
    g = np.sqrt(1.0 + tx**2 + ty**2) - 1.0
    np.testing.assert_allclose(f2 - f1, ds * g, rtol=1e-10, atol=1e-12)


def test_sphere_exact_phase_matches_concentric_lane():
    from optray.wave.propagators import concentric

    x = np.linspace(-10.0, 10.0, 21)[None, :]
    y = np.linspace(-6.0, 6.0, 13)[:, None]
    for ref in ((60.0, 60.0), (60.0, -250.0), (-35.0, -90.0)):
        np.testing.assert_allclose(
            wt.sphere_exact_phase(x, y, ref, 1.0e4, 1.45),
            concentric.reference_phase(x, y, ref, 1.0e4, 1.45),
            rtol=1e-13,
            atol=1e-9,
        )


def test_imaging_analysis_entrypoints():
    for name in ("centroid", "magnification", "contrast", "mtf_cutoff_fit"):
        assert ea.ENTRYPOINTS[f"imaging.{name}"] == f"optray.imaging.analysis:{name}"
    assert ea.ENTRYPOINTS["imaging.usaf_mask"] == "optray.imaging.usaf:usaf_mask"
    assert ea.ENTRYPOINTS["sources.presets"] == "optray.sources.presets:list_presets"


@pytest.mark.parametrize(
    "key",
    [
        "imaging.centroid",
        "imaging.magnification",
        "imaging.contrast",
        "imaging.mtf_cutoff_fit",
        "imaging.usaf_mask",
        "sources.presets",
    ],
)
def test_v12_entrypoints_resolve(key):
    module, _, attr = ea.ENTRYPOINTS[key].partition(":")
    assert callable(getattr(importlib.import_module(module), attr))


def test_ac17_luma_weights_match_mask_loader(tmp_path):
    from PIL import Image

    module, _, attr = ea.ENTRYPOINTS["load_mask"].partition(":")
    load_mask = getattr(importlib.import_module(module), attr)
    weights = tomllib.loads((ROOT / "tests" / "data" / "ac_constants.toml").read_text("utf-8"))["ac17"]["luma_weights"]
    assert weights == [0.2126, 0.7152, 0.0722] and math.isclose(sum(weights), 1.0)
    rgb = np.array([[[255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    path = tmp_path / "primaries.png"
    Image.fromarray(rgb, "RGB").save(path)
    t = np.asarray(load_mask(path, 4.0).t)
    np.testing.assert_allclose(t[0] ** 2, [1.0, *weights], rtol=1e-12)


def test_v13_name_mismatch_constants():
    import tomllib
    from pathlib import Path

    from optray.contracts import zmx_types as zt

    toml = tomllib.loads((Path(__file__).parents[1] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
    assert zt.NAME_MISMATCH_WARN_REL == toml["ac06"]["name_mismatch_warn_rel"]
    msg = zt.NAME_MISMATCH_WARNING.format(stated=150.0, efl=200.0, rel=0.25)
    assert msg == "NAME 초점거리 불일치: NAME f = 150 mm, 계산 EFL = 200 mm (25.0%)"


def test_v13_energy_loss_tolerance_matches_ac10():
    import tomllib
    from pathlib import Path

    toml = tomllib.loads((Path(__file__).parents[1] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
    assert wt.ENERGY_LOSS_WARN_REL == toml["ac10"]["tol_rel_power"]


def test_v13_sphere_exact_phase_infinite_and_zero_radius():
    x = np.linspace(-1.0, 1.0, 11)[None, :]
    y = np.linspace(-0.5, 0.5, 7)[:, None]
    cyl = wt.sphere_exact_phase(x, y, (math.inf, -100.0), 1.0e4, 1.0)
    assert np.all(np.isfinite(cyl))
    # cylinder about x: the limit of a very large R_x
    near = wt.sphere_exact_phase(x, y, (1.0e12, -100.0), 1.0e4, 1.0)
    np.testing.assert_allclose(cyl, near, rtol=0, atol=1e-6)
    assert np.all(wt.sphere_exact_phase(x, y, (math.inf, math.inf), 1.0e4, 1.0) == 0.0)
    with pytest.raises(ValueError):
        wt.sphere_exact_phase(x, y, (0.0, -100.0), 1.0e4, 1.0)


def test_v14_reject_reasons_and_pickup_warning():
    from optray.contracts import zmx_types as zt

    assert zt.REJECT_MESSAGES[zt.RejectReason.IO_ERROR].format(detail="x") == "파일 읽기 실패: x"
    assert zt.REJECT_MESSAGES[zt.RejectReason.INTERNAL_ERROR].format(detail="x") == "내부 오류: x"
    msg = zt.PICKUP_MISMATCH_WARNING.format(what="CURV", surf=3, stored=0.1, computed=0.2)
    assert msg == "픽업 불일치: CURV (SURF 3) 저장값 0.1, 재계산 0.2"


def test_v16_progress_failed_field_and_glas_pickup_template():
    from optray.contracts import engine_api as eapi
    from optray.contracts import zmx_types as zt

    upd = eapi.ProgressUpdate("mask", 1, 0.5, 1, 2, None, 0.0, 0.0, False, True)
    assert upd.failed is False
    assert zt.GLAS_PICKUP_MISMATCH_WARNING.format(surf=8, stored="___BLANK", computed=zt.AIR_MEDIUM_NAME) == (
        "픽업 불일치: GLAS (SURF 8) 저장값 ___BLANK, 재계산 공기"
    )
