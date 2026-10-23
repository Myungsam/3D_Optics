"""Decision F13: the SCBD "after surface" rule is ``keep``, because the vendor data says so (plan M2 l.477).

A surface's SCBD (before-surface decenter/tilt) either carries on to the next surface (``keep``) or is
undone after the surface (``restore``, Zemax "reverse"). Two real files decide it, traced with the real
loader, aiming and tracer, with the rule switched through ``surface_frames(scbd_after=...)``:

- ``MPD124-M01`` (OAP mirror): SURF 2 has an SCBD y decenter of -35.92 mm and the focus lies on SURF 4, whose
  auto DIAM is 1.97e-14 mm. Only ``keep`` focuses a collimated beam (RMS spot <= 1e-6 mm); ``restore`` leaves
  the image plane millimetres from the focus.
- ``PS810-A`` (wedge): SURF 3 and 4 carry opposite SCBD tilts (+3.883 / -3.883 deg) and SURF 4's auto DIAM
  is 12.4316 mm. The ENPD ring's traced max height there is within 0.1 % only under ``keep``.

``restore`` must fail both checks: the rule is decided by the data, not by taste. Constants:
``ac_constants.toml [decisions.scbd_semantics]``. Not ``wip``: this is the pinned decision.
"""

from __future__ import annotations

import functools
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.archive.manifest import open_lens_index
from optray.contracts.optics_types import RayBundle
from optray.geometry import frames
from optray.geometry.frames import DEFAULT_SCBD_AFTER, surface_frames
from optray.glass.catalog import default_glass_provider
from optray.trace import aiming, tracer
from optray.zmx.load import load_zmx

_CONST = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
C = _CONST["decisions"]["scbd_semantics"]

RING_RAYS = 360
PUPIL_FILL = 0.9
"""Fraction of the OAP clear radius filled by the pupil grid."""
PUPIL_STEPS = 21
DECENTER_ABS_TOL_MM = 1e-4
"""The loaded SCBD decenter vs the constant (-35.92102): the constant has 5 decimals."""
MPD_DIAM_REL_TOL = 5e-3
"""The constant is the rounded 1.97e-14; the loaded 1.9658e-14 differs by 2e-3 (``abs=0``: no hidden floor)."""
TILT_ABS_TOL_DEG = 1e-9
PS_DIAM_REL_TOL = 1e-5
"""The loaded 12.43162 vs the constant 12.4316 (rounded to 4 decimals)."""


@pytest.fixture
def rule(request, monkeypatch):
    """Run the real tracer and aiming under ``request.param`` (they call ``surface_frames`` with its default)."""
    chosen = functools.partial(surface_frames, scbd_after=request.param)
    monkeypatch.setattr(tracer, "surface_frames", chosen)
    monkeypatch.setattr(aiming, "surface_frames", chosen)
    return request.param


def _load(data_root, part):
    entry = next(e for e in open_lens_index(data_root).search(part, limit=5) if e.part == part)
    result = load_zmx(entry.zmx_path)
    assert result.ok, result.message
    return result.system


def _mpd124_rms_spot_mm(system, glass, rule_name):
    """RMS (about the centroid) of a collimated pupil grid on the image surface, image-local x, y."""
    wl = system.wavelengths_um[system.primary_wl_index]
    chief = aiming.aim_chief_ray(system, (0.0, 0.0, 0.0), wl, glass)
    stop = system.surfaces[system.stop_index]
    aperture = stop.apertures[0]
    m = np.array(surface_frames(system, scbd_after=rule_name)[system.stop_index].matrix)
    # the chief ray goes through the stop vertex; the clear aperture sits at its OBDC offset
    centre = chief.pos[0] + m[:3, :3] @ np.array([aperture.dx, aperture.dy, 0.0])
    direction = chief.dir[0]
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(direction, e1)
    radius = PUPIL_FILL * aperture.a
    axis = np.linspace(-radius, radius, PUPIL_STEPS)
    gx, gy = np.meshgrid(axis, axis)
    inside = gx**2 + gy**2 <= radius**2
    pos = centre + gx[inside, None] * e1 + gy[inside, None] * e2
    res = tracer.trace(system, RayBundle(pos, np.tile(direction, (len(pos), 1)), wl), glass)
    assert res.valid.all(), f"{(~res.valid).sum()} of {len(pos)} rays lost under {rule_name}"
    image = np.array(surface_frames(system, scbd_after=rule_name)[len(system.surfaces) - 1].matrix)
    local = (res.pos[-1] - image[:3, 3]) @ image[:3, :2]
    return float(np.sqrt(np.mean(np.sum((local - local.mean(axis=0)) ** 2, axis=1))))


def _ps810_surf4_max_height_mm(system, glass, rule_name):
    """Largest radial height on SURF 4 (its local frame) of the ENPD-radius ring of collimated rays."""
    t = np.linspace(0.0, 2.0 * math.pi, RING_RAYS, endpoint=False)
    radius = system.enpd_mm / 2.0
    pos = np.stack([radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)], axis=1)
    wl = system.wavelengths_um[system.primary_wl_index]
    res = tracer.trace(system, RayBundle(pos, np.tile([0.0, 0.0, 1.0], (RING_RAYS, 1)), wl), glass)
    assert res.valid.all(), f"{(~res.valid).sum()} of {RING_RAYS} rays lost under {rule_name}"
    m = np.array(surface_frames(system, scbd_after=rule_name)[4].matrix)
    local = (res.pos[4] - m[:3, 3]) @ m[:3, :2]
    return float(np.max(np.hypot(local[:, 0], local[:, 1])))


def _ps810_within(height_mm):
    return abs(height_mm - C["ps810_surf4_auto_diam_mm"]) <= C["tol_rel_ps810_height"] * C["ps810_surf4_auto_diam_mm"]


def test_default_rule_is_keep():
    assert DEFAULT_SCBD_AFTER == "keep"
    assert frames.SCBD_AFTER_RULES == ("keep", "restore")


def test_loaded_data_matches_the_oracle_premises(data_root):
    mpd = _load(data_root, "MPD124-M01")
    assert mpd.surfaces[2].before.dy == pytest.approx(C["mpd124_scbd_decenter_mm"], abs=DECENTER_ABS_TOL_MM)
    assert mpd.surfaces[4].semi_diameter == pytest.approx(C["mpd124_surf4_auto_diam_mm"], rel=MPD_DIAM_REL_TOL, abs=0)
    assert mpd.surfaces[4].semi_diameter_auto
    ps = _load(data_root, "PS810-A")
    assert ps.surfaces[3].before.tx_deg == pytest.approx(C["ps810_tilt_deg"], abs=TILT_ABS_TOL_DEG)
    assert ps.surfaces[4].before.tx_deg == pytest.approx(-C["ps810_tilt_deg"], abs=TILT_ABS_TOL_DEG)
    assert ps.surfaces[4].semi_diameter == pytest.approx(C["ps810_surf4_auto_diam_mm"], rel=PS_DIAM_REL_TOL)
    assert ps.surfaces[4].semi_diameter_auto


@pytest.mark.parametrize("rule", ["keep"], indirect=True)
def test_keep_focuses_mpd124(data_root, rule):
    system = _load(data_root, "MPD124-M01")
    rms = _mpd124_rms_spot_mm(system, default_glass_provider(), rule)
    assert rms <= C["max_mpd124_rms_spot_mm"], f"MPD124-M01 RMS spot {rms:.3e} mm under {rule}"


@pytest.mark.parametrize("rule", ["restore"], indirect=True)
def test_restore_fails_mpd124(data_root, rule):
    system = _load(data_root, "MPD124-M01")
    rms = _mpd124_rms_spot_mm(system, default_glass_provider(), rule)
    assert rms > C["max_mpd124_rms_spot_mm"], f"MPD124-M01 would focus under {rule} (RMS {rms:.3e} mm)"


@pytest.mark.parametrize("rule", ["keep"], indirect=True)
def test_keep_reproduces_ps810_auto_diam(data_root, rule):
    system = _load(data_root, "PS810-A")
    height = _ps810_surf4_max_height_mm(system, default_glass_provider(), rule)
    assert _ps810_within(height), (
        f"PS810-A SURF 4 max height {height:.5f} mm vs {C['ps810_surf4_auto_diam_mm']} under {rule}"
    )


@pytest.mark.parametrize("rule", ["restore"], indirect=True)
def test_restore_fails_ps810(data_root, rule):
    system = _load(data_root, "PS810-A")
    height = _ps810_surf4_max_height_mm(system, default_glass_provider(), rule)
    assert not _ps810_within(height), f"PS810-A would match its auto DIAM under {rule} ({height:.5f} mm)"


def test_default_rule_focuses_mpd124(data_root):
    """No rule is passed or patched anywhere: the shipped default (``keep``) must reach the same result."""
    system = _load(data_root, "MPD124-M01")
    rms = _mpd124_rms_spot_mm(system, default_glass_provider(), DEFAULT_SCBD_AFTER)
    assert rms <= C["max_mpd124_rms_spot_mm"], f"MPD124-M01 RMS spot {rms:.3e} mm under the default rule"


def test_default_rule_reproduces_ps810_auto_diam(data_root):
    system = _load(data_root, "PS810-A")
    height = _ps810_surf4_max_height_mm(system, default_glass_provider(), DEFAULT_SCBD_AFTER)
    assert _ps810_within(height), f"PS810-A SURF 4 max height {height:.5f} mm under the default rule"
