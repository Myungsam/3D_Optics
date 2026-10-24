"""AC-19 first-preview latency of the progressive engines (LED section and Abbe mask imaging).

Run with ``uv run pytest --perf -m perf -n 0`` on an idle machine, never while other lanes run (W6 drain).
Engine-level counterpart of ``tests/ac/test_ac19_progressive.py::test_first_preview_arrives_within_limit``:
it times ``led_section_iter`` / ``image_mask`` from the call to the first accumulator, i.e. the preview tier
(256^2, the whole emitter as ONE patch at the centre wavelength; ONE Abbe point), so a miss points at the
engine and not at the session scheduler. Limits: ``[perf].led_preview_max_s`` (LED) and
``[ac19].max_first_preview_s`` (mask); geometry from ``[ac19]``.
"""

from __future__ import annotations

import importlib
import os
import statistics
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LedSource, Mask, Spectrum
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

pytestmark = [pytest.mark.ac("AC-19"), pytest.mark.perf]

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    _CONST = tomllib.load(_fh)
C = _CONST["ac19"]
P = _CONST["perf"]
N_REPEATS = 3
_F_MM = 100.0
_LED_DISTANCE_MM = 200.0  # object at 2f -> image at s = +200 mm (m = -1), as in test_ac19_progressive.py
_OUT_S_MM = 200.0


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


@pytest.fixture(scope="module")
def exclusive():
    """Perf exclusivity and the CPU idle check (as test_perf_abbe_point.py)."""
    from tests._infra import idle, locks, semaphore

    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.fail(
            "perf tests need an exclusive machine: run with -n 0 (an xdist worker would wait for its own slots)"
        )

    stack = getattr(semaphore, "_stack", None)
    if stack is not None:
        stack.close()
        semaphore._stack = None
    with locks.acquire_perf_exclusive(timeout=locks.default_timeout()):
        yield idle.assert_cpu_idle()


@pytest.fixture(scope="module")
def setup(exclusive):
    from optray.glass.catalog import default_glass_provider

    system = build_system(
        [
            make_surface(0, thickness=_LED_DISTANCE_MM),
            paraxial_surface(1, _F_MM, _OUT_S_MM, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(C["led_center_nm"] * 1e-3,),
    )
    led = LedSource(
        emitter_mm=tuple(C["led_emitter_mm"]),
        spectrum=Spectrum(center_um=C["led_center_nm"] * 1e-3, fwhm_um=C["led_fwhm_nm"] * 1e-3),
        pattern=C["led_pattern"],
        pattern_param=1.0,  # Lambertian m = 1
        distance_mm=_LED_DISTANCE_MM,
    )
    n = C["n"]
    dx = 2.0 / n
    ax = (np.arange(n) - n / 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    t = ((xx**2 + yy**2) < 0.6**2).astype(np.float64)
    mask = Mask(t=t, dx_mm=dx, dy_mm=dx, name="perf-mask")
    grid = GridSpec(n=C["n"], preview_n=C["preview_n"], auto_promote=False)
    return system, default_glass_provider(), led, mask, grid


def _first_preview_s(start) -> tuple[float, object]:
    """Seconds from calling ``start()`` to its first accumulator; the iterator is closed afterwards."""
    t0 = time.perf_counter()
    it = start()
    acc = next(it)
    elapsed = time.perf_counter() - t0
    img = np.asarray(acc.image())  # the update a widget would draw
    it.close()
    assert np.all(np.isfinite(img)) and img.max() > 0.0
    return elapsed, acc


def _median_first_preview_s(start) -> tuple[float, object]:
    _first_preview_s(start)  # untimed: imports, FFT plans, glass index tables
    runs = [_first_preview_s(start) for _ in range(N_REPEATS)]
    return statistics.median(t for t, _ in runs), runs[-1][1]


def test_led_first_preview_within_limit(setup):
    system, glass, led, _, grid = setup
    led_section_iter = _resolve("led_section_iter")
    t, acc = _median_first_preview_s(lambda: led_section_iter(system, glass, led, _OUT_S_MM, grid))
    assert acc.is_preview and np.asarray(acc.image()).shape[0] <= C["preview_n"]
    assert t <= P["led_preview_max_s"], f"LED first preview {t:.3f} s > {P['led_preview_max_s']} s"


def test_mask_first_preview_within_limit(setup):
    system, glass, led, mask, grid = setup
    image_mask = _resolve("image_mask")
    t, acc = _median_first_preview_s(lambda: image_mask(system, glass, led, mask, _OUT_S_MM, grid, None, n_points=1))
    assert acc.is_preview and np.asarray(acc.image()).shape[0] <= C["preview_n"]
    assert t <= C["max_first_preview_s"], f"mask first preview {t:.3f} s > {C['max_first_preview_s']} s"
