"""A process that ran LED and mask jobs on a real Session exits promptly after ``close()`` (lead, W6).

The LED patch pool, the Abbe point pool and the GSM mode pool must never be left to the interpreter's atexit join:
a job that ends, or is cancelled, shuts its pool down, and ``Session.close()`` cancels what still runs. The check runs
in a subprocess so a leaked non-daemon thread shows up as a process that does not exit.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time

import pytest

pytestmark = pytest.mark.slow

EXIT_AFTER_CLOSE_S = 10.0  # a hang detector, not a perf limit: a leaked pool keeps the process alive for minutes
JOB_WAIT_S = 120.0

_SCRIPT = textwrap.dedent(
    """
    import importlib, sys, threading, time
    import numpy as np
    from optray.contracts.engine_api import ENTRYPOINTS
    from optray.contracts.source_imaging_types import LedSource, Mask, Spectrum
    from optray.contracts.wave_types import GridSpec
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

    module, attr = ENTRYPOINTS["session"].split(":")
    session = getattr(importlib.import_module(module), attr)()
    system = build_system(
        [make_surface(0, thickness=200.0), paraxial_surface(1, 100.0, 200.0, aperture_radius_mm=5.0, is_stop=True),
         make_surface(2)],
        wavelengths_um=(0.53,),
    )
    session.set_system(system)
    session.set_source(LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 200.0))
    session.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))

    class Rec:
        def __init__(self):
            self.image, self.done = threading.Event(), threading.Event()

        def __call__(self, upd):
            if upd.image is not None:
                self.image.set()
            if upd.done:
                self.done.set()

    led, mask = Rec(), Rec()
    gen = session.start_led_section(200.0, led)
    assert led.image.wait({wait}), "no LED image"
    session.cancel(gen, "led")  # cancelled mid-job
    assert led.done.wait({wait}), "LED cancel gave no terminal update"
    ax = (np.arange(64) - 32) * (2.0 / 64)
    t = (np.hypot(ax[None, :], ax[:, None]) < 0.6).astype(np.float64)
    session.start_mask_imaging(Mask(t=t, dx_mm=2.0 / 64, dy_mm=2.0 / 64, name="m"), 200.0, mask, n_points=4)
    assert mask.done.wait({wait}), "mask job did not finish"  # finished
    session.start_mask_imaging(Mask(t=t, dx_mm=2.0 / 64, dy_mm=2.0 / 64, name="m"), 200.0, Rec(), n_points=None)
    time.sleep(0.5)  # left running (the whole lattice, minutes): close() must stop it
    session.close()
    print("closed", flush=True)
    """
).format(wait=JOB_WAIT_S)


def test_process_exits_promptly_after_close_with_led_and_mask_jobs():
    proc = subprocess.Popen(
        [sys.executable, "-c", _SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8"
    )
    try:
        line = proc.stdout.readline()  # type: ignore[union-attr]  # blocks until "closed" or the script dies
        t_closed = time.perf_counter()
        assert line.strip() == "closed", proc.stderr.read()  # type: ignore[union-attr]
        proc.wait(timeout=EXIT_AFTER_CLOSE_S)
        assert time.perf_counter() - t_closed <= EXIT_AFTER_CLOSE_S
        assert proc.returncode == 0, proc.stderr.read()  # type: ignore[union-attr]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
