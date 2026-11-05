"""Verifier p0-v-cyl: a pytest plugin that installs the lane's counterfactuals for a test session (E1i, plan line 405).

``OPTRAY_V_CF=1`` installs CF1, ``OPTRAY_V_CF=2`` installs CF2 (the patches are the lane's own, ``e1_i_cyl45.py``). The
lane ran its suite under CF1 only; CF2 is what makes ordinary cylinders right (``p0-v-cyl.md``), so it needs the same
question asked of it. ``OPTRAY_V_CF_LOG``, when set, names a file that records which patch really ran. From the worktree
root::

    OPTRAY_V_CF=2 OPTRAY_V_CF_LOG=<file> PYTHONPATH="scripts/bench_p0/verify;scripts/bench_p0" uv run pytest -n 1 -q \\
        -p p0-v-cyl_cfplugin tests/unit/wave/test_pop4.py tests/unit/wave/test_pilot.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import e1_i_cyl45 as e1i

import optray.wave.pilot as pilot_mod
import optray.wave.propagators.pop4 as pop4_mod
import optray.wave.surface_op.inverse_aim as ia


def _logged(tag: str, fn: Any) -> Any:
    log = os.environ.get("OPTRAY_V_CF_LOG")
    if not log:
        return fn

    def call(*args: Any, **kwargs: Any) -> Any:
        with Path(log).open("a", encoding="utf-8") as out:
            out.write(tag + "\n")
        return fn(*args, **kwargs)

    return call


def pytest_configure(config: Any) -> None:
    mode = os.environ.get("OPTRAY_V_CF")
    if mode in ("1", "2"):
        ia._out_reference = _logged("reference", e1i.counterfactual_reference)
    if mode == "2":
        region = _logged("region", e1i._region_without_near_axis)
        pilot_mod.asm_region_s_mm = region
        pop4_mod.asm_region_s_mm = region
        pop4_mod._onto_pilot_sphere = e1i._onto_keeping_true_radii


def pytest_report_header(config: Any) -> str:
    return f"p0-v-cyl plugin: counterfactual {os.environ.get('OPTRAY_V_CF', 'none')}"
