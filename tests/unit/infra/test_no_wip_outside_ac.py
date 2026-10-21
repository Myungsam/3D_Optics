"""Guard: only tests/ac and the wip decision tests may carry the ``wip`` marker.

The default addopts deselect ``wip``, so a unit test marked ``wip`` never runs in the gate.
That hid the I1 cardinal BFL and mirror bugs (tests/unit/paraxial/test_cardinal.py).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS = REPO_ROOT / "tests"
# Decision tests that stay wip until their gate (plan R4, R14); everything else must run by default.
WIP_ALLOWED = {
    "tests/decisions/test_proxy_efl.py",
    "tests/decisions/test_surface_op_oracle.py",
}
WIP_RE = re.compile(r"\bmark\.wip\b|[\"']wip[\"']")


def test_no_wip_marker_outside_ac_and_allowed_decisions():
    offenders = []
    for path in sorted(TESTS.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("tests/ac/") or rel in WIP_ALLOWED or path == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        if WIP_RE.search(text):
            offenders.append(rel)
    assert offenders == [], f"wip markers outside tests/ac (these tests never run by default): {offenders}"
