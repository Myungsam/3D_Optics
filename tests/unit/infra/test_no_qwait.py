"""Guard: no ``QTest.qWait`` in tests or src.

PySide6's ``QTest.qWait`` keeps the GIL for its whole wait, so a qWait polling loop starves the
scheduler's build thread (I4: the AC-23 rig's cache stayed in building_preview for 40 s; 200 FFTs took
13.2 s instead of 0.3 s). Wait with a ``QEventLoop`` plus a single-shot ``QTimer``, or pytest-qt's
``qtbot.wait`` / ``qtbot.waitUntil``.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_no_qtest_qwait_in_tests_or_src():
    offenders = []
    for root in ("src", "tests"):
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            if path == Path(__file__).resolve():
                continue
            if "qWait(" in path.read_text(encoding="utf-8"):
                offenders.append(path.relative_to(REPO_ROOT).as_posix())
    assert offenders == [], f"QTest.qWait holds the GIL and starves worker threads: {offenders}"
