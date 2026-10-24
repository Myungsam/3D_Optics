"""util.paths.long_path: the Windows long-path prefix for paths near MAX_PATH (W7 core L5)."""

from __future__ import annotations

import os
from pathlib import Path

from optray.util.paths import long_path

_LONG = "\\\\?\\"
_UNC_LONG = _LONG + "UNC\\"
_DEEP = "\\".join(["segment_of_a_deep_vendor_folder"] * 9) + "\\part.zmx"


def test_a_short_path_comes_back_absolute_and_unprefixed(tmp_path):
    assert long_path(tmp_path / "a.zmx") == Path(os.path.abspath(tmp_path / "a.zmx"))
    assert not str(long_path("relative.zmx")).startswith(_LONG)


def test_a_long_path_gets_the_prefix_once():
    deep = "C:\\" + _DEEP
    assert len(deep) >= 240
    got = long_path(deep)
    want = _LONG + deep if os.name == "nt" else os.path.abspath(deep)
    assert str(got) == want
    assert long_path(got) == got  # idempotent


def test_a_long_unc_path_gets_the_unc_prefix():
    unc = "\\\\server\\share\\" + _DEEP
    got = str(long_path(unc))
    if os.name == "nt":
        assert got == _UNC_LONG + unc[2:]
        assert str(long_path(got)) == got
    else:
        assert not got.startswith(_LONG)
