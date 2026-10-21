import importlib
import pkgutil

import optray
from optray import config
from optray.util import paths


def test_all_subpackages_import():
    names = [m.name for m in pkgutil.walk_packages(optray.__path__, "optray.")]
    assert "optray.util.paths" in names
    for name in names:
        if name.startswith("optray.gui.app"):
            continue
        importlib.import_module(name)


def test_data_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("OPTRAY_DATA_ROOT", str(tmp_path))
    assert config.data_root() == tmp_path.resolve()


def test_data_root_fallback(monkeypatch):
    monkeypatch.delenv("OPTRAY_DATA_ROOT", raising=False)
    assert config.data_root() == config.repo_root()


def test_output_dir_named_optray():
    assert config.output_dir().name == "optray"


def test_data_root_fixture(data_root):
    assert data_root.is_dir()


def test_korean_tmp_path(kor_tmp_path):
    f = kor_tmp_path / "렌즈.txt"
    f.write_text("유리 N-BK7", encoding="utf-8")
    assert paths.read_text(f) == "유리 N-BK7"
    assert paths.exists(f)


def test_long_path_roundtrip(kor_tmp_path):
    deep = kor_tmp_path
    for _ in range(12):
        deep = deep / ("가" * 20)
    p = paths.long_path(deep)
    if len(str(deep)) >= 240:
        assert str(p).startswith("\\\\?\\")
    p.mkdir(parents=True)
    (p / "a.txt").write_text("x", encoding="utf-8")
    assert paths.read_text(p / "a.txt") == "x"
