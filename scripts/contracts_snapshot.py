"""Freeze and check the public API of ``optray.contracts``.

python scripts/contracts_snapshot.py --write   # regenerate tests/contracts/api_snapshot.json
python scripts/contracts_snapshot.py --check   # diff against the frozen snapshot (exit 1 on drift)
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import enum
import hashlib
import importlib
import inspect
import json
import pkgutil
import re
import sys
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = "optray.contracts"
DEFAULT_TOML = ROOT / "tests" / "data" / "ac_constants.toml"
DEFAULT_SNAPSHOT = ROOT / "tests" / "contracts" / "api_snapshot.json"

_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_SIMPLE = (int, float, str, bool, bytes, type(None), tuple, list, dict, set, frozenset)


def _canonical(value: Any) -> str:
    # set/frozenset/dict repr order depends on PYTHONHASHSEED; sort to keep the snapshot deterministic.
    if isinstance(value, (set, frozenset)):
        items = ", ".join(sorted(_canonical(v) for v in value))
        return f"{type(value).__name__}({{{items}}})"
    if isinstance(value, dict):
        items = ", ".join(sorted(f"{_canonical(k)}: {_canonical(v)}" for k, v in value.items()))
        return "{" + items + "}"
    if isinstance(value, tuple):
        inner = ", ".join(_canonical(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, list):
        return "[" + ", ".join(_canonical(v) for v in value) + "]"
    return repr(value)


def _repr(value: Any) -> str:
    return _ADDR.sub("", _canonical(value))


def _ann(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty:
        return ""
    if isinstance(annotation, str):
        return annotation
    if isinstance(annotation, type) and not getattr(annotation, "__args__", None):
        return annotation.__qualname__
    return _repr(annotation)


def _signature(func: Any) -> str:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return "<unavailable>"
    params = []
    for p in sig.parameters.values():
        text = p.name
        if p.kind is p.VAR_POSITIONAL:
            text = "*" + text
        elif p.kind is p.VAR_KEYWORD:
            text = "**" + text
        if p.annotation is not p.empty:
            text += ": " + _ann(p.annotation)
        if p.default is not p.empty:
            text += " = " + _repr(p.default)
        params.append(text)
    ret = "" if sig.return_annotation is sig.empty else " -> " + _ann(sig.return_annotation)
    return "(" + ", ".join(params) + ")" + ret


def _kind(cls: type) -> str:
    if issubclass(cls, enum.Enum):
        return "enum"
    if dataclasses.is_dataclass(cls):
        return "dataclass"
    if getattr(cls, "_is_protocol", False):
        return "protocol"
    if issubclass(cls, BaseException):
        return "exception"
    return "class"


def _methods(cls: type) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, raw in vars(cls).items():
        if name.startswith("_") and name != "__call__":
            continue
        if isinstance(raw, staticmethod):
            out[name] = "static " + _signature(raw.__func__)
        elif isinstance(raw, classmethod):
            out[name] = "classmethod " + _signature(raw.__func__)
        elif isinstance(raw, property):
            ret = _signature(raw.fget).partition(" -> ")[2] if raw.fget else ""
            out[name] = "property" + (" -> " + ret if ret else "")
        elif inspect.isfunction(raw):
            out[name] = _signature(raw)
    return out


def _describe_class(cls: type) -> dict[str, Any]:
    info: dict[str, Any] = {
        "kind": _kind(cls),
        "bases": [b.__qualname__ for b in cls.__bases__],
    }
    if issubclass(cls, enum.Enum):
        info["members"] = {m.name: _repr(m.value) for m in cls}
    if dataclasses.is_dataclass(cls):
        params = cls.__dataclass_params__
        info["frozen"] = bool(params.frozen)
        info["eq"] = bool(params.eq)
        info["order"] = bool(params.order)
        fields = {}
        for f in dataclasses.fields(cls):
            entry: dict[str, Any] = {"type": _ann(f.type)}
            if f.default is not dataclasses.MISSING:
                entry["default"] = _repr(f.default)
            if f.default_factory is not dataclasses.MISSING:
                entry["default_factory"] = _repr(f.default_factory)
            fields[f.name] = entry
        info["fields"] = fields
    methods = _methods(cls)
    if methods:
        info["methods"] = methods
    return info


def _describe_module(mod: types.ModuleType) -> dict[str, Any]:
    classes: dict[str, Any] = {}
    functions: dict[str, str] = {}
    constants: dict[str, str] = {}
    for name, value in vars(mod).items():
        if name.startswith("_"):
            continue
        if inspect.isclass(value):
            if value.__module__ == mod.__name__:
                classes[name] = _describe_class(value)
        elif inspect.isfunction(value):
            if value.__module__ == mod.__name__:
                functions[name] = _signature(value)
        elif isinstance(value, _SIMPLE) or dataclasses.is_dataclass(value):  # dataclass constants: W7 app L10
            constants[name] = _repr(value)
    return {"classes": classes, "functions": functions, "constants": constants}


def toml_hash(path: Path) -> str:
    if not path.is_file():
        return "missing"
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def build_snapshot(package: str = DEFAULT_PACKAGE, toml_path: Path = DEFAULT_TOML) -> dict[str, Any]:
    pkg = importlib.import_module(package)
    modules: dict[str, Any] = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{package}.{info.name}")
        modules[info.name] = _describe_module(mod)
    return {
        "package": package,
        "ac_constants_sha256": toml_hash(Path(toml_path)),
        "modules": modules,
    }


def render(snapshot: dict[str, Any]) -> str:
    return json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def diff(expected: str, actual: str) -> str:
    return "".join(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            "frozen api_snapshot.json",
            "current contracts",
        )
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--package", default=DEFAULT_PACKAGE)
    ap.add_argument("--toml", type=Path, default=DEFAULT_TOML)
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    args = ap.parse_args(argv)

    if args.check and not args.snapshot.is_file():
        print("snapshot not frozen — run scripts/contracts_snapshot.py --write at I0", file=sys.stderr)
        return 1
    text = render(build_snapshot(args.package, args.toml))
    if args.write:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.snapshot}")
        return 0
    frozen = args.snapshot.read_text(encoding="utf-8").replace("\r\n", "\n")
    if frozen == text:
        print("contracts match frozen snapshot")
        return 0
    print(diff(frozen, text), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
