"""refractiveindex.info 고정 커밋의 SCHOTT 원본(specs/schott/{optical,misc,infrared})을
``data/glass/parts/schott.json``으로 변환한다.

입력: 공유 읽기 전용 캐시 ``$OPTRAY_GLASSDB_RAW`` 또는 ``%LOCALAPPDATA%/optray/glassdb-raw/<short-commit>``
(``scripts/fetch_glass_db.py``가 만든다).
출력: ``{"record": dataclasses.asdict(GlassRecord), "provenance": {...}}`` 목록, db_path 순서로 정렬.
(``tests/data/glass_fixture.json`` 스키마)

규칙 (I0 결정 F-glass-1..5):
- DATA 항목 중 첫 번째 ``formula N`` / ``tabulated n`` / ``tabulated nk``를 쓴다. 두 번째 이후는 빌드 경고.
- formula: ``wl_range_um``은 YAML ``wavelength_range``, ``coefficients``는 YAML 계수 목록 그대로(선행 c0 포함).
- tabulated: ``wl_range_um`` = (첫 파장, 마지막 파장), 외삽 없음. ``tabulated nk``는 n 열만 쓴다.
- ``tabulated k``와 ``tabulated n2``는 굴절률 데이터가 아니므로 건너뛴다. 쓸 항목이 없는 유리는 DB에 없다.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import yaml

from optray.contracts.glass_types import GlassRecord

COMMIT = "c5c2f188e848453def5970e347399d653df2ffc2"
LICENSE_ID = "CC0-1.0"
CATALOG = "SCHOTT"
SUBDIRS = ("optical", "misc", "infrared")
DB_PREFIX = "database/data"
FORMULA_TYPES = frozenset(f"formula {i}" for i in range(1, 10))
TABULATED_TYPES = frozenset({"tabulated n", "tabulated nk"})
OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "glass" / "parts" / "schott.json"


def default_raw_root() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    return Path(os.environ["LOCALAPPDATA"]) / "optray" / "glassdb-raw" / COMMIT[:8]


def _numbers(value: str | list) -> tuple[float, ...]:
    tokens = value.split() if isinstance(value, str) else value
    return tuple(float(t) for t in tokens)


def parse_entry(name: str, db_path: str, data: list[dict], warnings: list[str]) -> GlassRecord | None:
    """DATA 목록에서 사용할 항목 하나를 골라 GlassRecord로 만든다. 쓸 항목이 없으면 None."""
    usable = [e for e in data if e.get("type") in FORMULA_TYPES | TABULATED_TYPES]
    if not usable:
        return None
    if len(usable) > 1:
        warnings.append(f"{db_path}: 사용 가능한 항목 {len(usable)}개, 첫 번째 {usable[0]['type']!r}만 쓴다")
    entry = usable[0]
    kind = entry["type"]
    if kind in FORMULA_TYPES:
        wl_min, wl_max = _numbers(entry["wavelength_range"])
        return GlassRecord(
            name=name,
            catalog=CATALOG,
            db_path=db_path,
            formula=kind,
            coefficients=_numbers(entry["coefficients"]),
            wl_range_um=(wl_min, wl_max),
        )
    rows = tuple(_numbers(line)[:2] for line in entry["data"].splitlines() if line.strip())
    if not rows:
        raise ValueError(f"{db_path}: {kind!r} 표가 비어 있다")
    return GlassRecord(
        name=name,
        catalog=CATALOG,
        db_path=db_path,
        formula=kind,
        coefficients=(),
        wl_range_um=(rows[0][0], rows[-1][0]),
        tabulated=rows,
    )


def build(raw_root: Path, warnings: list[str]) -> list[dict]:
    specs = raw_root / "database" / "data" / "specs" / "schott"
    entries: list[dict] = []
    for sub in SUBDIRS:
        for path in sorted((specs / sub).glob("*.yml")):
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            db_path = f"specs/schott/{sub}/{path.name}"
            record = parse_entry(path.stem, db_path, doc.get("DATA") or [], warnings)
            if record is None:
                continue
            entries.append(
                {
                    "record": dataclasses.asdict(record),
                    "provenance": {
                        "db_commit": COMMIT,
                        "db_path": f"{DB_PREFIX}/{db_path}",
                        "license": LICENSE_ID,
                    },
                }
            )
    return sorted(entries, key=lambda e: e["record"]["db_path"])


def render(entries: list[dict]) -> bytes:
    return (json.dumps(entries, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw", type=Path, default=None, help="원본 캐시 루트 (기본: OPTRAY_GLASSDB_RAW 또는 LOCALAPPDATA)"
    )
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="출력 JSON 경로")
    args = parser.parse_args(argv)

    raw_root = args.raw or default_raw_root()
    warnings: list[str] = []
    entries = build(raw_root, warnings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(render(entries))
    for w in warnings:
        print(f"경고: {w}", file=sys.stderr)
    print(f"{len(entries)}개 유리 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
