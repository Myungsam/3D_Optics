"""Hikari·Sumita 유리 항목을 data/glass/parts/hikari_sumita.json으로 변환한다 (F-glass-1..5, F-glass-8).

입력: 고정 커밋 원본 캐시의 database/data/specs/{hikari,sumita}/**/*.yml (about.yml 제외).
규칙: 첫 분산식(formula 1–9), 첫 tabulated n, 첫 tabulated nk(n열만)를 쓴다. tabulated k와 n2는 건너뛴다.
      두 번째 이후 분산식은 무시하고 경고를 남긴다. 계수는 YAML 원본 그대로(c0 포함) 쓴다.
      tabulated 범위는 표의 양 끝 파장이다. 외삽하지 않는다.
출력: tests/data/glass_fixture.json과 같은 형식의 {"record", "provenance"} 목록. 결정적이다(같은 입력이면 같은 바이트).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord

MANUFACTURERS = {"hikari": "HIKARI", "sumita": "SUMITA"}
FORMULA_TYPES = tuple(f"formula {i}" for i in range(1, 10))
TABULATED_TYPES = ("tabulated n", "tabulated nk")
LICENSE_ID = "CC0-1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "glass" / "parts" / "hikari_sumita.json"


def default_raw_root() -> Path:
    """원본 캐시의 database/ 폴더. OPTRAY_GLASSDB_RAW가 있으면 그것이 캐시 루트다."""
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    cache = Path(env) if env else Path(os.environ["LOCALAPPDATA"]) / "optray" / "glassdb-raw" / GLASS_DB_COMMIT[:8]
    return cache / "database"


def _usable_entries(doc: dict) -> list[dict]:
    """DATA에서 분산식·tabulated n·tabulated nk 항목만 원래 순서대로 고른다."""
    wanted = FORMULA_TYPES + TABULATED_TYPES
    return [entry for entry in (doc.get("DATA") or []) if entry.get("type") in wanted]


def _formula_fields(entry: dict) -> tuple[tuple[float, ...], tuple[float, float], tuple[tuple[float, float], ...]]:
    coefficients = tuple(float(x) for x in str(entry["coefficients"]).split())
    lo, hi = (float(x) for x in str(entry["wavelength_range"]).split())
    return coefficients, (lo, hi), ()


def _tabulated_fields(entry: dict) -> tuple[tuple[float, ...], tuple[float, float], tuple[tuple[float, float], ...]]:
    # tabulated nk는 wl n k 열이다. n 열(둘째)만 쓴다.
    rows = tuple(
        (float(cols[0]), float(cols[1]))
        for cols in (line.split() for line in str(entry["data"]).splitlines())
        if cols
    )
    return (), (rows[0][0], rows[-1][0]), rows


def parse_entry(path: Path, db_path: str, name: str, catalog: str) -> tuple[GlassRecord | None, list[str]]:
    """YAML 한 파일을 GlassRecord로 바꾼다. 쓸 수 있는 항목이 없으면 None을 돌려준다(부재)."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    usable = _usable_entries(doc)
    if not usable:
        return None, [f"{db_path}: 쓸 수 있는 분산식이 없어 제외"]

    warnings = []
    if len(usable) > 1:
        warnings.append(f"{db_path}: 분산식이 {len(usable)}개라 첫 번째만 쓴다")

    chosen = usable[0]
    kind = chosen["type"]
    if kind in FORMULA_TYPES:
        coefficients, wl_range, tabulated = _formula_fields(chosen)
    else:
        coefficients, wl_range, tabulated = _tabulated_fields(chosen)

    record = GlassRecord(
        name=name,
        catalog=catalog,
        db_path=db_path,
        formula=kind,
        coefficients=coefficients,
        wl_range_um=wl_range,
        tabulated=tabulated,
        birefringent=False,
    )
    return record, warnings


def build(raw_root: Path) -> tuple[list[dict], list[str]]:
    """두 제조사 항목을 모두 변환한다. 목록은 제조사 순서, 그 안에서는 경로 순서다."""
    entries: list[dict] = []
    warnings: list[str] = []
    for key, catalog in MANUFACTURERS.items():
        root = raw_root / "data" / "specs" / key
        paths = sorted(
            (p for p in root.rglob("*.yml") if p.name != "about.yml"),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        seen: set[str] = set()
        for path in paths:
            rel = path.relative_to(root).as_posix()
            db_path = f"specs/{key}/{rel}"
            name = path.stem
            if name in seen:
                raise ValueError(f"{catalog}: 이름이 중복된다: {name}")
            seen.add(name)

            record, found = parse_entry(path, db_path, name, catalog)
            warnings.extend(found)
            if record is None:
                continue
            entries.append(
                {
                    "record": asdict(record),
                    "provenance": {
                        "db_commit": GLASS_DB_COMMIT,
                        "db_path": f"database/data/{db_path}",
                        "license": LICENSE_ID,
                    },
                }
            )
    return entries, warnings


def render(entries: list[dict]) -> str:
    """바이트가 항상 같도록 키 순서를 고정하고 LF로 끝낸다."""
    return json.dumps(entries, ensure_ascii=False, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=None, help="원본 database/ 폴더 (기본: 원본 캐시)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="출력 JSON 경로")
    args = parser.parse_args(argv)

    raw_root = args.raw or default_raw_root()
    if not (raw_root / "data" / "specs").is_dir():
        print(f"원본 DB가 없다: {raw_root} (scripts/fetch_glass_db.py를 먼저 실행한다)", file=sys.stderr)
        return 1

    entries, warnings = build(raw_root)
    for message in warnings:
        print(f"경고: {message}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(entries), encoding="utf-8", newline="\n")
    print(f"{len(entries)}개 항목 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
