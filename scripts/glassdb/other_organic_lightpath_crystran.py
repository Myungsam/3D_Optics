"""refractiveindex.info 원본 캐시에서 lightpath, crystran, corning, 광학 접착제, 고분자, BK7을 변환한다.

결과: data/glass/parts/other_organic_lightpath_crystran.json (F-glass-1..5, F-glass-8).
각 항목은 tests/data/glass_fixture.json과 같은 {"record", "provenance"} 모양이다.

원본 위치: $OPTRAY_GLASSDB_RAW, 없으면 %LOCALAPPDATA%/optray/glassdb-raw/c5c2f188.
실행: uv run python scripts/glassdb/other_organic_lightpath_crystran.py
같은 원본이면 항상 같은 바이트를 쓴다. 다른 glassdb 변환기와 공유하는 헬퍼는 두지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "glass" / "parts" / "other_organic_lightpath_crystran.json"
LICENSE_ID = "CC0-1.0"
SHORT = GLASS_DB_COMMIT[:8]

# (원본 디렉터리, 카탈로그, 재료 폴더 여부). 재료 폴더는 nk/ 아래 페이지마다 항목 하나다.
GROUPS = (
    ("specs/lightpath", "LIGHTPATH", False),
    ("specs/crystran/optical", "CRYSTRAN", False),
    ("specs/corning", "CORNING", False),
    ("other/optical adhesives/NOA-61", "OTHER", True),
    ("organic/(C5H8O2)n - poly(methyl methacrylate)", "ORGANIC", True),
    ("glass/optical/BK7", "GLASS", True),
)

FORMULAS = frozenset(f"formula {i}" for i in range(1, 10))
TABULATED = frozenset({"tabulated n", "tabulated nk"})


def default_raw() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        raise SystemExit("LOCALAPPDATA가 없다. OPTRAY_GLASSDB_RAW로 원본 폴더를 지정하라.")
    return Path(base) / "optray" / "glassdb-raw" / SHORT


def pick_entry(name: str, doc: dict, warnings: list[str]) -> dict | None:
    """첫 번째 쓸 수 있는 DATA 블록을 고른다 (F-glass-1). tabulated k, n2는 건너뛴다."""
    chosen = None
    for block in doc.get("DATA", []):
        kind = block.get("type", "")
        if kind not in FORMULAS and kind not in TABULATED:
            continue
        if chosen is None:
            chosen = block
        elif kind in FORMULAS and chosen["type"] in FORMULAS:
            warnings.append(f"{name}: 두 번째 분산식 {kind!r} 무시, 첫 번째 사용 (F-glass-1)")
    return chosen


def formula_record(name: str, catalog: str, db_path: str, block: dict) -> GlassRecord:
    coefficients = tuple(float(x) for x in str(block["coefficients"]).split())
    lo, hi = (float(x) for x in str(block["wavelength_range"]).split())
    return GlassRecord(
        name=name,
        catalog=catalog,
        db_path=db_path,
        formula=block["type"],
        coefficients=coefficients,
        wl_range_um=(lo, hi),
    )


def tabulated_record(name: str, catalog: str, db_path: str, block: dict) -> GlassRecord:
    """n 열만 쓴다 (F-glass-4). 파장 오름차순으로 정렬하고 (첫, 끝) 파장을 범위로 쓴다 (F-glass-2)."""
    rows = []
    for line in str(block["data"]).splitlines():
        parts = line.split()
        if parts:
            rows.append((float(parts[0]), float(parts[1])))
    rows.sort()
    return GlassRecord(
        name=name,
        catalog=catalog,
        db_path=db_path,
        formula=block["type"],
        coefficients=(),
        wl_range_um=(rows[0][0], rows[-1][0]),
        tabulated=tuple(rows),
    )


def build_record(name: str, catalog: str, db_path: str, path: Path, warnings: list[str]) -> GlassRecord | None:
    with path.open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    block = pick_entry(name, doc, warnings)
    if block is None:
        warnings.append(f"{name}: 쓸 수 있는 분산식이 없어 제외 (F-glass-5)")
        return None
    if block["type"] in FORMULAS:
        record = formula_record(name, catalog, db_path, block)
    else:
        record = tabulated_record(name, catalog, db_path, block)
    if path.stem.endswith(("-o", "-e")):
        # 복굴절 결정의 o/e 한쪽 굴절률이다. 호출 쪽이 경고를 붙인다 (GlassRecord.birefringent).
        record = replace(record, birefringent=True)
    return record


def collect(data_root: Path) -> tuple[list[tuple[str, GlassRecord]], list[str]]:
    """(db_path, record) 목록과 빌드 보고서 경고를 돌려준다."""
    found: list[tuple[str, GlassRecord]] = []
    warnings: list[str] = []
    for rel_dir, catalog, is_material in GROUPS:
        root = data_root / rel_dir
        if not root.is_dir():
            raise SystemExit(f"원본 폴더가 없다: {root}")
        for path in sorted(root.rglob("*.yml")):
            if path.name == "about.yml" or "n2" in path.parts:
                continue  # 재료 설명과 비선형 n2는 굴절률 데이터가 아니다 (F-glass-4)
            db_path = path.relative_to(data_root).as_posix()
            name = f"{root.name}/{path.stem}" if is_material else path.stem
            record = build_record(name, catalog, db_path, path, warnings)
            if record is not None:
                found.append((db_path, record))
    found.sort(key=lambda item: item[0])
    return found, warnings


def serialize(found: list[tuple[str, GlassRecord]]) -> str:
    entries = [
        {
            "record": asdict(record),
            "provenance": {
                "db_commit": GLASS_DB_COMMIT,
                "db_path": f"database/data/{db_path}",
                "license": LICENSE_ID,
            },
        }
        for db_path, record in found
    ]
    return json.dumps(entries, ensure_ascii=False, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=None, help="원본 캐시 폴더 (기본: 환경변수 또는 LOCALAPPDATA)")
    parser.add_argument("--out", type=Path, default=OUT, help="출력 JSON 경로")
    args = parser.parse_args(argv)

    raw = args.raw if args.raw is not None else default_raw()
    found, warnings = collect(raw / "database" / "data")
    for message in warnings:
        print(f"경고: {message}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(serialize(found), encoding="utf-8", newline="\n")
    print(f"{len(found)}개 항목 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
