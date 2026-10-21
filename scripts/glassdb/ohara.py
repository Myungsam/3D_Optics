"""refractiveindex.info DB의 OHARA 유리 항목을 GlassRecord JSON으로 변환한다.

입력: 원본 캐시 `database/data/specs/ohara/optical/*.yml` (고정 커밋 c5c2f188).
출력: `data/glass/parts/ohara.json` — `{"record": GlassRecord 필드, "provenance": {...}}`의 목록, 이름순.

규칙 (i0 F-glass-1..5):
- DATA 항목 중 처음 나오는 `formula N`, `tabulated n`, `tabulated nk`를 쓴다. `tabulated nk`는 n 열만 쓴다.
- `tabulated k`와 `tabulated n2`는 굴절률 데이터가 아니므로 건너뛴다.
- 쓸 항목이 없는 재료는 결과에서 뺀다.
- formula의 wl_range_um은 YAML wavelength_range, 표 데이터는 표의 양 끝 파장이다 (외삽 없음).
- coefficients는 YAML 원본 목록(선두 c0 포함) 그대로 둔다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

GLASS_DB_COMMIT = "c5c2f188e848453def5970e347399d653df2ffc2"
LICENSE_ID = "CC0-1.0"
CATALOG = "OHARA"
SPEC_DIR = Path("database") / "data" / "specs" / "ohara" / "optical"
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "data" / "glass" / "parts" / "ohara.json"
FORMULA_TYPES = {f"formula {i}" for i in range(1, 10)}
TABULATED_TYPES = {"tabulated n", "tabulated nk"}


class ConvertError(RuntimeError):
    pass


def default_raw() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        raise ConvertError("LOCALAPPDATA가 없다. --raw 또는 OPTRAY_GLASSDB_RAW로 지정하라.")
    return Path(base) / "optray" / "glassdb-raw" / GLASS_DB_COMMIT[:8]


def _tabulated(entry: dict, name: str) -> list[list[float]]:
    rows = [line.split() for line in str(entry["data"]).splitlines() if line.strip()]
    if not rows:
        raise ConvertError(f"{name}: 표 데이터가 비어 있다")
    table = [[float(row[0]), float(row[1])] for row in rows]
    if any(b[0] <= a[0] for a, b in zip(table, table[1:], strict=False)):
        raise ConvertError(f"{name}: 파장이 증가하지 않는다")
    return table


def convert_file(path: Path, warnings: list[str]) -> dict | None:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    usable = [e for e in doc.get("DATA", []) if e.get("type") in FORMULA_TYPES | TABULATED_TYPES]
    if not usable:
        return None
    name = path.stem
    if len(usable) > 1:
        warnings.append(f"{name}: 쓸 수 있는 DATA 항목 {len(usable)}개 중 첫 항목 {usable[0]['type']}만 사용")
    entry = usable[0]
    kind = entry["type"]
    if kind in FORMULA_TYPES:
        coefficients = [float(x) for x in str(entry["coefficients"]).split()]
        wl_range = [float(x) for x in str(entry["wavelength_range"]).split()]
        tabulated: list[list[float]] = []
    else:
        coefficients = []
        tabulated = _tabulated(entry, name)
        wl_range = [tabulated[0][0], tabulated[-1][0]]
    rel = f"specs/ohara/optical/{path.name}"
    return {
        "record": {
            "name": name,
            "catalog": CATALOG,
            "db_path": rel,
            "formula": kind,
            "coefficients": coefficients,
            "wl_range_um": wl_range,
            "tabulated": tabulated,
            "birefringent": False,
        },
        "provenance": {
            "db_commit": GLASS_DB_COMMIT,
            "db_path": f"database/data/{rel}",
            "license": LICENSE_ID,
        },
    }


def build(raw: Path) -> tuple[list[dict], list[str]]:
    spec_dir = raw / SPEC_DIR
    if not spec_dir.is_dir():
        raise ConvertError(f"원본 폴더가 없다: {spec_dir}")
    warnings: list[str] = []
    items = [item for path in sorted(spec_dir.glob("*.yml")) if (item := convert_file(path, warnings))]
    items.sort(key=lambda item: item["record"]["name"])
    return items, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, help="원본 캐시 루트(기본: OPTRAY_GLASSDB_RAW 또는 LOCALAPPDATA)")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="출력 JSON 경로")
    args = ap.parse_args(argv)
    try:
        items, warnings = build(args.raw or default_raw())
    except ConvertError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    for line in warnings:
        print(f"경고: {line}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(items, indent=2) + "\n")
    print(f"완료: {len(items)}개 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
