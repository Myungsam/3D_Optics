"""refractiveindex.info `data/main` 결정·용융실리카 -> data/glass/parts/crystals_main.json.

아카이브가 쓰는 재료만 고정 목록(ENTRIES)으로 변환한다. 규칙 (I0 결정 F-glass-1..5, F-glass-8):
- 첫 DATA 항목 중 formula 1-9, `tabulated n`, `tabulated nk`인 것을 쓴다. `tabulated k`/`tabulated n2`는 건너뛴다.
  formula가 둘 이상이면 첫 번째를 쓰고 경고를 낸다.
- `coefficients`는 YAML 목록 그대로(선두 c0 포함, 재색인 없음).
- 표 형식은 `wl_range_um` = (첫, 마지막) 표 파장, 외삽 없음. `tabulated nk`는 n 열만 남기고 k는 버린다.
- 복굴절 재료는 o, e를 별도 레코드로 두고 둘 다 `birefringent=True` (소비자는 o광선 + 경고).
- `name`은 DB 저자 이름을 붙인 "<재료>-<저자>", `catalog`는 "MAIN".
출력 형식: 다른 parts 파일과 같은 [{"record": GlassRecord, "provenance": {db_commit, db_path, license}}] 목록.
결정적 출력: 고정 순서, sort_keys 없이 필드 순서 고정, 줄바꿈 LF, UTF-8.

사용: uv run python scripts/glassdb/crystals_main.py [--raw DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord

CATALOG = "MAIN"
LICENSE = "CC0-1.0"
FORMULA_TYPES = tuple(f"formula {i}" for i in range(1, 10))
USABLE_TYPES = (*FORMULA_TYPES, "tabulated n", "tabulated nk")

# (재료 폴더, 저자 파일 이름, 복굴절 여부). 저자 이름은 파일 이름(확장자 제외).
ENTRIES: tuple[tuple[str, str, bool], ...] = (
    ("SiO2", "Malitson", False),  # 용융실리카: F_SILICA, C79-80, SILICA, INFRASIL
    ("CaF2", "Malitson", False),
    ("BaF2", "Malitson", False),
    ("BaF2", "Querry", False),  # tabulated nk
    ("MgF2", "Dodge-o", True),
    ("MgF2", "Dodge-e", True),
    ("Al2O3", "Malitson-o", True),  # 사파이어
    ("Al2O3", "Malitson-e", True),
    ("ZnSe", "Connolly", False),
    ("ZnS", "Debenham", False),
    ("Ge", "Burnett", False),
    ("Ge", "Li-293K", False),  # tabulated n
    ("Si", "Salzberg", False),
    ("Si", "Li-293K", False),  # tabulated n
    ("SiO2", "Ghosh-o", True),  # 결정 석영
    ("SiO2", "Ghosh-e", True),
)


def default_raw() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        raise SystemExit("LOCALAPPDATA가 없다. --raw 또는 OPTRAY_GLASSDB_RAW로 지정하라.")
    return Path(base) / "optray" / "glassdb-raw" / GLASS_DB_COMMIT[:8]


def default_out() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "glass" / "parts" / "crystals_main.json"


def _parse_table(text: str) -> tuple[tuple[float, float], ...]:
    rows = []
    for line in text.splitlines():
        cols = line.split()
        if cols:
            rows.append((float(cols[0]), float(cols[1])))  # k 열(3번째)은 버린다
    return tuple(rows)


def convert(raw_db: Path, material: str, author: str, birefringent: bool, warnings: list[str]) -> GlassRecord:
    rel = f"main/{material}/nk/{author}.yml"
    doc = yaml.safe_load((raw_db / "data" / rel).read_text(encoding="utf-8"))
    usable = [d for d in doc["DATA"] if d["type"] in USABLE_TYPES]
    if not usable:
        raise ValueError(f"{rel}: 사용 가능한 DATA 항목이 없다")
    if len([d for d in usable if d["type"] in FORMULA_TYPES]) > 1:
        warnings.append(f"{rel}: formula가 둘 이상, 첫 번째를 사용")
    entry = usable[0]
    name = f"{material}-{author}"
    if entry["type"] in FORMULA_TYPES:
        lo, hi = (float(x) for x in str(entry["wavelength_range"]).split())
        return GlassRecord(
            name=name,
            catalog=CATALOG,
            db_path=rel,
            formula=entry["type"],
            coefficients=tuple(float(x) for x in str(entry["coefficients"]).split()),
            wl_range_um=(lo, hi),
            birefringent=birefringent,
        )
    table = _parse_table(entry["data"])
    return GlassRecord(
        name=name,
        catalog=CATALOG,
        db_path=rel,
        formula=entry["type"],
        coefficients=(),
        wl_range_um=(table[0][0], table[-1][0]),
        tabulated=table,
        birefringent=birefringent,
    )


def build(raw: Path) -> tuple[list[dict], list[str]]:
    warnings: list[str] = []
    records = [convert(raw / "database", *e, warnings) for e in ENTRIES]
    wrapped = [
        {
            "record": dataclasses.asdict(r),
            "provenance": {
                "db_commit": GLASS_DB_COMMIT,
                "db_path": f"database/data/{r.db_path}",
                "license": LICENSE,
            },
        }
        for r in records
    ]
    return wrapped, warnings


def render(records: list[dict]) -> str:
    return json.dumps(records, ensure_ascii=True, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    raw = args.raw or default_raw()
    out = args.out or default_out()
    records, warnings = build(raw)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(render(records))
    for w in warnings:
        print("경고:", w, file=sys.stderr)
    print(f"{len(records)}개 레코드 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
