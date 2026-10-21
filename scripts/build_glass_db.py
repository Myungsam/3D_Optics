"""data/glass/parts/*.json 과 supplement.yaml 의 해결된 항목을 data/glass/glass_db.json 하나로 합친다.

출력은 {record, provenance} 목록이며 (catalog, name, db_path) 순으로 정렬되어 결정적이다.
네트워크를 쓰지 않는다. `--check`는 커밋된 파일이 최신인지 확인한다(다르면 종료 코드 1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

SUPPLEMENT_LICENSE = "supplement (manufacturer datasheet)"


def default_glass_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "glass"


def _sort_key(row: dict) -> tuple[str, str, str]:
    rec = row["record"]
    return (rec["catalog"], rec["name"], rec["db_path"])


def load_parts(glass_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((glass_dir / "parts").glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            if not isinstance(row, dict) or "record" not in row or "provenance" not in row:
                raise ValueError(f"{path}: 항목은 {{'record', 'provenance'}} 형태여야 한다")
            rows.append({**row, "origin": "parts"})
    return rows


def load_supplement(glass_dir: Path) -> list[dict]:
    """Resolved ``entries`` only; ``unresolved`` rows carry no data."""
    path = glass_dir / "supplement.yaml"
    if not path.exists():
        return []
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows: list[dict] = []
    for e in doc.get("entries", ()):
        source = e.get("source", {})
        rows.append(
            {
                # origin keeps the catalog's resolution step: supplement rows resolve at the SUPPLEMENT step
                "origin": "supplement",
                "record": {
                    "name": e["name"],
                    "catalog": e["catalog"],
                    "db_path": e["db_path"],
                    "formula": e["formula"],
                    "coefficients": [float(c) for c in e["coefficients"]],
                    "wl_range_um": [float(e["wl_range_um"][0]), float(e["wl_range_um"][1])],
                    "tabulated": [[float(w), float(n)] for w, n in e.get("tabulated", ())],
                    "birefringent": bool(e.get("birefringent", False)),
                },
                "provenance": {
                    "license": SUPPLEMENT_LICENSE,
                    "source_document": source.get("document"),
                    "source_url": source.get("url"),
                    "accessed": str(source.get("accessed")),
                    "confidence": " ".join(str(e.get("confidence", "")).split()),
                },
            }
        )
    return rows


def build(glass_dir: Path) -> list[dict]:
    rows = load_parts(glass_dir) + load_supplement(glass_dir)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["record"]["catalog"], row["record"]["name"])
        if key in seen:
            raise ValueError(f"중복 (catalog, name): {key}")
        seen.add(key)
    return sorted(rows, key=_sort_key)


def render(rows: list[dict]) -> str:
    return json.dumps(rows, ensure_ascii=False, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="커밋된 glass_db.json 이 최신인지만 확인한다")
    ap.add_argument("--glass-dir", type=Path, default=default_glass_dir())
    args = ap.parse_args(argv)
    target = args.glass_dir / "glass_db.json"
    text = render(build(args.glass_dir))
    if args.check:
        if not target.exists() or target.read_bytes() != text.encode("utf-8"):
            print(f"{target} 이 최신이 아니다: scripts/build_glass_db.py 를 다시 실행한다", file=sys.stderr)
            return 1
        return 0
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"{target}: {text.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
