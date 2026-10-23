"""Thorlabs 도면 PDF에서 공칭 EFL / BFL / 작동거리를 읽어 nominal_values.csv 행으로 출력한다.

사용법:
    python scripts/extract_nominal_from_pdf.py LA1131 AL100200G
    python scripts/extract_nominal_from_pdf.py --pdf path/to/part.pdf --part NAME

PDF 경로는 ``$OPTRAY_DATA_ROOT/thorlabs/pdf_manifest.csv``의 ``PdfPath``로 찾는다.
벤더 폴더는 읽기 전용이며 재귀 탐색하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

COLUMNS = (
    "part",
    "vendor",
    "quantity",
    "value_mm",
    "ref_lambda_um",
    "kind",
    "tol_rel_mfr",
    "source",
    "note",
)

_NUM = r"(-?\d+(?:\.\d+)?)"
# 단위의 µ가 깨질 수 있으므로 'nm' 이외의 '?m' / '??m'은 모두 µm으로 본다.
_WL_RE = re.compile(_NUM + r"\s*(nm|[^\d\s.,&]{1,2}m)")
_EQ_MM_RE = re.compile(r"[:=]\s*" + _NUM + r"\s*mm")
_MM_RE = re.compile(_NUM + r"\s*mm")
# 허용치: mm 뒤에 깨진 ± 문자(0~6자)가 오고 숫자%가 온다. ± 자체는 믿지 않는다.
_TOL_RE = re.compile(r"mm[^\d\n]{0,6}(\d+(?:\.\d+)?)\s*%")
D_LINE_UM = 0.5876


@dataclass
class Nominal:
    design_wavelengths_um: list[float] = field(default_factory=list)
    efl_mm: float | None = None
    efl_tol_rel: float | None = None
    bfl_mm: float | None = None
    wd_mm: float | None = None

    @property
    def ref_lambda_um(self) -> float | None:
        wls = self.design_wavelengths_um
        if not wls:
            return None
        return next((w for w in wls if abs(w - D_LINE_UM) < 2e-3), wls[0])


def pdf_text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def _wavelengths(line: str) -> list[float]:
    out = []
    for value, unit in _WL_RE.findall(line):
        out.append(float(value) / 1000.0 if unit == "nm" else float(value))
    return out


def parse_text(text: str) -> Nominal:
    nom = Nominal()
    for raw in text.splitlines():
        line = raw.strip()
        upper = line.upper()
        if "DESIGN WAVELENGTH" in upper and not nom.design_wavelengths_um:
            nom.design_wavelengths_um = _wavelengths(line.split(":", 1)[-1])
        elif "BACK FOCAL" in upper:
            m = _EQ_MM_RE.search(line) or _MM_RE.search(line)
            if m and nom.bfl_mm is None:
                nom.bfl_mm = float(m.group(1))
        elif "FOCAL LENGTH" in upper and nom.efl_mm is None:
            m = _EQ_MM_RE.search(line)
            if m:
                nom.efl_mm = float(m.group(1))
                t = _TOL_RE.search(line)
                nom.efl_tol_rel = float(t.group(1)) / 100.0 if t else None
        elif "WORKING DISTANCE" in upper and nom.wd_mm is None:
            m = _MM_RE.search(line)
            if m:
                nom.wd_mm = float(m.group(1))
    return nom


def data_root() -> Path:
    return Path(os.environ.get("OPTRAY_DATA_ROOT", Path(__file__).resolve().parents[1]))


def pdf_path_for(part: str, root: Path) -> tuple[Path, str] | None:
    """pdf_manifest.csv에서 부품의 PDF를 찾는다. (절대 경로, 데이터 루트 기준 상대 경로)"""
    manifest = root / "thorlabs" / "pdf_manifest.csv"
    with open(manifest, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["PartNumber"] != part:
                continue
            rel = "thorlabs/" + row["PdfPath"].replace("\\", "/")
            if (root / rel).exists():
                return root / rel, rel
    return None


def rows_for(part: str, nom: Nominal, source: str) -> list[dict[str, str]]:
    lam = nom.ref_lambda_um
    base = {
        "part": part,
        "vendor": "thorlabs",
        "ref_lambda_um": f"{lam:g}" if lam else "",
        "source": source,
        "note": "",
    }
    rows = []
    if nom.efl_mm is not None:
        rows.append(
            {
                **base,
                "quantity": "efl",
                "value_mm": f"{nom.efl_mm:g}",
                "kind": "nominal",
                "tol_rel_mfr": f"{nom.efl_tol_rel:g}" if nom.efl_tol_rel else "",
            }
        )
    if nom.bfl_mm is not None:
        rows.append({**base, "quantity": "bfl", "value_mm": f"{nom.bfl_mm:g}", "kind": "nominal", "tol_rel_mfr": ""})
    if nom.wd_mm is not None:
        rows.append({**base, "quantity": "wd", "value_mm": f"{nom.wd_mm:g}", "kind": "nominal_ref", "tol_rel_mfr": ""})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parts", nargs="*", help="Thorlabs 부품 번호")
    ap.add_argument("--pdf", type=Path, help="매니페스트 대신 PDF 경로를 직접 지정")
    ap.add_argument("--part", help="--pdf와 함께 쓸 부품 이름")
    ap.add_argument("--no-header", action="store_true")
    args = ap.parse_args(argv)

    root = data_root()
    out = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    if not args.no_header:
        out.writeheader()
    status = 0
    jobs: list[tuple[str, Path, str]] = []
    if args.pdf:
        jobs.append((args.part or args.pdf.stem, args.pdf, args.pdf.as_posix()))
    for part in args.parts:
        found = pdf_path_for(part, root)
        if found is None:
            print(f"PDF 없음: {part}", file=sys.stderr)
            status = 1
            continue
        jobs.append((part, *found))
    for part, path, source in jobs:
        rows = rows_for(part, parse_text(pdf_text(path)), source)
        if not rows:
            print(f"추출 실패: {part}", file=sys.stderr)
            status = 1
        out.writerows(rows)
    return status


if __name__ == "__main__":
    sys.exit(main())
