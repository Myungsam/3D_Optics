"""ZMX 아카이브의 GLAS 이름 전수 집계. manifest CSV의 ZmxPath만 따라가며 폴더를 재귀 탐색하지 않는다.

출력: $OPTRAY_REPORTS_DIR 또는 %LOCALAPPDATA%/optray/reports 의 glass_names.csv
열: glas_name, file_count, gcat_lists, nd_values, vd_values, blank_placeholder_files
"""

from __future__ import annotations

import argparse
import codecs
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

ZOS_MAGIC = b"\xec\x03\x00\x00"
BLANK = "___BLANK"


def data_root() -> Path:
    return Path(os.environ.get("OPTRAY_DATA_ROOT", r"C:/Users/watqd/OneDrive/문서/Optical_Ray_Simulation"))


def reports_dir() -> Path:
    env = os.environ.get("OPTRAY_REPORTS_DIR")
    if env:
        return Path(env)
    return Path(os.environ["LOCALAPPDATA"]) / "optray" / "reports"


def manifest_paths(root: Path) -> list[Path]:
    """각 벤더 manifest의 ZmxPath를 현재 폴더 기준 절대 경로로 바꾼다(중복 제거, 순서 유지)."""
    out: dict[Path, None] = {}
    with open(root / "thorlabs" / "download_manifest.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row["ZmxPath"].strip()
            if p:
                out[root / "thorlabs" / Path(p.replace("\\", "/"))] = None
    marker = chr(92) + "edmundoptics" + chr(92)
    with open(root / "edmundoptics" / "download_manifest.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row["ZmxPath"].strip()
            if not p:
                continue
            idx = p.lower().find(marker)
            rel = p[idx + len(marker) :] if idx >= 0 else p
            out[root / "edmundoptics" / Path(rel.replace("\\", "/"))] = None
    return list(out)


def decode(raw: bytes) -> str | None:
    """BOM으로 인코딩을 고른다. ZOS 계열(EC 03 00 00)과 ZIP(PK)은 None."""
    if raw[:4] == ZOS_MAGIC or raw[:2] == b"PK":
        return None
    if raw[:3] == codecs.BOM_UTF8:
        return raw[3:].decode("utf-8", "replace")
    if raw[:2] == codecs.BOM_UTF16_LE:
        return raw[2:].decode("utf-16-le", "replace")
    if raw[:2] == codecs.BOM_UTF16_BE:
        return raw[2:].decode("utf-16-be", "replace")
    return raw.decode("utf-8", "replace")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    root = data_root()
    paths = manifest_paths(root)

    files = defaultdict(set)
    gcats = defaultdict(set)
    nds = defaultdict(set)
    vds = defaultdict(set)
    blank_files: set[Path] = set()
    skipped = {"missing": 0, "zos_or_zip": 0}
    read = 0
    for p in paths:
        try:
            raw = p.read_bytes()
        except OSError:
            skipped["missing"] += 1
            continue
        text = decode(raw)
        if text is None:
            skipped["zos_or_zip"] += 1
            continue
        read += 1
        gcat = ""
        for line in text.splitlines():
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "GCAT":
                gcat = " ".join(tok[1:])
            elif tok[0] == "GLAS" and len(tok) >= 2:
                name = tok[1]
                files[name].add(p)
                if gcat:
                    gcats[name].add(gcat)
                if len(tok) >= 6:
                    nds[name].add(tok[4])
                    vds[name].add(tok[5])
                if name == BLANK:
                    blank_files.add(p)
                    print(f"{BLANK}: {p.relative_to(root)}: {line.strip()}")

    out = args.out or reports_dir() / "glass_names.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["glas_name", "file_count", "gcat_lists", "nd_values", "vd_values"])
        for name in sorted(files, key=lambda n: (-len(files[n]), n)):
            w.writerow(
                [
                    name,
                    len(files[name]),
                    " | ".join(sorted(gcats[name])),
                    " ".join(sorted(nds[name])),
                    " ".join(sorted(vds[name])),
                ]
            )
    print(f"manifest 경로 {len(paths)}, 읽음 {read}, 건너뜀 {skipped}")
    print(f"고유 GLAS 이름 {len(files)} (MIRROR 포함={'MIRROR' in files}), {BLANK} 파일 {len(blank_files)}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
