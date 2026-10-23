"""AC-1 batch load: ``load_zmx`` over every unique manifest ZMX (manifest CSVs only, no folder scans).

Writes ``load_report.csv`` and ``resolution_report.csv`` (default ``%LOCALAPPDATA%/optray/batch``).
``load_report.csv`` columns: part, vendor, path, ok, reason, message, warnings, encoding.
``resolution_report.csv`` columns: glass_name, model_nd_vd, step, match_type, n_files, files
(``vendor/part``, ``;``-joined), glas_fields (the distinct raw GLAS line fields, `` | ``-joined).
One row per glass medium (name + model nd/vd) of the files that loaded ok, resolved with the same
arguments as the loader, plus one UNRESOLVED row per name of the ``GLASS_UNRESOLVED`` rejects.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import re
import sys
import traceback
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LOAD_COLUMNS = ["part", "vendor", "path", "ok", "reason", "message", "warnings", "encoding"]
RESOLUTION_COLUMNS = ["glass_name", "model_nd_vd", "step", "match_type", "n_files", "files", "glas_fields"]
EXCEPTION_REASON = "exception"
GLAS_FIELDS_SEPARATOR = " | "


def _entrypoint(name: str):
    from optray.contracts.engine_api import ENTRYPOINTS

    module, attr = ENTRYPOINTS[name].split(":")
    return getattr(importlib.import_module(module), attr)


def default_resolve(glass_name: str, gcat=(), glas_fields=(), surface_index=None):
    """Resolve through the loader's own process-wide provider (one GlassCatalog per process)."""
    from optray.zmx.load import _default_glass

    return _default_glass().resolve(glass_name, gcat=gcat, glas_fields=glas_fields, surface_index=surface_index)


def raw_glas_fields(path: Path) -> dict[int, str]:
    """SURF index -> fields of its last GLAS line as written (the line the loader uses)."""
    from optray.zmx.decode import decode
    from optray.zmx.lexer import lex

    doc = lex(decode(Path(path).read_bytes(), Path(path)))
    out: dict[int, str] = {}
    for block in doc.surfaces:
        for tok in block.tokens:
            if tok.keyword == "GLAS":
                out[block.index] = " ".join(tok.fields)
    return out


def _unresolved_pattern() -> re.Pattern[str]:
    from optray.contracts.zmx_types import REJECT_MESSAGES, RejectReason

    template = re.escape(REJECT_MESSAGES[RejectReason.GLASS_UNRESOLVED])
    return re.compile(template.replace(r"\{name\}", r"(?P<name>.+)").replace(r"\{surf\}", r"(?P<surf>\d+)"))


def process_one(task, load_fn: Callable | None = None, resolve_fn: Callable | None = None) -> dict:
    """Load one entry; never raises. ``task`` is ``(vendor, part, path)``.

    ``glasses`` holds (glass_name, model_nd_vd, step, match_type, raw GLAS fields) per glass surface.
    """
    from optray.contracts.glass_types import ResolutionStep
    from optray.contracts.zmx_types import RejectReason
    from optray.zmx.load import surface_glas_fields

    vendor, part, path = task
    load_fn = load_fn or _entrypoint("load_zmx")
    resolve_fn = resolve_fn or default_resolve
    row = {
        "part": part,
        "vendor": vendor,
        "path": str(path),
        "ok": False,
        "reason": "",
        "message": "",
        "warnings": 0,
        "encoding": "",
        "glasses": [],
    }
    try:
        res = load_fn(Path(path))
        row["ok"] = bool(res.ok)
        row["reason"] = res.reason.value if getattr(res.reason, "value", None) else (res.reason or "")
        row["message"] = res.message
        row["warnings"] = len(res.warnings)
        if res.ok and res.system is not None:
            row["encoding"] = res.system.encoding
            raw = raw_glas_fields(path)
            resolved: dict[tuple, tuple[str, str]] = {}
            for s in res.system.surfaces:
                if not s.glass_name or s.is_mirror:
                    continue
                key = (s.glass_name, s.model_glass)
                if key not in resolved:
                    r = resolve_fn(
                        s.glass_name, gcat=res.system.gcat, glas_fields=surface_glas_fields(s), surface_index=s.index
                    )
                    resolved[key] = (r.step.name, r.match_type)
                nd_vd = f"{s.model_glass[0]!r} {s.model_glass[1]!r}" if s.model_glass else ""
                row["glasses"].append((s.glass_name, nd_vd, *resolved[key], raw.get(s.index, "")))
        elif res.reason == RejectReason.GLASS_UNRESOLVED:
            match = _unresolved_pattern().fullmatch(res.message)
            if match is not None:
                raw = raw_glas_fields(path).get(int(match["surf"]), "")
                row["glasses"].append((match["name"], "", ResolutionStep.UNRESOLVED.name, "missing", raw))
    except Exception:  # noqa: BLE001 - recorded in the report, never crashes the batch
        row["ok"] = False
        row["reason"] = EXCEPTION_REASON
        row["message"] = traceback.format_exc().strip().splitlines()[-1]
    return row


def _worker(task) -> dict:
    return process_one(task)


def run_batch(
    tasks: Iterable[tuple[str, str, Path]],
    out_dir: Path,
    *,
    load_fn: Callable | None = None,
    resolve_fn: Callable | None = None,
    jobs: int = 1,
) -> dict:
    """Process ``tasks``, write both reports, return counts. A custom ``load_fn`` forces ``jobs=1``."""
    from optray.contracts.zmx_types import RejectReason

    tasks = sorted(tasks, key=lambda t: (t[0], t[1], str(t[2])))
    if jobs > 1 and load_fn is None and resolve_fn is None:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(_worker, tasks, chunksize=32))
    else:
        rows = [process_one(t, load_fn, resolve_fn) for t in tasks]
    rows.sort(key=lambda r: (r["vendor"], r["part"], r["path"]))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "load_report.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(LOAD_COLUMNS)
        for r in rows:
            writer.writerow(
                [r["part"], r["vendor"], r["path"], r["ok"], r["reason"], r["message"], r["warnings"], r["encoding"]]
            )

    users: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    texts: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for r in rows:
        for name, nd_vd, step, match, raw in r["glasses"]:
            users[(name, nd_vd, step, match)].add(f"{r['vendor']}/{r['part']}")
            texts[(name, nd_vd, step, match)].add(raw)
    with (out_dir / "resolution_report.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(RESOLUTION_COLUMNS)
        for key in sorted(users):
            files = sorted(users[key])
            writer.writerow([*key, len(files), ";".join(files), GLAS_FIELDS_SEPARATOR.join(sorted(texts[key]))])

    reasons: dict[str, int] = defaultdict(int)
    for r in rows:
        if not r["ok"]:
            reasons[r["reason"]] += 1
    return {
        "n_rows": len(rows),
        "n_ok": sum(1 for r in rows if r["ok"]),
        "n_rejected": sum(1 for r in rows if not r["ok"]),
        "n_exceptions": reasons.get(EXCEPTION_REASON, 0),
        "n_io_error": reasons.get(RejectReason.IO_ERROR.value, 0),
        "n_internal_error": reasons.get(RejectReason.INTERNAL_ERROR.value, 0),
        "reasons": dict(sorted(reasons.items())),
        "n_glass_names": len({k[0] for k in users}),
    }


def main(argv: list[str] | None = None) -> int:
    from optray import config
    from optray.archive.manifest import open_lens_index

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="process only the first N sorted entries")
    ap.add_argument("--out", type=Path, default=config.output_dir() / "batch")
    ap.add_argument("--jobs", type=int, default=1, help="process pool size")
    args = ap.parse_args(argv)

    entries = sorted(open_lens_index(config.data_root()), key=lambda e: (e.vendor, e.part, str(e.zmx_path)))
    if args.limit is not None:
        entries = entries[: args.limit]
    summary = run_batch([(e.vendor, e.part, e.zmx_path) for e in entries], args.out, jobs=args.jobs)
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
