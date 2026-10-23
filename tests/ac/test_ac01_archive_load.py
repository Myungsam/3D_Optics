"""AC-1: batch-load every manifest ZMX through LensIndex + load_zmx (plan l.775-777, [ac01]).

Implementations are resolved through ENTRYPOINTS inside the tests. Run with ``--archive``.
"""

from __future__ import annotations

import collections
import csv
import re
import tomllib
import traceback
from pathlib import Path

import pytest

from optray.contracts.glass_types import GlassRangeError
from optray.contracts.zmx_types import REJECT_MESSAGES, RejectReason

_CONSTANTS = Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml"
_KNOWN_RANGE_ERRORS = Path(__file__).resolve().parents[1] / "data" / "ac01_known_range_errors.csv"
_SCBD_LINE = re.compile(r"^\s*SCBD\s", re.MULTILINE)
_MODE_LINE = re.compile(r"^\s*MODE\s+(\S+)", re.MULTILINE)
_TYPE_MSG = re.compile(r"TYPE (\w+) \(SURF \d+\)")
_GLASS_MSG = re.compile(r"유리 미해결: (\S+) \(SURF \d+\)")
# Contract v1.4: only these reasons are "unsupported" and start with "미지원:" (GLASS_UNRESOLVED,
# IO_ERROR and INTERNAL_ERROR have their own templates).
_NOT_UNSUPPORTED = {RejectReason.GLASS_UNRESOLVED, RejectReason.IO_ERROR, RejectReason.INTERNAL_ERROR}

pytestmark = [pytest.mark.archive, pytest.mark.ac("AC-1")]


def _resolve(entry_name: str):
    import importlib

    from optray.contracts.engine_api import ENTRYPOINTS

    module, attr = ENTRYPOINTS[entry_name].split(":")
    return getattr(importlib.import_module(module), attr)


def _const() -> dict:
    with _CONSTANTS.open("rb") as fh:
        return tomllib.load(fh)["ac01"]


def _text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _mode(text: str) -> str | None:
    """Upper-cased first MODE value, None when the file has no MODE line."""
    match = _MODE_LINE.search(text)
    return match.group(1).upper() if match else None


@pytest.fixture(scope="module")
def batch(data_root):
    """Load every unique manifest file once. Returns rows of dicts; load exceptions are recorded."""
    index = _resolve("lens_index")(data_root)
    load_zmx = _resolve("load_zmx")
    entries = index.search("", limit=1_000_000)
    rows = []
    for entry in entries:
        row = {
            "vendor": entry.vendor,
            "part": entry.part,
            "path": entry.zmx_path,
            "scbd": False,
            "mode": None,
            "exception": None,
            "result": None,
        }
        try:
            text = _text(entry.zmx_path)
            row["scbd"] = _SCBD_LINE.search(text) is not None
            row["mode"] = _mode(text)
            row["result"] = load_zmx(entry.zmx_path)
        except Exception:  # noqa: BLE001 - the test counts unhandled exceptions
            row["exception"] = traceback.format_exc()
        rows.append(row)
    return rows


def _template_regex(reason: RejectReason) -> re.Pattern[str]:
    """REJECT_MESSAGES template with every ``{field}`` as ``.+`` (D17: compare by fullmatch)."""
    return re.compile(re.sub(r"\\{\w+\\}", ".+", re.escape(REJECT_MESSAGES[reason])))


def _reasons(batch) -> collections.Counter:
    return collections.Counter(r["result"].reason for r in batch if r["result"] is not None and not r["result"].ok)


def test_index_dedups_manifest_to_unique_files(batch):
    # [ac01].n_manifest_rows
    paths = [r["path"] for r in batch]
    assert len(paths) == _const()["n_manifest_rows"]
    assert len(set(paths)) == len(paths)


def test_batch_load_raises_no_unhandled_exceptions(batch):
    # [ac01].n_exceptions
    failures = [(r["part"], r["exception"]) for r in batch if r["exception"]]
    assert len(failures) == _const()["n_exceptions"], failures[:3]


def test_every_manifest_row_yields_a_load_result(batch):
    assert all(r["result"] is not None for r in batch)


def test_ok_plus_rejected_equals_manifest_rows(batch):
    # [ac01] invariant: n_ok + n_rejected == n_manifest_rows (every row is accepted or rejected, none lost)
    c = _const()
    assert c["n_ok"] + c["n_rejected"] == c["n_manifest_rows"]
    n_ok = sum(1 for r in batch if r["result"] is not None and r["result"].ok)
    n_rej = sum(1 for r in batch if r["result"] is not None and not r["result"].ok)
    assert n_ok + n_rej == len(batch)


def test_ok_count_matches_provisional_n_ok(batch):
    # [ac01].n_ok: real I2 count after the user decision of 2026-10-22 (six missing names became proxies,
    # PTFE stays unresolved), so n_ok / n_rejected / n_glass_resolution_errors move together.
    n_ok = sum(1 for r in batch if r["result"] is not None and r["result"].ok)
    assert n_ok == _const()["n_ok"]


def test_total_rejects_match_n_rejected(batch):
    # [ac01].n_rejected
    n_rej = sum(1 for r in batch if r["result"] is not None and not r["result"].ok)
    assert n_rej == _const()["n_rejected"]


def test_mode_nsc_rejects_match_n_reject_nsc(batch):
    # [ac01].n_reject_nsc
    assert _reasons(batch)[RejectReason.MODE_NSC] == _const()["n_reject_nsc"]


def test_unsupported_type_rejects_match_n_reject_type(batch):
    # [ac01].n_reject_type
    assert _reasons(batch)[RejectReason.UNSUPPORTED_TYPE] == _const()["n_reject_type"]


def test_zip_rejects_match_n_reject_zip(batch):
    # [ac01].n_reject_zip (ZIP without ZMX + ZIP with NSC inner ZMX)
    reasons = _reasons(batch)
    assert reasons[RejectReason.ZIP_NO_ZMX] + reasons[RejectReason.ZIP_INNER] == _const()["n_reject_zip"]


def test_binary_rejects_match_n_reject_binary(batch):
    # [ac01].n_reject_binary_ec03
    reasons = _reasons(batch)
    assert reasons[RejectReason.ZOS_BINARY] + reasons[RejectReason.UNKNOWN_BINARY] == _const()["n_reject_binary_ec03"]


def test_reject_reasons_are_only_the_expected_groups(batch):
    # four structural groups (NSC, TYPE, ZIP, EC03) plus GLASS_UNRESOLVED, which is PTFE only
    expected = {
        RejectReason.MODE_NSC,
        RejectReason.UNSUPPORTED_TYPE,
        RejectReason.ZIP_NO_ZMX,
        RejectReason.ZIP_INNER,
        RejectReason.ZOS_BINARY,
        RejectReason.UNKNOWN_BINARY,
        RejectReason.GLASS_UNRESOLVED,
    }
    assert set(_reasons(batch)) <= expected
    glass_names = set()
    for r in batch:
        res = r["result"]
        if res is not None and not res.ok and res.reason == RejectReason.GLASS_UNRESOLVED:
            match = _GLASS_MSG.fullmatch(res.message)
            assert match, res.message
            glass_names.add(match.group(1))
    assert glass_names == set(_const()["glass_unresolved_names"])


def test_type_reject_breakdown_matches_constants(batch):
    # [ac01.reject_type_breakdown]: BIRE (BIRE__IN + BIRE_OUT) / GRINSUR9 / BLACKBOX / FRESNELS / QED_TYPE
    expected = {k: v for k, v in _const()["reject_type_breakdown"].items() if k != "source"}
    counted: collections.Counter = collections.Counter()
    for r in batch:
        res = r["result"]
        if res is None or res.ok or res.reason != RejectReason.UNSUPPORTED_TYPE:
            continue
        match = _TYPE_MSG.search(res.message)
        assert match, res.message
        name = match.group(1)
        counted["BIRE" if name.startswith("BIRE") else name] += 1
    assert dict(counted) == expected


def test_scbd_files_all_load_ok(batch):
    # [ac01].n_scbd_files_must_load: every SCBD-bearing file is ok (none rejected for any reason)
    scbd_rows = [r for r in batch if r["scbd"]]
    bad = [(r["part"], r["result"].message) for r in scbd_rows if r["result"] is not None and not r["result"].ok]
    assert not bad, bad[:5]
    assert len(scbd_rows) == _const()["n_scbd_files_must_load"]


def test_no_file_rejected_for_scbd_flags(batch):
    assert _reasons(batch)[RejectReason.SCBD_FLAGS] == 0


def test_no_glass_resolution_errors(batch):
    # [ac01].n_glass_resolution_errors
    assert _reasons(batch)[RejectReason.GLASS_UNRESOLVED] == _const()["n_glass_resolution_errors"]


def _ok_rows(batch) -> list[dict]:
    return [r for r in batch if r["result"] is not None and r["result"].ok]


def test_blank_nd0_placeholders_match_constant(batch):
    # [ac01].n_blank_nd0_placeholders: a "GLAS ___BLANK" with nd = 0 (not a pickup) is a GLASS_UNRESOLVED reject
    blank = []
    for r in batch:
        res = r["result"]
        if res is not None and res.reason == RejectReason.GLASS_UNRESOLVED:
            match = _GLASS_MSG.fullmatch(res.message)
            if match and match.group(1) == "___BLANK":
                blank.append(r["part"])
    assert len(blank) == _const()["n_blank_nd0_placeholders"], blank


def test_ok_breakdown_by_mode_line(batch):
    # [ac01].n_ok_mode_seq_supported / n_ok_no_mode_line (F2, F4): every ok file is MODE SEQ or has no MODE line
    c = _const()
    modes = collections.Counter(r["mode"] for r in _ok_rows(batch))
    assert modes == {"SEQ": c["n_ok_mode_seq_supported"], None: c["n_ok_no_mode_line"]}
    assert c["n_ok_mode_seq_supported"] + c["n_ok_no_mode_line"] == c["n_ok"]


def test_ok_without_scbd_support_is_the_counterfactual(batch):
    # [ac01].n_ok_without_scbd_support: the ok files that would remain if SCBD files were rejected (plan L422)
    c = _const()
    assert sum(1 for r in _ok_rows(batch) if not r["scbd"]) == c["n_ok_without_scbd_support"]
    assert c["n_ok"] - c["n_scbd_files_must_load"] == c["n_ok_without_scbd_support"]


def test_text_parseable_files_match_constant(batch):
    # [ac01].n_text_parseable: every file except the EC03/binary and ZIP containers reaches the lexer (plan L211)
    containers = {RejectReason.ZOS_BINARY, RejectReason.UNKNOWN_BINARY, RejectReason.ZIP_NO_ZMX, RejectReason.ZIP_INNER}
    parseable = [r for r in batch if r["result"] is not None and r["result"].reason not in containers]
    assert len(parseable) == _const()["n_text_parseable"]


def _known_range_errors() -> set[tuple[str, str, str, float, str]]:
    """(vendor, part, glass, wl_um, wl_role) rows of tests/data/ac01_known_range_errors.csv (2026-10-22)."""
    with _KNOWN_RANGE_ERRORS.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    known = {(r["vendor"], r["part"], r["glass"], float(r["wl_um"]), r["wl_role"]) for r in rows}
    assert len(known) == len(rows), "duplicate rows in ac01_known_range_errors.csv"
    return known


def test_glass_range_errors_at_active_wavelengths_match_known_list(batch):
    # [ac01].n_glass_range_errors_active_wl / n_glass_range_errors_primary_wl: every ok system is indexed at
    # every active wavelength; the GlassRangeErrors must be exactly the documented list (a new error or a
    # vanished one fails). A file that lists the same wavelength twice (primary and secondary) has two rows.
    provider = _resolve("default_glass_provider")()
    found = set()
    for r in batch:
        res = r["result"]
        if res is None or not res.ok or res.system is None:
            continue
        for i, wl in enumerate(res.system.wavelengths_um):
            try:
                provider.indices(res.system, wl)
            except GlassRangeError as exc:  # keyed on the glass too (i2-r1 LOW-9)
                role = "primary" if i == res.system.primary_wl_index else "secondary"
                found.add((r["vendor"], r["part"], exc.glass_name, wl, role))
    known = _known_range_errors()
    new, vanished = sorted(found - known), sorted(known - found)
    assert not new and not vanished, f"new range errors: {new}\nvanished (still listed): {vanished}"
    c = _const()
    assert len(found) == c["n_glass_range_errors_active_wl"]
    assert sum(1 for row in found if row[4] == "primary") == c["n_glass_range_errors_primary_wl"]


def test_rejected_results_carry_reason_and_korean_message(batch):
    for r in batch:
        res = r["result"]
        if res is not None and not res.ok:
            assert res.reason is not None, r["part"]
            assert res.system is None, r["part"]
            assert _template_regex(res.reason).fullmatch(res.message), (r["part"], res.reason, res.message)
            unsupported = res.reason not in _NOT_UNSUPPORTED
            assert res.message.startswith("미지원: ") == unsupported, (r["part"], res.reason, res.message)


def test_ok_results_carry_a_lens_system(batch):
    missing = [r["part"] for r in batch if r["result"] is not None and r["result"].ok and r["result"].system is None]
    assert not missing, missing[:5]


def test_load_report_csv_written_with_one_row_per_file(batch, tmp_path):
    report = tmp_path / "load_report.csv"
    with report.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["vendor", "part", "path", "ok", "reason", "message", "n_warnings", "scbd"])
        for r in batch:
            res = r["result"]
            writer.writerow(
                [
                    r["vendor"],
                    r["part"],
                    str(r["path"]),
                    bool(res and res.ok),
                    res.reason.value if res and res.reason else "",
                    res.message if res else (r["exception"] or ""),
                    len(res.warnings) if res else 0,
                    r["scbd"],
                ]
            )
    with report.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == _const()["n_manifest_rows"]
    assert sum(1 for x in rows if x["ok"] == "True") == _const()["n_ok"]
