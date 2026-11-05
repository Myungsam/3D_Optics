"""Bench physics lock (plan 372, 432): scripts/make_physics_lock_bench.py, tests/data/physics_lock_bench.json.

Must hold today: the working tree matches the committed lock, and the committed lock is exactly what the generator
builds from the tree plus the decisions kept by hand.

Negative controls on temp copies (never the real files), each next to the harmless change that has to keep passing:
  rows        every AC-24..63 row: a changed digit, the row removed. A moved row, CRLF endings, a BOM, an edit outside
              the locked text and a row outside AC-24..63 pass.
  sections    every §6 section: a changed digit, the section removed. More blank lines and a rule after one pass.
  constants   every locked constant, changed by 1 ulp, by 1e-9 relative and by x10 (ints by 1, strings and lists too);
              a removed and an added one; a changed status. Other proposal keys, other ACs and sidecars are not locked.
  toml        a planted [acNN] table: a mismatch fails; another spelling of the number, a key the lock lacks, a
              not-adopted key and a table outside AC-24..63 pass.
  decisions   anyone but the user, an empty text, a bad date or target are rejected; a valid decision lets exactly its
              own target through; --write keeps the decisions and refuses a locked change that none names.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "tests" / "data" / "physics_lock_bench.json"
PLAN = "docs/plans/optical-bench-plan.md"
RESULTS = "scripts/bench_p0/results"
TOML = "tests/data/ac_constants.toml"
# What the lock must cover, spelled out here and not taken from the script under test.
ROW_IDS = [f"AC-{n}" for n in range(24, 64)]
SECTION_IDS = ["6.1", "6.2", "6.3", "6.4", "6.4b", "6.5", "6.6", "6.7", "6.8", "6.9", "6.10", "6.11", "6.12"]
# The proposals of the small result files that the temp trees get (the real results change under the lanes).
SYNTHETIC = {
    "E5": {"ac26.max_pos_mm": 2.3e-4, "ac27.max_z_mm": 1e-4, "ac27.max_slope": 1e-4, "paraxial.h_eps_mm": 1e-12},
    "E6": {
        "ac24.path_power_min": 1e-3,
        "ac25.max_pos_mm": 1e-9,
        "ac25.max_dir": 1e-12,
        "ac25.n_files": 21,
        "ac63.last": "end",
        "ac23.below": 1,
        "ac64.above": 1,
    },
    "E2.S-D": {
        "ac38.S-D.L_mm=1.n_sigma": 16,
        "ac38.S-D.L_mm=1.m": [1, 1],
        "ac38.S-D.L_mm=1.levels": ["L1", "L2"],
    },
    "E3": {"ac38.t0_geometric_limit": 0.25, "ac38.t0_geometric_limit_other": 0.5, "ac38.preview_tier": "T0"},
}
# Matches the lock of the temp tree, every number spelled another way where it can be.
TOML_MATCH = """
[ac24]
path_power_min = 1e-3

[ac25]
max_pos_mm = 0.000000001   # 1e-9
n_files = 21.0             # 21
unlocked_key = "kept"      # no such constant

[ac38."S-D"."L_mm=1"]
n_sigma = 16
m = [1, 1]
levels = ["L1", "L2"]

[ac27]
max_z_mm = 0.5             # not adopted: not compared

[ac23]
below = 123                # outside AC-24..63

[ac64]
above = 456
"""


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lockmod = _load("make_physics_lock_bench")
COMMITTED = json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def put_result(tree: Path, exp: str, proposals: dict | None) -> None:
    write_json(tree / RESULTS / f"{exp}.json", {"exp": exp, "verdict": "합격", "proposals": proposals})


def edit_result(tree: Path, exp: str, change) -> None:
    path = tree / RESULTS / f"{exp}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data["proposals"])
    write_json(path, data)


def read_plan(tree: Path) -> str:
    return (tree / PLAN).read_text(encoding="utf-8")


def write_plan(tree: Path, text: str) -> None:
    (tree / PLAN).write_text(text, encoding="utf-8", newline="\n")


def plant_toml(tree: Path, text: str) -> None:
    (tree / TOML).parent.mkdir(parents=True, exist_ok=True)
    (tree / TOML).write_text(text, encoding="utf-8", newline="\n")


def bump_digit(text: str, start: int) -> str:
    """``text`` with the first digit at or after ``start`` raised by one (9 becomes 0)."""
    found = re.compile(r"\d").search(text, start)
    assert found is not None
    return text[: found.start()] + str((int(found[0]) + 1) % 10) + text[found.end() :]


def change_row(tree: Path, lock: dict, key: str) -> None:
    text = lock["rows"][key]["text"]
    plan = read_plan(tree)
    assert plan.count(text) == 1
    write_plan(tree, plan.replace(text, bump_digit(text, len(f"| {key} |")), 1))


def change_section(tree: Path, lock: dict, key: str) -> None:
    text = lock["sections"][key]["text"]
    plan = read_plan(tree)
    assert plan.count(text) == 1
    write_plan(tree, plan.replace(text, bump_digit(text, text.index("\n")), 1))


def decision(
    target: str, who: object = "user", text: object = "사용자 결정: 허용치를 바꾼다", date: object = "2026-11-05"
) -> dict:
    return {"date": date, "who": who, "text": text, "target": target}


def problems_of(lock: dict, tree: Path) -> list[str]:
    return lockmod.check_lock(lock, tree)


def perturbations(value):
    """(size, changed value): floats by 1 ulp, 1e-9 relative and x10; the rest by their smallest step.

    Numbers also become their own text, strings also change case and gain a trailing space, lists also reverse: a
    comparison that is blind to type, case, whitespace or order would let those through.
    """
    if isinstance(value, bool):
        yield "flip", not value
    elif isinstance(value, int | float):
        if isinstance(value, int):
            yield "+1", value + 1
        else:
            yield "1 ulp", math.nextafter(value, math.inf)
            yield "1e-9 rel", value * (1 + 1e-9) if value else 1e-9
            yield "x10", value * 10 if value else 1.0
        yield "as text", str(value)
    elif isinstance(value, str):
        yield "append", value + "x"
        yield "first char", ("y" if value.startswith("x") else "x") + value[1:]
        yield "trailing space", value + " "
        if value.swapcase() != value:
            yield "case swapped", value.swapcase()
    elif value:
        if value[::-1] != value:
            yield "reversed", value[::-1]
        for size, last in perturbations(value[-1]):
            yield f"last item {size}", [*value[:-1], last]
    else:
        yield "append", [0]


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """The real plan and a few small result files in a temp folder, for a test to damage."""
    monkeypatch.setattr(lockmod, "NOT_ADOPTED", {"ac27.": "r-prefix", "ac38.t0_geometric_limit": "r-exact"})
    (tmp_path / PLAN).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / PLAN, tmp_path / PLAN)
    (tmp_path / RESULTS).mkdir(parents=True)
    for exp, proposals in SYNTHETIC.items():
        put_result(tmp_path, exp, proposals)
    write_json(tmp_path / RESULTS / "E5.detail.json", {"proposals": {"ac26.max_pos_mm": 99.0}})  # a sidecar
    return tmp_path


@pytest.fixture
def lock(tree):
    return lockmod.build_lock(tree)


# --------------------------------------------------------------------------- the lock holds today


def test_lock_holds_on_the_working_tree():
    assert lockmod.check_lock(copy.deepcopy(COMMITTED), ROOT) == []


def test_committed_lock_is_what_the_generator_builds_from_the_tree():
    built = lockmod.build_lock(ROOT)
    committed = {k: v for k, v in COMMITTED.items() if k != "decisions"}
    assert built.pop("decisions") == []
    assert built == committed
    assert LOCK_PATH.read_text(encoding="utf-8") == lockmod.render(COMMITTED), (
        "lock file is not in the generator's layout"
    )


def test_cli_write_reproduces_the_committed_lock(tmp_path):
    out = tmp_path / "lock.json"
    assert lockmod.main(["--write", "--lock", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == lockmod.render({**COMMITTED, "decisions": []})


def test_lock_covers_each_row_each_section_and_only_ac24_to_63_constants():
    assert sorted(COMMITTED["rows"]) == sorted(ROW_IDS)
    assert sorted(COMMITTED["sections"]) == sorted(SECTION_IDS)
    constants = COMMITTED["constants"]
    for key, entry in constants.items():
        found = re.fullmatch(r"ac(\d\d)\..+", key)
        assert found and 24 <= int(found[1]) <= 63, key
        assert entry["status"] in ("proposed", "not_adopted") and entry["from"], key
        assert ("reason" in entry) == (entry["status"] == "not_adopted"), key
    for prefix in ("ac25.", "ac26.", "ac28.", "ac38."):  # what plan 432 says G0 pins
        assert any(key.startswith(prefix) for key in constants), prefix
    assert not [k for k in constants if k.split(".")[0] in {"paraxial", "paraxial_oblique", "S-EV-lowtilt"}]
    assert COMMITTED["schema"] == 1 and isinstance(COMMITTED["decisions"], list)
    assert lockmod.validate_lock(COMMITTED) == []


def test_rows_are_plan_lines_verbatim_and_sections_stop_before_the_next_heading():
    plan_lines = (ROOT / PLAN).read_text(encoding="utf-8").split("\n")
    for key, entry in COMMITTED["rows"].items():
        assert entry["text"].startswith(f"| {key} |") and entry["text"] in plan_lines, key
        assert entry["sha256"] == hashlib.sha256(entry["text"].encode("utf-8")).hexdigest(), key
    for key, entry in COMMITTED["sections"].items():
        head, *body = entry["text"].split("\n")
        assert head.startswith(f"### {key} "), key
        assert body and body[-1].strip() not in ("", "---"), f"{key} ends in a blank line or a rule"
        assert not [line for line in body if re.match(r"#{1,3} ", line)], f"{key} runs into the next heading"
        assert not [line for line in body if line.startswith("| AC-")], f"{key} swallowed the AC table"
        assert entry["sha256"] == hashlib.sha256(entry["text"].encode("utf-8")).hexdigest(), key


def test_not_adopted_mapping_and_the_committed_lock_agree():
    reasons = {key: lockmod.not_adopted_reason(key) for key in COMMITTED["constants"]}
    for key, entry in COMMITTED["constants"].items():
        assert (entry["status"] == "not_adopted") == (reasons[key] is not None), key
        assert entry.get("reason") == reasons[key], key
    for pattern in lockmod.NOT_ADOPTED:
        assert any(reasons[key] for key in COMMITTED["constants"] if key.startswith(pattern)), (
            f"NOT_ADOPTED entry {pattern!r} matches no locked constant"
        )


# --------------------------------------------------------------------------- reading the plan


def test_scan_plan_rules():
    text = "\n".join(
        [
            "# Title",
            "### 6.1 first",
            "body",
            "```text",
            "# a comment, not a heading",
            "```",
            "",
            "---",
            "",
            "## 7. next",
            "| AC-24 | a |",
            "| AC-63 | b |",
            "| AC-23 | below the range |",
            "| AC-64 | above the range |",
            "| AC-5 | one digit |",
            "### 6.4b second (AC-33)",
            "x",
            "#### a deeper heading stays inside",
            "y",
            "",
            "### 6.13 not in the list, found all the same",
            "z",
            "### 5.1 not a section 6",
            "w",
        ]
    )
    rows, sections = lockmod.scan_plan(text)
    assert rows == {"AC-24": "| AC-24 | a |", "AC-63": "| AC-63 | b |"}
    assert sections == {
        "6.1": "### 6.1 first\nbody\n```text\n# a comment, not a heading\n```",
        "6.4b": "### 6.4b second (AC-33)\nx\n#### a deeper heading stays inside\ny",
        "6.13": "### 6.13 not in the list, found all the same\nz",
    }
    assert lockmod.scan_plan("```\n| AC-24 | in a fence |\n```") == ({}, {})


def test_scan_plan_refuses_a_row_or_a_section_that_appears_twice():
    with pytest.raises(ValueError, match=r"AC-24 has two rows \(lines 1 and 2\)"):
        lockmod.scan_plan("| AC-24 | a |\n| AC-24 | b |")
    with pytest.raises(ValueError, match=r"section 6\.1 has two headings \(lines 1 and 3\)"):
        lockmod.scan_plan("### 6.1 a\nx\n### 6.1 b")


def test_constants_are_the_acnn_proposals_with_their_result_and_status(tree, lock):
    assert lock["constants"] == {
        "ac24.path_power_min": {"from": "E6", "status": "proposed", "value": 1e-3},
        "ac25.max_dir": {"from": "E6", "status": "proposed", "value": 1e-12},
        "ac25.max_pos_mm": {"from": "E6", "status": "proposed", "value": 1e-9},
        "ac25.n_files": {"from": "E6", "status": "proposed", "value": 21},
        "ac26.max_pos_mm": {"from": "E5", "status": "proposed", "value": 2.3e-4},
        "ac27.max_slope": {"from": "E5", "reason": "r-prefix", "status": "not_adopted", "value": 1e-4},
        "ac27.max_z_mm": {"from": "E5", "reason": "r-prefix", "status": "not_adopted", "value": 1e-4},
        "ac38.S-D.L_mm=1.levels": {"from": "E2.S-D", "status": "proposed", "value": ["L1", "L2"]},
        "ac38.S-D.L_mm=1.m": {"from": "E2.S-D", "status": "proposed", "value": [1, 1]},
        "ac38.S-D.L_mm=1.n_sigma": {"from": "E2.S-D", "status": "proposed", "value": 16},
        "ac38.preview_tier": {"from": "E3", "status": "proposed", "value": "T0"},
        "ac38.t0_geometric_limit": {"from": "E3", "reason": "r-exact", "status": "not_adopted", "value": 0.25},
        "ac38.t0_geometric_limit_other": {"from": "E3", "status": "proposed", "value": 0.5},
        "ac63.last": {"from": "E6", "status": "proposed", "value": "end"},
    }
    assert lock["decisions"] == [] and lockmod.validate_lock(lock) == []
    assert problems_of(lock, tree) == []


# --------------------------------------------------------------------------- rows


@pytest.mark.parametrize("key", ROW_IDS)
def test_changed_digit_in_an_ac_row_fails(tree, lock, key):
    change_row(tree, lock, key)
    assert problems_of(lock, tree) == [f"row {key}: changed"]


@pytest.mark.parametrize("key", ROW_IDS)
def test_removed_ac_row_fails(tree, lock, key):
    plan = read_plan(tree)
    write_plan(tree, plan.replace(lock["rows"][key]["text"] + "\n", "", 1))
    assert read_plan(tree) != plan
    assert problems_of(lock, tree) == [f"row {key}: removed"]


def test_a_row_that_no_longer_starts_with_its_id_counts_as_removed(tree, lock):
    text = lock["rows"]["AC-33"]["text"]
    write_plan(tree, read_plan(tree).replace(text, text.replace("| AC-33 |", "|AC-33|", 1), 1))
    assert problems_of(lock, tree) == ["row AC-33: removed"]


def test_a_row_edited_in_the_lock_is_drift_too(tree, lock):
    entry = lock["rows"]["AC-33"]
    entry["text"] += " (edited in the lock)"
    entry["sha256"] = hashlib.sha256(entry["text"].encode("utf-8")).hexdigest()
    assert problems_of(lock, tree) == ["row AC-33: changed"]


def test_a_row_twice_in_the_plan_is_one_problem_and_not_a_guess(tree, lock):
    text = lock["rows"]["AC-33"]["text"]
    write_plan(tree, read_plan(tree) + "\n" + text + " (a copy)\n")
    problems = problems_of(lock, tree)
    assert len(problems) == 1 and problems[0].startswith(f"{PLAN}: AC-33 has two rows (lines "), problems


def test_a_missing_plan_or_results_folder_is_one_problem(tree, lock):
    (tree / "bare").mkdir()
    assert problems_of(lock, tree / "bare") == [f"{PLAN}: missing"]
    (tree / "half" / PLAN).parent.mkdir(parents=True)
    shutil.copyfile(tree / PLAN, tree / "half" / PLAN)
    assert problems_of(lock, tree / "half") == [f"{RESULTS}: missing"]


def test_row_order_other_rows_and_text_outside_the_locked_parts_may_change(tree, lock):
    plan = read_plan(tree)
    row24, row25, row63 = (lock["rows"][key]["text"] for key in ("AC-24", "AC-25", "AC-63"))
    plan = plan.replace(row24, "@@24@@").replace(row25, row24).replace("@@24@@", row25)  # two rows swap places
    plan = plan.replace(row63, row63 + "\n| AC-64 | 새 행 | M5 | `t.py` | 허용치 0.5 |", 1)  # outside AC-24..63
    plan = "# 다른 제목 0.1\n" + plan.split("\n", 1)[1] + "\n\n## 14. 이후 메모\n허용치 이야기 아님, 0.5 %\n"
    write_plan(tree, plan)
    assert problems_of(lock, tree) == []


def test_line_endings_do_not_matter(tree, lock):
    plant_toml(tree, TOML_MATCH)
    paths = [tree / PLAN, tree / TOML, *sorted((tree / RESULTS).glob("*.json"))]
    for to_crlf in (False, True):
        for path in paths:
            lf = path.read_bytes().replace(b"\r\n", b"\n")
            assert b"\n" in lf
            path.write_bytes(lf.replace(b"\n", b"\r\n") if to_crlf else lf)
        assert problems_of(lock, tree) == [], "CRLF" if to_crlf else "LF"


def test_a_bom_in_front_of_the_first_line_is_not_part_of_it(tree):
    (tree / PLAN).write_bytes("﻿| AC-24 | first line |\n".encode())
    assert lockmod.build_lock(tree)["rows"]["AC-24"]["text"] == "| AC-24 | first line |"


@pytest.mark.parametrize(
    "edit",
    [
        lambda t: t + " ",
        lambda t: t.replace(" | ", " |  ", 1),
        lambda t: t.replace("±", "+", 1),
        lambda t: t.replace("2", "２", 1),
    ],
    ids=["trailing space", "doubled space", "sign", "full-width digit"],
)
def test_nothing_in_a_row_is_normalized(tree, lock, edit):
    text = lock["rows"]["AC-33"]["text"]
    changed = edit(text)
    assert changed != text
    write_plan(tree, read_plan(tree).replace(text, changed, 1))
    assert problems_of(lock, tree) == ["row AC-33: changed"]


# --------------------------------------------------------------------------- sections


@pytest.mark.parametrize("key", SECTION_IDS)
def test_changed_digit_in_a_section_fails(tree, lock, key):
    change_section(tree, lock, key)
    assert problems_of(lock, tree) == [f"section {key}: changed"]


@pytest.mark.parametrize("key", SECTION_IDS)
def test_removed_section_fails(tree, lock, key):
    plan = read_plan(tree)
    write_plan(tree, plan.replace(lock["sections"][key]["text"], "", 1))
    assert read_plan(tree) != plan
    assert problems_of(lock, tree) == [f"section {key}: removed"]


def test_a_new_section_6_x_and_a_note_inside_a_section_are_changes(tree, lock):
    plan = read_plan(tree)
    write_plan(tree, plan + "\n### 6.13 새 기준식\n허용치 1 %\n")
    assert problems_of(lock, tree) == ["section 6.13: added"]
    text = lock["sections"]["6.5"]["text"]
    write_plan(tree, plan.replace(text, text + "\n#### 메모\n한 줄", 1))
    assert problems_of(lock, tree) == ["section 6.5: changed"]


def test_blank_lines_and_a_rule_after_a_section_are_not_part_of_it(tree, lock):
    text = lock["sections"]["6.5"]["text"]
    write_plan(tree, read_plan(tree).replace(text, text + "\n\n\n---\n\n", 1))
    assert problems_of(lock, tree) == []
    write_plan(tree, read_plan(tree).replace(text, text + "\n \n\t\n", 1))
    assert problems_of(lock, tree) == []


def test_nothing_inside_a_section_is_normalized(tree, lock):
    text = lock["sections"]["6.3"]["text"]
    plan = read_plan(tree)
    for changed in (text + " ", text.replace("\n", "\n\n", 1), text.replace("\n", " \n", 1)):
        assert changed != text
        write_plan(tree, plan.replace(text, changed, 1))
        assert problems_of(lock, tree) == ["section 6.3: changed"]


# --------------------------------------------------------------------------- constants


def test_every_locked_constant_is_enforced():
    """Small (1 ulp), mid (1e-9 relative) and large (x10) change of each float; the other types by one step."""
    lock = copy.deepcopy(COMMITTED)
    lock["decisions"] = []
    built = copy.deepcopy(lock)
    assert lockmod.compare(lock, built) == []
    tried, missed = 0, []
    for key, entry in built["constants"].items():
        original = entry["value"]
        for size, changed in perturbations(original):
            entry["value"] = changed
            if lockmod.compare(lock, built) != [f"constant {key}: changed"]:
                missed.append(f"{key} ({size})")
            tried += 1
        entry["value"] = original
    assert tried >= 2 * len(built["constants"]), "the loop did not try every constant"
    assert missed == []


def test_changed_removed_and_added_constants_fail(tree, lock):
    edit_result(tree, "E6", lambda p: p.update({"ac25.max_pos_mm": 2e-9}))
    assert problems_of(lock, tree) == ["constant ac25.max_pos_mm: changed"]
    edit_result(tree, "E6", lambda p: p.update({"ac25.max_pos_mm": 1e-9}))
    edit_result(tree, "E6", lambda p: p.pop("ac25.max_dir"))
    assert problems_of(lock, tree) == ["constant ac25.max_dir: removed"]
    edit_result(tree, "E6", lambda p: p.update({"ac25.max_dir": 1e-12, "ac25.extra": 1}))
    assert problems_of(lock, tree) == ["constant ac25.extra: added"]
    edit_result(tree, "E6", lambda p: p.pop("ac25.extra"))
    assert problems_of(lock, tree) == []


def test_a_constant_that_moves_to_another_result_is_a_change(tree, lock):
    edit_result(tree, "E6", lambda p: p.pop("ac25.n_files"))
    put_result(tree, "E6b", {"ac25.n_files": 21})
    assert problems_of(lock, tree) == ["constant ac25.n_files: changed"]


def test_a_proposal_in_two_results_and_an_unreadable_result_are_errors(tree, lock):
    put_result(tree, "E6b", {"ac25.max_pos_mm": 1e-9})
    assert problems_of(lock, tree) == ["proposal ac25.max_pos_mm is in two results: E6 and E6b"]
    for text, message in [
        ("{not json", f"{RESULTS}/E6b.json: "),
        ("[1]", "not a JSON object"),
        ('{"proposals": [1]}', "not a mapping"),
    ]:
        (tree / RESULTS / "E6b.json").write_text(text, encoding="utf-8")
        problems = problems_of(lock, tree)
        assert len(problems) == 1 and message in problems[0], problems


def test_other_proposals_other_acs_sidecars_and_results_without_proposals_are_not_locked(tree, lock):
    edit_result(tree, "E5", lambda p: p.update({"paraxial.h_eps_mm": 5.0, "S-EV.targets.v": 0.5}))
    edit_result(
        tree, "E6", lambda p: p.update({"ac23.below": 7, "ac64.above": 8, "ac250.x": 1, "ac2.x": 1, "AC25.x": 1})
    )
    write_json(tree / RESULTS / "E5.detail.json", {"proposals": {"ac26.max_pos_mm": 1.0}})
    write_json(tree / RESULTS / "E1x.json", {"exp": "E1x", "proposals": None})
    write_json(tree / RESULTS / "E1y.json", {"exp": "E1y"})
    write_json(tree / RESULTS / "E1z.detail.json", {"proposals": {"ac25.sidecar_only": 1}})
    assert problems_of(lock, tree) == []


def test_status_and_reason_follow_the_not_adopted_mapping(tree, lock, monkeypatch):
    both = {"constant ac27.max_slope: changed", "constant ac27.max_z_mm: changed"}
    monkeypatch.delitem(lockmod.NOT_ADOPTED, "ac27.")
    assert set(problems_of(lock, tree)) == both
    monkeypatch.setitem(lockmod.NOT_ADOPTED, "ac27.", "another reason")
    assert set(problems_of(lock, tree)) == both
    monkeypatch.setitem(lockmod.NOT_ADOPTED, "ac27.", "r-prefix")
    assert problems_of(lock, tree) == []
    monkeypatch.setitem(lockmod.NOT_ADOPTED, "ac25.n_files", "now held back")
    assert problems_of(lock, tree) == ["constant ac25.n_files: changed"]


# --------------------------------------------------------------------------- tolerance tables in ac_constants.toml


def test_matching_toml_tables_pass_in_any_spelling(tree, lock):
    plant_toml(tree, TOML_MATCH)
    assert problems_of(lock, tree) == []


@pytest.mark.parametrize(
    ("old", "new", "key"),
    [
        ("max_pos_mm = 0.000000001", "max_pos_mm = 2e-9", "ac25.max_pos_mm"),
        ("max_pos_mm = 0.000000001", "max_pos_mm = 1.000000001e-9", "ac25.max_pos_mm"),
        ("n_files = 21.0", "n_files = 22", "ac25.n_files"),
        ("n_sigma = 16", "n_sigma = 17", "ac38.S-D.L_mm=1.n_sigma"),
        ("m = [1, 1]", "m = [1, 2]", "ac38.S-D.L_mm=1.m"),
        ('levels = ["L1", "L2"]', 'levels = ["L2", "L1"]', "ac38.S-D.L_mm=1.levels"),
        ("path_power_min = 1e-3", 'path_power_min = "1e-3"', "ac24.path_power_min"),
    ],
)
def test_toml_value_that_differs_from_the_lock_fails(tree, lock, old, new, key):
    assert old in TOML_MATCH
    plant_toml(tree, TOML_MATCH.replace(old, new))
    problems = problems_of(lock, tree)
    assert len(problems) == 1 and problems[0].startswith(f"toml {key}: "), problems
    assert "in tests/data/ac_constants.toml" in problems[0] and "in the lock" in problems[0]


def test_toml_mismatch_is_waived_only_by_a_decision_for_that_constant(tree, lock):
    plant_toml(tree, TOML_MATCH.replace("n_files = 21.0", "n_files = 22").replace("n_sigma = 16", "n_sigma = 17"))
    assert len(problems_of(lock, tree)) == 2
    lock["decisions"] = [decision("constant:ac25.n_files"), decision("row:AC-25"), decision("section:6.5")]
    problems = problems_of(lock, tree)
    assert len(problems) == 1 and problems[0].startswith("toml ac38.S-D.L_mm=1.n_sigma: ")
    lock["decisions"].append(decision("constant:ac38.S-D.L_mm=1.n_sigma"))
    assert problems_of(lock, tree) == []


def test_unparsable_toml_is_a_problem(tree, lock):
    plant_toml(tree, "[ac25\nmax_pos_mm = ")
    problems = problems_of(lock, tree)
    assert len(problems) == 1 and problems[0].startswith(f"{TOML}: does not parse"), problems


# --------------------------------------------------------------------------- decisions


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (decision("row:AC-33", who="lead"), "who 'lead'"),
        (decision("row:AC-33", who="main"), "who 'main'"),
        (decision("row:AC-33", who="User"), "who 'User'"),
        (decision("row:AC-33", who=""), "who ''"),
        (decision("row:AC-33", who=None), "who None"),
        (decision("row:AC-33", text=""), "empty text"),
        (decision("row:AC-33", text=" \n\t"), "empty text"),
        (decision("row:AC-33", text=None), "empty text"),
        ({"date": "2026-11-05", "who": "user", "target": "row:AC-33"}, "exactly the keys"),
        ({**decision("row:AC-33"), "extra": 1}, "exactly the keys"),
        ("a bare string", "exactly the keys"),
        (decision("row:AC-33", date="yesterday"), "not an ISO date"),
        (decision("row:AC-33", date=""), "not an ISO date"),
        (decision("row:AC-33", date=20261105), "not an ISO date"),
        (decision("row:AC-33", date=None), "not an ISO date"),
        *[
            (decision(target), "must be row:AC-NN")
            for target in (
                "",
                "AC-33",
                "row:",
                "row:AC-23",
                "row:AC-64",
                "row:AC-3",
                "row:ac-33",
                "section:7.1",
                "section:6",
                "section:6.",
                "section:6.4B",
                "constant:ac23.x",
                "constant:ac64.x",
                "constant:ac25.",
                "constant:ac25",
                "constant:max_pos_mm",
                "toml:ac25.max_pos_mm",
            )
        ],
        (decision(None), "must be row:AC-NN"),
    ],
)
def test_malformed_decisions_are_rejected_and_waive_nothing(tree, lock, entry, message):
    change_row(tree, lock, "AC-33")
    lock["decisions"] = [entry]
    problems = problems_of(lock, tree)
    assert len(problems) == 1 and problems[0].startswith("lock: decision #0") and message in problems[0], problems
    lock["decisions"] = []
    assert problems_of(lock, tree) == ["row AC-33: changed"]


@pytest.mark.parametrize(
    "target",
    ["row:AC-24", "row:AC-63", "section:6.1", "section:6.4b", "section:6.13", "constant:ac24.x", "constant:ac63.x.y"]
    + ["constant:ac38.S-T.alpha_mrad=0.25.field_n"],
)
def test_valid_targets_and_date_times_are_accepted(lock, target):
    lock["decisions"] = [decision(target, date="2026-11-05 10:47")]
    assert lockmod.validate_lock(lock) == []


def test_a_decision_lets_exactly_its_own_target_through(tree, lock):
    change_row(tree, lock, "AC-33")
    change_row(tree, lock, "AC-34")
    change_section(tree, lock, "6.5")
    edit_result(tree, "E6", lambda p: p.update({"ac25.max_pos_mm": 2e-9, "ac25.extra": 1}))
    every = {
        "row AC-33: changed",
        "row AC-34: changed",
        "section 6.5: changed",
        "constant ac25.max_pos_mm: changed",
        "constant ac25.extra: added",
    }
    assert set(problems_of(lock, tree)) == every
    waivers = {
        "row:AC-33": "row AC-33: changed",
        "section:6.5": "section 6.5: changed",
        "constant:ac25.max_pos_mm": "constant ac25.max_pos_mm: changed",
        "constant:ac25.extra": "constant ac25.extra: added",
    }
    for target, problem in waivers.items():
        lock["decisions"] = [decision(target)]
        assert set(problems_of(lock, tree)) == every - {problem}, target
    lock["decisions"] = [decision(target) for target in waivers]
    assert problems_of(lock, tree) == ["row AC-34: changed"]


def test_a_decision_also_lets_a_removal_through_and_names_nothing_else(tree, lock):
    write_plan(tree, read_plan(tree).replace(lock["rows"]["AC-33"]["text"] + "\n", "", 1))
    lock["decisions"] = [decision("section:6.3"), decision("row:AC-34"), decision("constant:ac25.max_pos_mm")]
    assert problems_of(lock, tree) == ["row AC-33: removed"]
    lock["decisions"] = [decision("row:AC-33")]
    assert problems_of(lock, tree) == []


def test_unused_valid_decision_changes_nothing(tree, lock):
    lock["decisions"] = [decision("row:AC-33")]
    assert problems_of(lock, tree) == []


# --------------------------------------------------------------------------- a malformed lock


def test_a_lock_that_is_empty_or_malformed_is_reported_not_trusted(tree, lock):
    assert problems_of(lock, tree) == []
    for bad in ([], "x", None, 3):
        assert problems_of(bad, tree) == ["lock: not a JSON object"]
    assert problems_of({}, tree) == [
        *(f"lock: no '{k}' section" for k in ("rows", "sections", "constants", "decisions")),
        "lock: schema None, expected 1",
    ]

    def sha_of(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    cases = [
        (lambda b: b.update(schema=2), "schema 2"),
        (lambda b: b["rows"].pop("AC-33"), "no row AC-33"),
        (lambda b: b["sections"].pop("6.4b"), "no section 6.4b"),
        (
            lambda b: b["rows"]["AC-33"].update(text=b["rows"]["AC-33"]["text"] + " "),
            "row AC-33: sha256 is not the hash",
        ),
        (lambda b: b["sections"]["6.5"].update(sha256=sha_of("x")), "section 6.5: sha256 is not the hash"),
        (lambda b: b["rows"]["AC-33"].update(extra=1), "row AC-33: needs exactly the keys sha256, text"),
        (lambda b: b.update(rows=[]), "'rows' must be a mapping"),
        (lambda b: b.update(constants={}), "no constant is locked"),
        (lambda b: b["constants"]["ac25.max_pos_mm"].pop("from"), "constant ac25.max_pos_mm: needs the keys"),
        (lambda b: b["constants"]["ac25.max_pos_mm"].update(status="adopted"), "constant ac25.max_pos_mm: needs"),
        (lambda b: b["constants"]["ac25.max_pos_mm"].update(reason="x"), "constant ac25.max_pos_mm: needs"),
        (lambda b: b["constants"]["ac27.max_z_mm"].pop("reason"), "constant ac27.max_z_mm: needs"),
        (lambda b: b["constants"]["ac27.max_z_mm"].update(reason=" "), "constant ac27.max_z_mm: empty from or reason"),
        (
            lambda b: b["constants"].update({"ac23.x": {"value": 1, "from": "E6", "status": "proposed"}}),
            "not an ac24..ac63 key",
        ),
        (lambda b: b.update(decisions={}), "'decisions' must be a list"),
    ]
    for damage, message in cases:
        broken = copy.deepcopy(lock)
        damage(broken)
        problems = problems_of(broken, tree)
        assert problems and message in " | ".join(problems), (message, problems)


# --------------------------------------------------------------------------- command line


def run(tree: Path, *args: str) -> int:
    return lockmod.main([*args, "--root", str(tree), "--lock", str(tree / "lock.json")])


def test_cli_write_check_and_the_refusal_to_launder_a_changed_row(tree, lock, capsys):
    path = tree / "lock.json"
    assert run(tree, "--check") == 1  # no lock yet
    assert "no lock at" in capsys.readouterr().err
    assert run(tree, "--write") == 0  # none exists: it just writes
    assert path.read_text(encoding="utf-8") == lockmod.render(lockmod.build_lock(tree))
    assert run(tree, "--check") == 0
    assert run(tree, "--write") == 0  # nothing differs: no flag needed
    capsys.readouterr()
    change_row(tree, lock, "AC-33")
    assert run(tree, "--check") == 1
    captured = capsys.readouterr()
    assert "row AC-33: changed" in captured.err and "BROKEN" in captured.out
    before = path.read_bytes()
    assert run(tree, "--write") == 1
    err = capsys.readouterr().err
    assert "row:AC-33: changed" in err and "--allow-rewrite" in err
    assert path.read_bytes() == before, "a refused write must leave the lock alone"
    assert run(tree, "--write", "--allow-rewrite") == 0
    assert run(tree, "--check") == 0
    assert json.loads(path.read_text(encoding="utf-8"))["rows"]["AC-33"] != lock["rows"]["AC-33"]


def test_cli_write_refuses_a_changed_section_or_constant_too(tree, lock, capsys):
    path = tree / "lock.json"
    assert run(tree, "--write") == 0
    before = path.read_bytes()
    change_section(tree, lock, "6.4b")
    edit_result(tree, "E6", lambda p: p.update({"ac25.max_pos_mm": 2e-9}))
    capsys.readouterr()
    assert run(tree, "--write") == 1
    err = capsys.readouterr().err
    assert "section:6.4b: changed" in err and "constant:ac25.max_pos_mm: changed" in err
    assert path.read_bytes() == before


def test_cli_write_keeps_decisions_and_lets_through_exactly_what_they_name(tree, lock, capsys):
    path = tree / "lock.json"
    assert run(tree, "--write") == 0
    saved = json.loads(path.read_text(encoding="utf-8"))
    named = [decision("row:AC-33"), decision("constant:ac25.max_pos_mm", text="상한을 2e-9로")]
    saved["decisions"] = named
    path.write_text(lockmod.render(saved), encoding="utf-8", newline="\n")
    change_row(tree, lock, "AC-33")
    edit_result(tree, "E6", lambda p: p.update({"ac25.max_pos_mm": 2e-9}))
    assert run(tree, "--check") == 0
    assert run(tree, "--write") == 0  # everything that differs is named: no flag
    rewritten = json.loads(path.read_text(encoding="utf-8"))
    assert rewritten["decisions"] == named
    assert (
        rewritten["rows"]["AC-33"] != lock["rows"]["AC-33"]
        and rewritten["constants"]["ac25.max_pos_mm"]["value"] == 2e-9
    )
    change_row(tree, lock, "AC-34")  # not named
    capsys.readouterr()
    before = path.read_bytes()
    assert run(tree, "--write") == 1
    err = capsys.readouterr().err
    assert "row:AC-34: changed" in err and "row:AC-33" not in err
    assert path.read_bytes() == before
    assert run(tree, "--write", "--allow-rewrite") == 0
    assert json.loads(path.read_text(encoding="utf-8"))["decisions"] == named


def test_cli_write_picks_up_a_new_result_with_no_code_change(tree, capsys):
    path = tree / "lock.json"
    assert run(tree, "--write") == 0
    put_result(tree, "E2.S-S", {"ac38.S-S.base.field_n": 256, "ac38.S-S.base.m": [15, 3], "other.x": 1})
    capsys.readouterr()
    assert run(tree, "--check") == 1
    assert "constant ac38.S-S.base.field_n: added" in capsys.readouterr().err
    assert run(tree, "--write") == 1
    assert run(tree, "--write", "--allow-rewrite") == 0
    constants = json.loads(path.read_text(encoding="utf-8"))["constants"]
    assert constants["ac38.S-S.base.field_n"] == {"from": "E2.S-S", "status": "proposed", "value": 256}
    assert constants["ac38.S-S.base.m"]["value"] == [15, 3] and "other.x" not in constants
    assert run(tree, "--check") == 0


def test_cli_errors_leave_the_lock_alone(tree, capsys):
    path = tree / "lock.json"
    for text in ("{not json", "[]"):
        path.write_text(text, encoding="utf-8")
        assert run(tree, "--write") == 2
        assert path.read_text(encoding="utf-8") == text
    path.write_text("{not json", encoding="utf-8")
    assert run(tree, "--check") == 2
    good = lockmod.build_lock(tree)
    good["decisions"] = [decision("row:AC-33", who="lead")]
    path.write_text(lockmod.render(good), encoding="utf-8")
    capsys.readouterr()
    assert run(tree, "--write") == 2
    assert "malformed decisions" in capsys.readouterr().err
    assert run(tree, "--check") == 1  # a malformed lock is a lock problem for the check
    assert json.loads(path.read_text(encoding="utf-8"))["decisions"][0]["who"] == "lead"


def test_cli_write_needs_a_complete_tree_and_writes_nothing_otherwise(tree, lock):
    path = tree / "lock.json"
    plan = read_plan(tree)
    write_plan(tree, plan.replace(lock["rows"]["AC-40"]["text"] + "\n", "", 1))
    assert run(tree, "--write") == 2 and not path.exists()
    write_plan(tree, plan.replace(lock["sections"]["6.6"]["text"], "", 1))
    assert run(tree, "--write") == 2 and not path.exists()
    write_plan(tree, plan + "\n" + lock["rows"]["AC-40"]["text"] + "\n")
    assert run(tree, "--write") == 2 and not path.exists()
    write_plan(tree, plan)
    put_result(tree, "E6b", {"ac25.max_pos_mm": 1e-9})
    assert run(tree, "--write") == 2 and not path.exists()
    (tree / RESULTS / "E6b.json").write_text("{}", encoding="utf-8")
    for exp in SYNTHETIC:
        (tree / RESULTS / f"{exp}.json").write_text("{}", encoding="utf-8")
    assert run(tree, "--write") == 2 and not path.exists()  # not one acNN proposal left
    (tree / "bare").mkdir()
    assert run(tree / "bare", "--write") == 2 and not (tree / "bare" / "lock.json").exists()


def test_cli_reads_a_lock_saved_with_a_bom_and_allow_rewrite_needs_write(tree, capsys):
    path = tree / "lock.json"
    assert run(tree, "--write") == 0
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert run(tree, "--check") == 0
    assert run(tree, "--write") == 0
    with pytest.raises(SystemExit) as raised:
        run(tree, "--check", "--allow-rewrite")
    assert raised.value.code == 2
    assert "--allow-rewrite goes with --write" in capsys.readouterr().err
