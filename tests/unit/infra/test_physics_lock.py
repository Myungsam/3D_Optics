"""Physics lock (plan 370-375): scripts/make_physics_lock.py, scripts/check_wave_diff.py, tests/data/physics_lock_v11.json.

Must hold today: the working tree matches the lock; the committed lock is exactly what the generator builds from tag
v1.1; nothing under src/optray/wave or src/optray/optics differs from v1.1 without a rationale.

Negative controls, each next to the harmless change that has to keep passing:
  tolerance   every locked constant, changed by 1 ulp, by 1e-9 relative and by x10 (numbers also as text, strings by
              case and trailing space, lists reversed); a removed or added key. Formatting only (comments, spacing,
              key order, number spelling, 10 vs 10.0), CRLF and tables outside the lock pass.
  AC body     every whole-file test; every enforced node of the four AC files with a GUI part (AC-7, 11, 12, 17):
              function, constant, import, decorator, a shadowing assignment, deletion. Their GUI parts may change.
  data        a planted change in each of nominal_values.csv, glass_fixture.json and zmx/MANIFEST.csv.
  exceptions  a GUI exception lets exactly its target through; malformed ones are rejected; none can waive a
              physics test.
  wave diff   modified, added, deleted and untracked files; no, partial or wrong-gate rationale.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "tests" / "data" / "physics_lock_v11.json"
AC7 = "tests/ac/test_ac07_sideview.py"
AC11 = "tests/ac/test_ac11_wave_vs_abcd.py"
AC12 = "tests/ac/test_ac12_sources.py"
AC17 = "tests/ac/test_ac17_mask_io.py"
WHOLE_FILE = "tests/ac/test_ac13_led_coherent.py"  # an AC file without a GUI part: hashed whole
OTHER_WHOLE_FILE = "tests/ac/test_ac14_2f2f.py"
# The GUI part of each node-hashed AC file: what may change without an exception.
GUI_PARTS = {
    AC7: {"_grab_gray", "test_rendered_surf1_outline_matches_view_transform_within_one_pixel"},
    AC11: {
        "_section_view",
        "test_section_view_fetches_the_wave_ideal_pair_at_the_cursor_s",
        "test_section_view_redraws_both_wave_and_ideal_images_when_the_cursor_moves",
        "test_section_view_on_the_real_session_shows_the_full_pair_at_the_focus",
    },
    AC12: {
        "_qapp",
        "_widget",
        "_set",
        "test_laser_gui_inputs_reach_the_session_laser_source_within_roundtrip_tolerance",
        "test_led_gui_inputs_reach_the_session_led_source_within_roundtrip_tolerance",
        "test_panel_shows_session_laser_values_back_in_widgets_without_drift",
    },
    AC17: {
        "test_mask_tab_is_a_session_panel_with_injected_loader",
        "test_mask_tab_open_button_loads_the_chosen_file_and_previews_it",
    },
}
DATA = ["tests/data/glass_fixture.json", "tests/data/nominal_values.csv", "tests/data/zmx/MANIFEST.csv"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lockmod = _load("make_physics_lock")
wavemod = _load("check_wave_diff")
COMMITTED = json.loads(LOCK_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def lock():
    return copy.deepcopy(COMMITTED)


@pytest.fixture
def tree(tmp_path):
    """A copy of every file the lock looks at, for a test to damage."""
    for rel in [*COMMITTED["files"], *COMMITTED["nodes"], *COMMITTED["data"], COMMITTED["toml"]["file"]]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    return tmp_path


def read(tree: Path, rel: str) -> str:
    return (tree / rel).read_text(encoding="utf-8")


def write(tree: Path, rel: str, text: str) -> None:
    (tree / rel).write_text(text, encoding="utf-8", newline="\n")


def edit_node(tree: Path, label: str, change, path: str = AC7) -> None:
    """Apply ``change(segment) -> segment`` to the source lines of one top-level node of an AC file."""
    text = read(tree, path)
    node = next(n for n in lockmod.top_level_nodes(text) if n.label == label)
    lines = text.split("\n")
    segment = "\n".join(lines[node.start - 1 : node.end])
    changed = change(segment)
    assert changed != segment
    lines[node.start - 1 : node.end] = changed.split("\n")
    write(tree, path, "\n".join(lines))


def physics_test(path: str) -> str:
    """Label of the first enforced (non-GUI) test function of the file that contains an assert."""
    text = (ROOT / path).read_text(encoding="utf-8")
    lines = text.split("\n")
    for node in lockmod.top_level_nodes(text):
        if node.label.startswith("test_") and not node.gui and "assert " in "\n".join(lines[node.start - 1 : node.end]):
            return node.label
    raise AssertionError(f"{path} has no enforced test with an assert")


def set_key(text: str, table: str, key: str, literal: str) -> str:
    """Rewrite ``key = <literal>`` inside ``[table]`` of the TOML text, keeping the trailing comment."""
    start = text.index(f"\n[{table}]\n") + 1
    end = text.find("\n[", start + 1)
    end = len(text) if end < 0 else end
    body, hits = re.subn(rf"(?m)^({re.escape(key)}\s*=\s*)[^#\n]*", rf"\g<1>{literal} ", text[start:end], count=1)
    assert hits == 1, f"[{table}] has no line for {key}"
    return text[:start] + body + text[end:]


def toml_text(data: dict, *, int_floats: bool = False) -> str:
    """Another TOML writer than the file's own: reversed key order, repr() floats, no comments, spacing of its own."""

    def key(k: str) -> str:
        return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k, ensure_ascii=False)

    def val(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float):
            return str(int(v)) if int_floats and v.is_integer() and abs(v) < 2**53 else repr(v)
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False)
        return "[" + ",".join(val(x) for x in v) + "]"

    sections: list[str] = []

    def emit(table: dict, path: list[str]) -> None:
        scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
        if scalars or not path:
            head = [f"[{'.'.join(key(p) for p in path)}]"] if path else []
            sections.append("\n".join([*head, *(f"{key(k)}={val(scalars[k])}" for k in sorted(scalars, reverse=True))]))
        for k in sorted(k for k, v in table.items() if isinstance(v, dict)):
            emit(table[k], [*path, k])

    emit(data, [])
    return "# rewritten by the test\n\n" + "\n\n\n".join(s for s in sections if s) + "\n"


def get_leaf(data: dict, key: str):
    for part in key.split("."):
        data = data[part]
    return data


def set_leaf(data: dict, key: str, value) -> None:
    *parents, last = key.split(".")
    for part in parents:
        data = data[part]
    data[last] = value


def perturbations(value):
    """(size, changed value): floats by 1 ulp, 1e-9 relative and x10; the rest by their smallest step.

    Numbers also become their own text, strings also change case and gain a trailing space, lists also reverse: a
    hash that is blind to type, case, whitespace or order would let those through.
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


# --------------------------------------------------------------------------- the lock holds today


def test_lock_holds_on_the_working_tree(lock):
    assert lockmod.check_lock(lock, ROOT) == []


def test_lock_covers_each_ac_from_2_to_17_once_and_the_locked_tables():
    paths = [*COMMITTED["files"], *COMMITTED["nodes"]]
    numbers = sorted(int(re.fullmatch(r"tests/ac/test_ac(\d\d)_.+\.py", p).group(1)) for p in paths)
    assert numbers == list(range(2, 18))
    assert list(COMMITTED["nodes"]) == sorted(GUI_PARTS)
    assert list(COMMITTED["data"]) == DATA
    assert COMMITTED["toml"]["scope"] == [
        *(f"ac{n:02d}" for n in range(2, 18)),
        "ac22.tol_rel",
        "operator",
        "decisions",
    ]
    values = COMMITTED["toml"]["values"]
    for table in COMMITTED["toml"]["scope"]:
        assert any(k == table or k.startswith(table + ".") for k in values), f"nothing locked under {table}"
    assert "ac22.tol_rel" in values and not [k for k in values if k.startswith("ac22.") and k != "ac22.tol_rel"]
    assert not [
        k for k in values if k.split(".")[0] in {"ac01", "ac18", "ac19", "ac20", "ac21", "ac23", "perf", "_open"}
    ]
    assert COMMITTED["exceptions"] == [] or all(
        e["kind"] == "gui" and e["reason"].strip() for e in COMMITTED["exceptions"]
    )


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_gui_part_is_exactly_the_expected_nodes_and_the_physics_tests_are_enforced(path):
    entry = COMMITTED["nodes"][path]
    assert set(entry["gui_excluded"]) == GUI_PARTS[path]
    assert not GUI_PARTS[path] & set(entry["hashes"])
    assert len([label for label in entry["hashes"] if label.startswith("test_")]) >= 10


def test_ac7_enforces_its_oracle_and_constants():
    enforced = set(COMMITTED["nodes"][AC7]["hashes"])
    assert {
        "test_ray_vertices_lie_on_surface_sag",
        "assign:TOL_SAG",
        "assign:TOL_ORACLE_MM",
        "_sag",
        "stmt:With",
    } <= enforced


def test_committed_lock_is_what_the_generator_builds_from_tag_v1_1():
    built = lockmod.build_lock(ROOT, "v1.1")
    committed = {k: v for k, v in COMMITTED.items() if k != "exceptions"}
    assert built.pop("exceptions") == []
    assert built == committed
    assert LOCK_PATH.read_text(encoding="utf-8") == lockmod.render(COMMITTED), (
        "lock file is not in the generator's layout"
    )


def test_tag_v1_1_still_points_at_the_locked_commit():
    commit = lockmod.git(ROOT, "rev-parse", "--verify", "v1.1^{commit}").decode().strip()
    assert commit == COMMITTED["base"]["commit"] and COMMITTED["base"]["tag"] == "v1.1"


def test_lock_is_built_from_the_tag_not_the_working_tree(tmp_path):
    repo = tmp_path / "gen"
    node_hashed = {AC7, AC11, AC12, AC17}
    files = {f"tests/ac/test_ac{n:02d}_x.py": f"VALUE = {n}\n" for n in range(2, 18) if n not in (7, 11, 12, 17)}
    files.update(
        {
            path: "TOL = 1\n\n\ndef test_a():\n    assert TOL\n\n\ndef test_view(qtbot):\n    pass\n"
            for path in node_hashed
        }
    )
    files["tests/ac/test_ac21_cov.py"] = "OUT_OF_RANGE = 1\n"
    files[lockmod.TOML_PATH] = "[ac05]\ntol = 1e-6\n\n[ac18]\nmax = 1.0\n"
    files.update({path: f"first,second\r\n{path},1\r\n" for path in DATA})
    _make_repo(repo, files)
    for rel in ("tests/ac/test_ac05_x.py", *node_hashed, lockmod.TOML_PATH, *DATA):
        (repo / rel).write_text("# damaged after the tag\n", encoding="utf-8")
    built = lockmod.build_lock(repo, "v1.1")
    assert built["files"]["tests/ac/test_ac05_x.py"] == hashlib.sha256(b"VALUE = 5\n").hexdigest()
    assert not {"tests/ac/test_ac21_cov.py", *node_hashed} & set(built["files"])
    assert set(built["nodes"]) == node_hashed
    for entry in built["nodes"].values():
        assert entry["hashes"]["test_a"] == hashlib.sha256(b"def test_a():\n    assert TOL").hexdigest()
        assert entry["gui_excluded"] == ["test_view"]
    assert built["toml"]["values"] == {"ac05.tol": lockmod.value_hash(1e-6)}
    for path, digest in built["data"].items():  # the CRLF in the tag is folded; the damaged working copy is not read
        assert digest == hashlib.sha256(f"first,second\n{path},1\n".encode()).hexdigest()
    assert built["base"]["commit"] == lockmod.git(repo, "rev-parse", "HEAD").decode().strip()
    (repo / "tests/ac/test_ac09_x.py").unlink()
    _git(repo, "commit", "-aqm", "drop AC-9")
    _git(repo, "tag", "v-drop")
    with pytest.raises(ValueError, match=r"AC-\[9\]"):
        lockmod.build_lock(repo, "v-drop")


def test_cli_write_reproduces_the_lock_keeps_exceptions_and_check_reports_drift(tmp_path, tree, capsys):
    out = tmp_path / "lock.json"
    assert lockmod.main(["--write", "--lock", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == lockmod.render({**COMMITTED, "exceptions": []})
    exception = {"kind": "gui", "target": f"node:{AC12}::_new_panel", "reason": "GUI: 소스 패널을 옮겼다"}
    out.write_text(lockmod.render({**COMMITTED, "exceptions": [exception]}), encoding="utf-8")
    assert lockmod.main(["--write", "--lock", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["exceptions"] == [exception]
    assert lockmod.main(["--check", "--lock", str(LOCK_PATH), "--root", str(tree)]) == 0
    write(tree, "tests/ac/test_ac10_energy.py", "# gone\n")
    capsys.readouterr()
    assert lockmod.main(["--check", "--lock", str(LOCK_PATH), "--root", str(tree)]) == 1
    captured = capsys.readouterr()
    assert "test_ac10_energy.py: changed" in captured.err and "BROKEN" in captured.out


def test_cli_without_a_lock_or_with_an_unknown_rev_fails(tmp_path):
    assert lockmod.main(["--check", "--lock", str(tmp_path / "none.json")]) == 1
    assert lockmod.main(["--write", "--lock", str(tmp_path / "x.json"), "--rev", "no-such-tag"]) == 2
    assert not (tmp_path / "x.json").exists()
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert lockmod.main(["--check", "--lock", str(tmp_path / "bad.json")]) == 2


# --------------------------------------------------------------------------- tolerance


def test_every_locked_toml_value_is_enforced(lock):
    """Small (1 ulp), mid (1e-9 relative) and large (x10) change of each float; the other types by one step."""
    data = tomllib.loads((ROOT / lock["toml"]["file"]).read_text(encoding="utf-8"))
    assert lockmod.toml_problems(lock, data) == []
    tried, missed = 0, []
    for key in lock["toml"]["values"]:
        original = get_leaf(data, key)
        for size, changed in perturbations(original):
            set_leaf(data, key, changed)
            if lockmod.toml_problems(lock, data) != [f"toml {key}: changed"]:
                missed.append(f"{key} ({size})")
            set_leaf(data, key, original)
            tried += 1
    assert tried >= 2 * len(lock["toml"]["values"]), "the loop did not try every key"
    assert missed == []


@pytest.mark.parametrize(
    ("table", "key", "literal"),
    [
        ("ac08", "tol_rel", "0.05"),
        ("ac11", "tol_rel_wave_focus_pm_zR", "0.05"),
        ("ac09.physics", "tol_rel", "0.01"),
        ("ac17", "tol_amplitude", "1e-3"),
        ("ac22", "tol_rel", "1e-6"),
        ("operator.a2_vs_traced", "tol_rms_waves", "0.1"),
        ("decisions.parabasal", "max_symplectic_norm", "1e-6"),
    ],
)
def test_changed_tolerance_in_the_toml_file_fails(tree, table, key, literal):
    path = lockmod.TOML_PATH
    write(tree, path, set_key(read(tree, path), table, key, literal))
    assert lockmod.check_lock(COMMITTED, tree) == [f"toml {table}.{key}: changed"]


def test_removed_or_added_key_in_a_locked_table_fails(tree):
    path = lockmod.TOML_PATH
    text = read(tree, path)
    write(tree, path, text.replace("tol_amplitude = 1e-6", "", 1))
    assert lockmod.check_lock(COMMITTED, tree) == ["toml ac17.tol_amplitude: removed"]
    write(tree, path, text.replace("[ac17]\n", "[ac17]\ntol_extra = 1.0\n", 1))
    assert lockmod.check_lock(COMMITTED, tree) == ["toml ac17.tol_extra: added to a locked table"]
    write(tree, path, text.replace("\n[ac12.gui_laser]\n", "\n[ac12.gui_extra]\nx = 1\n\n[ac12.gui_laser]\n", 1))
    assert lockmod.check_lock(COMMITTED, tree) == ["toml ac12.gui_extra.x: added to a locked table"]


def test_formatting_only_toml_changes_do_not_fail(tree):
    path = lockmod.TOML_PATH
    original = read(tree, path)
    parsed = tomllib.loads(original)
    spelled = [toml_text(parsed), toml_text(parsed, int_floats=True)]
    assert spelled[0] != spelled[1], "the int/float spelling must differ between the two rewrites"
    for rewritten in spelled:
        assert lockmod.value_hash(tomllib.loads(rewritten)) == lockmod.value_hash(parsed), (
            "the rewrite lost information"
        )
        assert rewritten != original and "# rewritten by the test" in rewritten
        write(tree, path, rewritten)
        assert lockmod.check_lock(COMMITTED, tree) == []
    edited = original
    for table, key, literal in [
        ("ac04", "tol_abs_index", "0.00001"),  # 1e-5
        ("ac05", "shift_at_30deg_mm", "1.976210"),  # 1.97621
        ("ac05", "plate_thickness_mm", "10"),  # 10.0
        ("ac08", "tol_rel", "2e-2"),  # 0.02
        ("operator", "newton_tol_mm", "1.0E-9"),  # 1e-9
        ("decisions.parabasal", "eps_position_mm", "0.001"),  # 1e-3
    ]:
        before = edited
        edited = set_key(edited, table, key, literal)
        assert edited != before, f"[{table}] {key} was already spelled {literal}"
    edited = "# a new banner\n\n" + edited.replace("\n[ac14]\n", "\n\n\n[ac14]   # trailing note\n", 1) + "\n\n"
    write(tree, path, edited)
    assert lockmod.check_lock(COMMITTED, tree) == []


def test_tables_outside_the_lock_may_change(tree):
    path = lockmod.TOML_PATH
    text = read(tree, path)
    text = set_key(text, "ac18", "max_p95_s", "0.5")
    text = set_key(text, "ac21", "ac_last", "63")
    text = set_key(text, "ac22", "default_lambda_um", "0.55")
    text = set_key(text, "perf", "gsm_m2", "2.0")
    text = set_key(text, "ac23", "cursor_s_mm", "31.0")
    write(tree, path, text + "\n[ac24]\nsource = 'a later AC'\ntol_rel = 0.5\n")
    assert lockmod.check_lock(COMMITTED, tree) == []


def test_line_endings_do_not_matter(tree):
    """Every locked file as LF only, then as CRLF only: a checkout's line endings are not a change."""
    paths = [*COMMITTED["files"], *COMMITTED["nodes"], *COMMITTED["data"], COMMITTED["toml"]["file"]]
    for to_crlf in (False, True):
        for rel in paths:
            lf = (tree / rel).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            assert b"\n" in lf
            (tree / rel).write_bytes(lf.replace(b"\n", b"\r\n") if to_crlf else lf)
        assert lockmod.check_lock(COMMITTED, tree) == [], "CRLF" if to_crlf else "LF"


# --------------------------------------------------------------------------- AC body


@pytest.mark.parametrize("rel", sorted(COMMITTED["files"]))
def test_changed_body_of_a_whole_file_ac_test_fails(tree, rel):
    text = read(tree, rel)
    assert "assert " in text
    write(tree, rel, text.replace("assert ", "assert True or ", 1))
    assert lockmod.check_lock(COMMITTED, tree) == [f"{rel}: changed"]
    write(tree, rel, text + "\n# a comment is a change too\n")
    assert lockmod.check_lock(COMMITTED, tree) == [f"{rel}: changed"]


def test_missing_ac_test_fails(tree):
    (tree / WHOLE_FILE).unlink()
    assert lockmod.check_lock(COMMITTED, tree) == [f"{WHOLE_FILE}: missing"]


def flip_first_sha256(raw: bytes) -> bytes:
    """The last hex digit of the first 64-digit hash in the file."""
    found = re.search(rb"\b[0-9a-f]{64}\b", raw)
    assert found is not None
    flipped = b"1" if raw[found.end() - 1 : found.end()] == b"0" else b"0"
    return raw[: found.end() - 1] + flipped + raw[found.end() :]


# The data behind the physics ACs: one planted change each, the kind that no other test would notice.
PLANTED = {
    # LA1131's nominal EFL moved by 0.1 mm (AC-6 compares the lens against this row)
    "tests/data/nominal_values.csv": lambda raw: raw.replace(b",efl,49.8,", b",efl,49.9,", 1),
    # N-BK7 Sellmeier B1 changed in the 8th digit: an index shift of about 1e-8, far below the AC-4 tolerance of 1e-5
    "tests/data/glass_fixture.json": lambda raw: raw.replace(b"1.03961212", b"1.03961213", 1),
    # one hex digit of the first recorded fixture hash, which would hide a changed ZMX fixture
    "tests/data/zmx/MANIFEST.csv": flip_first_sha256,
}


@pytest.mark.parametrize("rel", DATA)
def test_planted_change_in_a_data_file_fails(tree, rel):
    raw = (tree / rel).read_bytes()
    planted = PLANTED[rel](raw)
    assert planted != raw and len(planted) == len(raw)
    (tree / rel).write_bytes(planted)
    assert lockmod.check_lock(COMMITTED, tree) == [f"{rel}: changed"]
    (tree / rel).unlink()
    assert lockmod.check_lock(COMMITTED, tree) == [f"{rel}: missing"]


def test_missing_or_unparsable_inputs_fail(tree):
    toml_path = lockmod.TOML_PATH
    original = read(tree, toml_path)
    (tree / toml_path).unlink()
    assert lockmod.check_lock(COMMITTED, tree) == [f"{toml_path}: missing"]
    write(tree, toml_path, "[ac08\ntol_rel = 0.02\n")
    problems = lockmod.check_lock(COMMITTED, tree)
    assert len(problems) == 1 and problems[0].startswith(f"{toml_path}: does not parse"), problems
    write(tree, toml_path, original)
    source = read(tree, AC7)
    (tree / AC7).unlink()
    assert lockmod.check_lock(COMMITTED, tree) == [f"{AC7}: missing"]
    write(tree, AC7, source + "\ndef broken(:\n")
    problems = lockmod.check_lock(COMMITTED, tree)
    assert len(problems) == 1 and problems[0].startswith(f"{AC7}: does not parse"), problems


def test_a_lock_that_is_empty_or_malformed_is_reported_not_trusted(tree, lock):
    sections = ("base", "files", "nodes", "toml", "data")
    assert lockmod.check_lock({}, tree) == [
        *(f"lock: no '{k}' section" for k in sections),
        "lock: schema None, expected 1",
    ]
    assert lockmod.check_lock({**lock, "schema": 2}, tree) == ["lock: schema 2, expected 1"]
    assert lockmod.check_lock({**lock, "files": {}, "nodes": {}}, tree) == ["lock: no AC test is locked"]
    assert lockmod.check_lock({**lock, "toml": {**lock["toml"], "values": {}}}, tree) == ["lock: no constant is locked"]
    assert lockmod.check_lock({**lock, "data": {}}, tree) == ["lock: no data file is locked"]


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_changed_physics_test_of_a_node_hashed_file_fails(tree, path):
    label = physics_test(path)
    edit_node(tree, label, lambda s: s.replace("assert ", "assert True or ", 1), path)
    assert lockmod.check_lock(COMMITTED, tree) == [f"{path}::{label}: changed"]


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_removed_physics_test_of_a_node_hashed_file_fails(tree, path):
    label = physics_test(path)
    text = read(tree, path)
    node = next(n for n in lockmod.top_level_nodes(text) if n.label == label)
    lines = text.split("\n")
    write(tree, path, "\n".join(lines[: node.start - 1] + lines[node.end :]))
    assert lockmod.check_lock(COMMITTED, tree) == [f"{path}::{label}: removed"]


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_gui_part_of_a_node_hashed_file_may_change(tree, path):
    for label in sorted(GUI_PARTS[path]):
        edit_node(tree, label, lambda s: s.partition("\n")[0] + "  # reworked\n" + s.partition("\n")[2], path)
    assert lockmod.check_lock(COMMITTED, tree) == []


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_new_assignment_that_shadows_a_constant_fails(tree, path):
    labels = COMMITTED["nodes"][path]["hashes"]
    name = next(m.group(1) for m in map(re.compile(r"assign:(?!pytestmark)([A-Za-z_]\w*)").fullmatch, labels) if m)
    write(tree, path, read(tree, path) + f"\n{name} = 1.0\n")
    assert lockmod.check_lock(COMMITTED, tree) == [
        f"{path}::assign:{name}#2: new non-GUI node that the lock does not have"
    ]


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_new_non_gui_test_fails_but_a_new_gui_test_does_not(tree, path):
    plain = "\n\ndef test_extra():\n    assert True\n"
    write(tree, path, read(tree, path) + plain)
    assert lockmod.check_lock(COMMITTED, tree) == [f"{path}::test_extra: new non-GUI node that the lock does not have"]
    gui = "\n\ndef test_extra_view(qtbot):\n    assert True\n\n\ndef test_extra_lazy():\n    import pygfx\n    assert pygfx\n"
    write(tree, path, read(tree, path).replace(plain, "") + gui)
    assert lockmod.check_lock(COMMITTED, tree) == []


@pytest.mark.parametrize(
    ("label", "old", "new"),
    [
        ("assign:TOL_ORACLE_MM", "1e-6", "1e-3"),
        ("assign:FAN_FILL", "0.8", "0.5"),
        ("assign:SINGLETS", '["LA1131", "AL100200G"]', '["LA1131"]'),
        ("assign:SAG_SYSTEMS", '["LA1131", "AL100200G", *FOLDED]', '["LA1131"]'),
        ("assign:pytestmark", 'pytest.mark.ac("AC-7")', 'pytest.mark.ac("AC-8")'),
    ],
)
def test_changed_ac7_constant_fails(tree, label, old, new):
    edit_node(tree, label, lambda s: s.replace(old, new))
    assert lockmod.check_lock(COMMITTED, tree) == [f"{AC7}::{label}: changed"]


def test_changed_ac7_parametrization_decorator_fails(tree):
    label = "test_ray_vertices_lie_on_surface_sag"
    edit_node(tree, label, lambda s: s.replace('["meridional", "full"]', '["meridional"]'))
    assert lockmod.check_lock(COMMITTED, tree) == [f"{AC7}::{label}: changed"]


def test_changed_ac7_import_fails(tree):
    old = "from optray.contracts.engine_api import ENTRYPOINTS"
    write(tree, AC7, read(tree, AC7).replace(old, "from tests.fake_api import ENTRYPOINTS", 1))
    assert set(lockmod.check_lock(COMMITTED, tree)) == {
        f"{AC7}::import:{old}: removed",
        f"{AC7}::import:from tests.fake_api import ENTRYPOINTS: new non-GUI node that the lock does not have",
    }


def test_renamed_ac7_function_fails(tree):
    text = read(tree, AC7)
    node = next(n for n in lockmod.top_level_nodes(text) if n.label == "test_unknown_fan_is_rejected")
    lines = text.split("\n")
    write(tree, AC7, "\n".join(lines[: node.start - 1] + lines[node.end :]))
    assert lockmod.check_lock(COMMITTED, tree) == [f"{AC7}::test_unknown_fan_is_rejected: removed"]
    write(tree, AC7, text.replace("def test_unknown_fan_is_rejected", "def test_unknown_fan_is_fine"))
    assert sorted(lockmod.check_lock(COMMITTED, tree)) == [
        f"{AC7}::test_unknown_fan_is_fine: new non-GUI node that the lock does not have",
        f"{AC7}::test_unknown_fan_is_rejected: removed",
    ]


def test_ac7_gui_part_comments_and_docstring_may_change(tree):
    edit_node(tree, "_grab_gray", lambda s: s.replace("astype(float)", "astype(np.float32)"))
    label = "test_rendered_surf1_outline_matches_view_transform_within_one_pixel"
    edit_node(tree, label, lambda s: s.replace("TOL_PX", "2 * TOL_PX"))
    text = read(tree, AC7).replace('"""AC-7 side view:', '"""AC-7 side view (reworded):', 1)
    text = text.replace("# --- (1) vertices on the sag", "# a new remark\n\n\n# --- (1) vertices on the sag", 1)
    write(tree, AC7, text)
    assert lockmod.check_lock(COMMITTED, tree) == []


@pytest.mark.parametrize(
    ("source", "gui"),
    [
        ("def f():\n    from PySide6 import QtGui\n", True),
        ("def f():\n    import pyqtgraph as pg\n", True),
        ("from optray.gui.main import App\n", True),
        ("import pygfx\n", True),
        ("def f(qtbot): ...\n", True),
        ("def f(*, qapp): ...\n", True),
        ("import pytest\n@pytest.mark.gui\ndef f(): ...\n", True),
        ("import pytest\n@pytest.mark.gui()\ndef f(): ...\n", True),
        ("class T:\n    def test_a(self, qtbot): ...\n", True),
        ("def f():\n    from optray.guilike import x\n", False),
        ("def f():\n    import numpy as np\n", False),
        ("import pytest\n@pytest.mark.ac('AC-7')\ndef f(session): ...\n", False),
    ],
)
def test_gui_classification(source, gui):
    assert lockmod.top_level_nodes(source)[-1].gui is gui


def test_node_labels_spans_and_line_endings():
    decorated = '@pytest.mark.parametrize("a", [1])\n@pytest.mark.ac("AC-7")\ndef f(a):\n    return a'
    source = f'"""doc"""\nimport pytest\nX = 1\nX = 2\n\n\n{decorated}\n\n\nwith open("x") as fh:\n    pass\n'
    nodes = lockmod.top_level_nodes(source)
    assert [n.label for n in nodes] == ["import:import pytest", "assign:X", "assign:X#2", "f", "stmt:With"]
    assert (nodes[3].start, nodes[3].end) == (7, 10)
    assert nodes[3].sha256 == hashlib.sha256(decorated.encode()).hexdigest()
    assert lockmod.top_level_nodes(source.replace("\n", "\r\n")) == nodes


# --------------------------------------------------------------------------- GUI exceptions


def _exception(target: str, reason: str = "GUI: the panel was rebuilt on pygfx") -> dict:
    return {"kind": "gui", "target": target, "reason": reason}


def test_gui_exception_lets_exactly_its_target_through(tree, lock):
    write(tree, WHOLE_FILE, read(tree, WHOLE_FILE) + "\n# GUI rework\n")
    write(tree, OTHER_WHOLE_FILE, read(tree, OTHER_WHOLE_FILE) + "\n# GUI rework\n")
    # _new_panel builds the source panel, but the GUI rule cannot see that: it is the kind of node an exception is for
    edit_node(
        tree, "_new_panel", lambda s: s.replace("panel.set_session(session)", "panel.set_session(session)  # x"), AC12
    )
    edit_node(tree, "_sag", lambda s: s.replace("COORDBRK", "COORDBRK2"))
    edit_node(tree, "test_unknown_fan_is_rejected", lambda s: s.replace("spiral", "swirl"))
    write(tree, AC7, read(tree, AC7) + "\nEXTRA = 1\n")
    write(tree, lockmod.TOML_PATH, set_key(read(tree, lockmod.TOML_PATH), "ac07", "tol_render_surf1_px", "2.0"))
    write(tree, lockmod.TOML_PATH, set_key(read(tree, lockmod.TOML_PATH), "ac08", "tol_rel", "0.5"))
    every_problem = {
        f"{WHOLE_FILE}: changed",
        f"{OTHER_WHOLE_FILE}: changed",
        f"{AC12}::_new_panel: changed",
        f"{AC7}::_sag: changed",
        f"{AC7}::test_unknown_fan_is_rejected: changed",
        f"{AC7}::assign:EXTRA: new non-GUI node that the lock does not have",
        "toml ac07.tol_render_surf1_px: changed",
        "toml ac08.tol_rel: changed",
    }
    assert set(lockmod.check_lock(lock, tree)) == every_problem
    waivers = {
        f"file:{WHOLE_FILE}": f"{WHOLE_FILE}: changed",
        f"node:{AC12}::_new_panel": f"{AC12}::_new_panel: changed",
        f"node:{AC7}::assign:EXTRA": f"{AC7}::assign:EXTRA: new non-GUI node that the lock does not have",
        "toml:ac07.tol_render_surf1_px": "toml ac07.tol_render_surf1_px: changed",
    }
    for target, problem in waivers.items():
        lock["exceptions"] = [_exception(target)]
        assert set(lockmod.check_lock(lock, tree)) == every_problem - {problem}, target
    lock["exceptions"] = [_exception(t) for t in waivers]
    assert set(lockmod.check_lock(lock, tree)) == {
        f"{OTHER_WHOLE_FILE}: changed",
        f"{AC7}::_sag: changed",
        f"{AC7}::test_unknown_fan_is_rejected: changed",
        "toml ac08.tol_rel: changed",
    }


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"kind": "gui", "target": f"file:{WHOLE_FILE}", "reason": ""}, "empty reason"),
        ({"kind": "gui", "target": f"file:{WHOLE_FILE}", "reason": "   \n"}, "empty reason"),
        ({"kind": "gui", "target": f"file:{WHOLE_FILE}"}, "exactly the keys"),
        ({"kind": "gui", "target": f"file:{WHOLE_FILE}", "reason": "r", "extra": 1}, "exactly the keys"),
        ({"kind": "physics", "target": f"file:{WHOLE_FILE}", "reason": "user decision"}, "only 'gui'"),
        ({"kind": "gui", "target": WHOLE_FILE, "reason": "GUI"}, "must start with"),
        ({"kind": "gui", "target": "file:tests/ac/test_ac99_none.py", "reason": "GUI"}, "not a locked file"),
        ({"kind": "gui", "target": f"file:{AC7}", "reason": "GUI"}, "not a locked file"),
        ({"kind": "gui", "target": f"file:{AC12}", "reason": "GUI"}, "not a locked file"),
        ({"kind": "gui", "target": f"node:{WHOLE_FILE}::f", "reason": "GUI"}, "not in a node-hashed"),
        ({"kind": "gui", "target": "toml:ac18.n", "reason": "GUI"}, "outside the locked tables"),
        ({"kind": "gui", "target": "toml:ac22.default_lambda_um", "reason": "GUI"}, "outside the locked tables"),
        ("a bare string", "exactly the keys"),
    ],
)
def test_malformed_exceptions_are_rejected_and_waive_nothing(tree, lock, entry, message):
    write(tree, WHOLE_FILE, read(tree, WHOLE_FILE) + "\n# GUI rework\n")
    lock["exceptions"] = [entry]
    problems = lockmod.check_lock(lock, tree)
    assert len(problems) == 1 and problems[0].startswith("lock: exception #0") and message in problems[0], problems
    assert lockmod.check_lock({**lock, "exceptions": []}, tree) == [f"{WHOLE_FILE}: changed"]


@pytest.mark.parametrize("path", sorted(GUI_PARTS))
def test_no_exception_can_waive_a_physics_test(tree, lock, path):
    label = physics_test(path)
    edit_node(tree, label, lambda s: s.replace("assert ", "assert True or ", 1), path)
    lock["exceptions"] = [_exception(f"node:{path}::{label}")]
    problems = lockmod.check_lock(lock, tree)
    assert len(problems) == 1 and "is a physics test" in problems[0], problems
    assert lockmod.check_lock({**lock, "exceptions": []}, tree) == [f"{path}::{label}: changed"]


def test_exception_may_name_a_new_unlocked_test_but_not_a_locked_one(tree, lock):
    write(tree, AC12, read(tree, AC12) + "\n\ndef test_new_panel_layout():\n    assert True\n")
    problem = f"{AC12}::test_new_panel_layout: new non-GUI node that the lock does not have"
    assert lockmod.check_lock(lock, tree) == [problem]
    lock["exceptions"] = [_exception(f"node:{AC12}::test_new_panel_layout")]
    assert lockmod.check_lock(lock, tree) == []


def test_unused_valid_exception_changes_nothing(tree, lock):
    lock["exceptions"] = [_exception("toml:ac07.tol_render_surf1_px")]
    assert lockmod.check_lock(lock, tree) == []


# --------------------------------------------------------------------------- wave diff


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-c", "user.name=lock-test", "-c", "user.email=lock-test@example.invalid"]
    cmd += ["-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args]
    done = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return done.stdout


def _make_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True)
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "v1.1")
    _git(repo, "tag", "-a", "v1.1", "-m", "v1.1")


PROOF = "tests/unit/wave/test_bits.py::test_v11_bits"
WATCHED_FILES = ["src/optray/wave/a.py", "src/optray/wave/sub/deep.py", "src/optray/optics/b.py"]


@pytest.fixture(scope="module")
def base_repo(tmp_path_factory):
    repo = tmp_path_factory.mktemp("wave") / "repo"
    _make_repo(
        repo,
        {
            "src/optray/wave/a.py": "A = 1\n",
            "src/optray/wave/sub/deep.py": "DEEP = 1\n",
            "src/optray/optics/b.py": "B = 1\n",
            "src/optray/trace/c.py": "C = 1\n",
            "tests/unit/wave/test_bits.py": "def test_v11_bits():\n    pass\n\n\ndef test_param(x):\n    pass\n\n\n"
            "class TestBits:\n    def test_method(self):\n        pass\n",
        },
    )
    return repo


@pytest.fixture
def repo(base_repo, tmp_path):
    target = tmp_path / "repo"
    shutil.copytree(base_repo, target)
    return target


@pytest.fixture
def handoffs(kor_tmp_path):
    return kor_tmp_path


def rationale(handoffs: Path, gate: int, entries: dict[str, tuple[str, list[str]]]) -> Path:
    lines = [f"# Wave diff rationale, gate {gate}", "", "한글로 쓴 설명도 읽는다.", ""]
    for path, (reason, proofs) in entries.items():
        lines += [f"## `{path}`", f"- reason: {reason}", *(f"- proof: {p}" for p in proofs), ""]
    out = handoffs / f"wave-diff-g{gate}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def check(repo: Path, handoffs: Path, gate: int = 3):
    return wavemod.check(repo, "v1.1", gate, handoffs)


def touch(repo: Path, rel: str) -> None:
    (repo / rel).write_text("CHANGED = 2\n", encoding="utf-8", newline="\n")


def test_unchanged_tree_passes_without_a_rationale(repo, handoffs):
    assert check(repo, handoffs) == ({}, [], [])


@pytest.mark.parametrize("rel", WATCHED_FILES)
def test_unexplained_modification_fails(repo, handoffs, rel, capsys):
    touch(repo, rel)
    changed, problems, missing = check(repo, handoffs)
    assert changed == {rel: "M"} and missing == [rel]
    assert len(problems) == 1 and "wave-diff-g3.md: missing" in problems[0]
    args = ["--repo", str(repo), "--handoffs", str(handoffs), "--gate", "3"]
    assert wavemod.main(args) == 1
    captured = capsys.readouterr()
    assert f"M {rel}" in captured.out and f"## `{rel}`" in captured.err and "NOT explained" in captured.out


def test_rationale_for_another_file_does_not_cover_the_change(repo, handoffs):
    touch(repo, "src/optray/wave/a.py")
    rationale(handoffs, 3, {"src/optray/optics/b.py": ("not this one", [PROOF])})
    changed, problems, missing = check(repo, handoffs)
    assert changed == {"src/optray/wave/a.py": "M"} and missing == ["src/optray/wave/a.py"]
    assert problems == ["src/optray/wave/a.py: no entry in wave-diff-g3.md"]


def test_complete_rationale_passes(repo, handoffs):
    for rel in WATCHED_FILES:
        touch(repo, rel)
    entries = {
        "src/optray/wave/a.py": ("회절 구간의 위상 부호를 고쳤다", [PROOF]),
        "src/optray/wave/sub/deep.py": ("reason two", ["tests/unit/wave/test_bits.py::test_param[0.5-x]", PROOF]),
        "src/optray/optics/b.py": ("reason three", ["tests/unit/wave/test_bits.py::TestBits::test_method"]),
        "src/optray/wave/unchanged.py": ("an entry for a file that did not change is harmless", [PROOF]),
    }
    rationale(handoffs, 3, entries)
    changed, problems, missing = check(repo, handoffs)
    assert sorted(changed) == sorted(WATCHED_FILES) and problems == [] and missing == []


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (("", [PROOF]), "no 'reason:'"),
        (("why", []), "no 'proof:'"),
        (("why", ["tests/unit/wave/test_bits.py"]), "must look like"),
        (("why", ["src/optray/wave/a.py::test_v11_bits"]), "must look like"),
        (("why", ["tests/unit/../../src/optray/wave/a.py::A"]), "must look like"),
        (("why", ["tests/unit/wave/test_nowhere.py::test_v11_bits"]), "no such test file"),
        (("why", ["tests/unit/wave/test_bits.py::test_not_defined"]), "defines no function test_not_defined"),
        (("why", [PROOF, "tests/unit/wave/test_bits.py::test_gone[1]"]), "defines no function test_gone"),
    ],
)
def test_incomplete_entry_fails(repo, handoffs, entry, message):
    touch(repo, "src/optray/wave/a.py")
    rationale(handoffs, 3, {"src/optray/wave/a.py": entry})
    changed, problems, missing = check(repo, handoffs)
    assert changed == {"src/optray/wave/a.py": "M"} and missing == []
    assert len(problems) == 1 and message in problems[0], problems


def test_added_staged_untracked_and_deleted_files_all_need_a_rationale(repo, handoffs):
    touch(repo, "src/optray/wave/new_untracked.py")
    touch(repo, "src/optray/optics/new_staged.py")
    _git(repo, "add", "src/optray/optics/new_staged.py")
    (repo / "src/optray/optics/b.py").unlink()
    touch(repo, "src/optray/wave/a.py")
    _git(repo, "mv", "src/optray/wave/sub/deep.py", "src/optray/wave/sub/moved.py")
    want = {
        "src/optray/wave/new_untracked.py": "A",
        "src/optray/optics/new_staged.py": "A",
        "src/optray/optics/b.py": "D",
        "src/optray/wave/a.py": "M",
        "src/optray/wave/sub/deep.py": "D",
        "src/optray/wave/sub/moved.py": "A",
    }
    changed, problems, missing = check(repo, handoffs)
    assert changed == dict(sorted(want.items())) and sorted(missing) == sorted(want)
    rationale(handoffs, 3, {p: ("why", [PROOF]) for p in want})
    assert check(repo, handoffs)[1:] == ([], [])


def test_changes_outside_the_watched_folders_are_ignored(repo, handoffs):
    touch(repo, "src/optray/trace/c.py")
    touch(repo, "tests/unit/wave/test_bits.py")
    (repo / "src/optray/waves").mkdir()  # shares the prefix "src/optray/wave" but is another folder
    touch(repo, "src/optray/waves/not_wave.py")
    (repo / "src/optray/wave/__pycache__").mkdir()
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    (repo / "src/optray/wave/__pycache__/a.cpython-312.pyc").write_bytes(b"\0")
    assert check(repo, handoffs) == ({}, [], [])


def test_rationale_of_another_gate_does_not_count(repo, handoffs):
    touch(repo, "src/optray/wave/a.py")
    rationale(handoffs, 2, {"src/optray/wave/a.py": ("why", [PROOF])})
    assert check(repo, handoffs, gate=3)[1] != []
    assert check(repo, handoffs, gate=2)[1] == []


def test_next_gate_follows_the_newest_bench_tag(repo):
    assert wavemod.next_gate(repo) == 0
    for tag in ("bench-g0", "bench-g1", "bench-g10", "bench-gx", "other-g99"):
        _git(repo, "tag", tag)
    assert wavemod.next_gate(repo) == 11


def test_rationale_saved_by_a_windows_editor_is_read(repo, handoffs):
    touch(repo, "src/optray/wave/a.py")
    text = f"## `src/optray/wave/a.py`\n- reason: 한글 사유\n- proof: {PROOF}\n"
    (handoffs / "wave-diff-g3.md").write_text(text, encoding="utf-8-sig", newline="\r\n")
    assert (handoffs / "wave-diff-g3.md").read_bytes().startswith(b"\xef\xbb\xbf## ")
    assert check(repo, handoffs)[1:] == ([], [])


def test_rationale_parser_takes_paths_in_any_spelling_and_ignores_prose():
    text = "\n".join(
        [
            "# A title with words",
            "reason: before any heading, not an entry",
            "## `.\\src\\optray\\wave\\a.py`",
            "Some prose. Reason: not a field because the line starts with prose",
            "Reason: Mixed case is fine",
            "* proof: `tests/x/test_y.py::test_z`",
            "- proof:",
            "- proof: tests/x/test_y.py::test_w",
            "### src/optray/optics/b.py",
        ]
    )
    entries, problems = wavemod.parse_rationale(text)
    assert problems == []
    assert entries == {
        "src/optray/wave/a.py": {
            "reason": "Mixed case is fine",
            "proofs": ["tests/x/test_y.py::test_z", "tests/x/test_y.py::test_w"],
        },
        "src/optray/optics/b.py": {"reason": "", "proofs": []},
    }


def test_duplicate_entries_are_rejected(repo, handoffs):
    touch(repo, "src/optray/wave/a.py")
    path = rationale(handoffs, 3, {"src/optray/wave/a.py": ("why", [PROOF])})
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    assert check(repo, handoffs)[1] == ["src/optray/wave/a.py: two entries in the rationale file"]


def test_default_handoffs_is_the_main_checkouts_even_from_a_linked_worktree(repo, tmp_path):
    expected = (repo / ".omc" / "handoffs").resolve()
    assert wavemod.default_handoffs(repo).resolve() == expected
    _git(repo, "worktree", "add", "-q", "-b", "lane/x", str(tmp_path / "lane"))
    assert wavemod.default_handoffs(tmp_path / "lane").resolve() == expected
    (repo / ".omc" / "handoffs").mkdir(parents=True)
    touch(tmp_path / "lane", "src/optray/optics/b.py")
    rationale(repo / ".omc" / "handoffs", 0, {"src/optray/optics/b.py": ("why", [PROOF])})
    assert wavemod.main(["--repo", str(tmp_path / "lane")]) == 0


def test_cli_exit_codes_and_running_as_a_program(repo, handoffs):
    base = ["--repo", str(repo), "--handoffs", str(handoffs), "--gate", "3"]
    assert wavemod.main(base) == 0
    assert wavemod.main([*base, "--base", "no-such-tag"]) == 2
    assert wavemod.main([*base[:-1], "three"]) == 2
    touch(repo, "src/optray/wave/a.py")
    assert wavemod.main(base) == 1
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    script = [sys.executable, str(ROOT / "scripts" / "check_wave_diff.py"), *base]
    assert subprocess.run(script, capture_output=True, env=env).returncode == 1
    rationale(handoffs, 3, {"src/optray/wave/a.py": ("why", [PROOF])})
    done = subprocess.run(script, capture_output=True, env=env, encoding="utf-8")
    assert done.returncode == 0 and "wave diff explained" in done.stdout, done.stderr


def test_real_repo_diff_against_an_older_tag_is_seen_and_each_file_needs_its_entry(handoffs):
    """The same code on the real repository and a real, mixed diff (tag wave-3 against the working tree)."""
    changed, problems, missing = wavemod.check(ROOT, "wave-3", 0, handoffs)
    assert {"A", "M"} <= set(changed.values()) and len(changed) >= 10
    assert all(p.startswith(("src/optray/wave/", "src/optray/optics/")) and p.endswith(".py") for p in changed)
    assert missing == list(changed) and len(problems) == 1
    name = "test_real_repo_diff_against_an_older_tag_is_seen_and_each_file_needs_its_entry"
    proof = f"tests/unit/infra/test_physics_lock.py::{name}"
    rationale(handoffs, 0, {p: ("older tag", [proof]) for p in changed})
    assert wavemod.check(ROOT, "wave-3", 0, handoffs)[1:] == ([], [])
    dropped = next(iter(changed))
    rationale(handoffs, 0, {p: ("older tag", [proof]) for p in changed if p != dropped})
    assert wavemod.check(ROOT, "wave-3", 0, handoffs)[1:] == ([f"{dropped}: no entry in wave-diff-g0.md"], [dropped])


def test_real_tree_diff_against_v1_1_is_explained_today():
    gate = wavemod.next_gate(ROOT)
    changed, problems, _ = wavemod.check(ROOT, "v1.1", gate, wavemod.default_handoffs(ROOT))
    assert problems == [], f"unexplained wave/optics changes against v1.1 (gate {gate}): {changed}"
