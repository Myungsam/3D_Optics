"""Collects the P0 result JSONs into ``report_tables.md`` (plan lines 387-434, lane sheet row p0-harness).

    uv run python scripts/bench_p0/make_report.py

Reads the registry's results (``run_all.REGISTRY``) from ``common.results_dir()`` and writes the Korean tables next to
them: the verdict per experiment, the items needing attention, every criterion, negative controls, proposals in one
constants table, recovery and checked ranges, timing, and the environment. Any other result in the folder gets one row
at the end. A missing result is ``미실행``. A result that contradicts itself is listed in the attention section, not
corrected: ``passed`` is recomputed from value, op and limit.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import common

REPORT_NAME = "report_tables.md"


@dataclass(frozen=True)
class Loaded:
    entry: Any
    data: dict[str, Any] | None
    error: str | None = None

    @property
    def verdict(self) -> str:
        if self.error:
            return "결과 손상"
        return common.NOT_RUN if self.data is None else str(self.data.get("verdict", "결과 손상"))


def _load(entry: Any, results: Path) -> Loaded:
    try:
        data = json.loads((results / f"{entry.exp}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Loaded(entry, None)
    except (OSError, ValueError) as exc:
        return Loaded(entry, None, f"{type(exc).__name__}: {exc}")
    if not isinstance(data, dict):
        return Loaded(entry, None, f"JSON 최상위가 객체가 아님: {type(data).__name__}")
    return Loaded(entry, data)


def _text(value: Any) -> str:
    """One table cell: short numbers, no pipes or line breaks (the JSON keeps the full precision)."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else str(value)
    if isinstance(value, Mapping | list | tuple):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(_text(cell) for cell in row) + " |" for row in rows]
    return lines


def _recomputed(item: Mapping[str, Any]) -> bool | None:
    """``passed`` from value, op and limit; ``None`` if the row cannot be evaluated."""
    try:
        return common.Criterion(str(item.get("name")), item["value"], item["limit"], item["op"]).passed
    except (KeyError, TypeError, ValueError):
        return None


def _problems(loaded: Loaded, report_is_quick: bool) -> list[str]:
    """What a reader must know before trusting this result; the report states it and changes nothing."""
    data, exp = loaded.data, loaded.entry.exp
    if loaded.error:
        return [f"읽을 수 없음 ({loaded.error})"]
    if data is None:
        return []
    out = []
    if data.get("exp") != exp:
        out.append(f"파일 안의 exp가 {data.get('exp')!r}")
    verdict = data.get("verdict")
    if verdict not in common.VERDICTS:
        out.append(f"판정 단어 오류 {verdict!r}")
    criteria = data.get("criteria") or []
    controls = data.get("negative_controls") or []
    for item in criteria:
        recomputed = _recomputed(item)
        if recomputed is None or recomputed != item.get("passed"):
            out.append(f"기준 {item.get('name')!r}의 passed가 값·한도와 맞지 않음")
    if verdict == "합격" and not all(item.get("passed") for item in criteria):
        out.append("합격인데 불합격 기준이 있음")
    if verdict in ("합격", "복구"):
        if not criteria:
            out.append(f"{verdict}인데 기준이 없음")
        if not controls:
            out.append(f"{verdict}인데 음성 대조가 없음")
        if not all(c.get("ok") for c in controls):
            out.append(f"{verdict}인데 실패한 음성 대조가 있음")
        if not data.get("checked_range"):
            out.append(f"{verdict}인데 점검 범위가 없음")
    if verdict == "복구" and not data.get("recovery"):
        out.append("복구인데 조치 기록이 없음")
    env = data.get("env") or {}
    if env.get("git_dirty"):
        out.append("커밋되지 않은 상태에서 실행함")
    if env.get("git_commit") is None or env.get("git_dirty") is None:
        out.append("커밋 기록이 없음")
    source = env.get("measured_from")
    if source and source.get("git_dirty"):
        out.append(f"재사용한 값이 커밋되지 않은 상태에서 측정됨: {source.get('git_commit')}")
    if source and source.get("git_commit") is None:
        out.append("재사용한 값의 커밋 기록이 없음")
    if env.get("optray_in_repo") is False:
        out.append(f"optray를 다른 곳에서 읽음: {env.get('optray_file')}")
    if env.get("quick") and not report_is_quick:
        out.append("quick 결과임")
    timing = data.get("timing") or {}
    if timing.get("official") and (timing.get("power") or {}).get("source") == "battery":
        out.append("공식 시간을 배터리 전원으로 측정함")
    if timing and not timing.get("official") and verdict in ("합격", "복구"):
        out.append(f"공식 시간 측정 전 판정: {verdict}")
    commit = env.get("git_commit")
    for name, info in (env.get("checkpoints") or {}).items():
        others = sorted(set(info.get("hit_commits") or []) - {commit})
        if others:
            out.append(f"체크포인트 {name}에 이전 커밋의 값이 쓰임: {others}")
    return out


def _summary_section(loaded: Sequence[Loaded]) -> list[str]:
    rows = []
    for item in loaded:
        data = item.data or {}
        criteria = data.get("criteria") or []
        controls = data.get("negative_controls") or []
        timing = data.get("timing") or {}
        exp = item.entry.exp if item.entry.gating else f"{item.entry.exp} (비게이트)"
        rows.append(
            [
                exp,
                item.verdict,
                data.get("summary_ko"),
                f"{sum(bool(c.get('passed')) for c in criteria)}/{len(criteria)}" if item.data else None,
                f"{sum(bool(c.get('ok')) for c in controls)}/{len(controls)}" if item.data else None,
                ("공식" if timing.get("official") else "잠정") if timing else None,
                ((data.get("env") or {}).get("git_commit") or "")[:10] or None,
            ]
        )
    return ["## 1. 실험별 판정", "", *_table(["실험", "판정", "요약", "기준", "음성 대조", "시간", "커밋"], rows), ""]


def _attention_section(loaded: Sequence[Loaded], report_is_quick: bool) -> list[str]:
    rows = []
    for item in loaded:
        if item.verdict in ("복구", "사용자 보고", "미완료"):
            rows.append([item.entry.exp, "판정", item.verdict])
        rows += [[item.entry.exp, "결과 점검", problem] for problem in _problems(item, report_is_quick)]
        for key, value in ((item.data or {}).get("proposals") or {}).items():
            if str(key).startswith(("ac25.", "ac26.")):  # plan 393: above the spec target, these lead the report
                rows.append([item.entry.exp, "AC-25·26 상한 제안 (spec 목표와 대조)", f"{key} = {_text(value)}"])
    body = _table(["실험", "종류", "내용"], rows) if rows else ["없음"]
    return ["## 2. 먼저 볼 항목 (복구, 사용자 보고, 미완료, 결과 점검, AC-25·26)", "", *body, ""]


def _criteria_section(loaded: Sequence[Loaded]) -> list[str]:
    lines = ["## 3. 기준 전체", ""]
    for item in loaded:
        criteria = (item.data or {}).get("criteria")
        if not criteria:
            continue
        rows = [
            [
                c.get("name"),
                c.get("case"),
                c.get("value"),
                c.get("op"),
                c.get("limit"),
                c.get("unit"),
                "통과" if c.get("passed") else "불합격",
                c.get("note"),
            ]
            for c in criteria
        ]
        lines += [
            f"### {item.entry.exp}",
            "",
            *_table(["기준", "경우", "값", "연산", "한도", "단위", "결과", "비고"], rows),
            "",
        ]
    return lines


def _controls_section(loaded: Sequence[Loaded]) -> list[str]:
    rows = [
        [item.entry.exp, c.get("name"), c.get("expected"), c.get("observed"), "정상" if c.get("ok") else "실패"]
        for item in loaded
        for c in (item.data or {}).get("negative_controls") or []
    ]
    body = _table(["실험", "음성 대조", "기대", "관측", "결과"], rows) if rows else ["없음"]
    return ["## 4. 음성 대조", "", *body, ""]


def _proposals_section(loaded: Sequence[Loaded]) -> list[str]:
    by_key: dict[str, list[tuple[str, Any]]] = {}
    for item in loaded:
        for key, value in ((item.data or {}).get("proposals") or {}).items():
            by_key.setdefault(str(key), []).append((item.entry.exp, value))
    rows = []
    for key in sorted(by_key):
        sources = by_key[key]
        distinct = {json.dumps(value, sort_keys=True) for _, value in sources}
        values = ", ".join(_text(value) for _, value in sources)
        rows.append([key, values, ", ".join(exp for exp, _ in sources), "값 충돌" if len(distinct) > 1 else ""])
    body = _table(["상수", "제안값", "출처", "비고"], rows) if rows else ["없음"]
    return ["## 5. 상수 제안", "", *body, ""]


def _notes_section(loaded: Sequence[Loaded]) -> list[str]:
    rows = []
    for item in loaded:
        data = item.data or {}
        rows += [[item.entry.exp, "복구 조치", text] for text in data.get("recovery") or []]
        if data.get("checked_range"):
            rows.append([item.entry.exp, "점검 범위", data["checked_range"]])
        rows += [[item.entry.exp, "메모", text] for text in data.get("notes_ko") or []]
    body = _table(["실험", "종류", "내용"], rows) if rows else ["없음"]
    return ["## 6. 복구 조치, 점검 범위, 메모", "", *body, ""]


def _timing_section(loaded: Sequence[Loaded]) -> list[str]:
    rows = []
    for item in loaded:
        timing = (item.data or {}).get("timing")
        if not timing:
            continue
        before = (timing.get("cpu_other_before") or {}).get("others_pct")
        after = (timing.get("cpu_other_after") or {}).get("others_pct")
        rows.append(
            [
                item.entry.exp,
                "공식" if timing.get("official") else "잠정",
                len(timing.get("samples_ms") or []),
                timing.get("p95_ms"),
                timing.get("max_ms"),
                timing.get("median_ms"),
                before,
                after,
                (timing.get("power") or {}).get("source"),
            ]
        )
    header = ["실험", "구분", "표본", "p95 ms", "최대 ms", "중앙값 ms", "다른 프로세스 전 %", "후 %", "전원"]
    return ["## 7. 시간", "", *(_table(header, rows) if rows else ["없음"]), ""]


def _env_section(loaded: Sequence[Loaded]) -> list[str]:
    rows = []
    for item in loaded:
        env = (item.data or {}).get("env")
        if not env:
            continue
        ram = env.get("ram_total_gb")
        rows.append(
            [
                item.entry.exp,
                (env.get("git_commit") or "")[:10],
                env.get("git_dirty"),
                env.get("python"),
                env.get("numpy"),
                env.get("scipy"),
                env.get("pygfx"),
                env.get("wgpu"),
                env.get("rendercanvas"),
                env.get("cadquery_ocp"),
                env.get("optray_file"),
                env.get("cpu"),
                f"{ram:.1f} GB" if isinstance(ram, int | float) else None,
                (env.get("power") or {}).get("source"),
                (env.get("cpu_other") or {}).get("others_pct"),
                env.get("time_utc"),
            ]
        )
    header = [
        "실험",
        "커밋",
        "dirty",
        "Python",
        "numpy",
        "scipy",
        "pygfx",
        "wgpu",
        "rendercanvas",
        "cadquery-ocp",
        "optray",
        "CPU",
        "RAM",
        "전원",
        "다른 프로세스 CPU %",
        "시각(UTC)",
    ]
    return ["## 8. 실행 환경", "", *(_table(header, rows) if rows else ["없음"]), ""]


def _extras_section(entries: Sequence[Any], results: Path) -> list[str]:
    """Results no registry entry names, such as a driver's proof or a lane's answers: a failure there can't vanish."""
    known = {entry.exp for entry in entries}
    rows = []
    for path in sorted(results.glob("*.json")):
        if path.name.endswith(".detail.json") or path.stem in known:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            rows.append([path.stem, "결과 손상", _text(f"{type(exc).__name__}: {exc}"), "-"])
            continue
        criteria = data.get("criteria") or []
        passed = sum(1 for item in criteria if item.get("passed"))
        rows.append([path.stem, _text(data.get("verdict")), _text(data.get("summary_ko")), f"{passed}/{len(criteria)}"])
    return ["## 9. 등록 밖 결과", "", *(_table(["결과", "판정", "요약", "기준"], rows) if rows else ["없음"]), ""]


def build_report(entries: Sequence[Any], results: Path) -> str:
    report_is_quick = common.quick()
    loaded = [_load(entry, results) for entry in entries]
    head = ["# P0 실험 결과표 (자동 생성)", "", f"- 생성: {datetime.now(UTC).isoformat(timespec='seconds')}"]
    head.append(f"- 결과 폴더: `{results}`")
    if report_is_quick:
        head.append("- **quick 실행 결과다. 격자가 가장 작은 점검용이므로 판정 근거로 쓰지 않는다.**")
    not_run = [item.entry.exp for item in loaded if item.verdict == common.NOT_RUN]
    if not_run:
        head.append(f"- {common.NOT_RUN}: {', '.join(not_run)}")
    return "\n".join(
        [
            *head,
            "",
            *_summary_section(loaded),
            *_attention_section(loaded, report_is_quick),
            *_criteria_section(loaded),
            *_controls_section(loaded),
            *_proposals_section(loaded),
            *_notes_section(loaded),
            *_timing_section(loaded),
            *_env_section(loaded),
            *_extras_section(entries, results),
        ]
    )


def write_report(entries: Sequence[Any], results: Path | None = None) -> Path:
    results = common.results_dir() if results is None else results
    return common.atomic_write_bytes(results / REPORT_NAME, build_report(entries, results).encode("utf-8"))


def main() -> int:
    from run_all import REGISTRY

    print(f"보고서: {write_report(REGISTRY)}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
