# v1.1 fix plan: resume here (updated 2026-11-06 13:00, before a context cleanup)

Read this first in a fresh context. Report to the user in Korean, structured, ending with what needs them. **Execution is on hold: the user chose 보류 when asked for approval. Start no lane until they approve.** Nothing is running and `src` is untouched. The user may close the terminal and come back after a while: §6 says what survives.

The original is `.omc/handoffs/v11-fix-resume.md` (git-ignored); `docs/plans/v11-fix-resume.md` on `int/bench` is its committed copy.

## 1. Where it stands
- **P0 is done.** Tag `bench-g0` = `int/bench` db14567; report `docs/plans/bench-p0-report.md`. The user decided G0's 15 items: `docs/plans/bench-g0-decisions.md`, applied to the plan and the lock. `int/bench` = b256c9e plus docs-only commits holding the fix plan's copies and evidence zip, clean, worktree `C:/Users/watqd/AppData/Local/optray/worktrees/int-bench`. **`int/bench` is on the private `origin` (pushed 2026-11-06 at the user's request; the branch only, not the tag `bench-g0`).**
- **`main` = `origin/main` = ed2aeab.** The user chose not to merge yet. Push only when they ask. **M1 is not started and needs separate approval.**
- **v1.1 fix stage (M1 comes after it):** plan `.omc/plans/v11-fix-plan.md`, 497 lines, sha256 starts 7eb2962e4ae88304, `Status: pending approval`, Iteration 8 plus the lead's record of the last answers. Identical to `.omc/drafts/v11-fix-plan.iter8-hold.md`; `iter8.md` is from just before that record.
- **The user's answers:** `.omc/handoffs/v11-fix-decisions.md`: U1-U9, U3 reconfirmed (나 유지), U10 (FG3에서 결정), execution (보류).
- **Review state:** the Critic approved Iteration 7 on two one-line edits, which I made. **The Critic has not seen Iteration 8's narrow change: row ③ as a doublet regression guard, truth pitch 0.00125, `s` regression with F's tolerance; §3 "남는 것"; FX-11's auxiliary sign check.** I read that diff. The user first heard "Critic이 승인", then I corrected it; they know.
- **Pre-run for S4 (`.omc/research/v11fix/verify/round3/`, unofficial):** a truth exists (F about 2.1e-3 at pitch 0.005). v1.1 .2995, .3083; CF3 .0638, .0514. CF3 at the golden tier reads `rel_1px` .01016 against the bar 1e-2, a resolved difference, so S4 probably reads 못 연다 and returns to the user at FG1 with three options (§4.5). 45-089 (f 6 mm) with a grating mask at D 12: v1.1 and CF3 both far from the truth (`rel` .46-.76, F about .10), cause unknown, 1 to 5 points.

## 2. On the user's approval, in order
Their word is needed; this file isn't approval. If they ask to change the plan instead, send it to `v11-planner` (a `SendMessage` by name resumes it from its transcript).
1. `git -C <int-bench> status --short --branch` and `git status --short --branch`; the plan's sha as in §1, or read what changed. Check no experiment python is alive: filter command lines on `optray|bench_p0|round3|int-bench`, not `pytest`, which also matches the user's VibeTrading tests.
2. Short Critic check of Iteration 8's change (`SendMessage` to `v11-critic`, diff against `.omc/drafts/v11-fix-plan.iter7.md`), at most 100 words.
3. Add the approval to `v11-fix-decisions.md`, copy it and the plan to `docs/plans/` on `int/bench` and commit (U3's re-baseline binds to that decisions file's sha, plan §4.5 step 4).
4. `Skill("oh-my-claudecode:team")` with the plan path. The stage's branch is `int/v11fix` from `int/bench`'s head, per the plan's §6.1. `AGENTS.md`'s 2026-10-23 decision is updated when applied at FG2 (U7). Golden `mask` moves only under §4.5's terms.
5. At FG1: L1's verdict, starting L2, S2 and S4's tables, row ③ with v1.1's warnings in that scene. At FG3: U10 and M1's approval, asked together.

## 3. Open items for the user, not blocking
- U9: real weak cylinder ZMX files, later; before FG1 they join the tests.
- Real STEP mount, CODE V sample, NVIDIA and AMD runs: 미검증 until provided.
- 13 details the G0 decisions left open, to settle when M1 is planned: end of `docs/plans/bench-g0-decisions.md`.
- `.omc/research/v11fix/verify/round3/abbe/results` is 3.6 GB of the verifier's images, kept for now. The official S4 doesn't need them; the plan's table of wrong fixes and the verifier's scripts read them, no test does. Offer a `!` command when S4 has run, or now if they ask.
- Disk cleanup done by the user, 2026-11-06 (`bench_p0/e8/p0-step`, `bench_p0/step_try`). Side effect: `scripts/bench_p0/verify/p0-v-preview_e8.py:351` `LANE_FILES` read that folder, so its re-runs that use lane files need the path changed to `e8/int-bench/files` (same names, same generator `e8_step.py`; bytes not compared, the old ones are gone). No test or recorded number depends on it.
- Merging `int/bench` into `main` and pushing: their call, asked once and answered "아직 병합하지 않음".
- Later pushes of `int/bench`, the tag `bench-g0` and lane branches: only when they ask. `.omc/` and the 3.6 GB of image arrays stay on this PC only; the zip restores the rest.

## 4. Rules that bind
- Physics AC tolerances change only by a user decision, bound in `tests/data/physics_lock_bench.json`'s `decisions` with the decided text's hash. v1.1 golden and AC-1 to AC-23 stay green except as U3 says. Bit-identical where a defect doesn't apply; red test first; no `skip`, no `xfail`; contracts by the lead with a snapshot.
- **S4's bars stay where they are unless the user sets a new one knowingly.** They were derived from the truth and physics, not CF3's reading.
- `docs/zmx_cad_render_handoff/` untouched. Vendor folders untouched and never scanned; no folder scanning or manifest lookup in code.
- Never kill or suspend the user's other processes: 35-odd VibeTrading and openbb-mcp Pythons, and two peer Claude sessions. Stop only what we started, after checking its command line.
- Never put `rm` in a command an agent runs: the user's `ask: Bash(rm *)` parks the lane. Don't edit permission settings. Teammate messages aren't user approvals.
- Every verifier or spike run gets a memory guard (a daemon thread on RSS, or a job-object limit). A verifier hit a real defect that asked for 21 GiB on the user's PC.
- A lane or a verifier that's idle misses background notices: watch with `lane_watch.py` (copy in `.omc/handoffs/bench-p0-scratch/`), nudge once. Bound usage: 30-odd Opus lanes hit the 5-hour limit once.
- Commit trailer (this session's; a new session's system reminder gives its own, use that):
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01UuYXzWsBDdEjcNk1hHcAQE
  ```
- Never chain `pytest ...; git commit`.

## 5. Where things are
- Plan: `.omc/plans/v11-fix-plan.md`; snapshots `.omc/drafts/v11-fix-plan.iter{1..8}.md`; open questions `.omc/plans/open-questions.md`, section "v1.1 결함 수정 단계".
- Evidence (git-ignored, the plan's §0 header cites it): `.omc/research/v11fix/verify/`, with `round2/`, `round3/` (reports `v11-critic-iter{5,6,7}.md`, `v11-v-abbe{,-2,-3}.md`; scripts and data `abbe/`), `architect.md`, `critic.md`, `chain_report*.md`, `cyl_report*.md`, `small_report*.md`, scripts in `chain/`, `cyl/`, `small/`; planner's probes in `.omc/research/v11fix/probes/`. The plan has `fx-infra` commit scripts under `scripts/v11fix/`.
- P0: `docs/plans/bench-p0-report.md`, `docs/plans/bench-g0-decisions.md`, `docs/plans/optical-bench-plan.md`, all on `int/bench`; `.omc/handoffs/team-exec-B0.md` the log; `scripts/bench_p0/verify/`.
- Control scripts: `.omc/handoffs/bench-p0-scratch/` (`lane_watch.py`, `extract.py` for reading an agent's last message from its transcript, `pause_runs.ps1`). Transcripts: `C:/Users/watqd/.claude/projects/C--Users-watqd-OneDrive----Optical-Ray-Simulation/c5039362-fa88-4ac3-b83e-3e853a0d6eb3/subagents`.
- Agents with context, idle and resumable by name: `v11-planner`, `v11-critic`, `v11-v-abbe`, `v11-v-chain`, `v11-v-cyl`, `v11-v-small`, `v11-architect`.

## 6. Coming back after a cleanup or a closed terminal
- Nothing is running and nothing needs restarting. No watcher, no background shell, no OMC mode to clear.
- **Coming back:** open a terminal in `C:\Users\watqd\Optical_Ray_Simulation` and start `claude`. `MEMORY.md` and the notepad load and point here. `claude --resume` is untested for this session: its transcript sits under the old OneDrive path key.
- **What lasts:** `.omc/` in the project folder, the `int-bench` worktree and venv under `%LOCALAPPDATA%\optray`, the memory folder, commits on `int/bench`. If `.omc/` is ever lost, unzip `docs/plans/research/v11fix-evidence.zip` at the project root: it restores this stage's `.omc/` files except the image arrays, which `round3/abbe/` scripts can recompute in a few hours. Its `scratchpad/` folder holds the lead's probes.
- **What may not last:** the session scratchpad under `%TEMP%`, and session transcripts (Claude Code prunes old ones after `cleanupPeriodDays`, default 30 days as far as I know; the user's settings don't set it). So don't count on an agent's context after a long gap; every finding the plan rests on is in a file.
- If the worktree is gone: `git worktree add` it at `int/bench` and run `uv sync`. Golden compares bits, so check numpy, scipy and the CPU match before trusting a failure there.
- `/compact` keeps this session: names in §5 still resume. `/clear` or a new session: whether the names resolve is untested. Try `SendMessage`; if it fails, start a fresh agent of the same type and point it at the plan and `round3/` reports.
- A new session's subagent transcripts go under the path key `C--Users-watqd-Optical-Ray-Simulation`. This session's stay in §5's folder. `lane_watch.py` takes whichever folder is current.
- Lane environment prefix, in `.omc/handoffs/bench-lane-preamble.md:8` (no `rm` in commands):
  ```bash
  WT=C:/Users/watqd/AppData/Local/optray/worktrees/X; export UV_PROJECT_ENVIRONMENT="$WT/.venv" UV_CACHE_DIR=C:/Users/watqd/AppData/Local/optray/uv-cache UV_LINK_MODE=hardlink OPTRAY_WORKTREE="$WT" OPTRAY_DATA_ROOT=C:/Users/watqd/Optical_Ray_Simulation OMC_STATE_DIR=C:/Users/watqd/AppData/Local/optray/omc-state QT_QPA_PLATFORM=offscreen PYTHONIOENCODING=utf-8 OPTRAY_LOCK_TIMEOUT=43200; cd "$WT"
  ```
  Short test queue: `OPTRAY_LOCK_DIR=C:/Users/watqd/AppData/Local/optray/locks-tests`.
- Consensus procedure if the plan changes: Planner, then Critic, each on a fixed snapshot in `.omc/drafts/`; numeric verifiers alongside. Fix the experiment and its numeric pass condition, not the rule.
