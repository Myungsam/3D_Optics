# v1.1 fix plan: the user's answers (`.omc/plans/v11-fix-plan.md` §3)

Asked one at a time through the question dialog, 2026-11-06. Applied to the plan (Iteration 8). **Execution: the user chose 보류 when asked for approval, about 11:25.** It still needs their approval.

| # | Question | Answer |
|---|---|---|
| U1 | Cylinder scope | 라: through L3 (high NA, rods, rotated). No candidate exists for L3; capped rounds, whatever doesn't pass stays a warning and comes back with its table |
| U2 | Defects 2, 3: split form | 게이트: rule decided by S2 |
| U3 | Golden `mask` | 나: open and re-baseline, with an Abbe truth spike in this stage. `test_v11_golden.py:8` forbids regeneration: this decision is the basis; show the rows that change. Against the planner's recommendation |
| U4 | Defect 10 over the cap | 가: cap at 1.4·n_max and warn |
| U5 | Defect 5's regression | 가: apply, report changed rows |
| U6 | New limits for FX only | 승인, as listed in §3 |
| U7 | 2026-10-23 decision in split elements | 승인: split elements build their entries by the hop chain; closed elements unchanged; update `AGENTS.md` when applied; the warnings lost are listed |
| U8 | Defect 7: input tilt past Nyquist | 경고, with its own text; resampling is M1's |
| U9 | Real weak cylinder ZMX | 나중에 줌: the user will provide files; if they come before FG1 they join the cylinder tests, otherwise "실제 파일 미검증" stands |
| U3 again | Keep 나, told the pre-run: a truth exists (F about 0.002), v1.1 0.30 → CF3 0.06, but CF3 at the golden tier reads `rel_1px` 0.01016 against 0.0100, a real difference, so golden probably stays | 나 유지: S4 실행 |
| U10 | L2, L3 alongside M1, or M1 waits | FG3에서 결정: answered at FG3 with L1's result and L2's table, together with M1's approval |
| Execution | Approve via team, change the plan, or hold | 보류 |
