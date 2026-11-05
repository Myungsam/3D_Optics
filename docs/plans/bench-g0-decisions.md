# G0 decisions by the user (bench P0, report `bench-p0-report.md` §3)

The user chose on 2026-11-05 to decide one at a time. Asked through the question dialog; answers verbatim. Not yet applied to the plan, the lock or the code. Bind a tolerance change into `tests/data/physics_lock_bench.json`'s `decisions` with its hash when it's applied.

| § | Item | Answer |
|---|---|---|
| 3.1 | Cylinder lens wave sections (Q12) | A: M1 전 별도 수정 |
| 3.2 | Hard-edged beams past focus | 다: M1에서 수정 |
| 3.2 | E1c row's piston reference | 기준 변경: "ABCD Gouy + 광선 OPD piston", tolerance 0.05 rad unchanged |
| 3.3 | Flat mirror or plate near an aberrated focus | All four: A (M1 pipeline passes the routing pilot on), B (bridge unfolds flat mirrors), C (warn or refuse), D (a3 refactor of `_Build`). Note told to the user: A and B aim at the same mirror failure and neither cures a plate or lens at focus; D isn't needed for this failure. Size and order at M1 planning |
| 3.4 | AC-25 gate | C: cos i ≥ 0.1 position and OPL 1e-9, direction 1e-12; all rays position and OPL 1e-6, direction 2e-10 |
| 3.5 | AC-27 | 다: narrow the rim gate on an end-to-end basis (rule to design in M1; ±500 mm: slope past 1e-4 from |g| ≈ 1.65, z from |g| ≈ 4.8). `ac27.*` proposals stay not adopted |
| 3.5 | AC-26 | 나: measure again with a beam filling the lens, then ×1.5 (M1 re-measures); the proposals 2.3e-4, 0.13, 0.66 are not final |
| 3.6 | E4 worst branching | 가: pass on the base scene; accept frame drop on etalon and cavity scenes and notify the user in the app |
| 3.7 | AC-33 threshold and reference | 라: reference with the r⁴ term and a low threshold (L1 + L3 evidence to 1e-6; move the reference from `p0-v-time_wave.py` into code in M1). AC-33 only; tolerance unchanged |
| 3.8 | AC-36's power | All four: a (add S-L-AL convex facing as a gated scene), b (S-L at w0 1.5, BS radius 12 mm), c (S-L limits RMS 0.05 rad, V 1 %), d (R2 reference RMS 0.01 rad). c and d tighten physics tolerances: record as user decisions in the lock when applied. c and d were checked at w0 1 only: re-measure at w0 1.5 in M1 and go back to the user if a correct job fails |
| 3.9 | Preview tier | 가: keep T0; scenes it refuses answer with T1 as an accepted exception to 0.2 s (S-LI 246 ms official, LA1131 focus about 750 ms provisional); redesign the badge in M1 |
| 3.11 | v1.1 defects with no measured fix | All eight go in the separate fix before M1 with the cylinder work: `ray`/`hybrid` glass diffraction, rear glass power, `tracer.py` Newton free step, `_Segment.ideal_at`, lens arm phase above 512² and `n_rays`, input tilt past Nyquist, `aim_chief_ray` rejection, side view centre ray |
| 3.12 | Intensity at dark frames | 가: more samples: L4's floor up to M = 15 near V ≈ 1 and a denser L3 LUT; time cost to be measured in M1 |
| 3.13 | E7 two replays over 60 s on far S-S | 나: L5 on those frames when two replays run. Measure L5 + two replays at u 5.5, 10.5 directly in M1 (time and accuracy), with L5's J assert and a λ/4 frame |
| 3.14 | E9 GPU f64 for bulk rays | 나: keep GPU f64; the row read literally passes (≥ 3.84×); the new-job clock (S-Mich-L 2.44×) is information. Self-check cold 1.2-1.4 s to be budgeted in M1 |
| 3.15 | `straight_path` on all six E2 scenes | 가: approved as an acceleration level; M1 implements it with the patch condition, blocks the tilted ideal lens and measures the allowed tilt |
| 3.16 | S-L-B on one worker | 가: approved, 25.3 s stands as official; M1 keeps builds off the pool; plan 857's wording is settled in M1 |

3.10 explains the 60 s history and asks nothing beyond 3.16. 3.17's plan defaults stay unless the user says otherwise.

**Consequence told to the user:** 3.1 and 3.11 add a v1.1 fix stage before M1, the first work to touch the frozen `src/`; the cylinder work has no design and no measured fix exists for the others. M1 re-measures AC-26's caps, AC-27's gate rule, dark-frame time cost, L5 + two replays, the allowed tilt for `straight_path`, AC-36 c and d at w0 1.5.
