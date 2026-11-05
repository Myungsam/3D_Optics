# p0-v-vector: independent check of E7, what polarization costs on the fringe job

**Under test**: `scripts/bench_p0/e7_vector.py`, `scripts/bench_p0/proto/vector_field.py`, `scripts/bench_p0/results/E7.json`. Started at `65c8e1d`, ended on `87cb1a5` (the result is now REV e7-2 from `1096bbd`, clean, 58 rows run at that commit, 0 checkpoint hits; its clock part is still the older provisional one on rule grids).

**Order of work**: the reference (`p0-v-vector_ref.py`, numpy and scipy only, no `optray`, nothing from `scripts/bench_p0`) was written and committed as `7abe845` before anything under `scripts/bench_p0/` was opened. Fields come from unfolded straight-line Gaussians with Siegman's signs, each emitter's chief carried through the arm's own reflections. Jones vectors come from `E' = -reflect(E)` in bench coordinates. No run here was official.

Every command below starts with `uv run python scripts/bench_p0/verify/p0-v-vector`, so `_clock.py coverage` means `uv run python scripts/bench_p0/verify/p0-v-vector_clock.py coverage`.

## Bottom line

- **E7's physics holds wherever I could test it**, on E2's final grids and well outside the row: S-S and S-TS against a dense reference, odd arms, non-planar arms, three arms, L5, a non-uniform arm. No row in `E7.json` is refuted.
- **One finding would have made the official clock wrong**, reported at once: its gate left out S-S's two slowest final jobs. `1096bbd` fixed it, and the fix is checked below.
- **A third of the accuracy rows cannot see a field.** 11 of 32 read the same on random maps or are 0 by construction. The list is below, with what can really fail.
- **Past the row**, the two-replay and emitter routes are wrong for a non-unitary insert (a polarizer), y wider than x breaks the two-replay grid, the map route loses the bit rule, and the cap's zeroed interference term is wrong under image reversal or rotation. None of these reach E7's verdict; all of them reach M1 or M4.

## Refuted or limited

| # | Claim | Theirs | Mine | Effect | Rerun |
|---|-------|--------|------|--------|-------|
| R1 | Clock docstring: gated "small to large per scene" (until `1096bbd`) | largest gated S-S job 154 s (d = 291.5 far); d = 2199.5 takes L5 at 38 s | E2's slowest final 249 s (d = 1616.5 far, M 100×15), 225 s (d = 556.5 far), neither gated | **Fixed in `1096bbd`** (`clock_table`). Verified: slowest final of S-S and S-TS is in the table, E2's rows align with `scene_cases` | `_clock.py coverage` |
| R2 | `clock_table` picks "each scene's slowest E2 final" | by E2's provisional `wall_s`, under load | d = 556.5 (885 emitters) read 225 s, d = 1616.5 (1500 emitters) read 249 s: 0.254 against 0.166 s per emitter. Picks the right case today, by a 10 % margin that comes from load. My own run: d = 556.5 took 130 s | Low: a rerun of E2 could flip the pick. Choosing by emitter count would not | `_clock.py coverage`, `_more.py far` |
| R3 | "An official run refuses accuracy measured on rule grids" | true of rule grids | an accuracy row from an **older** E2 final passes: `accuracy_on_rule_grids` reads the prefix "E2 최종 조합", not the combination. A planted other commit returns `[]` | Only if E2 moves between `--accuracy` and the drain | `_mix.py guard` |
| R4 | The clock's control "성분마다 replay 두 번" | 3.53, 3.67 on rule grids | Not vacuous today: 3.0 (S-S), 2.6 to 2.7 (S-TS) on the final grids at 4 threads. **On L5 it is a no-op**: `_replay_terms` takes the L5 branch before the doubled replay, so `double`/scalar = 1.27 (S-S far, M 15×5) against the ×2.2 limit, 0 replays either way | None now: no `EXTRA_CASE` final takes L5. If one does, the control fails and the verdict turns 사용자 보고 for no physical reason | `_clock.py l5control`, `_clock.py double` |
| R5 | Note: "판별력은 Δψ 주사 ... 에서 온다" | sweep deviation 1.02e-14 | The same on random maps: 1.04e-14. The sweep sees `arm_tables`, never a field. What it can catch is a wrong Jones product, not a wrong job | Reading only | `_more.py census` |
| R6 | Docstring, Sum: "Two replays give each arm one U per component and each pair up to four terms" | HWP, QWP only (polarizer listed as not checked, but `inserts` takes any J without complaint) | Polarizer at 45° on both arms, 45° input: arm power **0.50** against Malus 1.00, V **1.277** (over 1) against 0.638, rel L2 0.30 to its own `LiteralSum`. The within-arm term `p_x·p_y*` is missing. It is 0 only for a unitary J | M4: AC-41's polarizer and PBS. The two-replay cost goes up with that term | `_job.py cross`, `_mix.py nonunitary` |
| R7 | `emitter` route, same insert | not checked | Polarizer on arm b, x input: arm b's power **1.00** against 0.50, V 0.319 against 0.426. `one` gets both right. `_multiplied_terms` leaves the arm power alone | M4, same | `_mix.py nonunitary` |
| R8 | AC-42's bit rule on the map route | `bit_row` runs `uniform` only | `map` single arm: **not** bit-identical. rel L2 1e-15 on S-S, S-TS (griddata's rounding), 2.5e-6 on a lens arm (interpolated unit vectors are not unit). A rotation keeps the norm, so the route has no reason to touch `arm_intensity` | M4: normalize or skip the norm map | `_more.py bits` |
| R9 | `rule_y`: y's narrower beam keeps M, read as "two replays can use x's grid" | M equal at θ_y = 0.75 θ only | Narrower is fine to 0.25 (I rel L2 2.2e-3, though y's own rule wants M 23×15 against 23×5). **Wider breaks**, x's window clips y: θ_y = 2θ on a far frame 1.0e-2 against the 5e-3 limit, 3θ 0.11 far and 0.079 near, 4θ near 0.23. The far frame warns `nyquist` from 2θ on; the near one at 2θ (4.2e-3, just inside) says nothing | M4: the job's grid must come from the wider component. V stays inside tolerance throughout | `_more.py scalefar`, `_job.py scale` |
| R10 | `sampling.emitter_grid`: past the cap "the true V is below the tolerance there" | holds on translation shear | Under image reversal or rotation the shear goes to 0 on a line or a point, and V is 1 there. Three non-coplanar mirrors, a = 0.2 mm: the job reads **0** (needs 79×79, past the 4096 cap), the emitter sum 0.07304, closed form 0.07298, tolerance 0.004. Odd arms, a = 1 mm: 0 against 0.0106. A half turn, a = 0.2 mm: 0 against 0.0028, inside the area tolerance, though V is 0.98 on lit pixels near the centre. The job does warn `coherence_undersampled` | Outside S-S, S-TS. M1 benches with odd or rotated arms and an LED | `_arms.py zero` |

Three smaller ones:

- **Provenance after a drain**: an official run keeps the accuracy part of the `E7.json` it finds and writes a new `env`, so the file no longer says which commit ran the accuracy. Today's file shows the same thing the other way round: `env` is `1096bbd`, and `params.clock` is the old provisional clock.
- **The ×1.2 holds because of the pair form, not plan line 300 as written.** The literal 3-component sum cost ×1.04 to ×1.22 in my toy job and ×1.16 to ×1.28 in `LiteralSum` (with its four arm steps). M4 has to keep the pair form; the proposal should say so.
- **`two_cross`** (an arm that mixes x and y, four pair terms) reads ×2.17 to ×2.46 in `E7.json` and ×2.03 to ×2.62 here, over ×2.2. The note reports it as out of gate, which is right for this row's scenes. A two-replay scene with a waveplate can exceed ×2.2.

## Claim table: accuracy rows of `E7.json`

확인 means my number agrees to the precision shown. **(구성상)** marks a row that cannot see a field (see the census).

| # | Row | Theirs | Mine | Verdict | Rerun |
|---|-----|--------|------|---------|-------|
| 1 | 스칼라 자기 재현 bit | True, 14 arms | True, 6 arms plus 4 on L5 | 확인 | `_more.py bits`, `_l5.py` |
| 2 | 단일 팔 x bit, y None | True | True, same arms | 확인 (구성상: `run_job` × exactly 1.0) | `_more.py bits`, `_l5.py` |
| 3 | 단일 팔 x bit, y 0 필드 | True | True. Planted y = 1e-7 changes 59,536 of 65,536 pixels (the rest are 0); 1e-9 changes none (below f64) | 확인. A real test: another loop, `_replay_terms` | `_more.py bits` |
| 4 | 두 팔 x·y·45° vs 스칼라 | 3.45e-16 | 3.24e-16; garbage 4.11e-16; my overlaps all +1 | 확인 (구성상) | `_more.py census`, `_job.py chain` |
| 5 | 직교 V, Jones 출력 | 2.22e-16 | 1.48e-16; garbage 6.7e-18 | 확인 (구성상) | `_more.py census` |
| 6 | 직교 V, 발광점별 기울기 | 6.97e-6 | job 6.87e-6, dense ref 6.79e-6 (det 128); mutual 3.11e-6 against 3.07e-6 | 확인 ±3 %. The limit is out of reach: ⟨α²⟩ ≤ 8.3e-6 at a = 1 mm | `_more.py tilt` |
| 7 | 직교 V, 2 replay | 4.35e-9 | 3.67e-9 (128 grid) | 확인, rounding of two maps | `_clock.py repro`, `_mix.py same45` |
| 8 | 직교 V, 3-D 합, 4단 | 5.10e-16 | identical at this commit; 5.43e-16 on the odd job | 확인 (구성상) | `_clock.py repro`, `_job.py odd` |
| 9 | 직교 V, 실제 거울 4단 | 3.31e-9 | 3.31e-9; arm power's own spread 5.5e-9 | 확인 (구성상: G = 0, only arm power is left) | `_more.py fourstep` |
| 10 | 거울 4단이 스칼라 V 재현 | usage 0.4208 | job 0.32898, dense 0.32836; each 0.9916 of its frame V, so the 0.8 % is physical | 확인 | `_more.py fourstep` |
| 11 | 직교 프레임의 스칼라 V | 0.03073 | job 0.03073 at the final grid; dense 0.02917 | 확인 | `_more.py far` |
| 12 | 무손실 소자 뒤 팔 전력 | 4.47e-16 | 4.42e-16; garbage 4.48e-16 | 확인 (구성상) | `_more.py census` |
| 13 | V = \|cos Δψ\|·V_s 편차 | 1.02e-14 | 1.03e-14; garbage 1.04e-14 | 확인 (구성상), see R5 | `_more.py census` |
| 14 | V = \|cos Δψ\|·§6.2 사용률 | 0.4007 | 0.406 with my own integral. At each Δψ the job's V and mine carry the same factor | 확인. This is E2's scalar V | `_more.py far`, `_job.py ss` |
| 15 | 한도 민감도, 89.9° | 1.7453e-3 | 1.7453e-3 | 확인 (구성상: cos 89.9° at V = 1) | `_job.py ss` |
| 16 | 기울기 V vs ⟨α_x²⟩ | 2.25e-5 | job 8.1631e-6, grid mean 8.1633e-6; dense 8.328e-6 | 확인, a formula against itself | `_more.py tilt` |
| 17 | 쌍 형식 vs 3-D 합 | 1.81e-10 | reproduced exactly on S-S and S-TS (difference 0.0). Against **my own** literal sum with x, y of two widths and a mixing HWP: 2.3e-4 to 3.9e-4; planted swap 0.019 to 0.050 | 확인, and past theirs: E7's mixing row has one amplitude, where an index swap cannot show | `_clock.py repro`, `_mix.py mix` |
| 18 | 픽셀 V: mutual vs 세기만 | 8.45e-11 | reproduced exactly (difference 0.0) | 확인 | `_clock.py repro` |
| 19, 20 | 45° 입력, 2 replay vs 스칼라 | 1.47e-9, 3.35e-9 | 1.47e-9, 3.36e-9 (128 grid) | 확인 | `_mix.py same45` |
| 21, 22 | 45° 입력, 전파 1회 vs 스칼라 | 3.14e-16, 4.13e-16 | 3.11e-16; garbage 4.11e-16 | 확인 (구성상) | `_more.py census` |
| 23 | x·y 섞는 팔: 2 replay vs 전파 1회 | 1.55e-9 | 8.3e-10 to 2.3e-9 | 확인 | `_job.py cross`, `_clock.py repro` |
| 24, 25 | x·y 진폭 다름 vs 스칼라 2회 합 | 1.45e-6, 5.25e-6 | Their row is the job against itself. Against mine, all five S-TS finals: arm power ratio 0.78125 (closed form 0.78125), V within usage 0.09 to 0.28 of the mean over the two widths. S-S: y alone 1.8e-3 to dense | 확인 | `_more.py tsfinal`, `_more.py ts`, `_job.py scale` |
| 26 | y 0 필드, 두 팔 전력 bit | True | True, mutual rel L2 0.0 | 확인 | `_clock.py repro` |
| 27 | 출구 D2 vs 스칼라 | 7.55e-16 | 7.55e-16; my overlaps +1; garbage 4.11e-16 | 확인 (구성상) | `_more.py ports`, `_more.py census` |
| 28 | 두 출구 간섭항 상쇄 | 1.45e-10 | 1.39e-10; garbage 1.9e-2 | 확인. It sees a field | `_more.py ports`, `_more.py census` |
| 29 | y 규칙 M = x의 M | True at 0.75 | same at 0.75; differs at 0.25 | 확인 inside 0.75, see R9 | `_job.py scale` |
| 30 | 체인 기저 vs Field.frame | 8.98e-16 | 8.98e-16 from my own basis loop | 확인 | `_more.py frames` |
| 31, 32 | 체인 vs E′ = −reflect(E) | 4.44e-16 | ≤ 3e-14 on 1,600 random chains to 13 mirrors with waveplates at any token; planted `+reflect` 1.44 | 확인 | `_job.py chain` |

## Clock rows, controls, notes, proposals, verdict

| Claim | Theirs | Mine | Verdict | Rerun |
|-------|--------|------|---------|-------|
| 44 clock rows | ratios, times | all 30 ratio cells recompute from the samples, 0 mismatches | 확인 as arithmetic. Provisional, on rule grids: the drain replaces them | `_clock.py recompute` |
| `one` ≤ ×1.2 | worst 1.048 | Jones takes 1 to 2 ms of a 0.7 to 5 s job: model 1 + 2e-3. Measured 0.96 to 1.05 across my runs, which is noise | 확인 불가 officially. **Only noise can fail it**: same code, same job. If it fails in the drain, read `splits_median_s.jones` first | `_clock.py cost`, `_clock.py double` |
| `two` ≤ ×2.2 | worst 2.028 | model (fixed + 2·variable) / total: 1.75 to 1.87. Measured 1.75 to 2.16 under load on one thread, 1.72 to 1.88 at 4 threads | 확인 불가 officially, model agrees. Margin about 10 % over a ratio that cannot pass 2 except by noise | `_clock.py cost`, `_clock.py double` |
| 60 s | S-S far over it | E2's scalar alone is 154 to 249 s on one thread | 확인 불가 officially. Expect 사용자 보고 from `two` | `_clock.py coverage` |
| 9 accuracy controls | all ok | run again at this commit: all ok, same numbers | 확인 | `_clock.py controls` |
| 3 clock controls | ok | first is a proxy: it reads `two`'s samples against ×1.2 and never plants anything in `one`. Other two: R4 | 확인 with those notes | `_clock.py logic`, `_clock.py double` |
| Note: S-S, S-TS pair factor +1, U-turn undoes itself | stated | mine: E_a = E_b, overlap 1.0 at x, y, 45° | 확인 | `_job.py chain`, `_ref.py` |
| Note: splitter's conductor sign changes nothing on an MZ | stated | with and without it: same overlap on S-S, S-TS, D1, D2, the odd MZ, Michelson | 확인 | `_mix.py bsign` |
| Note: ×0.814, ×1.548 at 4 threads | budget probe, S-S d = 397.5 | mine, final grids: `one` 0.96 to 1.04, `two` 1.72 to 1.88. Theirs read under heavier load | 확인 in order | `_clock.py double` |
| Note: `two_cross` 2.169, 2.459; `double` 3.533, 3.675 | rule grids, one thread | `two_cross` 2.03 to 2.62; `double` 2.6 to 3.1 on final grids, 4 threads | 확인 | `_clock.py cost`, `_clock.py double` |
| Proposal `ac42.tol_orthogonal_v` 1e-3 | plan's | plan line 411 | 확인 | plan |
| Proposal `ac42.factor_zero` 1e-14 | lane's | off-diagonal rounding ≤ 1.1e-16 at 60 mirrors, 0 and 2e-48 on the row's scenes | 확인, 100× margin | `_clock.py factor` |
| Proposals `ac38.vector_ratio_*` | 1.048, 2.028 | provisional | 확인 불가 until the drain | |
| Verdict 미완료 | | follows the code: no official clock | 확인 | `_clock.py logic` |

## Beyond the row

| Probe | Result | Rerun |
|-------|--------|-------|
| Odd difference in a job, (2, 3) arms, D1 and D2 | My overlaps equal theirs: x (in-plane) +1, y (s) −1, 45° 0. Point emitter: I rel L2 2.5e-4 to mine at y, 45° V = 1.1e-16 against scalar 0.9999999, energy D1 + D2 = 1 ± 1e-7. Extended, where the arms carry the tilt differently: V 0.5193 against 0.5192 (0.02 mm), 0.05283 against 0.05286 (0.2 mm) | `_job.py odd`, `_arms.py` |
| Non-planar, periscope (4, 2) | overlap −1 at every state (a half turn). Point: complex mutual 2.8e-4. 0.02 mm: V 0.2697 against 0.2696 | `_arms.py` |
| Non-planar, three mirrors against four (3, 4) | x alone 0 with no element in the path, V = 1e-31; 45° −1. Point: mutual 2.7e-4. 0.02 mm: V 0.5700 against 0.5698 | `_arms.py` |
| Three arms, one odd | I rel L2 2.3e-4 to 6.3e-4 to plan line 300 written out; a scalar sum would be 0.83 off at y | `_arms.py three` |
| Laser, tilted M_B, 1 and 2 mrad | in-plane overlap is cos 2α to 1e-15 (0.999998, 0.999992), s exactly 1. I rel L2 2.7e-16. Two replays refuse a laser ("a separate y input needs an LED source") | `_arms.py laser` |
| Non-uniform arm, map against the ray that lands on each pixel | 1.5e-7 to 6.9e-6, where the chief value is 0.014 to 0.098 off. Frame plane is the detector, ζ ≈ 1e-14 mm | `_job.py map` |
| Two arms, a lens in one, map route | I rel L2 3.8e-8 to 2.4e-7; the chief value is 1.8e-6 to 5.4e-6 off. Real and small at these NA, and well inside AC-42's 1e-3 | `_more.py twomap` |
| Defining plane (plan line 299) | `|det A|` ratio 0.42, 0.11, 1.106e-3 not degenerate, 8.96e-4 and 0 degenerate with the warning. So it trips at 1e-3. **At the threshold the map jumps from 1.7e-6 to 0.048**: past it the chief value stands in for the plan's matching by direction, which is not implemented (disclosed) | `_job.py map` |
| Inserts past the defining plane | The map route refuses any insert, and two replays refuse the map route, so the mix cannot be reached. The uniform route has no defining plane: chains with waveplates at any token match mine (row 31) | `_job.py map`, `_job.py chain` |
| A lens that turns the chief, then a mirror | `arm_jones` calls transmission the identity. The job rejects a decentred ideal lens (`paraxial_oblique`), so that cannot go wrong silently in P0 | `_job.py lensframe` |
| L5, which E7's accuracy rows never read while the clock times it | bits True; `two` on L5 against no L5 1e-6 to 6.5e-6; at d = 2199.5 final, I rel L2 9.6e-4 to mine, V 0.00447 against 0.00363 (inside tolerance 0.004); S-TS with L5 8.9e-7 | `_l5.py`, `_more.py far` |
| S-S at E2's finals against the dense sum | near: I 3.6e-4 to 1.8e-3, V 0.63638 against 0.63523, 0.20951 against 0.20808, 0.04555 against 0.04443. far: I 1.1e-3 to 1.4e-3, usage 0.39 to 0.45 | `_job.py ss`, `_more.py far` |
| S-TS at E2's finals against the dense V(Δ, d) | All five frames: usage 0 to 0.30; at Δψ = 60° the same with factor 0.5. For d = 133, Δ = 4: 0.3325 against 0.33188. Plan's table reproduced: 0.33188 (0.3319), 0.11052 (0.1105), 0.07692 (0.0769), 0.76551 (0.7655) | `_more.py tsfinal`, `_more.py ts` |
| Rerun path | `OPTRAY_BENCH_QUICK=1 uv run python scripts/bench_p0/e7_vector.py --accuracy`, then `--timing`: both exit 0 and write only to the quick folder. `test_e7.py` at the merged commit: 88 passed | shown; `uv run pytest scripts/bench_p0/tests/test_e7.py -n 1` |

One unexplained number, not chased: the lane's reference gives V(0, 0) = 0.99987 at S-TS d = 0, where the plan's formula and mine give 1. Usage 0.006, so harmless.

## The clock as a claim

| Question | Answer |
|----------|--------|
| How is the ratio computed? | The larger of median/median and max/max, per route, against scalar. Recomputed: 0 mismatches. A planted max/max of 1.3 with median 1.0 fails the row. |
| CPU or wall? | Provisional reads CPU (`process_time`, whose values in `E7.json` come in 15.625 ms steps, so about 1 % on the smallest job), official reads wall. CPU hides load but not its cache and thread effects: my 3-round CPU ratio on one frame moved from 1.75 to 2.16 between two runs. Treat provisional ratios as ±20 %. In `E7.json` a CPU-read row can hide a wall max/max over the limit (S-S L5 corners: 2.34, 2.27), and the official wall read does not look at CPU. |
| Which routes and cases? | `scalar`, `one`, `two` on `clock_table`: S-S 0, 3, 5, 7, 8; S-TS 0, 1, 2. Extras on S-S 3, S-TS 1. Now holds each scene's slowest (R1, R2). |
| Official path | Runs no accuracy, keeps the JSON's. Refuses a case with no E2 final and accuracy on rule grids. Both confirmed before E2.S-TS merged: three S-TS cases refused, 11 rule-grid rows flagged in the old `E7.json`. An older final passes (R3). |
| Can it say 합격 with a case untimed? | Yes by design: 4 of 9 S-S frames and 2 of 5 S-TS frames are never timed. With the slowest now in the table that is defensible. By reading, a route missing from a case raises rather than passes. |
| Can a control pass vacuously? | The first clock control is a proxy (above). The nine accuracy controls run the defect through the real estimator; the retardance control does so on 16×16 arrays, not the job, which is enough for a sign. None passes on nothing. `double` on L5 would fail, not pass (R4). |
| Rounds | 5 official, 2 once the first scalar sample is past 60 s. The `one` row could then pass on 2 samples, but `two` is about twice that and fails anyway, so the answer does not move. |

## Census: what can really fail

Run on random maps in place of the job's (`_more.py census`). Column two is on the job, column three on garbage.

| Row | Job | Garbage |
|-----|-----|---------|
| 두 팔 x·y·45° vs 스칼라 | 3.24e-16 | 4.11e-16 |
| 직교 V, HWP | 4.96e-17 | 2.24e-18 |
| 직교 V, 원편광 쌍 | 1.48e-16 | 6.66e-18 |
| 무손실 소자 뒤 팔 전력 | 4.42e-16 | 4.48e-16 |
| V = \|cos Δψ\|·V_s 편차 | 1.03e-14 | 1.04e-14 |
| 45°, 전파 1회 vs 스칼라 | 3.24e-16 | 4.11e-16 |
| D2 vs 스칼라 | 8.83e-16 | 4.11e-16 |
| 두 출구 상쇄 (control: this one sees a field) | 7.87e-10 | 1.86e-2 |

**0 or fixed by construction, 11 rows**: 4, 5, 8, 9, 12, 13, 15, 21, 22, 27, and 2 (bits through `run_job` × 1.0). These can only catch a wrong Jones product or a chain with the wrong sign; no field reaches them. Row 8 and 9 go through real fields, but orthogonal vectors drop them. Two more are a formula against itself or out of reach of their limit: 6 and 16.

**Can really fail, 19 accuracy rows**: 1, 3, 7, 10, 11, 14, 17, 18, 19, 20, 23, 24, 25, 26, 28, 29, 30, 31, 32. Of the row's own claims, that leaves the bit rows and `two`'s ratio as the real tests; orthogonal V ≤ 1e-3 is not one, as the lane's first note says.

**Clock**: `two` and the 60 s rows can fail. `one` can fail only by noise (see above).

The plan's row can't ask for more here: S-S and S-TS have uniform elements and equal parity, so the vector layer multiplies by +1 or by a chosen constant. The discriminating work belongs to the probes above, and to M4's AC-42.

## My estimators, planted defects

| Estimator | Good | Planted | Rerun |
|-----------|------|---------|-------|
| Basis rule against `E' = -reflect(E)` | ≤ 1e-15 | metal sign dropped: 2.0 | `_ref.py` |
| V and I on parity | | odd parity: same V, I rel L2 1.0 | `_ref.py` |
| V_area, dense sum | 0.2066 | M = 3: 0.3266 | `_ref.py` |
| Intensity, dense sum | | beam shift off: 0.214 | `_ref.py` |
| 3-D overlap | 0.9397 | Z dropped: 0.9698 | `_ref.py` |
| Lens sign, f = 100 | peak at +100, 28.5 | wrong ASM sign: 0.25 | `_ref.py` |
| Complex mutual against the job | 2.3e-3 (S-S), 5.2e-4 (odd) | conjugated: 0.179, 0.90 | `_job.py ss`, `_arms.py` |
| Chain against `ArmJones` | ≤ 3e-14 | `+reflect`: 1.44 | `_job.py chain` |
| My literal sum against the job | 2.3e-4 to 3.9e-4 | y fields swapped on one arm: 0.019 to 0.050 | `_mix.py mix` |
| Bit test | identical | y = 1e-7: 59,536 of 65,536 pixels differ | `_more.py bits` |
| Map against the rays | 1.5e-7 to 6.9e-6 | chief value: 0.014 to 0.098 | `_job.py map` |
| Clock rows | pass at 1.19, 2.19 | fail at 1.21, 2.21, at 80 s, at max/max 1.3 | `_clock.py logic` |
| Census | | a field-seeing row moves 7.9e-10 to 1.9e-2 on garbage | `_more.py census` |

My reference had two bugs along the way, neither in a number reported here. The unfolded lens image carried +L in y and the detector did not; its own planted checks caught that as NaN. It had no split coefficient on arms with unequal `r`, `t`; that showed as complex mutual rel L2 √2 and went away with the plan's `r = i√R`, `t = √T`.

## Ranges tried

- Δψ 0, 30, 45, 60, 85 (`ref`), 89, 89.9, 90°.
- S-S d, in jobs: 0, 132.5, 397.5, 1457.5 (near); 132.5, 556.5, 2199.5 (far, a = 1 mm), and 291.5 with M reduced. In the reference alone: 66, 133, 265, 400, 663, 1391.
- S-TS (d, Δ): all five finals; (0, 0), (133, 4), (400, 4); table points (0, 8), (66, 2).
- Reflections per arm: 1 to 7 in jobs, to 13 in chains, to 60 for rounding; differences 0, 1, 2, 3.
- θ_y/θ: 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4.
- Emitter: point, 0.02, 0.2 mm in odd and non-planar jobs; 0.05, 0.1, 0.5, 1 mm on the rule alone. Lens f: 30, 60, 200, 250, 400 mm, with `|det A|` ratio from 0 to 0.42.
- Grids: field 128, 256, 512; detector 64, 128, 256.

## Not checked

- Anything official: no official clock here, and every ratio is provisional under load. `E7.json`'s own clock is still on rule grids until the drain.
- The far frames d = 291.5, 1616.5 of S-S and any far frame on `two` other than L5, at full M: too slow against the budget. Near frames and d = 132.5, 556.5, 2199.5 stand in for them.
- A real ZMX lens in an arm under the map route: only ideal lenses. No high-NA case, so the matching by ray direction (not implemented) was not compared to anything; the chief value was only shown to differ by the local ray angle.
- A waveplate's dispersion and Fresnel coefficients: no code path holds them. Laser with different x, y amplitudes: refused by the route.
- S-L, S-L-B, S-D and the other E2 scenes under the vector layer: outside the row.
