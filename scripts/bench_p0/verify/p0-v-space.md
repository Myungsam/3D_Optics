# p0-v-space: spatial coherence verification (S-S, S-TS, S-EV′, S-W′, S-LI and the driver parts they use)

Code under test: `proto/fringe_job.py`, `accel.py`, `sampling.py`, `references.py`, `e2_samples.py` on `int/bench` 9f4d864
(`proto/` unchanged since a192940, where the queue ran; only `e2_samples.py` moved, and the repairs were run on it).
Lane results read: `lane/p0-e2-ss` b35fc55 (22:44 UTC), `lane/p0-e2-sts` df23607, E2x c4d80d6 merged, E2.core 17a3a2b.

Reference: `p0-v-space_ref.py`, written from the plan before reading the code under test. Closed-form tilted Gaussian per
emitter, hand-unfolded arms; `p0-v-space_straight.Unfolded` reflects detector points through the scene's mirrors for
tilted and odd paths. Own checks: sign test (focus at +100, flipped lens does not), closed form vs plain ASM 2e-10 to
5e-7, wrong emitter sign 1.41, `references.py` agrees to 1e-8 (arms), 1.5e-3 (mutual, u = 41.5). The job's sphere is exact
where the closed form's is paraxial: 0.029 rel L2 on the field at w = 2, f = 100, common to the arms, so mutual reads
0.4 to 3 % against it at large shear; I, V and pixel V stay inside the limits. Scored at absolute scale on every pixel,
with the complex mutual term, which the lanes' best-scale |I| on 64² does not see.

Rerun everything: `uv run python scripts/bench_p0/verify/p0-v-space_all.py OUT_DIR` (one slot; about 40 min on the loaded
PC), or one step by the name in `STEPS`. `P0VS_SHORT=1` skips the slot for a chunk under 20 s. Commands below are
`p0-v-space_<script>.py <args>` under `scripts/bench_p0/verify/`.

## Refuted

No merged number and no running S-TS job is affected: every case below lies outside the frames the lanes run.

| # | Claim | Theirs | Mine | Rerun |
|---|-------|--------|------|-------|
| R1 | The rule's u is `max` over lit pixels (`_emitter_axis_rule`) | u = 0 when no probe pixel has both arms lit, no warning | S-S geometry, shear ≥ 3.5 w: M = 5, V_area 0.2022 vs 0.0118 (d = 7 mm, usage 47.6), 0.6418 vs 0.0060 (d = 8, usage 159), dim-pixel V 0.82 vs 0.005. d = 6 mm is right. S-S far u = 200.5: u = 0, M = 15, no zero and no badge | `driver.py overlap`, `driver.py rule` |
| R2 | `emitter_grid`: a product over 4096 zeroes the term only when coherence broke it, "true V is below the tolerance" (plan 262 keeps it for shift and imaging) | zeroes on any product | S-LI with a ≥ 0.42 mm (u = 0, V = 1): M 75 × 75, term dropped, I = I_a + I_b, truth 2×. u = 2.5, S_y/w = 50: true V 0.127, usage 32, no `untrusted`. 59 of 360 grid points zero a V above tolerance | `driver.py capz`, `mrule.py` (`code_rule`) |
| R3 | w is the detector beam radius (`_beam_width`, D4σ of the detector map) | collapses on a detector that does not resolve the spot | S-LI, ±5 mm 256² (39 µm): w = 0.52 µm vs 16.87, S/w 192, M [25, 161], term dropped. ±2 mm 64²: w = 2e-4 µm. ±2 mm 256² (15.6 µm): M 19, fine | `driver.py capz` |
| R4 | The M rule holds "화면 값" (pixel V, plan 663, F41 at S-S, S-EV only) | no term for u and S/w large together | Real job vs direct sum: u 5.5, S/w 2: 1.27; 10.5, 2: 1.32; 5.5, 5: 1.31; 10.5, 5: 2.71; 41.5, 5: 1.14 (limit 1). Closed form: above 1 for u ≥ 4.5 with S/w ≥ 1.5, 28 at (79.5, 50), 55 of 288 points. M needed: 58 vs 43, 105 vs 59, 417 vs 116 (over the cap). Failing pixels sit at the image edge (midpoint end correction scaled by S/w). Area V and I hold everywhere. AC-34's scenes pass: S-S ≤ 0.70, S-EV′ 0.29 | `driver.py pixelrule2`, `mrule.py` |
| R5 | `straight_path`: "no physics changes", straightens any flat-mirror and ideal-lens path | no test on the chief's angle at a lens | Tilted ideal lens, straightened, no warning: 3.0e-2 (5°), 0.37 (10°), 2.73 (20°) vs folded + patch. Spot at 10°: 20.14 µm vs 25.48 (f/cos θ with the Gaussian's zR, by hand: 25.4). v1.1 rejects this path (`paraxial_oblique`), so it needs p0-e1g's patch: an M1 condition, not a P0 number | `straight.py lens` |
| R6 | L5's wrong-J controls (J×0, ×0.5 listed as must-catch) cover J | sign not tested | See below: |I| and V are blind to J×−1 at the lane's frames | `l5.py near15 near15q far25 far25q far415 far415q far415off` |

### L5 answer: is |I| enough? Magnitude yes, sign no.
Every S-S frame has d = a whole number of wavelengths (d = 500 u λ at a = 0.2, 100 u λ at a = 1), so Re(mutual) is
stationary and |I| is first-order blind to phase. J×−1 on the symmetric grid, dI (limit 5e-3): u 1.5 near 1.35e-4 (lane's
number) → 1.23e-2 at d + λ/4; far u 2.5 9.1e-4 → 1.49e-2; far u 41.5 2.6e-5 → 6.8e-5, invisible on any frame. Complex
mutual catches it: 5.8e-2, 0.12, 5.5e-3 (1.48e-2 at λ/4). An offset grid catches it always: dI 0.156, 0.463, 0.411. Even
phase or u = 0 (S-EV′, S-W′): identical output, harmless. Magnitude: J×1.1 dI 3.0e-2 (u 2.5), 1.3e-2 (u 41.5); V alone
stays under its limit at u = 41.5 for every wrong J (0.97 at J×0), confirmed. At S/w = 0.2 J×1.1 reads 1.5e-3 uncaught, but
the true error is then inside the limits. Right J: L5 vs L0 1e-5 at S/w = 4.8, 8e-7 at far u 41.5. Suggested: assert J vs
`j_rays` at run time (a unit test only now) and add a λ/4 or offset frame. `mixed` (shear + 19.2 mm OPD): J×−1 pixel 123.

## Confirmed

| Claim | Theirs | Mine | Rerun |
|-------|--------|------|-------|
| VCZ area V, half-integer u | 0.1289 / ref 0.12746 (u 2.5), 0.00945 / 0.00764 (41.5), usage 0.36, 0.45 | line emitter, job / direct / |sinc|: 2.5: 0.12890 / 0.12736 / 0.12732, 5.5: 0.05946 / 0.05795 / 0.05787, 10.5: 0.03195 / 0.03044 / 0.03032, 30.5: 0.01221 / 0.01048 / 0.01044, 41.5: 0.00950 / 0.00770 / 0.00767; usage ≤ 0.45 | `driver.py far` |
| Pixel V with the beam shift, full pixels | ≤ 0.57 (64²) | far 0.61, 0.70, 0.65, 0.35, 0.28; near ≤ 0.38; the 64² subsample misses ≤ 2 % | `driver.py far`, `near` |
| Near S-S curve, field 128 = 256 | 0.21369, 0.63778 | same to 5 digits, power 0.99997 absolute | `driver.py near` |
| Plan 6.4b table | all cells | re-integrated, every cell equal to 4 digits | `ref.py` |
| S-TS job, 9 frames (d 0 to 1391, Δ 0 to 16) | core 0.087, 0.22 | L1′ + L3 and L0: usage ≤ 0.29, pixel ≤ 0.30, I ≤ 1e-3; L1′ vs L0 V within 1e-4. τ sign flipped: 3.56 caught. Δ flipped: V blind, mutual 0.52, pixel 3.5 caught | `sts.py table`, `plant` |
| Plan 685 out of date | line 257's 18√u | Its errors reproduce with its stale M: 17 → 0.00144, 32 → 0.00184, 15 → 0.00061. Job M 24, 44: 0.00072, 0.00096 | `sts.py rule` |
| M rule, area V | F29: 0.55 at u = 80 | six phase families, u 1e-3 to 80: worst 0.5515, no failure. 13√u fails 36.47 to 43.5 (0.00424). Past 80: zero within tolerance for area V (0.00395 at 80.5). Job's M = formula at every u; the boundary S/w 0.2001 gives 5 not 3 | `mrule.py`, `driver.py rule` |
| Intensity, beam shift | F31: 3.4e-3 | worst 3.37e-3 at S/w 5, M 15; falls past 50 up to 500 | `mrule.py` |
| S-W gives 16, not 15 | w 1.9915, S/w 5.021 | own ASM: exact sphere w 1.9906, paraxial 2.0002 → 3S/w 15.07. Real: the lens leaves spherical. S-W′ 15 | `driver.py sphere` |
| S-EV fails the tilt rule at 2048² | 2.321 rad, N ≥ 3027 | 2.3210, 3026.1, on ±10.024 | `ref.py` |
| S-EV′ targets | area 0.6812, phase 0.6854, dense 0.9881, 0.893 | direct 0.68081 (job 0.68216, usage 0.10), phase 0.68539, 0.98809, 0.89256. 0.6812 is the real-beam model with w(Z): overlap of a shifted beam is unitary, it goes with the waist w, closed form 0.68079. Scene's 0.9846, 0.8803 are wrong, as E2x says | `ref.py`, `driver.py ev` |
| S-EV′, S-W′ intensity, controls | 1.72e-3, 2.82e-3 | 1.91e-3, 2.92e-3 best scale, 2.41e-3, 3.14e-3 absolute. M = 3: pixel 10.9; no shift: 15.25, V alone passes | `driver.py ev` |
| `nyquist`: per axis, not vector | corner 1.968 at 512²; 192²: 3.71 fails, 2.97 / 4.20 passes | exact ASM, one emitter, I_a: 1.1e-4 flat from n = 1024 to axis 2.97, vector 4.20. Axis 3.10: 0.15 to 0.22. 3.17: 1.1. Vector 3.94 at axis 2.78: 1.1e-4. Whole job u 2.5: 512, 384, 256 identical (0.12889), 192: 0.188, usage 15. Why: `compose` takes the residual tilt out before it interpolates. The break is π minus the beam's own bandwidth, so π/2 leaves a factor 2 | `nyquist.py fields`, `job`, `detector` |
| Straight paths ≤ 7.5e-7 | S-T, S-TS, S-S at D1 | |I| vs ray: D1 3.4e-7, D2 (1, 3 mirrors) 3.8e-7, K-mirror (2, 5: mixed parity, offset grid) 6.6e-7, tilted mirrors ≤ 3.8e-7, up to 20 mrad in and out of plane (mutual up to 6.8e-6 at 20 mrad). No flip planted: 0.056, 1.61 caught. e1b 1, 2, 3 mirrors centroids right. Lens decentred 0.2 mm 4.5e-6; mirror 1, 5 mrad before a lens 1.7e-4, 8.3e-5: straightenable. S-S, far, S-T, S-TS, S-EV, S-W, S-EV′, S-W′, S-LI all straighten: no wrong refusal (S-L's lens arms not tried) | `straight.py parity`, `folding`, `tilt`, `mirrors`, `lens`, `refuse` |
| S-LI repair, closed-form imaging | 3.34e-3, 3.96e-3, 6.17e-3 | spot (0.04, 0) → u −0.0400000, (0, 0.03) → v +0.0300000; w 16.8723 vs 16.8704 µm; power 0.88354 vs 0.88357, both arms; M 18 vs 36 3.346e-3; vs analytic 4.38e-3, max 7.55e-3 (absolute scale); same points 7.3e-5. Folded path 1.2e-4, 2.2e-4, arm ratio 0.999978 | `sli.py table` |
| S-LI, unequal arms | not run | M1 + 2, 5 mm: arms ≤ 2.9e-3 vs closed form, V 0.64461 / 0.64476, 0.31917 / 0.31969, pixel 0.40, 0.72, arm ratio 1.00005 | `sli.py offset`, `offsetv` |
| Other LED scenes unaffected | same bits | S-S, far, S-T, S-D, S-TS, S-L-B, S-EV′, S-W′: coefficient ratio 1.0 exactly, r0 = source distance = 100, straight and ray. Only S-LI moves (0.375, 0.375; 1, 0.6) | `sli.py others` |
| Detector ladder repair | judged from the base map, cubic | `detector_row` on my direct-sum maps = an independent `RectBivariateSpline` to 2 digits. Lowest pass 32² (S-S), 64² (S-EV′, S-W′). 16² fails all. The old reading is 0.0 | `repairs.py det` |
| 4-step centred | 0.4208 (d 133), 0.3429 (d 400) | job 0.4208, closed 0.34; off centre 1.87 job, 1.26 closed; π/4 step 4.7 to 22. Off centre cannot trip at Δ = 0 (0.005): no slope there | `repairs.py four` |

## Comparisons that are 0 by construction (the lead's question)
- `final` vs `base` on far S-S (d 1616.5, 2199.5): `change` exactly 0.0. Final differs from base only in det_n and `change_from` reads the common pixels, so "최종 vs 기준점" cannot fail there. Same flaw as the old ladder, harmless now that `detector_row` judges det_n.
- `m_scale = 1.0` where the rule's M ≥ 31 (d 1457.5, far): the row is the base. A first rung, harmless.
- E2x.S-EV-lowtilt, S-W-lowtilt, merged: `det_n` rows 512, 256 still 0.0 from the old ladder, and `chosen det_n = 256` comes from them. It holds (64² passes), but the rows are stale. S-LI was rerun.
- E2x.S-LI "두 팔 전력비 | straight": exactly 0.0, both arms are one twin. thin and ray are real (−2.2e-5).
- V rows on S-W, S-W′ and S-S d = 0: usage 1e-13, V = 1 by construction. Only I can fail. Listed as criteria.
- `--brute` keeps L2 and L4, so it cannot test L4. Only the 2-axis scan does, once per scene.
- `score` reads 64² pixels whatever det_n: blind to det_n by construction, as designed.
- Related, not zero: integer-λ frames (R6). Also a fringe row is stricter than the plan: analytic fringes at 5.65 px per fringe read 2.2e-3 > 1.25e-3, so 4 px (plan 272) cannot pass ¼ of the limit; for the S-T lane.

## Verdict logic
E2.S-S 미완료 and E2.S-TS 미완료 follow from the row: timing pending. E2.S-S's note says `--brute` closes the straight path; its `brute` rows are empty at b35fc55, so that closure is mine alone so far. S-S far ran u = 2.5, 30.5, 41.5 only; 5.5 and 10.5 are covered here on a line emitter. E2x clean at c4d80d6. E2.core comes from a dirty tree (17a3a2b, `git_dirty` true). Checkpoint hits in E2.S-S come from a8f734b, c7e027c.

## Planted defects that tripped
No beam shift 2.1, M = 3: 28.5, offset reference I 0.32, wrong detector coefficient mutual 2.0 (`driver.py defects`). Also τ sign, Δ sign, no flip, π/4 step, 13√u, M = 3 at S/w = 5 (0.2702, F31), fixed M at u = M (1.0), flipped lens, wrong emitter sign, J×−1 on offset grids.

## Not checked
S-EV and S-W through the job at 2048² myself (lane's numbers, with my reference). Per-emitter rebuild. Timing. S-TS final grids and `--brute` (lane unfinished). L5 with a spectrum. The full 1 × 1 mm emitter at far u 5.5, 10.5, 30.5 (line emitter: the y axis moves V under 1e-4 in the phase integral). Fringe-scene detector ladders (S-T). `theta` tolerance for R5.
