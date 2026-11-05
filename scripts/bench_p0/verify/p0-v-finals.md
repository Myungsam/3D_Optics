# p0-v-finals: S-S and S-TS final combinations, independent check

Code under test: `e2_samples.py`, `e2_scene_S-TS.py`, `proto/fringe_job.py`, `proto/accel.py`, at `int/bench` 3f08390. Results read: `E2.S-S.json`, `.detail.json`, `E2.S-TS.json`, `.detail.json`, `.extra.detail.json`.

**No final combination on a listed frame is wrong, in either scene.** What fails lies off the listed frames, or in what a row can see. The job itself is right wherever I rebuilt it: against my reference's midpoint sum at the job's own M and N_σ it reads `|I|` ≤ 1.2e-6 (S-S L0), 3.4e-6 (S-TS L0), 3.3e-5 (S-TS final), 5.6e-6 (L5).

Reference: `p0-v-finals_ref.py`, written and self-checked before the lane's results or job code were opened (`p0-v-finals_table.py`, `_table_sts.py` hold its numbers from then). No `proto`, no experiment script, no `references.py`: numpy and scipy only. The scene comes from plan §7, §6.4b: every reflection composed numerically (each arm comes out a pure translation), the emitter's exact sphere of `led_section.point_field` read as the definition of the source, the paraxial lens, a Hankel transform with exact k_z for the on-axis beam, shift-and-tilt for each emitter, Gauss-Legendre over emitter and wavenumber.

Its distance from its own convergence: area V 1e-11, pixel V 3e-10 against 40 more nodes (`table.py`), S-TS area V 5e-12 against twice the wavelengths and 24 more emitters (`table_sts.py`). 2-D FFT ASM of an off-axis emitter against the form used: rel L2 ≤ 2.8e-7, phase ≤ 1.8e-6 rad. Plan's far table within 3.7e-5, §6.4b table within 4.9e-5 (its rounding). Sign test: f = +100 focuses at +100, flipped H keeps 7 % of that peak (`ref.py`).

Commands are `uv run python scripts/bench_p0/verify/p0-v-finals_<name>`. Each takes one slot and checkpoints under `p0-v-finals.ss`, `.sts`. "Usage" is `|V − V_ref| / (0.02·max(V_ref, 0.2))`. "I" with no other word is rel L2 with no free scale: the job's level is known (c_a c_b* = 1/4), and job and reference agree on it to 1e-6.

# S-S

## Refuted

**R1. The rule's floors M = 3, 5 do not hold `|I|` rel L2 ≤ 5e-3 (plan 276, 285, 665) at a dark port.** Every listed frame has d = a whole number of λ, so D1 is bright. On the scene's other port, or at d + λ/2 on D1, the same combination gives:

| Frame (a = 0.2, job at field 128, det 256) | M | V usage | I | With the lane's fitted scale | Frame peak / bright |
|---|---|---|---|---|---|
| D2, d = 5.3 µm (u = 0.02) | 5 × 5 | 0.001 | **3.92e-2** | 6.6e-4 | 0.001 |
| D2, d = 26.5 µm (u = 0.1) | 5 × 5 | 0.032 | **3.88e-2** | 6.5e-4 | 0.016 |
| D2, d = 50.35 µm (u = 0.19) | 5 × 5 | 0.116 | **3.77e-2** | 6.5e-4 | 0.058 |
| D1, d = 26.5 µm + λ/2 | 5 × 5 | 0.033 | **3.88e-2** | 6.5e-4 | 0.017 |
| D2, d = 66.25 µm (u = 0.25) | 15 × 5 | 0.022 | 3.93e-3 | 2.0e-4 | 0.099 |
| D2, d = 132.5 µm (u = 0.5) | 15 × 5 | 0.089 | 3.02e-3 | 2.0e-4 | 0.362 |

The job is right to its M (9e-7 against the midpoint sum). The rule is short: the midpoint sum's second moment of the emitter's phase misses by 1/M², so `V_M − V = (1 − V)/M²` and the error at arm phase θ is `(1 − V)|cos θ| / (M²(1 + V cos θ))`: 1/M² in the dark, 11 %, 4 %, 0.44 % for M = 3, 5, 15 (measured 1.10e-1, 3.92e-2, 3.93e-3). It is not one bad phase: at u = 0.1 it fails on 14.6 % of the OPD circle, at u = 0.19 on 24.7 %. M = 3 needs S/w ≤ 0.2 (a = 0.15: 1.10e-1); a = 0.2 sits at S/w 0.2001, so S-S lands on 5. L4 is what lands there, and `--brute` keeps L4, so no brute row can see this.

V stays inside its limit, and the shape too (fit 6.5e-4): it is the level of a dim frame, 2.2e-3 of the bright level at worst. So this is a decision, not a broken number: either the limit gets a normalization at a dark port, or L4 stops at 15 near V = 1. Rerun: `ss.py --d2`, `ss.py --between`, law `rule_scan.py --dark`, `--floors`.

**R2. `세기 rel L2 (조밀 기준)` cannot see a wrong level.** `e2_samples.score` fits a free scale that the plan's limit does not have. A V error is nearly uniform across the frame, so the fit takes it out. Lane worst 6.41e-4 (far 291.5); without the scale 1.73e-3 (d 397.5, lane 3.08e-4). All inside 5e-3, so no final moves. But the lane's M = 3 control reads 1.49e-2 where the job's intensity is off by **0.785** (area V 0.667 against 0.058), and R1 reads 6.5e-4 where it is 3.9e-2. Rerun: `ss.py --listed`, `--controls`; `i_rel_fit` and `i_rel_noscale` in `ss.py --report`.

**R3. `최종 vs 브루트포스` at u = 41.5 did not run the final.** `detail.brute[d_um=2199.5,far=1].final_row.config.levels` is L2, L4: it ran before L5 was adopted, so its 3.99e-7 is L0 straight against L0 ray. The closure holds by chain (L5 vs L0 straight 3.5e-6; L5 vs my midpoint sum 3.46e-6), but the row's title is wrong for that frame. Rerun: read the detail; `ss.py --listed`.

## Confirmed

My run at HEAD reproduces all 11 scored values of all 9 listed frames, bit for bit, so the four `NO_NUMBER_CHANGE` commits hold for S-S. Every M is also the plan's rule by my own formula (`rule_scan.py`, `rule_for`).

| # | Claim | Lane | Mine (every pixel of 256², dense reference) | Verdict, rerun |
|---|---|---|---|---|
| 1 | Pixel V, I ≥ 10 %: d 132.5, 397.5, 1457.5; far 132.5, 291.5, 556.5, 1616.5, 2199.5 | .085, .322, .375; .572, .647, .661, .357, .278 | .089, .351, .390; .619, **.736**, .708, .361, .281 | 확인 for the limit. Lane under-reads by up to 14 %: its 64² subset (mine on 64²: .672 at far 291.5) and `references.py`'s M = max(81, 40u + 1), which errs the same way as the job (V_ref +1.4e-4 at u = 2.5). `ss.py --listed` |
| 2 | Area V usage | .088, .320, .367; .359, .381, .401, .439, .452 | .092, .352, .396; .392, .397, .410, .445, .460 | 확인, same reason |
| 3 | Area V of the job | .63778, .21369, .05940; .12889, .05946, .03194, .01218, .00945 | same digits; reference .63662, .21219, .05782; .12732, .05787, .03030, .01040, .00761 | 확인 |
| 4 | I against dense | ≤ 6.4e-4 fitted | ≤ 1.73e-3 no scale, ≤ 5.5e-4 fitted | 확인 for the limit; R2 |
| 5 | Fields at 128² near, 512² far (`change` ≤ 6.7e-7) | | job vs midpoint sum at its M: I ≤ 8.9e-7 on listed frames, complex J ≤ 3.9e-5 of a small J. My reference never saw these grids | 확인, stronger |
| 6 | Absolute level, sign of the OPD in `mutual` | not tested | level 1e-6; job against conj J reads 2.0 at d + λ/4, against J 2e-3 to 0.24 (the rule) | 확인 |
| 7 | 1 × 1 mm emitter at u = 5.5, 10.5, 30.5 (earlier gap) | | rows 1, 2. M_y = 15 alone: usage 2e-4, I 4.7e-4, at u 2.5 to 41.5 (the lane's 2-axis row ran only at S/w 0.2) | 확인. `rule_scan.py --yaxis` |
| 8 | L5 magnitude, far frames | I vs L0 3.5e-6 to 5.7e-6, V ≤ 8e-4 | L5 vs my midpoint sum: 3.5e-6 to 5.6e-6, on +λ/4, +λ/2 too; V ≤ 1e-3 usage | 확인. `ss.py --l5` |
| 9 | Worst emitter under L5 | 2.37e-5 | L5 vs replay 2.37e-5; L5 vs my field 2.36e-5; replay vs my field 4.5e-6, level 1.000000 | 확인, exact. `ss.py --emitter` |
| 10 | J | −2.0220, −2.0000 | c_e = x_e(1 − s/f): −2.021995, −2.0 | 확인 |
| 11 | J's sign, a frame that can see it | J×−1 blind at integer λ; 1.23e-2 at near u 1.5 + λ/4 | Far u 1 + λ/4: **J×1 4.7e-6, J×−1 0.43.** Far u 2.5 + λ/4: 4.6e-6, 1.48e-2. Far u 41.5 + λ/4: I 3.6e-6, 6.3e-5 (blind), complex J 2.6e-5, 1.48e-2 | 확인: the sign is right. u = 41.5, the one frame in the final with L5, can show it only in complex `mutual`. `ss.py --l5` |
| 12 | Table's M rows, 2-axis row, no job | 5.479e-4 .0682; 1.243e-3 .1450; 8.335e-4 .1578; 2.311e-3 .4511; 2.224e-4; 1.638e-4 .0773; 1.410e-3 .5357; 1.045e-3 .6138; 8.254e-4 .2870 | same to 3 or 4 digits from my fields | 확인. `rule_scan.py --ladder` |
| 13 | Field tilt; far 256² refused | 1.4237, 1.389 to 1.392; 2.78 rad | same | 확인 |
| 14 | `nyquist` counts on the ray path | 16, 48, 80, 133 | same; ray vs my midpoint sum ≤ 1.14e-6 | 확인, near frames. `ss.py --ray` |
| 15 | Control M = 3 | V 186.04, I 1.49e-2 | 186.3 (64²: 186.07), fit 1.48e-2 | 확인; R2. `ss.py --controls` |
| 16 | Control no beam shift, far u 5.5 | V 10.41, dim 29.77, I 0.147 | 12.83 (64²: 10.38), dim 31.2, fit 0.147 | 확인; path read: `_no_shift_field` |
| 17 | Control u = M | V 0.802 | 0.80232 = overlap 0.80296 × 0.9992: V ≈ 1 as the plan says. The test `v ≥ 0.8` sits 0.003 under the overlap | 확인 |
| 18 | The 10 % gate cannot come down (plan 664) | `v_pixel_usage_dim` 1.14 at far 291.5, in params only | far 291.5: 1.20 at 1e-3, 1.01 at 1e-2, 0.82 at 5 %. Rule alone, a = 1: 0.89 at 5 %, 0.96 at 3 %, 1.09 at 1 %, 1.27 at 0.1 % | 확인. The result does not say this in `notes_ko`. `rule_scan.py --fine` |

## Non-grid frames at the same combination

- Job, 22 frames between the listed ones, with +λ/4 and +λ/2 (`ss.py --between`, `--far-between`). Near, u = 0.02 to 5.5: V ≤ 0.395, area ≤ 0.401, I ≤ 1.52e-3 bright, 3.93e-3 at M = 15 dark, R1 at M = 5 dark. Far, u 3.5, 4.5, 5.5 + λ/4, 10.5 + λ/2, 20.5 + λ/4: V 0.752, 0.746, 0.736, 0.709, 0.521; I ≤ 1.65e-3. Job vs midpoint sum ≤ 1.2e-6 on every one. D2 likewise, 6 frames.
- Rule alone, no job, every pixel, all arm phases (`rule_scan.py`, `--fine`): a = 0.2, u 0.02 to 5.5; a = 1, u 0.1 to 79.5, then 3 to 5 in steps of 0.1. Worst V at 10 %: **0.781** at a = 1, u 3.9, between the listed frames, so they are not the worst, and it still holds. Worst area 0.531 at u 79.5.
- Other emitter sizes (`rule_scan.py --sizes`): worst V at 10 %: a = 0.5 0.481, a = 0.75 0.621, a = 1 0.781, a = 1.25 0.919, a = 1.5 **1.10**. So a = 1, AC-34's scene, has a margin of 1.28 in V, and the rule crosses 1 near S/w 1.3 to 1.4. Plan 965 has this (`p0-v-space.md` R4); this says where. At a = 0.49, M = 5, the frame's own phase (d = 10.82 µm, not a whole λ) reaches 4.47e-3, inside the limit by 10 % (`--floors`).

## The ¼ protocol

- Chosen levels: field 128 near, 512 far; detector 256; M the rule's, δσ none.
- Near field 128 and detector 256 are the ladder's last rungs. They pass by 2000×, so they are not "the last that truly passes", only the last offered. Below: `field_grid` narrows its window at n ≈ 116, the tilt rule stops at n = 79, and with the rule broken 64² and 48² still read 2.7e-6 and 7.2e-6. The first failure is 40² at 3.08 rad (V 33.9). Far 256² is refused by the rule, not by a failure (p0-v-space: it would pass); the rule's floor there is 453. Rerun `ss.py --field-floor`.
- Rows unable to fail on S-S: `field_n` near (no rung fails; a rung would need 40²). `final` vs base on far frames, `m_scale = 1` where the rule ≥ 31: both marked not applicable, correctly. `area_usage` of the detector rows: only aliasing can move it (below).
- The M rows measure the rule's margin against a base that is not converged. At u = 1.5 the final reads V .158 against M = 31 and .351 against dense; at far u = 2.5, .077 and .619; the base itself is .193 and .541 from dense. Only the reference row sees that, and it holds. `chosen.m_scale` in the result is not what ran: the final has `m: null`. `rule_scan.py --ladder`.

## Trying to fail the detector rows (`detector.py`)

`e2_samples.detector_row` on my own 1024² maps, three frames (near u 1.5 + λ/4, far 2.5 + λ/4, far 5.5). Ladder past its last rung: dI 3.4e-7 at 256², 1.5e-6 at 128², 2.5e-5 at 64², 4.9e-4 to 5.3e-4 at 32² (passes ¼), 1.5e-2 to 1.7e-2 at 16² (fails). Lane's 9.5e-8 to 3.3e-7, and 1.2e-2 to 1.7e-2. Planted in the map:

| Planted | Reads | Row |
|---|---|---|
| I ripple 1 %, 2.2 px of 256² | dI 3.3e-3 | fails, right |
| I ripple 1 %, 3 px | dI 6.2e-4 | passes: the spline keeps the ripple to 6 %, fair |
| mutual ripple 20 %, 3 px; 2.2 px | dV 0.66 to 1.5; 3.2 to 6.9 | fails, right |
| mutual ripple 2 %, 3 px | dV 0.07 to 0.13 | passes, fair: the spline keeps it |
| mutual ripple at exactly the coarse pitch, 5 %; 50 % | area 0.72 to 2.5; 7.2 to 25 | fails: the area row is alive only here. Every other plant reads ≤ 0.005 |
| ripple 50 %, under the 10 % gate only | dI 8.8e-3 (arms), dV 7 to 25 (mutual, leaking at the gate's edge) | fails |

The rows can fail. 확인. On S-S only dI bites first, because the scene has nothing finer than the beam. Not checked: a defect special to a coarse job (no job runs here; `final` closes it on near frames).

## Verdict logic

- 미완료 follows from the row: timing pending. `recovery` L5 is on the row's list; `straight_path` is off it, and the plan says so (967).
- Limits are the plan's, except the free scale in R2. Nothing left the gate after failing: `v_pixel_usage_dim` was never a criterion (`git log -G`, since a1f82da).
- Clean: `env.git_dirty` false at ebd1a48; `final_commit` c7e027c, b35fc55, 08a68e9; `timed_refusals` empty.
- Each control runs the code it claims: read in `negative_controls`, `_emitter_terms`, reproduced in `ss.py --controls`.
- `summary_ko` says 음성 대조 4개 and the list holds 25: it counts `detail.negatives` only. Cosmetic.

## Planted in my estimators (`ss.py --plant`)

M = 3 × 3 near: V 28.6, I 6.4e-3. No beam shift near: V 2.03, I 1.1e-2. M = 9 × 5 far: V 7.0, I 5.2e-3. No beam shift far: V 23.7, I 0.23. A frame off by 1 µm: I 0.137, J 0.70. All trip.

# S-TS

Finals: field 128, detector 256, L1′ + L2 + L3 + L4, N_env 1, M and N_σ the rule's.

## Refuted

**R4. The centred 4-step frames do not cancel the envelope's slope; its row passes on the lane's two frames by the fringe's phase.** `four_step_frames`: "−1.5 centres them on the frame's own OPD, so the coherence envelope's slope cancels"; the result's note gives the off-centre mean as the cause. With a step δ = λ/4 of OPD, centred frames still read, first order, `V + ½·δ·V′(Δ)·sin(4πΔ/λ)`.

| (d, Δ) µm | Lane or job, 4-step usage | 4-step V / `mutual` V, job | Dense integrals alone |
|---|---|---|---|
| (133, 4), lane's | 0.4208 | .32898 / .33177 | 0.420 |
| (400, 4), lane's | 0.3429 | .10767 / .10904 | 0.348 |
| (133, **4.1715**) | **1.487** | .32290 / .31358 | 1.487 |
| (66, 4.1559) | **1.641** | .46180 / .44713 | 1.641 |
| (133, 5.2338) | **1.745** | .21738 / .21005 | 1.745 |
| (0, 5.2338) | **1.906** | .34259 / .33001 | 1.915 |

Same d, same M, 0.17 µm of OPD. The dense integrals read the same, so the job is right and the estimator isn't. Worst over one half wave of OPD, 13 of 35 neighbourhoods (d 0 to 663, Δ 0 to 8) go over 1, (133, 4) among them; (400, 4) stays at 0.64. The row cannot tell a good job from a bad one away from those phases. Plan 645 asks only for one cross-check, so this moves no limit. But AC-34's 4-step in M1 must not pick a frame by chance: read job and dense through the same estimator, or take more steps. Rerun: `fourstep.py` (no job), `sts.py --fourstep` (job, lane's config).

**R5. L3 does not hold `|I|` ≤ 5e-3 against brute force (plan 276) at a dark frame.** d = 0, Δ = λ/2, final combination: **1.17e-2**, with L0 at the same M and N_σ 5.5e-4. Against my midpoint sum: 1.20e-2, L0 3.4e-6. Dark level 2.8e-3 of bright, LUT linear error h²Γ″/8 = 1.7e-4 at 64 per FWHM. At 128, 256, 512 per FWHM: 5.35e-3, 2.2e-3, 7.2e-4; L1′ with no L3: 5.5e-4. Δ = 3λ/2: 3.08e-3, 5λ/2: 1.42e-3, inside. V is unaffected (usage 0.002). The lane's fitted scale reads 4.4e-4 here. Same class as R1, a level at a dark frame. Rerun: `sts.py --frames`, `--dark`, `--lut`.

**R6. R1 on S-TS.** d = 26.5, Δ = λ/2, M = 5 × 5: 2.95e-2 (L0 3.27e-2). d = 66, 133 at M = 15: 2.8e-3, 2.7e-3, inside. `sts.py --frames`, `--dark`.

**Note: the plan's LUT.** Plan 284 says Δ_FWHM/16; the job runs 64 (`LUT_STEP_OF_FWHM`, `lut_per_fwhm` in each final). Safe direction, and p0-v-time #35 covers it, but neither the plan nor `notes_ko` says the finals took 64.

## Confirmed

| # | Claim | Lane | Mine | Verdict, rerun |
|---|---|---|---|---|
| 1 | §6.4b signature | `BS1:T M_A:R Ta1:R Ta2:R Ta3:R Ta4:R BS2:R D1`, `BS1:R M_B:R Tb1:R Tb2:R Tb3:R Tb4:R BS2:T D1` | same strings; every part position and normal, the mirrors composed by hand: arm A translation (−160.5, 100.5, 0) for d = 0.5, arm B (−164, 100, 0) for Δ_t = 2 | 확인. `sts.py --signature`, `ref.py` |
| 2 | M, N_σ | 5, 15, 44, 24, 30; 12, 13, 12, 13, 13 | same from the plan's text | 확인. `sts.py --rule` |
| 3 | Pixel V, I ≥ 10 %: (133, 4), (1391, 0), (400, 4), (663, 2) | .084, .311, .161, .281 | .101, .234, .210, .307 | 확인 for the limit. Differences both ways, ±.08: `references.py` lacks the sphere's r⁴ and takes M = 81 + 40u. The job at L0 reads 0.000 against my midpoint sum |
| 4 | Area V usage | .089, .221, .163, .283 | .094, .237, .181, .307 | 확인 |
| 5 | Area V of the job | .33250, .04037, .11124, .10806 | same digits; reference .33188, .03942, .11052, .10684 | 확인 |
| 6 | I against dense | ≤ 8.42e-4 fitted | ≤ 8.97e-4 no scale, ≤ 4.4e-4 fitted | 확인 for the limit; R2 applies |
| 7 | §6.4b table, 35 cells | worst .330 (2-D), .351 (1-D) at (663, 0) | job's V against my dense: worst .356 there; lane's reference within 1.3e-4 of mine | 확인. `table_sts.py` |
| 8 | L1′, L3, N_env against L0 at the same M, N_σ, at I ≥ 10 % and below | `change` dV ≤ .024 at the base | N_env 1, against my midpoint sum, six frames: 10 % ≤ .023, 5 % ≤ .032, 1 % ≤ .056, 0.1 % ≤ .096. N_env ≥ 2: ≤ .006 at every gate, and falling (S-L-B's R6 of p0-v-time does not appear). L0 0.000. I ≤ 3.3e-5 | 확인: inside the limit by 10× and more. `sts.py --levels` |
| 9 | Final vs brute (ray L0) | 3.22e-5 at (133, 4) | final vs my midpoint sum 3.33e-5; ray L0 vs the same 3.3e-6, also at Δ + λ/8 | 확인. `sts.py --brute` |
| 10 | Table's δσ and M rows, 2-axis, no job | 12 rows: 1.295e-6 .0003 to 6.172e-3 .8773, 3.722e-4 | same to 3 or 4 digits from my fields | 확인. `sts.py --ladder` |
| 11 | Window frames | V 1e-7 to 4.6e-6; N = 21: V 0.6349 | 4.4e-7, 4.2e-7, 4.6e-6; 0.63486 (truth 0) | 확인. `sts.py --window` |
| 12 | Lane's 4-step frames | .42083, .34286; off centre 1.8706, 1.3470 | same digits, job at HEAD. Frames are the centred ones: `3dd5cc6` is an ancestor of `final_commit` df23607 | 확인; R4 for what it means |
| 13 | L5 with a spectrum (earlier gap; no final uses it) | none | right J at the final grid: V within .002 of L1′, I vs my midpoint sum ≤ 3.0e-5. J×−1: V 1.56 to 3.7, I up to 8e-2; at (1391, 0) blind (.262, 2e-4), OPD 0 is even. J×0.9: V .27 to .42, I 2e-3 to 5.1e-3, nearly uncaught | 확인, works; as blind to a small J as S-S. `sts.py --l5` |
| 14 | Off-grid, final combination | | 20 frames away from dark: Δ + λ/8, + λ/4, d 0 to 3000, Δ up to 16: V ≤ .301, area ≤ .300, I ≤ 1.3e-3. Past the lane's range: d = 3000 V .215, .185; Δ = −4 the same as +4 to all digits | 확인. `sts.py --frames` |

## The ¼ protocol

Field, detector and N_env all stop at their last rung, passing; δσ is the one rung that fails (N = 7 at (133, 4): .877, 6.2e-3; (400, 4): .558), and it does not choose. Rows unable to fail: at d = 0 every N_env and δσ row reads ≤ 4.4e-7 (V 1 for any samples, `chosen` there means nothing; the lane marks V, not these). `field_n`, as S-S. N_env 1 is the floor and passes everywhere I ran; only τ off fails (1.30 at (1391, 2)). Detector rows: the function holds (S-S above); lane's S-TS numbers not rebuilt on my maps.

The 4-step and `scans` rows run `scan_config`, N_env 3 at field 256, not the final N_env 1 at 128. It moves V by under 1e-4 at frames I compared (N_env 1 vs 3: .33250, .33250), so harmless.

## Verdict logic

- 미완료 follows from the row. `recovery` L1′ is on the list. `final_commit` df23607, `git_dirty` false at b149b91, `timed_refusals` empty, lead's bits 5 of 5; my area V agrees with stored rows to all printed digits.
- Limits are the plan's, except the free scale. **One row left the gate after failing:** the driver's 4-step frames read 1.87, 1.35, then `3dd5cc6` moved the frames so the row reads 0.42, 0.34, and the failing reading became a planted control that must read over 1. The lane reported both and the job is not at fault, but the new pass is R4's phase, so it isn't evidence. It is a change of method after a failure: for the lead to record.
- `L1′ 필요` on (133, 4) rests on the dim gate (`_caught` includes `v_pixel_usage_dim`): at 10 % plain L1 reads .66. At (1391, 0), (400, 4), (663, 2) it fails at 10 % (1.13, 1.73, 1.68), so the recovery stands.

## Planted in my estimators (`sts.py --plant`)

M = 3 × 3: V 2.29, I 7.3e-3. N_σ = 4 L0: V 35.2, I 0.24. Plain L1 at (1391, 2): V 1.30, I 5.9e-3. No beam shift: V 2.42, I 4.3e-2. All trip.

# Not checked

Official timing. The job at the base grids (field 512, detector 1024): base rows and maps are the lanes'; N_env rows at those grids. `--direct`. Far S-S on D2, and +λ/2 at every far frame (u 10.5, 41.5 only). Detector rows on S-TS maps. A defect special to a coarse detector. Emitters other than a = 0.2, 1 through the job (rule only). S-TS at a ≠ 0.2 or other bands (p0-v-time ran some).
