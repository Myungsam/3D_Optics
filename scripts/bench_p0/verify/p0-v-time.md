# p0-v-time: temporal coherence, independent check (S-T, S-D, the driver)

Tree: `lane/p0-v-time`, merged up to `int/bench` 9f4d864. The checks ran on c7d3ed1 and 16184ff. `proto/` job code did not
change between them or up to 9f4d864 (only `proto/vector_field.py` was added). Lane results read: `E2.S-T*` (14eb11e run,
merged), `E2.S-D*` (e606dd8 run, merged), other lanes' worktree files for the census only.

**Nothing here invalidates a merged number or S-TS's running jobs.** The job is right wherever I could rebuild it. What fails
is a rule that cannot see what it should (R1), and test rows that cannot fail (R2, R3).

Rerun: `uv run python scripts/bench_p0/verify/p0-v-time_<script>.py <section>`. The key in the last column is
`<script> <section>`. Sections over 20 s take `common.cpu_slots(1)`. `p0-v-time_all.py <logdir> <script>:<sections> ...` runs
several under one slot. Heaviest: `jobs sd` and `ts frames` (L0 per wavelength), several minutes each on a loaded PC.

Own references, none importing `proto.*` or `references.py`:
- `refs`: spectrum, Sellmeier typed from the catalogue, dense FT. `rule`: the N rule against dense FT.
- `wave`: exact reflection of detector points into source space, one ASM per wavenumber, sign test (f = 100 focuses at +100:
  axial I 128, 6189, 133 at 90, 100, 110 mm). Two field models: `gauss` (what `references.py` assumes) and `sphere` (exact sphere
  × paraxial lens × emission amplitude and cone, what the job builds).
- `ts`: own S-TS unfolding from §6.4b coordinates and own emitter sum.

## Refuted or weakened

**R1. L3's node test (plan 284, `accel.lut_decision`) is blind to the phase that matters.** It reads only the reference term
`Δ_ab(P; σ)`. In a `plane` representation that is exactly 0, and the chromatic phase sits in `û`.
- S-L-B 30 nm: `plane` at ±2 s with r-term exactly 0.000, `sphere_exact` R = +2627, −2821 mm only at the band edges. The 8.16 rad
  the rule reads comes from that switch, measured from the two edge builds under its linear-in-σ assumption.
- Same scene, narrower: 20 nm reads 3.45 rad and `direct`. 15 nm reads **0.0 and `ok`**, with `û` holding 2.19 rad lit and 0.47
  bright at the band edge. L1 at one node against L0 there: V usage 0.159 at 10 %, **1.76 at 1e-3**. 10 nm 1.15, 5 nm 1.23, 2 nm 0.21.
- The decision flips with a representation threshold, not with physics. The test needs the phase of `û_a û_b*` as well.
- No running job is affected: S-L-B at 30 nm lands on `direct`, the plate has `û` 0.000 rad (α = 0, lit) and S-T at most 0.017 rad.
- The criterion `S-D: L3 규칙 0.0 ≤ 0.05` is 0 by construction.

**R2. S-L-B's `포락선 FWHM 편차 (브루트포스 기준)` cannot fail.** The rule picks direct, so "규칙" and "브루트포스" are bit identical at
the base and all 3 scan offsets I ran. Its L3 is never exercised. With the rule off, L1 + L3 at one node reads I 8.1e-4, V 0.166
against L0, so the rule's direct is safe but not needed at the 10 % gate.

**R3. Other protocol rows that read 0 by construction** (the lead's question; `zero census`, `zero plants`).

| Class | Where | Absurd value planted | Reads |
|---|---|---|---|
| Balanced, V = 1 for anything | S-T α = 0 | N_σ = 3 | V 2.8e-14, I 1.6e-7: no row can fail |
| same, emitters | S-S d = 0, S-TS d = 0 (S-W, S-LI per census) | M = (1, 1) | V ≤ 8e-12; I 9e-3, 1.5e-2 can fail |
| Window empties the lit pixels | S-T (2, 33), S-D −213 | N_σ = 3, field 32 | V exactly 0, I ≤ 1.8e-4: no row can fail |
| Self-comparison | `m_scale = 1.0` when rule M ≥ 31 (S-S d = 1457.5, far 2199.5) | | 0.0 exactly: base against itself |
| Self-comparison | `final` when only the detector differs (S-S far 2199.5) | | 0.0 exactly |
| V criteria on S-W, S-W-lowtilt | criteria 1e-13 to 1e-16 | | V ≡ 1, only I tests anything there |
| No rung fails | `field_n` on S-T and S-D | field 32², 8 frames | V ≤ 3.5e-3, I ≤ 1.8e-4: the ladder's floor 128 has no failing rung |

Effect on accuracy: none, the job is right at these frames. But each frame's `chosen` and `ac38.*` proposal from such rows carries
no information. Suggest `not_applicable`, as `det_controls` already does. Controls showing the same plants do fail elsewhere:
S-T α = 2 N_σ = 3 usage 193, offset 6 249, S-D x = 0 72, S-TS d = 133 M (1, 1) 28, S-S u = 1.5 187.

Two more with the same shape, which I closed: L2 is on both sides of every comparison, and on against off is **bit identical**
(S-T, S-T L1 + L3, S-D, S-L-B). `i_rel_l2_ref` fits out the scale, so a global factor would read 0; own maps without a fit read ≤ 2.2e-5.

**R4. The same-estimator demod gate is fair to the job but cannot test the estimator, and it did not need to replace the absolute gate.**
- Fair: a real V error reads the same as pixel V (M × 0.98: 1.000 both). It adds what pixel V cannot see: 0.5 rad phase ripple,
  period 1 mm, reads 1.82 against pixel V 0.000.
- Blind: `v_map` planted × 1.3 reads 0.020 to 0.046, while the absolute value reads 13.8 to 18.5.
- Blind like the 10 % gate: N = 15 reads 0.19, N = 16 0.043 (rule 26), piston and carrier ≤ 0.5 % read ≤ 0.043. `I` rel L2 catches
  piston 0.5 rad (2.2e-2) and carrier +0.5 % (1.5e-2), not carrier +0.1 % (3.1e-3).
- Width 0.4 with the background removed passes the **absolute** gate: worst 0.744 on S-T, 0.514 on S-D (own demod = `metrics`
  to all printed digits). Lane table: planted N = 14 reads 1.855 there. Suggest gating absolute at 0.4 as well.
- Leaving the gate after failure is not in E2's recovery list (plan 406); it is the lead's recorded decision.

**R5. "L0 holds to 1e-4 (0.984), L1 + L3 to 1e-6" reverses against a reference with the r⁴ term.**
- At (2, 6) against own `sphere`: L0 0.006 to 0.008 down to 1e-6, 0.019 at 1e-7. L1 + L3 0.29 at 1e-3, 0.75 at 1e-6.
- L1 + L3 looks better only because it omits the same chromatic term the paraxial reference omits.
- 0.984 is the reference's gap, not the job's. With the term in the reference, the gate could go to 1e-7 with margin about 50 and
  still catch every plant: N 16 4.52 at 1e-3, N 12 2.77 at 1e-4, N 21 131 at 1e-4, N 18 2.38 at 1e-5.

**R6. Error does not fall monotonically with N_env when `û` holds chromatic phase.** S-L-B rule off against L0, V usage at 10 %:
N_env 1: 0.166, 2: 7.63, 3: 1.89, 5: 1.58, 9: 0.93, 17: 0.20, 33: 0.049. `I` at 2 nodes is 5.9e-3, over the limit. The driver's ladder
(9 down, stops at first failure) stops at 9 and never sees 1. The rule's "more nodes" path crosses worse counts. Hats blend `û`
linearly across more than a radian. S-TS is unaffected: L1′ takes τ out, env 3 is better than env 1 everywhere I ran.

**R7. The spacing limit against `λ0/(2 sin α)` holds only at the V peak.** The carrier is σ*(D). Correct job, S-D off peak: 1.59 % (L 10,
x 15), 1.69 % (x −15), 3.42 % (x −30), 2.72 % (L 5, x 15), 1.09 % (L 2, x 5), V fine (usage ≤ 0.026). S-D's criterion runs only at
x = 0, so it passes. Own exact S-T data: 0.47 % at offset 6, 0.81 % at α = 1 offset 5, under 1 % wherever V_lit ≥ 0.2. Local σ from
own FT: −0.44 % at D = 6, −1.25 % at D = 10.

**R8. Small plan and docstring numbers, all harmless against the tolerance floor 0.004.**
- F17 "30 nm ≤ 3e-5": own 4.8e-5 to 6.7e-5.
- F32 window edge "≤ 4.1e-8" holds at L = 10 (3.9e-8), not L = 50 (8.7e-6). "100 nm ≤ 2.9e-6": own 1.6e-4.
- F17a "≤ 9.6e-13, L = 0 to 50": refuted by the same numbers.
- Plan §6.5 full group width 182.4 at L = 10: own 187.1 (first-order band), 187.3 (job's band), lane 187.3. One-sided 100.3: 100.63.
- Driver docstring "Fourier passes 16² (I 2e-5 on S-T)": true at α = 0 only (2.3e-5). Tilted frames read 0.63 to 0.81.

## Claims

| # | Claim | Lane or plan | Own | Verdict | Rerun |
|---|---|---|---|---|---|
| 1 | Δ_FWHM dense; closed form | 8.264; 8.257 | 8.2644; half-power 8.2569, first order 8.2635 | 확인 | `rule forbidden` |
| 2 | Rule N per frame | 12 13 14 17 22 26 32 32 | same; D_max 0, 3.019, 6.075, 12.300, 25.200, 34.706, cap | 확인 | `refs`, `jobs st` |
| 3 | 22 and 32 against plan 21 and 48 | | Same formula. 21 is at D_max 24, first order; exact geometry gives 25.2. 48 is at raw 90; the window caps it at 49.5 | 확인, 22 and 32 are right | `refs` |
| 4 | N = 32 needs the window | | on: V 8.5e-6; off: V 1.000 at 75.95; N = 48 off: 9.5e-6 | 확인 | `rule frame` |
| 5 | Rule's margin, lowest N at 10 %, 1e-3, 1e-4 | 7 9 9; 9 12 13; 15 17 18 | same on analytic beams; N 14 reads 1.86 (lane 1.87) | 확인 | `gates ladder` |
| 6 | Cap 2·spread + 6Δ inside the window, 2 to 100 nm × L 0.1 to 50 | | err ≤ 5.7e-4 | 확인, past the lane's range | `rule bands` |
| 7 | Job L0 against own wave, S-T, 8 frames | | usage ≤ 0.008 to 1e-6; complex mutual ≤ 2.9e-4 where V is defined; absolute I ≤ 2.2e-5 | 확인 | `jobs st` |
| 8 | `references.py` independent of the job | | Code yes. Against own `gauss`: V ≤ 0.034, I ≤ 7e-5, complex ≤ 2.1e-4. It shares the scene file; own unfolding from plan coordinates closes that | 확인 | `jobs st` |
| 9 | Final rows S-T | 7 frames | every I and V to 4 digits | 확인 | `gates rerun` |
| 10 | Stored OPD scan; FWHM | 8.26472 | \|V − ref\| ≤ 1.3e-4; own 8.26440 | 확인 | `rule scans` |
| 11 | Straddling frame: 25142 pixels kept, V 1.92e-4, N 21 V 0.526 | | same | 확인 | `gates rerun` |
| 12 | N = 21: \|γ\| 1.000, V 0.513 at 49 µm | | \|γ\| 1.000, V 0.520 at the pixel within 0.05 µm; centre 49: V 0.995 | 확인 | `gates alias` |
| 13 | 10 % gate misses both plants, 1e-4 catches | 0.053; 17.5; 131 | 0.018; 17.4; 132 | 확인 | `gates alias` |
| 14 | Window blanks lit pixels 38, 92, 100 % at centre 49, 57, 67 | | same, 27541 pixels | 확인 | `gates ladder` |
| 15 | Correct job 0.984 at 1e-4, reference gauss | 0.984 | 0.951; reference gap 0.034 | 확인; reading refuted, R5 | `jobs st`, `jobs plants` |
| 16 | Floor follows f⁻³ | 0.610, 0.082, 0.024, 0.019 at 1e-3 | no job: 0.574, 0.061, 0.005, 0.000. The lane's flat floor 0.02 is `references.py`'s table | 확인 | `jobs floor` |
| 17 | ln(I ratio) at r = 2, 3, 4, 5 | −0.0001 −0.0055 −0.0233 −0.0623 | −0.0001 −0.0054 −0.0230 −0.0619 | 확인 | `jobs floor` |
| 18 | Dim V is single-precision rounding | 5e-6, 1.9e-4, 2.7e-3 at 1e-4, 1e-8, 1e-10 | double flat 4.4e-6; single 6.4e-6, 2.4e-4, 3.8e-3 | 확인 | `gates single` |
| 19 | Estimator alone at width 0.2, 0.3, 0.4 | 2.69, 1.26, 0.74 | 2.697 at 0.2, 0.744 at 0.4; first order σ_x²[∂ln b ∂V + V″/2]: 2.84, 0.79 | 확인 | `gates demod` |
| 20 | Same-estimator gate | 0.040; N 14 1.82 | 0.040 to 0.043; 1.822 | 확인; reading weakened, R4 | `gates plants`, `gates transfer` |
| 21 | Forbidden quadratures | 0.4622; 0.931 0.967 0.956 0.908 | same | 확인 | `rule forbidden` |
| 22 | Detector: dI at 512², α = 2 | 1.863e-3 | 1.863e-3; also 1.059e-4, 2.002e-3, 1.051e-4, 7.09e-6 | 확인, 4 digits | `zero detector` |
| 23 | 1024² minimum at α = 2 | | Holds at offset 0 only under the ¼ rule: offset 3 reads 1.08e-3, offset 6 1.7e-4 at 512² | 확인, see note below | `zero detector` |
| 24 | N-BK7 n, n_g, d²n | 1.519584, 1.54926, 0.3075 | 1.519584, 1.549260, 0.30749 | 확인 | `refs` |
| 25 | Dense Δ_peak L = 1, 2, 5, 10 | 549.393 1098.563 2745.811 5491.369 | 549.396 1098.560 2745.823 5491.367 | 확인 | `refs` |
| 26 | Peak 1.2 µm under the table at L = 10 | +1.231 | 1.233 | 확인 | `refs` |
| 27 | W, V_peak | 49.388, 0.40906 at L = 10 | 49.39, 0.40906; L = 1, 2, 5 alike | 확인 | `refs` |
| 28 | −213 outside window ±150.17 | | D_g −0.0012, spread 100.63, window 150.17; job 150.174 | 확인 | `rule caps`, `jobs sd` |
| 29 | Plan's −213 frame cannot test N with the window on | V = 0 | N = 3 reads V 0.0 | 확인 | `zero plants` |
| 30 | Cap control −145 | rule 1.09e-5; N 73 0.1393, 34.82 | 0.1393, 34.82; job against own wave 34.819 | 확인 | `rule caps`, `jobs sd` |
| 31 | Window off −213: rule 2.16; N 73 19.97; −240: 0.0973 | | 2.16; 19.97; 0.0973 | 확인, exact | `rule caps` |
| 32 | Job against own wave, S-D L 2, 10, 50, α = 2 | | V ≤ 0.004 at 10 %; complex ≤ 1.1e-3 | 확인, L 50 past range | `jobs sd` |
| 33 | Job OPL fit against own Sellmeier | | offset 0.000000 µm, phase ≤ 4.1e-5 rad, group ≤ 1.1e-3 µm, K = 6 | 확인 | `jobs fit` |
| 34 | S-D frames across the window, α = 0 | ≤ 0.0136 | L 2, 10: ≤ 0.012 against own γ | 확인 | `gates sd` |
| 35 | L3 LUT, F27 | ≤ 0.0027 (per 16); job uses 64 | 2.7e-3, 1.4e-3, 8e-4 at L 0, 2, 10; per 64: 1.7e-4, usage 0.019; 2 to 100 nm alike | 확인 | `levels lut` |
| 36 | Hat weights sum back | | gap ≤ 3e-17, none negative | 확인 | `levels hats` |
| 37 | L1′ τ | | fit within 7.7e-3 µm of the plane wave at x_e 0.1 (r⁴ term), 2e-3 rad at 1 s | 확인 | `ts tau` |
| 38 | L1′ + L3 against L0 | S-TS 0.006 to 0.014 | d 133, 1391, 3000, OPD 0 to 8, a 0.2 and 0.4: env 1 ≤ 0.014, env 3 ≤ 0.002 | 확인, past range | `ts frames` |
| 39 | L1 without τ fails | 2.18 at d 3000 | 2.13; a 0.4: 1.48, 1.62 | 확인 | `ts frames` |
| 40 | §6.4b table | 35 cells | all to 4 decimals, usage ≤ 0.012 | 확인 | `ts table` |
| 41 | Job on other bands, 2 to 150 nm, 400 to 1060 nm | not checked by lanes | usage ≤ 0.24 at 10 %; at 1e-3 up to 1.27 (L0, 100 nm, against `gauss`, the r⁴ gap not separated there); S-D ≤ 0.028 | 확인, past range | `jobs bands` |
| 42 | S-L-B direct bit identical | | True, 4 runs | 확인; R2 | `levels direct` |
| 43 | Every S-T and S-D negative control runs the code it names | | read in code; 5 rerun | 확인 | `gates alias` |
| 44 | `프레임 중심 D_max` control `ok` | true | Caught only by `v_pixel_usage_dim`, not a criterion. Criteria pass the defect (0.05) | verdict logic, known G0 item | code, `gates alias` |

Detector note (#23). The kernel sets the requirement, and the law holds across frames: pure-fringe cubic read-back error ×
fringe energy (0.52 at balanced α = 2). At 5.65 px/fringe that gives 3.57e-3 × 0.52 = 1.86e-3. The ¼ limit asks for about 6.2 px/fringe.
Plan 272's Nyquist 4 px at σ_hi (4.44 at σ0) leaves 5.9e-3 at a balanced frame, over the hard 5e-3 under this kernel, so the two
standards disagree. A detector row runs no job, so it cannot see a defect special to a coarse grid; the final row closes that.
16² and the sub-Nyquist controls do fail.

## Planted defects outside the driver's controls

At S-T (2, 6), through `e2_samples.score` (`gates plants`). Gate reads are V at 10 %, I rel L2, and whether the row catches it:

| Plant | V 10 % | I rel L2 | Caught? |
|---|---|---|---|
| None | 0.047 | 1.41e-3 | |
| Spectrum without λ² | 0.391 | 2.81e-3 | **passes all** (true effect under the limits) |
| Band cut ±3 s_σ | 0.540 | 2.12e-3 | **passes all** |
| Band cut ±2 s_σ | 8.97 | 1.76e-2 | yes |
| Centre +1 nm | 0.597 | 6.38e-3 | yes, I only |
| Centre +3 nm | 1.70 | 1.74e-2 | yes |
| FWHM +3 % | 4.18 | 4.02e-3 | yes |
| FWHM +10 % | 12.9 | 1.13e-2 | yes |
| L3 carrier e = 2e-4 (α = 2, offset 0) | blind | 3.64e-3 | **passes** |
| L3 carrier e = 1e-3 (α = 2, offset 0) | blind | 1.44e-2 | yes, I only |

S-D at α = 0, L = 10 (`gates sd`), usage over 17 frames:
- `D_spread` halved: 0.146, **passes and is harmless**, N falls from 112 to 73 at most; on these frames the window and cap carry a margin of 2.
- OPL fit K = 2: 24.1. K = 3: 1.14. K = 4: 0.064, with `opl_chebyshev` warning 17 times, which no gate reads.
- GVD off 1 %, 3 %, 10 %: 0.175, 0.545, 1.815. The W ±2 % gate should catch 3 % (inferred, not run).
- Group delay +1 µm: 2.56. +3 µm: 7.46.

## Ranges tried

- Spectral rule: Δλ 1 to 100 nm, D_max/Δ_FWHM 0 to 120 (`rule table`).
- Cap: L 0.1 to 50 at 2 to 100 nm. 200 nm leaves the glass range and was skipped.
- S-T: all frames. S-D: L 1, 2, 5, 10, 50.
- L1′: a 0.2, 0.4; d up to 3000; OPD 0 to 8.

## Not checked

- Official timing.
- The job at field 512 or detector 1024: my job comparisons ran at field 128 (64 in the α = 0 scans), detector 128 to 512. Base maps
  are the lanes'.
- S-TS results themselves (not finished); emitter rule M and S-S (p0-v-space).
- S-L-B's ray reference. N_env = 3 under the rule at narrower bands.
- L5, L6, cubic LUT. L1′ on a lens arm. Glass other than N-BK7, non-normal incidence.
- Census values for lanes not yet merged may have moved (S-L, S-L-B, S-TS: read from worktrees around 06:10).
