# Verifier p0-v-lens: E1g (oblique ideal lens) and E1d (two-arm sum)

References were written before the lane's results and code were read: `p0-v-lens_refs.py` is numpy only (exact `deflect`
ray fan, first-kind Rayleigh-Sommerfeld integral from the lens plane with flux conserved per ray, mirror images of the
waist with the closed-form Gaussian). The patch and `sum_arms` appear only as the thing tested.

Rerun: `E1G` = `uv run python scripts/bench_p0/verify/p0-v-lens_e1g.py <check>`, `E1D` = the same with `p0-v-lens_e1d.py`,
`REFS` = `uv run python scripts/bench_p0/verify/p0-v-lens_refs.py`. All at 0.6328 µm. Px are those of each plane's grid.

## Should the strict centroid reading be the gate? No.

Keep the chief as the row's gate and keep the verdict 복구, but report the omitted term to the user at G0.

1. The term is real physics. The RS wave, the Gaussian-weighted fan and the closed form agree to 1e-5 µm, so the true
   centroid is **not** on the chief and the patch's is. At ±2 zR it is exactly `(λ/2π)·tan θ′`, whatever f, w and h are:
   0.0367 µm at θ′ = 20°.
2. "≤ 0.1 px" cannot judge it. The same scene and the same |Δ| read +0.146 px before focus and −0.008 px after it,
   because dx there differs by 18 times. Before focus the value is the same at every plane, and it scales with N (0.073
   at 256²). Of the row's 20 cases only (ii) θ = 20°, w = 2 exceeds 0.1 px at 512², and none does at 256².
3. The physical invariant is small: offset / w(Z) = (w/f)·sin θ′/4 at h = 0, which is 0.17 % at the row's worst.
4. It is amplitude only, so fringes do not see it. Phase against RS is ≤ 1.6e-3 waves near focus and ≤ 8.6e-4 waves at
   far planes (limit λ/31). The V a truth/patch pair would show is ≤ 4.5e-3 on the row cases run (limit 2 %).

Conditions on keeping the chief:

- The chief test **cannot fail on this term**. A symmetric Gaussian on a chief-centred grid has its centroid on the chief
  by construction, so 1.2e-5 px is a frame check, as `v1.1` tripping at 870 px shows. Say so in the plan and in AC-62.
- **No warning covers the term.** At h = 0, θ′ = 60° it is 0.19 px and at f = 20, w = 2, θ = 30° it is 1.07 px, with
  every warning silent. M1 needs a fourth limit on `(w/f)·sin θ′`, in units of beam radius rather than px.
- The E1g row does not state the grid, so "0.1 px" is undefined there. It does not state λ either, and "zR" is taken at f
  by the lane where the true value at the focus is at f/cos θ′ (2.01 vs 2.28 mm at θ = 20°).

## Refuted

| Claim (E1g notes) | Lane | Mine | Rerun |
|---|---|---|---|
| Clipped centroid: "not the patch's geometry but v1.1's 1 px mask slope" | 0.140 px, all mask | **Half true.** Against the lane's input-plane integral the ramp alone reproduces it (0.137 px at 512²). That reference has no ray map. Against outgoing rays, w = 2, h = 5, θ = 10°: 0.536 px at 512², 0.341 at 256², 0.930 at 1024². A fixed 9.35 µm is geometry (c′/c = 0.990 plus the second-order term), and only ~0.13 px is mask. h = 0, θ = 30°: 0.211 px with no warning | `E1G clip` |
| Fan term: "a limit the symmetric kept grid does not hold" | limit of the grid | **The grid can hold it; the phase-only operator cannot.** The same grid with the ray map's amplitude warp gives +0.03667 µm vs fan +0.03666 (+0.42759 vs +0.42754 at Z = Zf/2). Kept and cos-ratio amplitudes give 0.00000. So not a patch defect against §3.2: §3.2 omits it | `E1G warp` |

Neither makes the merged E1g numbers wrong. The first changes what the note may conclude; the second changes the M1
options (an amplitude resample exists).

## E1g claims

| # | Claim | Verdict | Lane | Mine | Rerun |
|---|---|---|---|---|---|
| 1 | h = 0, θ = 0 and below thresholds bit-identical | 확인 | 0 differ | bit-identical on 5 own builds (f < 0, aperture, h 0.5e-12, θ 0.5e-9). `replay` and `image_mask` not rerun | `E1G bits` |
| 2 | Past the threshold continuous | 확인, number differs | 0.0 | 4.6e-8, up to 2.3e-7 at h = θ = 1e-4. Exact 0.0 not reproduced; both complex64 noise, under the lane's 1e-5 | `E1G bits` |
| 3 | Centroid vs chief | 확인 | 1.2e-5 px | ≤ 1.2e-5 px, ≤ 2e-4 px past the row. See conditions above | `E1G planes`, `mirror`, `range` |
| 4 | Focus at f/cos θ′ | 확인 | ≤ 0.037 mm, limit 0.30 | Fans 1e-15 mm. RS waist −0.0425 to −0.0489 mm = Gaussian shift. Patch by my 5-plane fit: θ = 20°, w = 1: −0.03694 (lane 0.0371); h = 5, θ = 10°: −0.03331 (0.0330); w = 2: −0.0098 to −0.0116 (≤ 0.0103). Against the kept q −1.9 µm at w = 1, −8 µm at w = 2, also at θ = 0: the parabolic phase, not the tilt | `REFS`, `E1G focus` |
| 5 | x·y focus difference | 확인 | 2.8e-8 mm | Patch x = y by construction. Truth by RS is 1.7e-3 mm (h = 5, θ = 10°), both ≪ limit | `REFS` |
| 6 | Direction | 확인 | 1.1e-16 | 1.1e-16 | `E1G mirror` |
| 7 | Phase RMS (lane: against its own kept model) | 확인 | 1.87e-3 waves | Against RS: 1.62e-3 near focus, 8.6e-4 at Z = 50, 160 | `E1G phase`, `phasefar` |
| 8 | Fan term formula | 확인 | (c²Δ/f)(c sin θ′/f)⟨δ²⟩ | Exact, in all 12 + 7 comparisons, f < 0 too | `REFS`, `E1G far` |
| 9 | Fan 0.147 px, 0.073 px at 256² | 확인 | 0.147, 0.073 | 0.146, 0.073 (grids are really N = 606, 304) | `E1G planes` |
| 10 | "0.032 µm, a fixed length" | 확인, understated | 0.032 µm | True in its scan (±1.007 mm). 0.0367 at the true ±2 zR. Toward the lens 3.39 µm at w = 2, θ = 20° | `E1G planes` |
| 11 | Clipped power ±5 % | 확인 | 0.66 % | 0.64 %; lost ≤ 1.6 % | `E1G clip` |
| 12 | Limit (i) max 0.0096 | 확인 | 0.0096 | 0.00962; focal sxx ratio 0.9805 = (c′/c)² | `E1G planes` |
| 13 | Pair phase, AC-62 | 확인 | ≤ 3.9e-4 rad | Lens arm vs RS, phase incl. piston: 4e-6 rad at θ = 0, h = 0.1, 5 | `E1G pair` |
| 14 | AC-8, 9, 13, 14, 15, golden under the patch | 확인 | 97 passed | 97 passed | see below |
| 15 | Finding 1, curved input misses focus under §3.2 | 확인 | 0.765 mm vs 0.573, ray rule 0.001 | RS waist 154.5645 = closed form. Plan rule +0.7651, ray rule −0.0012. Also fails at h = −5: −0.5679 vs 0.557 | `E1G curved` |
| 16 | Two-lens relay under finding 1 | 확인 불가 | 0.358 vs 0.304 | Scene not rebuilt; the rule held on 6 other cases | |
| 17 | Finding 2, tilted replay 5.62 px | 확인 | 5.62 px | 5.622 px by my own ray. Ratios 0.98066–0.98107 vs (c′/c)² = 0.98085, across 0.99039 vs 0.99038 | `E1G replay` |
| 18 | V1.1 focus 99.97 at θ = 5, 10, 20, F22 not reproduced | 확인 | 99.97 | 99.970 at all three, = f plus the Gaussian shift. F22's 100.02, 100.05, 99.94 not reproduced here either | `E1G focus` |
| 19 | Verdict logic | 확인 | 복구 | Limits are the plan's. Two checks left the gate after failing, disclosed in the first note. Clean commit 511f2d4, no checkpoint reuse. Negative controls run the code they name. The bridge rejects oblique lenses by default (`allow_oblique_paraxial`). Later bridge change 1a2559f does not touch the laser pair | read |

## Outside the lane's checked range (E1g)

| Range | Result | Rerun |
|---|---|---|
| **f < 0**, −50 to −1000, h ≤ 5, θ ≤ 20°, w = 0.5–2 | Virtual focus err +0.058 to +0.067 mm vs limit 0.30 (f = −100); kept beam's q within 5–19 µm; chief ≤ 1e-7 px; fan = RS (−0.4149 µm). Strict fan 0.115 px at f = −50 | `E1G fneg`, `far` |
| **Non-circular tilted apertures**: rect, ellipse, annulus, obscuration, with decentre, θ up to 60°, skew tilt, tz = 30° | Kept −0.05 to −0.43 %, lost +0.18 to +0.80 % (limit ±5 %). Orientation right. Centroid vs rays up to 0.29 px | `E1G shapes` |
| **h, θ past the row**: θ ≤ 60°, h ≤ 50 (100 at f = 1000), f = 20–1000, w = 0.5–5 | Chief ≤ 2e-4 px, x = y, direction exact. Focus = kept q plus a parabolic-phase term ≈ w²/(5f) (40 µm at w = 5, limit 108) | `E1G range` |
| Row (iv) past θ = 10°: θ = 20° | Chief 8.7e-6 px, fan 0.125 px, warnings fire | `E1G mirror` |
| Pair at f = 1000 with θ ≠ 0 (lane unchecked) | Phase ≤ 4.4e-5 rad at θ ≤ 20°, h ≤ 5 | `E1G pair` |

Findings for M1 beyond the lane's:

- **Focus limit fails on correct fields at weak lenses.** f = 1000, w = 1: −39.76 mm against 20.24, and the patch equals
  the kept q to 0.2 µm: it is the real Gaussian focal shift. The limit assumes f ≲ 0.1 zR_in. AC-62 does not gate focus at
  f = 1000 today; it must not start to.
- **The ray rule's scalar form is exact only for isotropic curvature.** Numeric Jacobian: 2e-13 /mm for any isotropic K,
  and for anisotropic K with h ∥ t. With h not parallel to t it is off by 2.7e-5 /mm, 0.6 mm of focus at Z = 150. M1 should use
  `D·Re Q⁻¹·A⁻¹`, not `(c′/c)·Re Q⁻¹` (`E1G skew`).
- **Replay errors pass silently.** h = 1, θ = 5° (c′/c = 0.99908): 0.57 px at 5 mrad with limits (i) and (ii) quiet. h = 0, θ = 20°:
  0.20 px, second order in the tilt, which the lane's D-block explanation does not cover (`E1G replay`).
- Past the row V(truth vs patch) reaches 2.9e-2 at h = 20, θ = 20° (c′/c = 0.927), over AC-62's 2 %. Warning (i) fires.

## E1d claims

| # | Claim | Verdict | Lane | Mine | Rerun |
|---|---|---|---|---|---|
| 1 | Spacing worst | 확인 | +0.01141 % | +0.01141 % by my plane fit and my FFT; closed 150/R = 0.01141 %; w0 = 3.2: 0.00174, w0 = 8: 0.00004 | `E1D row` |
| 2 | +0.0114 % is physics | 확인 | same R, centres 0.3 mm apart | Exact: Λ₀/Λ = 1 − 150/R at every α. At w0 = 0.5, α = 2 it is +2.838 %, so ±0.5 % holds only under the plan's zR ≫ path | `REFS`, `E1D beyond` |
| 3 | V at field level | 확인 | 2.0e-4 % | ≤ 5.0e-4 % vs my closed form, incl. (0.8, 0.5) | `E1D row` |
| 4 | V demod 0.538 % is the filter | 확인 | 0.538, 0.137 % | Their `demodulate` on my closed form, no pipeline: 0.538, 0.137; (0.8, 0.3) 2.825, 0.827 | `E1D filter` |
| 5 | λ/4 phase | 확인 | 3.7e-7 rad | Map 6.3e-6 against exactly −π/2 when the tilted mirror moves: the physical α²·π/2 (the mirror's cos²α). My intensity-only projection ≤ 1.8e-4 on the row, 2.0e-3 at (0.8, 0.5). This step cannot see a field error: a moved mirror changes only OPL | `E1D row` |
| 6 | Absolute phase | 확인 | 2.9e-8, rms 1.6e-7 | 3.0e-8, 1.6e-7 | `E1D row` |
| 7 | Gouy at +200 mm path (M2 moved 100) | 확인 | −0.2067; 7.6e-5; +0.6528 | −0.2067; −7.55e-5; +0.6528, and my formula atan(first surface b/zR) − atan(first surface a/zR) = +0.6529 | `E1D unequal` |
| 8 | Unequal arms past the lane's 3 | 확인 with one exception | w0 0.2–2, +200 | 12 cases, w0 0.1–2, path −80 to +1000, either arm: piston ≤ 1.24e-4, rms ≤ 6.2e-4; analysis formula right to 4 digits in all. Exception in the row below | `E1D unequal` |
| 9 | Unequal arms, M2 −40 mm (path −80), w0 = 0.2, α = 1 | new, past the row | not run | Piston still −8.4e-5, but V error 100 %: 5 of 981 lit pixels lie outside arm b's window (n = 32, ±0.619 mm, r/w ≥ 2.12). û = 0 there, so V reads 0 against V_ref ≤ 0.063, consistent with rms 0.035 rad (others ≤ 6.2e-4). Not a phase error; an M1 V or phase map must mask pixels outside an arm's window | `E1D unequal`, `window` |
| 10 | V 0.709 % at w0 = 0.2 | 확인, is sampling | 0.709 % | 0.7088 %, at V_ref = 0.12: arm a holds only n = 24 px. 0.207 at field 512, 0.388 at 1024 | `E1D grid` |
| 11 | AC-32 area V vs nominal fails ±2 % at α = 2 | 확인 and stronger | 0.9766, 0.7689 | Under **every** weighting: Michelson −2.32 to −5.18 %, MZ (0.8, 0.5) −3.88 to −4.49 %. Whole-plane: exp(−S²/2w²) exact. α ≤ 1: lane's weighting −0.97 %, worst weighting −1.29 % | `E1D ac32` |
| 12 | AC-32 local V | 확인, addition | 지역 기준 | At the detector centre, α = 2, (0.8, 0.5): V = 0.8421, +5.3 %. V = 0.8 holds only midway between the beams; lit range 0.463–0.996. AC-32 does not state α or the weighting. M1 must compare to the analytic map | `E1D ac32` |
| 13 | Filter off at (0.8, 0.3): 2.825 % | 확인, addition | 2.825 % | AC-32's **own** splitter (0.8, 0.5) is 2.23 % too, over ±2 % per pixel; its table has it, the note does not. The area passes | `E1D filter` |
| 14 | F4 is bin quantisation | 확인 | −0.19, −0.19, +0.14 | −0.193, −0.193, +0.136 on the closed form | `E1D f4` |
| 15 | Past the row | new | | α = 0.05, 5, 10: spacing and phase hold; MZ tilt 316.40 and 447.46 µm vs plan's 316.4, 447.5 | `E1D beyond` |
| 16 | phase_fit +0.917 % at 1.26 fringes; complement 3.7e-7; rule 6 iris | 확인 불가 | | Not rerun | |
| 17 | Verdict logic | 확인 | 합격 | Limits are the plan's. AC-32 splitters gate on the wide filter, stated, and are outside the row. Clean commit 12f8a0d; no relevant file changed since | read |

## Planted defects (mine)

| Estimator | Defect | Expected | Observed | Rerun |
|---|---|---|---|---|
| RS centroid | focus moved 0.1 µm | +0.0957 µm | +0.0957 | `E1G controls` |
| RS centroid | flux factor off; obliquity off | leaves the fan | +0.0733; −0.0359 vs +0.0367 | `E1G controls`, `REFS` |
| RS waist | sign test, f = +100 | 99.9594 | 99.9594 | `E1G controls` |
| My centroid | v1.1 on the same scene | trips | 870 px | `E1G controls` |
| My focus | C alone | trips 0.2 mm | 0.996 mm | `E1G controls` |
| Spacing | tilt +1 % | −0.98 % | −0.979 % | `E1D controls` |
| Absolute phase | Gouy sign flipped | −0.0302 rad | −0.0302 | `E1D controls` |
| Step | OPL + λ/40 | −0.1571 rad | −0.1571 | `E1D controls` |
| Local V | amplitude × 0.7; walk removed | trips 1 % | 0.932 at centre; 5.34 % | `E1D controls` |

Patched ACs: `OPTRAY_LOCK_DIR=<locks-tests> PYTHONPATH=scripts/bench_p0 uv run python -m pytest -p proto.paraxial_patch -n 1 -q
tests/ac/test_ac08_gaussian_focus.py tests/ac/test_ac09_airy.py tests/ac/test_ac13_led_coherent.py tests/ac/test_ac14_2f2f.py
tests/ac/test_ac15_cutoff.py tests/integration/test_v11_golden.py`: 97 passed.

## Not checked

Clipped beam at the focal plane by RS. Relay scene. `e1g_pair` through the bridge. Bit identity through `replay` and
`image_mask`. RS at far planes for w = 2 centroids (near focus only; phase at Z = 53 was). Phase against RS for w = 2,
h = +5, θ = 10° (my sign: c′/c = 0.990). Calibration of warning limit (ii) against a real phase error: my check crashed on
its own index at the second tilt and was removed as past the brief. LED and GSM. E1d: Fresnel on, M² ≠ 1, tilted detector,
lane's `phase_fit` at few fringes, complement, rule 6 iris. Timing: none.

RS rows at far planes printed by the first `planes` run were under-sampled and are not used; the current `planes` restricts
RS to near focus and `far` has the sampled ones. My first `REFS` run (2.5 min) held no CPU slot, against the preamble; the
script now takes one.
