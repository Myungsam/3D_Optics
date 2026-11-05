# p0-v-reverse: independent check of E1f (reverse pass) and E1e (lens in one arm)

Scope: `results/E1f.json` (commit 42c3cac, clean, 252 fresh values) and `results/E1e.json` (commit 65aa70e, clean).
References never go through `optray`, `proto` or the lanes' scripts: own Sellmeier, own meridional Snell, own quasi-discrete
Hankel ASM (`p0-v-reverse_refkit.py`). Scenes are rebuilt from the ZMX constants (`p0-v-reverse_scene.py`). `src/` is untouched;
counterfactuals are monkeypatches inside these scripts.

## 1. Corrected E1f cause and option list (for the user)

**E1f's stated cause is refuted.** E1f says: past `M2_ROUTE_MIN` the fan rays follow the wavefront normal, so the fitted sphere
centre lands right in front of the mirror and the next leg's window blows up. The refit at the mirror is real, but the short
sphere is harmless. All numbers below are the end plane, T = 100 mm, w0 = 2.5 on focus unless stated:

| Counterfactual at the mirror (`e1f_cause.py`) | vs unfolded | vs own wave | Power |
|---|---|---|---|
| As is: R_fit = 0.72 mm, pilot w = 28 nm | 1.00 | 1.00 | 0 |
| Keep R_fit = 0.72 mm, imaginary part of Q from the arriving pilot (`keepc`) | 3.3e-4 | 1.3e-3 | 0.9998 |
| Keep the collapsed imaginary part, sphere R = 50 mm (`keepg`) | 1.00 | 1.00 | 0 |
| Pass the arriving routing pilot through the mirror (`routepass`) | 3.3e-4 | 1.3e-3 | 0.9998 |
| Fit off at the mirror only, E1f's "fit off" (`mirroroff`) | 5.2e-2 | 5.1e-2 | 1.002 |
| Fit off everywhere (`fitoff`) | 1.9e-3 | 1.2e-3 | 0.9997, warns `nyquist` |

**The actual mechanisms:**

1. **Fan collapse (w0 ≥ 2, M² from the lens > 2).** The refit weights its 41² ray fan by the *paraxial* pilot's intensity. On the
   focal plane that pilot is 4 µm wide while the fan spans the aberrated blur (pitch 9.8 µm at w0 = 2.5), so 5 of 1253 rays stay
   lit, σx = 38 nm, Im Q⁻¹ explodes, the pilot's waist sits on the mirror, and `_onto_pilot_sphere` scales the window by 1e7 (half
   5.1e6 mm). With a sane Im Q the same R = 0.72 mm scales it ×65 to 28.5 mm, the unfolded file's own window.
2. **Fit returns None (w0 ≥ 3 on focus, n_lit = 1).** The pipeline falls back to the paraxial pilot with M² = 1. There is no fit to
   blame and turning it off changes nothing: w0 = 3 gives 6.8e-2 either way, `routepass` gives 5.1e-4.
3. **Not the fit at all (w0 = 1.5, δ = −1, m2_in = 1).** 1.46e-2, silent, P = 0.9989, the same in all four modes and at n = 256 to
   2048 (1.46e-2 to 1.51e-2). The unfolded file is right (1.2e-3 vs own wave). Mechanism not isolated. The window at the mirror is
   a candidate (half 0.0969 mm vs ray support 0.0923 mm), unverified.

**The failure is not specific to mirrors.** A plain forward file with a 1 mm plate at the focus and no mirror: w0 = 2 on focus rel
L2 **1.38 with no numeric warning**, w0 = 2.5 1.00, w0 = 3 0.79, δ = +0.5 mm 0.32 to 0.34. Fit off cures the on-focus cases
(6e-3), not δ = +0.5 (0.07 to 0.12). Two LA1131, gap 40 mm, w0 = 2: `ray` 0.159, only `fresnel_invalid` (fit off 0.0136, pure rays vs
own wave 0.0024).

**Corrected counts.** Same 8 × 20 grid, same exclusion rule: **29/144 fail, 7 silent, worst silent 2.55e-2** (E1f: 33/144, 10, 2.5e-2).
E1f's other 4 are its comparator: `compare_fields` inflates coarse or steep folded fields. On the same fields:
w0 = 2 gap 45: 1.175e-1 vs mine 1.81e-2 (own wave at the field's own pixels 1.95e-2); w0 = 2.5 gap 44.467: 1.824e-1 vs 3.39e-2 (3.47e-2);
w0 = 2.5 gap 45.467: 1.59e-2 vs 1.23e-3 (8.2e-4). The scenes agree (references within 6.5e-6). False fails in E1f:
(2.5, δ −1), (3, gap 45), (3, δ −5), (4, δ +5). The row's own cases are unaffected (6.38e-4 on both).

**Options, measured:**

| Option | Measured | Limits |
|---|---|---|
| **A. M1 pipeline fix: a flat mirror passes the routing pilot on** (E1f's (4), made concrete) | 29 → 5/144. w0 ≤ 3: only (1.5, δ −1) remains; next worst 9.9e-3. Flat side first w0 = 2, 2.5: ≤ 3.3e-3 (as is 5.5e-2 to P = 0). Phase vs own wave on focus = the unfolded file's (0.0052, 0.0097, 0.030 rad at w0 = 2, 2.5, 3) | Measured as a monkeypatch only. Remaining: (4, δ −5, ±0.05) at 1.3e-2 to 2.5e-2, and the exception at (4, δ −0.5) in both modes. Plate or lens at a focus not cured |
| **B. Bridge unfolds flat mirrors** (E1f's (2)) | Viable. Unfolded vs own wave, \|δ\| ≤ 10: ≤ 5.3e-3 at w0 ≤ 3, 7.7e-3 at w0 = 4 (2 cases only). Parity holds on 7 scenes (§4) and on replay (1.5e-6) | E1f's "restore the frame and flip the rows only" is not enough: each later part must be imaged (frames; aperture dy flips, and after an odd product the file's dy, tx, tz). Verbatim dy: 0.56. Plate or lens at a focus not cured |
| **C. Warn or reject** (E1f's (1)) | `m2_in > 1 and n_lit < 150` flags 5 of the 7 silent cases | Misses (1.5, δ −1) and (4, gap 40). Stopgap. Thresholds not tested for false alarms beyond this map |
| **D. a3** (E1f's (3)) | Not needed for this failure: A keeps the mirror's station and is cured, so the station is not the cause | |
| Rejected: fit off | Mirror only: 5.2e-2 (w0 2.5), 6.8e-2 (w0 3). Everywhere: S-L phase vs own wave 0.60 rad at w0 2.5 (as is 0.062), 0.24 at w0 2, with `nyquist` | |

One attempt at the fit itself, weighting the fan by the field's intensity (`beamwt`), did not cure: P = 0.52, 5.1e-1. A fix at powered
elements needs its own design.

## 2. E1f claims

| Claim | Theirs | Mine | Status |
|---|---|---|---|
| Row: seed geometry, end plane rel L2 | 3.55e-7 (worst of 6 planes 2.12e-6) | 2.44e-7, P 0.9999996 | 확인 (end plane; other planes not read) |
| Row: S-ML geometry rel L2 | 6.38e-4 | 6.39e-4 | 확인 |
| Unfolded converges, stays on rays | yes | vs own wave \|δ\| ≤ 10: 4.9e-3, 3.0e-4, 1.5e-3, 1.8e-3, 3.5e-3, 3.8e-3, 5.3e-3 (w0 0.25..3), 7.7e-3 (w0 4) | 확인. At w0 0.25 the folded file is closer to truth (δ −5: 3.9e-4 vs 4.9e-3): that row's 5.3e-3 is the reference's own floor |
| S-ML V_ray | 0.9988, 0.9770, 0.8903, 0.7571 | 0.99885, 0.97698, 0.89033, 0.75711 | 확인 |
| S-ML V, w0 = 1 | folded 0.9984 | own wave 0.99774 = their unfolded 0.9977 | 확인 within ±2 %; folded is 0.0007 high |
| S-ML V, w0 = 1.5, 2 | folded 0.9833, 0.8973 | own wave 0.97541, 0.88905 | Row limit passes, but folded is 0.8 % high; unfolded 0.9754, 0.8911 is right |
| S-ML V, w0 = 2.5 | 0 | own wave 0.75638, folded P = 0 | 확인 |
| S-ML V, M1 offsets | ±0.5 etc. | V_ray all equal to 4 digits; own wave within 0.0025 of folded | 확인 |
| Cat's eye closed forms | 0.5066, 0.8825 | 0.50662, 0.88254 | 확인 (formula; their numeric V not rerun) |
| Phase RMS vs ray OPD, S-ML | 0.0124 rad | own wave vs ray map 0.0203 rad | Same order, both ≪ λ/31 = 0.2027; not a precise match |
| Failure region "33/144, 10 silent" | | 29/144, 7 silent | **반박** (§1) |
| Worst silent | 2.5e-2 | 2.55e-2 | 확인 |
| w0 = 2.5 on focus loses all power | yes | P = 0, also δ −0.1..+0.1 | 확인 |
| Failure rel_i values (coarse folded fields) | 1.175e-1 etc. | 1.81e-2 etc. | **반박**: comparator artifact, ×5 to ×13 |
| Cause | fitted sphere centre | fan collapse, None fallback, a third case | **반박** (§1) |
| "Fit off" table | 3.27e-3 at w0 2 | 3.268e-3 | 확인 (w0 2.5: their 1.19e-1 vs my 5.2e-2 on my comparator) |
| Flat side first fails | w0 2: 5.57e-2, P 3.5 % | 5.51e-2, P 0.9647; δ ±0.167: P = 0; w0 1 passes | 확인 |
| 45-089 fails | only w0 = 1, 4.5 % clip, loud | not rerun | 확인 불가 |
| Pipeline exception at w0 4, gap 45.97 | yes | yes, also under `routepass` | 확인 |
| Verdict 사용자 보고 | | Row passes, range fails, the plan names a3 as an option | Logic fine; option text needs §1 |

**v1.1 finding A (`ray`/`hybrid` skip glass diffraction, silent).** Forward file, two LA1131, z0 = T = 100, vs own wave (Hankel with k = n·k0 in
glass):

| w0, gap | ray = hybrid | thin | Warnings beyond `fresnel_invalid` | Theirs |
|---|---|---|---|---|
| 0.5, 20 | 7.59e-2 | 1.5e-4 | none | ray vs thin 7.60e-2 (identical), ABCD 8.0e-2 / 9.7e-5 |
| 0.25, 20 | 4.11e-2 | 1.3e-3 | none | 4.24e-2 vs thin |
| 0.25, 30 | 7.88e-2 | 1.0e-3 | none | not in their list |
| 0.5, 23 | 4.93e-2 | 8.2e-4 | `near_caustic` | |
| 1, 23 | 3.58e-2 | 1.44e-2 | `near_caustic` | |

확인, and fit off changes nothing here (w0 = 0.5: 7.59e-2). Two corrections. (i) The Fresnel number is not a monotonic predictor: my entry N_F 0.19 → 4.9 %, 2.1 → 7.6 %,
2.5 → 7.9 %, 8.3 → 0.7 % (theirs uses w at the glass exit, 0.59 at w0 = 0.5). (ii) E1f's w0 = 2 gap 20 row (0.14 to 0.16) is the routing fit, not glass: fit off 0.0136.
Pure rays vs own wave at these detectors: 0.0004 to 0.0024. In one cemented gap the same skip reaches 0.103, silent (block, interface at 60 mm, w0 0.5).

**v1.1 finding B (in-glass power ×2.27).** Reproduced: 45-089, w0 0.5, gap 2: P ×2.22 at z0 = 20 (theirs ×2.27 at z0 = 30), rel L2 0.22 to 0.40, sections warn `energy_loss`, `nyquist`.
**The rule "past a focus" is refuted.** Sections past the focus in the focus's own gap are right (s 7.7 to 8.0: P 0.9999, rel ≤ 2.1e-3; single block through its focus: P 1.0, ≤ 6.6e-3).
Power goes wrong in a *later* glass gap, whose entry comes from the element operator, before the focus too: cemented block with the interface at 60 mm (focus further on), w0 1: P ×1.455 at s 61, 70.
With the interface at 90 mm (entry past the focus): P = 1.0, rel 3.5e-2, silent, w0 0.5. Exact trigger not mapped. `thin`: P 0.998 to 1.

## 3. E1e claims

| Claim | Theirs | Mine | Status |
|---|---|---|---|
| S-L V | 0.980914 | direct pipeline, no bridge or compose 0.980914; own wave 0.980939 | 확인 |
| S-L V_R1 | 0.984485 | 0.984485 | 확인 |
| S-L RMS vs R1, piston removed | 0.019131 | 0.019116; own wave 0.01934 | 확인 |
| V below V_R1 is the q mismatch | 396.4 vs 600 mm | 396.40; B arm at that q: V 0.98417, so 0.0032 of the 0.0036 | 확인 |
| S-L-AL V, RMS | 0.999995, 0.003648 | 0.999995, 0.003649 | 확인 |
| `thin` | S-L 0.0082, 0.064; AL 0.073, 0.439 | 0.008195, 0.0644; 0.0729, 0.4392 | 확인 |
| Ideal lenses pass S-L | 1.56 %, 0.163 rad | 1.5554 %, 0.1632 rad through PARAXIAL; own wave 0.015554, 0.1632 | 확인 |
| S-L-AL is a null test | signal 0.00058 rad | 0.000578; V_R1 = 1; ideal 5e-6, 0.0037; w0 12 signal 0.018, V_R1 0.9998 | 확인 |
| S-ML (AC-36's other half) | V_ray 0.9988 | V_ray 0.99885, signal 0.048 rad | Also no power at w0 = 1 |
| AL convex stress | V 0.81139, R1 0.81085, ideal 0.233, 0.736 | R1 0.81085, ideal 0.23327, 0.7361; own wave 0.81005 | R1 and ideal 확인; V is 0.17 % above own wave at 1.9 px/fringe |
| Ray estimate independent | "no optray, no proto" | AST walk from `reference()`: no optray or proto name reached; a planted `trace` call is found | 확인. Shared *inputs*: lens placement from `lens_values` → `cardinal_points` + v1.1 glass, equal to own 2·EFL within 1e-12 mm; wave's \|M\| and lit mask weight the phase statistics (not V) |
| Checkpoints | 74 of 79 from 5861ff4, 89d9111, c6d638d | Fresh direct numbers match the gating values (V to 6 digits, RMS ≤ 1.5e-5) | No stale value found |
| n_rays = 128 goes coarse | 0.00041, 0.00051, 0.00192, 0.00555; 256: 0.00048; 512: 0.00040 | vs own wave: 0.00030, 0.00045, 0.00181, 0.00538; 256: 0.00041; 512: 0.00031 | 확인, arises across L2 |
| Residual growth is numeric, unverified | 0.065 at w0 2.5 | see below | 확인, mechanism still open |

**Residual growth.** Phase RMS vs own wave at the detector (own wave converged to 4e-4 rad, N 6000 vs 9000):

| Variant | w0 1.5 | w0 2 | w0 2.5 |
|---|---|---|---|
| As is | 0.0043 | 0.0282 | 0.0624 |
| Grid 1024², n_max 4096 | 0.0043 | 0.0268 | 0.0624 |
| n_rays 256 | 0.0043 | 0.0282 | 0.0624 |
| No caustic Debye leg | same route | same route | 0.164 |
| Fit off | 0.0158 | 0.243 | 0.596 |
| Own wave vs R1 (the physics) | 0.0082 | 0.0042 | 0.0023 |

So it is not diffraction, grid, n_rays or the fit, and the D5 leg already helps. It appears across the focus (w0 2.5: focus −25 mm 0.004, +25 mm 0.030) and doubles at L2 (0.032 → 0.062). Which term inside the
legs is not isolated; E1e's slope candidate is not contradicted and not proven. It moves V: pipeline 0.5108 vs own wave 0.5027 at w0 2.5.

**What has power (limits unchanged).** Real must pass, ideal must trip:

| Scene | Signal | Real: V dev, RMS vs R1 (pipeline) | Ideal: V dev, RMS |
|---|---|---|---|
| S-L w0 1 | 0.172 | 0.36 %, 0.0191 | 1.56 %, 0.163: passes, no power |
| S-L w0 1.1 | 0.252 | own wave 0.38 %, 0.0159 | 2.97 %, 0.250: trips, thin margin |
| S-L w0 1.25 | 0.396 | 0.31 %, 0.0108 | 6.4 %, 0.398 |
| **S-L w0 1.5** | 0.626 | 0.11 %, 0.0038 | 16.2 %, 0.634 |
| S-L w0 2 | 1.00 | 0.77 %, 0.0246 | 50 %, 1.01 |
| S-L w0 2.5 | 1.24 | 1.47 %, 0.062: margin going | 99 %, 1.25 |
| S-L planes facing, w0 2 | 0.547 | own wave 0.16 %, 0.0049 | 12.3 %, 0.550 |
| S-L-AL convex | 0.739 | own wave 0.10 %, 0.0033 | 23.3 %, 0.736 |

E1e's candidates: (a) convex AL and (b) S-L w0 1.5 both have power; (c) RMS ≤ 0.05, V ≤ 1 % and (d) R2 ≤ 0.01 rad separate real from ideal at w0 1 by my numbers too, but change limits. S-L w0 1.25 to 1.5 is the smallest change.
A second blind spot, in E1f's limit: at T = f (50 mm) |u|² hardly sees the mirror (2 mm shift: 1.6e-4; at T = 150: 0.27), because that plane is the Fourier plane of the focus. E1f's T = 100 and 40 are clear of it (0.5 mm at T = 100: 2.8e-2).

## 4. Parity of option B (`e1f_options.py`)

Row flip rel L2 vs the folded file, with the wrong flip as the control, frames ≤ 3e-14 mm, chief OPL ≤ 3e-14 mm:

| Scene | Row flip | Wrong flip | corr⟨xy⟩ folded = unfolded |
|---|---|---|---|
| One fold, cyl45 forward | 1.7e-6 | 1.13 | +0.933 |
| cyl45, then one fold | 4.8e-7 | 1.13 | −0.933 |
| Two folds, cyl45 | 2.5e-6 | 1.13 | −0.933 |
| Three folds, cyl45 | 3.4e-6 | 1.13 | −0.933 |
| cyl45 round trip, normal incidence | 4.0e-7 | 0.82 | −0.750 |
| One fold, LA1131 tilted and decentred | 1.4e-5 | 0.021 | 0.011 |
| One fold, plate with decentred aperture | 7.2e-4 | 0.56 | 0 |
| Replay of a handed input, cyl45 after one fold | 1.5e-6 | 1.14 | |

The first row's +0.933 has the sign the closed form gives behind a cylinder at +45° in the part's own axes. The wrong-flip image is also what a verbatim +45° copy would give after an odd product, so that control stands for it. A rigid copy of the part keeps dy: 0.56. My `rel_l2_naive` for the cylinder (0.000) and the tilted lens (0.069) is not a real plant: see the script's docstring.

## 5. Planted defects

| Check | Plant | Result |
|---|---|---|
| Hankel | 3 distances vs closed-form Gaussian | 2.5e-11, 2.5e-9, 3.2e-6 |
| Sign | Converging f = 100 mm lens; flipped phase | Peak at +100 (×5 over 90); flipped < 0.1× |
| Snell | Paraxial BFL | −2.2e-10 mm, own 46.4668 |
| V | Half-wave defocus vs closed form; 200 mm defocus | 0.5299 vs 0.5358; 0.07951 vs 0.07951 |
| Map comparators | Pitch 1 %; mirror 0.5 mm in the reference; power ×1.05; conjugate | 1.4e-2, 2.8e-2, 4.8e-2, 6.9e-2 (clean 2.0e-4 to 6.4e-4, field with itself 2e-15) |
| Parity | Wrong flip | Above |
| Independence | `trace` call added to the kernel | Found |

## 6. Rerun

Each from the worktree root as `uv run python scripts/bench_p0/verify/<script>`; all take one slot. `--out <file>` adds a JSONL. `p0-v-reverse_driver.py <queue> <log>` runs a list inside one slot.

| Result | Script and flags |
|---|---|
| Kernel self test | `p0-v-reverse_refkit.py` |
| Cause table | `p0-v-reverse_e1f_cause.py --w0 2.5 --delta 0 --modes asis,keepc,keepg,routepass,mirroroff,fitoff,beamwt` (also `--w0 3`, `--w0 2`, `--w0 1.5 --delta -1 --n 256`) |
| Map | `p0-v-reverse_e1f_scan.py --mode asis --out a.jsonl`, `--mode routepass --out b.jsonl` |
| Flat side first | `p0-v-reverse_e1f_scan.py --mode asis --flat-first --w0 1,2,2.5 --delta=-1,-0.167,0,0.167,1 --gaps 20 --out c.jsonl` |
| Seed | `p0-v-reverse_e1f_scan.py --w0 1 --delta "" --gaps 20 --z0 30 --t 40 --out d.jsonl` |
| Comparator controls | `p0-v-reverse_e1f_scan.py --controls` |
| Comparator difference | `p0-v-reverse_e1f_lanediff.py` |
| S-ML | `p0-v-reverse_e1f_sml.py` |
| Findings A, B | `p0-v-reverse_e1f_glass.py` (`--claim BC` for B only) |
| Option B, plate at focus | `p0-v-reverse_e1f_options.py` |
| E1e reference and power ladder | `p0-v-reverse_e1e_ref.py --power` |
| E1e through the plain pipeline | `p0-v-reverse_e1e_direct.py` |
| Independence | `p0-v-reverse_e1e_indep.py` |
| n_rays, growth, two lenses | `p0-v-reverse_e1e_numerics.py` |

## 7. Ranges and what I did not check

Ranges: w0 0.25 to 4 mm; mirror δ −10 to +10 plus gaps 5 to 100 mm; T 40, 100, 150; z0 20, 30, 100; n 256 to 2048; three surface models; curved and flat side first; plate, cemented block, doublet; 0 to 3 folds.

Not checked:
- E1f's 4-step, fringes, demodulation and piston vs ABCD; numeric cat's-eye V; mirror tilt rows; reverse span alone; AL100200G round trip; 45-089 with its clip.
- Planes other than the end plane in the map.
- The bridge on the map: it runs my own files, and the bridge only in the parity scenes and `lanediff` (references there agree within 6.5e-6).
- Own wave where it is not valid, so those rows rest on folded vs unfolded alone: far gaps (gap ≤ 20, ≥ 80), where its window or thin screen does not hold, and most of w0 = 4.
- `routepass` and option B as real code, or against the wider test suite: both are prototypes here. Replay under `routepass`. False-alarm rate of option C.
- Mechanism 3 of §1, the inner cause of the residual growth, and the exact trigger of finding B.
- `compare_fields`' inflation is shown by its numbers, not traced into `compose.evaluate_arm`.
- E1e's `surface_model` table at other grids, and S-L-B and S-LI of AC-36.
