# p0-v-cyl: independent check of E1i (cyl45, Q12) and E1c (hard-edged disc)

Rerun from the worktree root. `E1I` means `uv run python -u scripts/bench_p0/verify/p0-v-cyl_e1i.py`, `E1C` means
`uv run python -u scripts/bench_p0/verify/p0-v-cyl_e1c.py`, each followed by a section name. The lead allowed
`OPTRAY_LOCK_DIR=C:/Users/watqd/AppData/Local/optray/locks-tests` for these runs. Nothing under `src/` changed. CF1 and CF2
are the lane's own patches from `e1_i_cyl45.py`, imported as the thing under test.

Unless a row says otherwise: lambda 0.5876 um (the file's primary; the plan's row E1i names none, which is a finding), n =
1.5168, "user grid" = `GridSpec()`, "F38 grid" = `GridSpec(n=256, preview_n=256, n_max=512)`, 2 sigma widths.

## The references, and what they can claim

`p0-v-cyl_ref.py` and `p0-v-cyl_disc.py` import numpy and scipy only.

| Reference | What it is | Checked against | Can't claim |
|---|---|---|---|
| `flat_axis` | A cylinder is invariant along its flat axis, so k_x is conserved exactly: dense 1-D ASM and the analytic Gaussian with the reduced path | Each other: 4e-6 at w0 0.05, 2e-12 at w0 1 | Cross terms with the strong axis: bounded at about 2e-6 rad at w0 1 (by hand, not run) |
| `kirchhoff_*` | The curved axis as a true 2-D (y, z) problem: Green's identity sample by sample with H0, H1, local plane-wave rule on each face | Free-space Gaussian: complex rel L2 3.1e-8. ABCD on a weak lens: 1e-4. Debye rod: profile rel L2 <= 1e-3. Power within 2e-4 | Caustics on a surface, a hard edge's near field |
| `RodDebye` | Exact 2-D solution for a circular rod: the Debye p = 1 term of the Mie series, TE or TM, with a true Gaussian by plane-wave decomposition | Power to 1e-8; Kirchhoff, as above | Internal multiple reflections and Fresnel loss are left out on purpose (v1.1's rule); TE and TM are printed beside it and differ by <= 1 % |
| `rs_disc` | Rayleigh-Sommerfeld first kind by direct double sum from boundary data on a plane | Uniform disc on axis: 4e-8 at a 100, z 50. Sphere's peak: all 7 digits printed. First zero at 0.99 of 0.61 lambda / NA | See below |
| `AsphereExit` | AL100200G's boundary data on the flat back, from my own meridional rays | Rim 41.0568 = the file's semi-diameter. Ray intercepts 187.4957 to 187.4964 (file 187.4963). OPD 4.4 nm P-V | No diffraction inside the 19 mm of glass (same physics as a2). No ripple from the disc's 41 mm lead to the lens. Scalar, at NA 0.21 |

Planted defects, each of which trips (`E1I refcheck`, `E1C check`, `E1I phase`):

- Geometric path instead of reduced: 3.2e-2 at w0 0.05 (at w0 1 it moves 2.6e-6, so only the small beam can see it).
- Cylinder R 1 % long: s = 43 reads 0.5719 instead of 0.5676.
- Rod n + 0.01: 0.00774 instead of 0.00881.
- Disc k + 0.1 %: moves U by 1.85.
- Sphere radius + 0.1 %: focus peak 0.006 of the right one.
- Phase estimator, truth with a wrong curvature (R 1000): 0.179 waves.

## E1i: claim table

Refuted first. Reruns are in the last column.

| # | Lane's claim | Lane | Mine | Verdict | Rerun |
|---|---|---|---|---|---|
| 1 | Option A: CF1 makes cylinder sections right; only "45-940-type" strong axes stay wrong | Known limit, rod only | Catalogue cylinders stay wrong (table below). f 25, w0 1, waist on the lens: strong axis at 0.9 f 0.999 vs 0.0885, focus 1.03 vs 0.0050 (Kirchhoff). cyl45 itself on its own default source: 2.27 vs 0.047 at s = 100 | **Refuted** | `E1I catalogue`, `E1I jump` |
| 2 | CF1 only improves things | "bit-identical elsewhere", warnings `[]` | It regresses cases v1.1 gets right: f 50 w0 1 focus x1.00 to x56; f 12.7 w0 0.5 focus x1.01 to x47; cylinder + f 50, w0 2: P 1.00 to 0.20 at s = 103. It also removes the `nyquist` warning while the strong axis is wrong | **Refuted** | `E1I catalogue`, `E1I behind` |
| 3 | CF2 "fixes only the glass; past focus has no solution" | Rod only | On ordinary cylinders CF2 is right past focus too: f 25 w0 1 s 37.54 0.4496 vs 0.4495; cyl45 default s 130 0.6674 vs 0.6673 | **Refuted** for ordinary cylinders, confirmed for rods (x0.23 at s = 20) | `E1I catalogue`, `E1I rod` |
| 4 | Law: width = 1 + d/R | 2.2 % over six waists | F38 grid only, and 3.6 % at waist -35, between the lane's points. User grid: 4.70 vs 4.34 at -10, 1.97 vs 2.82 at -20, and at -35, -50 the width is right (1.01, 1.00), not the law (2.08, 1.77) | **Refuted** as a general law | `E1I flat` |
| 5 | "The beam only stretches in mm" | Pixel width unchanged | On the user grid it breaks up. s = 43, waist -10: core half-width 0.64 (truth 1.00), 23 % of the power in two stripes at +-4.7 to 5.2 mm, nearly nothing between. A second moment reads 4.70. Closed form: P(\|x\| > x_c) = erfc(sqrt(2) x_c / w), x_c = lambda_m R / (2 dx): 0.230 vs measured 0.244; -5: 0.484 / 0.508; -20: 0.0275 / 0.0308; -35: 2.1e-4 / 2.5e-4 | **Refuted** as a description; the mm figures stand | `E1I ghost` |
| 6 | 45-940 warnings `energy_loss, fresnel_invalid, grid_promoted, nyquist` | w0 0.5 | Worst and quiet at w0 0.3: x31.7 at s = 3.7 with `fresnel_invalid, grid_promoted` only | **Incomplete**: the range missed it | `E1I rod` |
| 7 | Rotated: "air side looks fine above M^2 2", glass worst 19 % | Waist -10 | Waist on the vertex (the default): in-glass width 3e12 mm at tz 5 and 9e10 at tz 30, 1e14 at tz 1. R is round-off, so the scale R2/R1 explodes. Exact tz = 0 and 45 miss it | **Refuted** as a bound; new failure | `E1I rotated` |
| 8 | Disc source s = 43 | 7.26 vs 2.00 | 4.65 on the user grid; 7.26 is the F38 grid. Same defect | Confirmed, grid not stated | `E1I default` |
| 9 | Truth 1.00 on the flat axis | 1.00 | 1.000002 at s = 2.7 by dense ASM, analytic and a2 straight to the plane | Confirmed | `E1I refcheck`, `E1I chain` |
| 10 | 1.178 at s = 2.7, 4.70 at s = 43 | 1.1778, 4.70 | 1.1778 (F38), 1.180 and 4.700 (user), 4.399 (F38) | Confirmed | `E1I flat`, `E1I chain` |
| 11 | Born in the hop, not in a2 | Chain | a2 entry 1.000002, a2 straight 1.000002, hop 1.177823; dx ratio 1.1780 | Confirmed | `E1I chain` |
| 12 | Concentric transfer itself is right | nx 8192: 1.0000 | 1.1792 at nx 256; 1.0029 at 4096 (residual step 3.65 rad); 1.0000 at 8192 | Confirmed | `E1I chain` |
| 13 | Threshold zR/\|z\| | <= 134 right, >= 267 wrong | User grid: 145, 153, 214 right, 243 wrong. F38 grid: 27 right, 103 wrong | Confirmed; narrowed; grid-dependent | `E1I flat` |
| 14 | Along the axis | 9.69 at 95, 1.0002 at 96 | 9.690, 1.000 | Confirmed | `E1I axis` |
| 15 | Default source tz 0 | 9.08, 19.19 at s = 10, 20 | 9.079, 19.192 | Confirmed | `E1I default` |
| 16 | File with default source avoids it | 1.983 vs 1.982 | 1.983 vs 1.982 | Confirmed, at tz 45 exactly | `E1I default` |
| 17 | M^2 laser, point source | 4.69; unaffected | 4.694; 1.8363 vs cone 1.8399 | Confirmed | `E1I default` |
| 18 | Cylinder + f 50: P ratio, widths | 0.77, 0.08, 5.65, 9.06 | 0.771, 0.080, 5.647, 9.060 (truth 1.000 at 52.9 and 153) | Confirmed | `E1I behind` |
| 19 | 45-940 x1.88, x9.25, x0.43 vs rays | Ray second moment | Exact truth: 0.19034, 0.01682, 3.8826. Lane's rays 0.19034, 0.0168, 3.8942. Ratios x1.88, x9.25, x0.43 | Confirmed; the ray moment is good here | `E1I rod` |
| 20 | Not cured by CF1 | Same | CF1 column equals v1.1 at every plane and beam | Confirmed | `E1I rod` |
| 21 | Why: the near axis widens the ASM region, ASM runs on an aliased plane field | Stated | Exit-plane step 14.6 rad/px at w0 0.3, 12.4 at 0.5, 1.5 at 0.1 (which is right); ASM region (-490, 472) at w0 0.3. CF2 narrows the region and the glass plane comes right | Confirmed for the route; the finer-pitch test is at the end of this table | `E1I rod`, `E1I rodfine` |
| 22 | w0 0.1 "worst 2.1 % except the focal plane" | Focal plane not judged | Focal plane is right too: 0.00411 vs Debye 0.00411 | Confirmed, and the exclusion wasn't needed | `E1I rod` |
| 23 | CF1 fixes the flat axis | 5e-5, 0.0003 waves | Flat ratio 1.00 in every catalogue row but one (f 1000 w0 5 at the focus, 0.93); phase 0.0000 waves | Confirmed | `E1I catalogue`, `E1I phase` |
| 24 | v1.1 phase on the flat axis | 0.16 waves | 0.1582 at s = 2.7 | Confirmed | `E1I phase` |
| 25 | 7 lenses bit-identical under CF1 | 7 files, one beam | 97 of 97 rows bit-identical under both CF1 and CF2: every loadable bundled file except the two cylinders, w0 0.02, 1, 5, and w0 0.005..5 on the anamorphic files, 7 planes, preview grid 128 | Confirmed and extended | `E1I bits` |
| 26 | 2392 tests pass under CF1 | Lane's run | Not rerun under CF1. Under CF2 see below | Not checked | |
| 27 | `anamorphic_cases` read by no test; no test runs a cylinder through the wave path | Text scan | The key is only in `ac_constants.toml` and the lock file. The scan is by name, so I also searched `TOROIDAL`: 14 test files, none build a wave pipeline on one | Confirmed | Grep |
| 28 | `src` changed only in `lens_browser.py` since v1.1 | Yes | `git diff --stat v1.1 HEAD -- src`: one file | Confirmed | git |
| 30 | tz 45 +- 1e-10 swaps the reference radii; tz 30 doesn't | (16.67, -145.21) at s 1.5 | (17.87, -144.01) and back at s 2.7, F38 and user grid. Neither side is right: both read I rel L2 0.35 against the rotated truth, widths 1.094, 1.084 vs 1.000, 0.982. Air side right at both | Confirmed | `E1I flip` |
| 31 | Rigid poses flip it | 7 of 40, raw 1.40 | 6 of 20 on my seed, raw 1.40, I 0.32 at s 1.5. tz 0 and 30: none. CF1: 0 of 20, raw 1.9e-10 | Confirmed | `E1I pose` |
| 32 | tz 1.75 vs 2 on the F38 grid | 4.40, 1.00 | 4.395, 1.000 | Confirmed | `E1I flip` |
| 29 | Verdict `사용자 보고` | | Follows the plan row. Results came from a clean commit; six sections resumed from a checkpoint of 7edeaed, with `src` unchanged since and only the script's bridge sections reworked | Confirmed | git |

## Strong axis on catalogue cylinders (`E1I catalogue`)

Plano-convex, N-BK7, waist on the lens (Session's default), width / truth (rays off the focus; Kirchhoff agrees with the rays
to 1e-3 there). s = t + 0.9 (BFL - t). The flat column is at s = t + 0.5 (BFL - t), where v1.1 is worst when its route stays
concentric.

| f | w0 | flat v1.1 | strong v1.1 | strong CF1 | strong CF2 | warnings of v1.1 |
|---|---|---|---|---|---|---|
| 12.7 | 0.5 | 1.00 | 1.01 | 5.27 | 1.01 | fi, gp, ny |
| 12.7 | 1 | 1.00 | 11.2 | 11.2 | 1.00 | fi, gp |
| 25 | 0.5 | 5.76 | 1.00 | 1.02 | 1.02 | gp, ny |
| 25 | 1 | 1.00 | 5.48 | 11.3 | 1.00 | fi, gp, ny |
| 25 | 2 | 1.00 | 10.7 | 10.7 | 1.00 | fi, gp |
| 50 | 0.5 | 11.2 | 1.04 | 1.06 | 1.06 | gp, ny |
| 50 | 1 | 10.1 | 0.94 | 1.00 | 1.00 (x56 at the focus) | gp, ny |
| 50 | 2 | 1.00 | 10.7 | 10.7 | 1.00 | fi, gp |
| 100 | 1 | 19.6 | 0.95 | 1.01 | 1.01 | gp, ny |
| 100 | 2 | 19.5 | 5.39 | 11.2 | 1.00 | fi, gp, ny |
| 100 | 5 | 1.00 | 10.3 | 10.3 | 1.00 | fi, gp |
| 300 | 2 | 57.4 | 0.81 | 1.01 | 1.01 | gp, ny |
| 300 | 5 | 1.00 | 11.2 | 10.5 | 1.00 | fi, gp, ny |
| 1000 | 5 | 253 | 0.95 | 1.00 | 1.00 | gp, ny |

fi = `fresnel_invalid`, gp = `grid_promoted`, ny = `nyquist`.

Of the combinations tried, v1.1 is right at every plane only at f 12.7 w0 0.5 and f 1000 w0 0.5.

CF2's limits, all measured:

- f 50 w0 1: x56 at the focus, x1.64 past it, where v1.1 is right. The Fresnel route falls to ASM on an aliased plane field,
  the same family of failure through another door.
- NA >= about 0.08, past the focus: x0.6 to 0.9 with `energy_loss` (f 25 w0 2, f 50 w0 5, f 100 w0 5).
- f 12.7 w0 2 (sin 0.16 to 0.4 at the rim): x1.12, x0.46 at the focus, x0.88.
- Cylinder + f 50, w0 2 (v1.1 right): s 80 x 0.77 vs 0.92; s 103 P 0.76 and a NaN ISO radius; s 153 x 2.91 vs 2.00.
- Rotated: tz 5 raises `ValueError: reference radius -2.89 -> 12.58` and the Session build fails; tz 90 doesn't finish in
  400 s (v1.1 builds it in 5.7 s, CF1 in 2.3 s).

CF1 and CF2 are counterfactual probes, not designs.

## CF2 under the tests

`OPTRAY_V_CF=2 PYTHONPATH="scripts/bench_p0/verify;scripts/bench_p0" uv run pytest -n 1 -q -p p0-v-cyl_cfplugin <paths>`:

| Paths | Result | Patch really ran |
|---|---|---|
| `tests/unit/wave/test_pilot.py`, `test_pop4.py`, `test_concentric.py`, `tests/integration/test_v11_golden.py` | 330 passed | not logged in this run; golden's log is below |
| `tests/decisions`, `tests/unit/sources` | 257 passed | region 1118, reference 65 |
| `tests/ac` | about 690 of 730 passed, then the worker died at the team's usage stop | region 1762, reference 64 |
| `tests/ac/test_ac21..23`, `tests/unit/wave`, `tests/unit/imaging`, `tests/unit/engine` | 1484 passed, 1 failed | region 4216, reference 590 |

The one failure is `test_collect_only_wip_selects_nothing`, a `--collect-only` subprocess that failed under load. Alone under
CF2 it passes in 31 s. The `tests/ac` files between the crash point and `test_ac21` are the only part I can't place exactly;
the crash came inside `test_ac21`'s range by count. These suites can't judge CF2 on a cylinder, because none runs a cylinder
through the wave path. They say only that other paths don't move.

## Exposure

**Bundled files, round beams** (`E1I reach`: 80 beams per file, w0 0.005 to 20, waists -1000 to 0): only `45-940.zmx` (61 of 80)
and `cyl45.zmx` (55 of 80) reach a near-field axis beside an out axis. The other 19 loadable files: 0 of 80, as the algebra
says (a round beam on a rotationally symmetric or flat system has equal Q on both axes).

**Elliptical beams** (5 shapes, 8 waists): every file reaches the path somewhere. It needs zR_x/|z| above about 130 on the wide
axis with the other axis out, which takes an aspect ratio of about 11:1 or more and no strong lens right after:
plates, wedge, fold mirror, MPD124, landscape, AX2510-A, one AL75150G beam. On LA1131, 45-089, AL100200G and LA1116 the
worst ratio stays below 130.

**Default `Session` on the real file 45-940** (`E1I filedefault`: w0 1.5, waist 0): s = 2.7 reads 1.534 vs Debye 0.434 (x3.5);
s = 8 0.524 vs 3.90; s = 20 1.30 vs 34.4 (the true second moment is dominated by rim rays). The beam doesn't converge inside
the glass. The ideal curve does (0.580 at s = 2.7). P/P(in) falls to 0.907. Warnings fired at every plane: `energy_loss,
grid_promoted, nyquist`, plus `fresnel_invalid` behind the rod. None says the section is wrong.

**Default `Session` on `cyl45.zmx` as shipped** (tz 45): right at the planes I read (s <= 20), by exact symmetry only.

**The same cylinder at tz = 0, its default w0 2** (`E1I jump`): s = 47 x 46.5 vs 2.0. s = 48 the x axis is right and the strong
axis is 1.33 vs 1.03. s = 100 the strong axis is 1.19 vs ideal 0.047 (x25). Under CF1 the same cursor step 47 to 48 mm jumps y
from 1.049 to 1.997, truth 1.03.

**What the user would have seen:** the ABCD curve focuses and the wave section doesn't, or the section at planes before the
focus shows a narrow core plus two stripes. Warnings are `nyquist` and `grid_promoted`, or at some combinations only
`fresnel_invalid, grid_promoted`, and correct cases show the same `nyquist` (cyl45 w0 1, waist -100: right, `nyquist` fired).
So no warning tells the user the section is wrong.

**Real vendor cylinders:** `AGENTS.md` counts 1,498 TOROIDAL surfaces in the deleted archive. The only one left here is 45-940.
The catalogue table is synthetic: real f, R and t ranges, no real file. Rotated real files were not available.

## Disc and E1c

Claims from `results/E1c.json`. My reference never reads a field from the lane or from v1.1 as boundary data.

| # | Lane's claim | Lane | Mine | Verdict | Rerun |
|---|---|---|---|---|---|
| c1 | Hard disc on an exact sphere fails past focus | RMS 0.237 past, 0.056 before (NA 0.214); 0.226, 0.009 (NA 0.05); 0.043, 0.001 (NA 0.0125) | 0.38 past, 0.063 before; 0.28, 0.010; 0.028, 0.0004. I rel L2 up to 0.40, 0.28, 0.045 | Confirmed in kind; numbers differ by up to x1.6 | `E1C truth` |
| c2 | Right at the focus | | RMS 0.0000, I 2e-4 at NA 0.214 | Confirmed | `E1C truth` |
| c3 | AL100200G user path, intensity | 0.10, 0.38, 0.62, 0.26 before; 0.32, 0.50, 0.55, 0.17 after (-1000 .. +1000 um) | 0.095, 0.38, 0.41, 0.15 before; 0.14, 0.39, 0.45, 0.40 after | Confirmed in kind. At these planes the row has 2 or 3 pixels across the beam radius, so neither set is a precise number | `E1C lens` |
| c4 | Silent on the user path | `fresnel_invalid, grid_promoted` | Same at every plane read | Confirmed | `E1C lens` |
| c5 | The steep light is the one moved wrongly | 0.106 to 0.040, 0.203 to 0.016 (NA 0.05) | My own start plane and RS: 0.169 to 0.052, 0.205 to 0.015; I rel L2 0.28 to 0.07, 0.23 to 0.07 | Confirmed in phase; at +1000 um the cut leaves 0.052, just over 0.05 | `E1C window` |
| c6 | Clipped Gaussian, worst RMS | 0.123, 0.040, 0.0096, 0.0041 at r/w 1, 1.5, 2, 3 | 0.148, 0.0502, 0.0119, 0.0045 | Trend confirmed. **r/w 1.5 sits on the limit** (mine 0.0502 > 0.05): "r/w >= 1.5 is inside" has no margin; r/w 2 does | `E1C clipped` |
| c7 | Not sampling | Upsampling doesn't help | Not rerun | Not checked | |
| c8 | Gaussian routes, closure, wavelength continuity | 109 cases | r/w 3 is the only near-Gaussian I ran | Not checked | |
| c9 | Ideal lens + iris | 0.060 | Section exists; not run (the first try's build was too slow on a contended machine) | Not checked | `E1C ideal` |

What the disc reference can claim on AL100200G: the route from the flat back to the focus and past it, for a2's boundary data,
with an exact scalar integral. It can't speak for diffraction inside the 19 mm of glass, the 0.1 mm rim ripple from the lead
before the lens (v1.1's grid doesn't resolve that either), or vector effects at NA 0.21.

## Ranges tried

- cyl45 tz = 0: waist -1 to -1000, w0 0.1 to 2, s 2.7, 13, 43, both grids; along s to 200.
- Catalogue: f 12.7 to 1000, w0 0.5 to 5, five planes each.
- Rod: w0 0.1, 0.3, 0.5 (exact), and 1.5 by default; s 2.7 to 20.
- Rotated: tz 0, 1, 5, 30, 45, 90 at f 25, w0 1.
- Reach: 120 beams on each of 21 loadable bundled files.
- Discs: NA 0.0125, 0.05, 0.214; dz -10 mm to +10 mm.

## Not checked

- LED and mask sections on a cylinder (plane-wave disc and point source stand in; a mask should behave like the disc).
- A real weak vendor cylinder file (none left).
- Any combination of CF2 with the elliptical beams.
- CF1 on the full 2392-test suite: not rerun.
- E1c's upsampling, wider-sphere and pilot experiments, its Gaussian suite, and its a2 piston note.
- `E1C ideal`.
