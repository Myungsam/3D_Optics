# E6 verification (p0-v-nonseq)

Scope: E6, non-sequential tracer equals `trace` (plan line 410, F39, §3.1). Result under test: `scripts/bench_p0/results/E6.json` from a44b07b, code `proto/roots.py`, `proto/nonseq.py`, `e6_nonseq.py` at 429a31f. `src/` untouched. "Tree" below means `trace_nonseq`.

The own references (`p0-v-nonseq_ref.py`, checks 01 and 02) were written and run before E6's JSON and code were read: own sag, own frames, a sequential trace at 60 digits, a brute-force root search. They import nothing from `proto`. Later checks import `proto` only as the thing tested. Every number here comes from a script in this folder, listed in section 9. Timing is provisional.

## 1. Refuted, in short

| # | Claim | Theirs | Mine | Rerun |
|---|---|---|---|---|
| R1 | Exact arithmetic on the 74 m ray (ray 45395, cause note) | `trace` 1.67e-9, tree 8.04e-12 mm | `trace` 2.335e-7, tree 2.319e-7 mm, 1.66e-9 apart | 03 |
| R2 | Trend note, 1e-5 rad: tree stays small | `trace` 1.2e-6, tree 1.44e-10 mm | `trace` 7.84e-5, tree 7.72e-5 mm, 1.2e-6 apart | 07 `--part a` |
| R3 | Just inside the cap | `trace` 3.63e-13, tree 9.14e-14 mm | `trace` 2.36e-12, tree 2.82e-12 mm | 07 `--part a` |
| R4 | "0 misses" for the rule M1 adopts | 0 | AX2510-A: 94 of 3240 rays lose a root, 1 of them the first. Off the copies: 2221 of 55008, 1351 of them the first root | 04, 12 |
| R5 | The distance cap is what keeps the value under 1e-9 | capped 2.72e-13 | Inside 1000 mm on a denser launch: MPD124-M01 1.8e-9, mirror_fold 1.4e-6. Tree with one or two ulps of different rounding on the fixed launch: 1.8e-8 to 8e-8 | 13 |
| R6 | F39: own root ≤ 3.9e-9 mm for cos i > 1e-5 | 3.9e-9 | 5.04e-9 (lane's re-measure 5.08e-9 is right). T_EPS stays safe | 08 |

The E6 numbers themselves stand: check 11 reproduces every criterion and per-file value of the JSON bit for bit. The verdict 복구 stands (section 5, C25). What must change are the two notes (R1 to R3), the M1 rule (R4, section 4) and the gate (R5, section 3).

R1 by hand, from the lane's own JSON: a plate in air must keep the input direction. Input d_z = 3.24490314925060e-4, exit d_z = 3.24490314924041e-4, so 1.019e-15 off, 3.14e-12 relative, × 73854 mm = 2.319e-7 mm. The lane's reference (`e6_nonseq._exact_crossing`) starts from the tree's own f64 last segment, so it can only see the last crossing's rounding. Redone in mpmath that way it reads 1.672e-9 and 8.69e-12 (Euclidean; theirs is max-norm). The attribution of the difference holds: the 1.66e-9 between the tracers is `trace`'s re-basing at the far COORDBRK. Both tracers carry the same 2.3e-7 on top, and E6 can't see it because they share those bits.

Corrected numbers for the trend note (07 `--part a`, full trace from the launch, mm):

| elevation rad | crossing mm | `trace` vs exact | tree vs exact | `trace` vs tree |
|---|---|---|---|---|
| 0.1 | 200 | 9.53e-13 | 9.53e-13 | 0 |
| 0.023 | 870 | 2.36e-12 | 2.82e-12 | 4.5e-13 |
| 0.01 | 2.0e3 | 2.55e-11 | 2.45e-11 | 9.1e-13 |
| 1e-3 | 2.0e4 | 1.06e-8 | 1.07e-8 | 1.2e-10 |
| 1e-4 | 2.0e5 | 9.13e-8 | 7.93e-8 | 1.2e-8 |
| 1e-5 | 2.0e6 | 7.84e-5 | 7.72e-5 | 1.2e-6 |
| 1e-6 | 2.0e7 | 3.94e-5 | 1.59e-4 | 1.2e-4 |

The tests `test_the_worst_value_is_traced_to_trace_and_not_to_the_nonsequential_tracer` and `test_near_parallel_trend_shows_traces_error_growing_and_the_trees_staying_small` assert the anchored numbers, so they pass by construction. They should go through a full exact trace, or only assert the difference between the tracers.

## 2. What bounds the gap between `trace` and the tree

Check 13. cos i is the smallest |d·N| over every row up to the compared one, COORDBRK and planes included. L is the lane's crossing distance: from the last real surface or the launch to that row. Each cell: position / OPL gap in mm (comparisons). The fixed launch is the lane's, all wavelengths. The dense launch is 400000 rays per file at the primary wavelength, half uniform to 90° and half close to it.

- **16 of 21 files read exactly 0 in every cell, on both launches.** With no extra row in `trace`, the tree shares every bit (its Newton is a copy). That holds with the tree in chunks of 1, 3, 7 and 1000 rays (LA1131, AL100200G, AX2510-A). On those files E6 tests route and root choice, not arithmetic.
- **The other five** (MPD124-M01, PS810-A, plate_coordbrk20, mirror_fold, cyl45) have a row where `trace` re-bases and the tree doesn't. E6 only reached their real surfaces at cos i ≥ 0.17.
- **Distance alone does not bound it:** inside 1000 mm, MPD124-M01 reads 1.8e-9 (cos 1e-6 to 1e-5), cyl45 1.1e-9 (cos 1e-5 to 1e-4), plate_coordbrk20 6.3e-8 and mirror_fold 1.4e-6 (cos < 1e-6). Crossing the cap shows no jump: plate_coordbrk20 goes 9.8e-13 (900-1000 mm), 1.4e-12 (1000-1100). So the cap hides only rounding, but it doesn't hold rounding down either.
- **The bound is Q = eps·(L + |p|)/cos²**, |p| the distance from the global origin. Largest gap/Q: 85 on the fixed launch, 42 on the dense one, over all five files. With one ulp of jitter: 660 fixed; dense 170, except 7.4e4 on 45-940 (rim of the half cylinder).
- **At cos i ≥ 0.1 the gap is small at every distance reached:** plain ≤ 1.6e-11 dense, 2.7e-13 fixed; one ulp of jitter ≤ 7.6e-10 dense, 1.6e-10 fixed. Below 0.1 it isn't: plain 3.2e-9 at cos 0.01 to 0.1, L 1e3 to 1e4 (cyl45).
- **E6's agreement isn't accuracy.** Both tracers can be far from exact and still agree to the bit: 45-940 at L = 2648 mm is 1.0e-6 mm off exact, L = 12255 mm 6.9e-6 (check 03), with gap 0. Plan row 410 only asks for agreement, so this is a reading note, not a failure.
- **If the two stop sharing bits the numbers move:** with `trace` whole and the tree one ray at a time, plate_coordbrk20's far ray goes from 1.7e-9 to 1.4e-7 (real surfaces 8e-15 to 9.8e-14).

**plate_coordbrk20.zmx**, fixed launch (largest gap / K = gap ÷ Q: 20):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 2.9e-14 / 2.3e-13 (81630) | 5.9e-14 / 5.7e-14 (39031) | 4.0e-15 / 0 (576) |  |
| 0.01-0.1 |  | 2.3e-13 / 2.3e-13 (27) | 7.4e-13 / 6.8e-13 (5) |  |
| 1e-3-0.01 |  |  | 3.7e-12 / 4.1e-12 (2) |  |
| 1e-4-1e-3 |  |  |  | 1.7e-09 / 1.7e-09 (1) |

**plate_coordbrk20.zmx**, dense launch (246750 eligible rays, 18 left the route, K = 6):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 4.5e-14 / 1.1e-13 (315982) | 1.1e-13 / 1.1e-13 (171319) |  |  |
| 0.01-0.1 | 1.1e-13 / 1.1e-13 (28235) | 1.0e-12 / 1.1e-12 (26869) | 4.2e-12 / 4.1e-12 (876) |  |
| 1e-3-0.01 | 1.2e-12 / 1.3e-12 (19081) | 1.2e-12 / 1.3e-12 (15765) | 6.7e-11 / 6.5e-11 (1010) | 2.3e-10 / 2.3e-10 (92) |
| 1e-4-1e-3 | 1.2e-11 / 1.2e-11 (18100) | 1.2e-11 / 1.2e-11 (15112) | 1.8e-12 / 3.6e-12 (394) | 1.2e-08 / 1.2e-08 (138) |
| 1e-5-1e-4 | 1.1e-10 / 1.1e-10 (18163) | 1.1e-10 / 1.1e-10 (15153) | 3.6e-12 / 3.6e-12 (379) | 4.6e-07 / 4.6e-07 (45) |
| 1e-6-1e-5 | 1.3e-09 / 1.3e-09 (18349) | 1.3e-09 / 1.3e-09 (15214) | 1.8e-12 / 2.7e-12 (363) | 5.8e-11 / 5.8e-11 (43) |
| < 1e-6 | 6.3e-08 / 6.3e-08 (32134) | 6.3e-08 / 6.3e-08 (26678) | 3.6e-12 / 1.8e-12 (636) | 2.3e-10 / 2.3e-10 (66) |

**MPD124-M01.zmx**, fixed launch (largest gap / K = gap ÷ Q: 18):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 4.0e-14 / 4.5e-13 (14041) | 3.2e-14 / 1.1e-13 (26310) | 2.0e-14 / 4.5e-13 (1142) |  |

**MPD124-M01.zmx**, dense launch (109218 eligible rays, 0 left the route, K = 4):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 1.9e-13 / 1.7e-13 (115761) | 9.9e-12 / 9.8e-12 (208029) |  |  |
| 0.01-0.1 |  | 1.0e-10 / 1.0e-10 (3184) |  |  |
| 1e-3-0.01 |  | 4.0e-10 / 4.0e-10 (618) |  |  |
| 1e-4-1e-3 |  | 7.9e-10 / 7.6e-10 (56) |  |  |
| 1e-5-1e-4 |  | 3.3e-10 / 3.1e-10 (4) |  |  |
| 1e-6-1e-5 |  | 1.8e-09 / 1.7e-09 (2) |  |  |

**mirror_fold.zmx**, fixed launch (largest gap / K = gap ÷ Q: 10):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 1.4e-13 / 4.5e-13 (25104) | 9.1e-14 / 1.1e-13 (46780) | 1.9e-13 / 2.3e-13 (1280) |  |

**mirror_fold.zmx**, dense launch (221591 eligible rays, 226 left the route, K = 4):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 1.7e-13 / 1.7e-13 (183352) | 3.1e-13 / 3.1e-13 (321237) |  |  |
| 0.01-0.1 | 1.0e-13 / 1.1e-13 (12854) | 2.4e-12 / 2.4e-12 (19462) |  |  |
| 1e-3-0.01 | 9.7e-14 / 1.1e-13 (9080) | 2.6e-11 / 2.6e-11 (13938) |  |  |
| 1e-4-1e-3 | 1.0e-13 / 1.1e-13 (8764) | 2.3e-10 / 2.3e-10 (13370) |  |  |
| 1e-5-1e-4 | 9.0e-14 / 1.1e-13 (8813) | 2.4e-09 / 2.4e-09 (13463) |  |  |
| 1e-6-1e-5 | 1.0e-13 / 1.1e-13 (8508) | 2.4e-08 / 2.4e-08 (13204) |  |  |
| < 1e-6 | 8.6e-14 / 1.1e-13 (14858) | 1.4e-06 / 1.4e-06 (23192) |  |  |

**cyl45.zmx**, fixed launch (largest gap / K = gap ÷ Q: 85):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 1.3e-13 / 2.3e-13 (85078) | 2.7e-13 / 2.3e-13 (40460) | 2.2e-15 / 1.1e-13 (579) |  |

**cyl45.zmx**, dense launch (176370 eligible rays, 0 left the route, K = 42):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 2.8e-13 / 2.8e-13 (293138) | 1.6e-11 / 1.5e-11 (183647) |  |  |
| 0.01-0.1 | 3.0e-13 / 2.8e-13 (11659) | 2.3e-10 / 2.3e-10 (23904) | 3.2e-09 / 3.2e-09 (635) |  |
| 1e-3-0.01 | 2.6e-13 / 2.3e-13 (4239) | 9.0e-11 / 9.0e-11 (8015) | 3.2e-09 / 3.2e-09 (476) | 1.4e-07 / 1.4e-07 (13) |
| 1e-4-1e-3 | 9.1e-13 / 9.1e-13 (916) | 2.9e-10 / 2.9e-10 (1591) | 4.7e-08 / 4.7e-08 (233) | 3.5e-05 / 3.5e-05 (8) |
| 1e-5-1e-4 | 3.6e-12 / 3.6e-12 (178) | 1.1e-09 / 1.1e-09 (270) | 1.6e-07 / 1.6e-07 (85) | 0 / 0 (1) |
| 1e-6-1e-5 | 4.6e-12 / 4.7e-12 (25) | 2.0e-10 / 2.0e-10 (32) | 4.6e-08 / 4.6e-08 (16) | 2.6e-12 / 0 (2) |
| < 1e-6 | 3.0e-11 / 2.9e-11 (9) | 1.6e-09 / 1.6e-09 (11) | 9.6e-09 / 9.6e-09 (3) | 6.0e-04 / 6.0e-04 (4) |

**PS810-A.zmx**, fixed launch (largest gap / K = gap ÷ Q: 77):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 7.4e-14 / 2.3e-13 (74756) | 7.1e-14 / 8.5e-14 (70984) | 3.7e-15 / 2.3e-13 (1152) |  |

**PS810-A.zmx**, dense launch (175624 eligible rays, 0 left the route, K = 26):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 7.5e-14 / 1.1e-13 (327525) | 6.8e-14 / 5.7e-14 (328112) |  |  |
| 0.01-0.1 | 1.0e-13 / 1.1e-13 (27821) | 1.1e-13 / 2.3e-13 (19035) | 0 / 0 (1) |  |
| 1e-3-0.01 |  |  | 0 / 2.3e-13 (2) |  |

**The other 16 files: the gap is exactly 0 in every cell, on both launches.** How far the rays went:

| file | fixed: smallest cos i bin, largest L bin | dense: smallest cos i bin, largest L bin, left the route |
|---|---|---|
| LA1131.zmx | cos ≥ 0.0001, L ≥ 1000 | cos ≥ 1e-05, L ≥ 10000, 0 |
| AL100200G.zmx | cos ≥ 0.0001, L ≥ 1000 | cos ≥ 1e-06, L ≥ 10000, 0 |
| AL75150G.zmx | cos ≥ 0.001, L ≥ 1000 | cos ≥ 1e-06, L ≥ 10000, 0 |
| 45-089.zmx | cos ≥ 0.001, L ≥ 1000 | cos ≥ 0.001, L ≥ 1000, 0 |
| 45-940.zmx | cos ≥ 1e-05, L ≥ 10000 | cos ≥ 0, L ≥ 10000, 0 |
| AX2510-A.zmx | cos ≥ 0.1, L ≥ 1000 | cos ≥ 0, L ≥ 100, 0 |
| 22-155.zmx | cos ≥ 0.01, L ≥ 1000 | cos ≥ 0, L ≥ 10000, 0 |
| LA1116-AB.zmx | cos ≥ 0.001, L ≥ 1000 | cos ≥ 1e-06, L ≥ 1000, 0 |
| plate.zmx | cos ≥ 0.1, L ≥ 1000 | cos ≥ 0, L ≥ 10000, 0 |
| plate_scbd20.zmx | cos ≥ 0.1, L ≥ 1000 | cos ≥ 0, L ≥ 10000, 26 |
| landscape.zmx | cos ≥ 0.1, L ≥ 1000 | cos ≥ 0.1, L ≥ 100, 0 |
| enc_ascii_crlf.zmx | cos ≥ 0.01, L ≥ 1000 | cos ≥ 1e-06, L ≥ 10000, 0 |
| enc_ascii_lf.zmx | cos ≥ 0.01, L ≥ 1000 | cos ≥ 0, L ≥ 10000, 0 |
| enc_utf8bom_crlf.zmx | cos ≥ 0.01, L ≥ 1000 | cos ≥ 1e-06, L ≥ 10000, 0 |
| enc_utf16le_bom.zmx | cos ≥ 0.01, L ≥ 1000 | cos ≥ 0, L ≥ 10000, 0 |
| unknown_kw_zero.zmx | cos ≥ 0.1, L ≥ 1000 | cos ≥ 1e-06, L ≥ 10000, 0 |

**One ulp of jitter on the tree, all 21 files merged, fixed launch** (the floor once the two stop sharing bits):

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 3.4e-12 / 3.4e-12 (2107671) | 1.6e-10 / 1.6e-10 (1168832) | 7.1e-11 / 7.0e-11 (18068) |  |
| 0.01-0.1 | 1.6e-10 / 1.6e-10 (9274) | 1.1e-09 / 1.1e-09 (4144) | 1.0e-08 / 1.0e-08 (151) |  |
| 1e-3-0.01 | 3.1e-10 / 3.1e-10 (529) | 1.3e-08 / 1.3e-08 (253) | 1.2e-08 / 1.2e-08 (4) |  |
| 1e-4-1e-3 | 5.8e-11 / 5.8e-11 (49) | 7.4e-09 / 7.4e-09 (23) | 1.7e-07 / 1.7e-07 (3) | 1.4e-08 / 1.4e-08 (1) |
| 1e-5-1e-4 | 2.7e-10 / 2.5e-10 (6) | 4.4e-16 / 5.7e-14 (3) |  | 1.8e-12 / 1.8e-12 (1) |

**The same, dense launch:**

| cos i | L < 100 | 100-1000 | 1e3-1e4 | > 1e4 |
|---|---|---|---|---|
| ≥ 0.1 | 7.6e-10 / 5.9e-10 (5540697) | 5.4e-10 / 5.4e-10 (3833127) | 8.9e-11 / 9.0e-11 (2553) |  |
| 0.01-0.1 | 2.2e-10 / 2.2e-10 (682390) | 3.1e-09 / 3.1e-09 (646497) | 2.1e-08 / 2.1e-08 (23670) | 5.4e-08 / 5.4e-08 (33) |
| 1e-3-0.01 | 4.0e-09 / 4.0e-09 (189913) | 2.5e-07 / 2.5e-07 (183441) | 1.7e-06 / 1.7e-06 (35816) | 1.3e-05 / 1.3e-05 (13980) |
| 1e-4-1e-3 | 2.1e-08 / 2.1e-08 (112331) | 3.7e-06 / 3.7e-06 (100105) | 6.7e-05 / 6.7e-05 (763) | 1.3e-02 / 1.3e-02 (45740) |
| 1e-5-1e-4 | 5.7e-08 / 5.7e-08 (103830) | 5.1e-06 / 5.1e-06 (90192) | 2.8e-03 / 2.8e-03 (497) | 1.3e+01 / 1.3e+01 (45038) |
| 1e-6-1e-5 | 3.2e-07 / 3.2e-07 (102958) | 6.4e-05 / 6.4e-05 (89103) | 1.5e-03 / 1.5e-03 (380) | 1.3e+04 / 1.3e+04 (45177) |
| < 1e-6 | 1.3e-05 / 1.3e-05 (177841) | 1.1e-03 / 1.1e-03 (153550) | 4.3e-02 / 4.3e-02 (617) | 1.4e+09 / 1.4e+09 (77104) |

## 3. Proposal for AC-25's gate

Jitter = the tree's hit, path and direction moved by up to 1 or 2 ulps at each interaction, 3 and 2 seeds (13 `--part s`). A correct tree that doesn't share bits with `trace` looks like this. All on the fixed launch, 3,309,614 comparisons.

| Gate | Clean pos / OPL / dir | With 1-2 ulps pos / dir | Dropped | In row 410's list? |
|---|---|---|---|---|
| Plan as written, 1e-9 | 1.68e-9 / 1.67e-9 / 9.1e-16, **fails** | 2.8e-7 to 1.0e-6 / 3.5e-11 to 9.0e-11 | 0 | yes |
| Distance cap 1000 mm (now), 1e-9 | 2.7e-13 / 4.6e-13 / 9.1e-16 | **1.8e-8 to 8.0e-8 / 3.5e-11 to 9.0e-11** | 2,073 | no |
| A: cos i ≥ 0.1, 1e-9 | 2.7e-13 / 4.6e-13 / 9.1e-16 | 1.2e-10 to 2.1e-10 / 9.1e-14 to 1.6e-13 | 14,441 (0.44 %) | no |
| A′: Q ≤ 1e-10, 1e-9 | 2.7e-13 / 4.6e-13 / 9.1e-16 | 1.2e-10 to 2.6e-10 / 1.4e-13 to 3.1e-13 | 1,263 (0.04 %) | no |
| B: recovery, measured × 2 = 3.36e-9 | 1.68e-9 / 1.67e-9 / 9.1e-16 | **2.8e-7 to 1.0e-6 / 3.5e-11 to 9.0e-11** | 0 | yes |
| C: A at 1e-9, everything at the row's 1e-6 | as A; all rows 1.68e-9 | as A; all rows up to 1.0e-6 | 0 | yes, and A only tightens |

cos i ≥ 0.03 isn't enough: its jitter floor is 1.5e-9 to 2.6e-9.

Smallest defect each gate catches, worst of LA1131, AL100200G, 45-089, plate_coordbrk20, MPD124-M01, cyl45 (scaled from one defect size, not bisected; 13 `--part g`):

| Defect on the tree | Cap | B | A or C |
|---|---|---|---|
| Vertex shift, first surface, mm | 1.3e-10 | 1.3e-10 | 1.5e-10 |
| Vertex shift, second surface, mm | 5.1e-10 | 1.7e-9 | 5.1e-10 |
| Tilt, first surface, rad | 4.3e-13 | 4.3e-13 | 4.3e-13 |
| Glass index | 1.9e-12 | 1.9e-12 | 1.9e-12 |
| Curvature, relative, curved surfaces | 5.0e-12 | 5.0e-12 | 5.0e-12 |
| Comparison plane shift, mm | 9.7e-10 | 3.2e-9 | 9.7e-10 |

What each admits:

- **Cap:** passes today only because the tree shares `trace`'s bits. One ulp of different rounding fails it, on position and on direction, with no physical defect. Its limit also isn't a statement about distance: the gap inside 1000 mm reaches 1.4e-6 on other rays.
- **A:** survives rounding changes with a factor 5 to spare. It judges nothing below cos 0.1, so a defect that shows only near the rim or on far planes goes unjudged numerically. Route, rim and mismatch still see those rays. Not in the row's list, so by preamble rule 3 it goes to the user like the cap.
- **B:** inside the plan, nothing dropped, but it requires bit sharing with `trace`: 1.4e-7 with the tree in single-ray chunks, 2.8e-7 and up with one ulp. M1 would have to keep the same operations and batch shapes for AC-25 to pass. A correct refactor would fail it.
- **C, my proposal:** every comparison stays judged at the row's own ceiling, 1e-6 mm, and cos i ≥ 0.1 is held to the plan's 1e-9 and 1e-12. Direction on the rest: 2e-10, twice the 2-ulp floor of 9.0e-11. Route, rim and mismatch at 0 on every eligible ray. Retire `ac25.crossing_cap_mm`. Below cos 0.1 a defect may hide up to 1e-6 mm, but those rows amplify defects (a 1e-8 mm vertex shift reads 4.3e-3 mm on LA1131), so nothing that matters gets in unseen. Today it reads 2.7e-13 and 1.68e-9.
- **Risk in C:** the 1e-6 tier has little margin if M1 really stops sharing bits (floor up to 1.0e-6 at 2 ulps, from about 10 comparisons at cos < 1e-4). M1 shares the helpers (plan line 168), so I expect far less, but that's a judgement, not a measurement. The row says "measured × 2"; using its ceiling instead is a reading of the row, so it's your call. If you want it literal, use B and accept the bit-sharing requirement.

**The launch needs one change either way.** `e6_nonseq.py:135` aims the point family at `np.linspace(0.05, 1.0, 10)` of the range, so those rays sit exactly on the aperture edge and their route hangs on the last bit: with one ulp of jitter 196 to 242 eligible rays change route over all wavelengths (315 to 367 at two ulps). At the primary wavelength it's 95, all ending BLOCKED: 81 on the first surface's range edge, 14 on landscape's stop edge (check 15). Use 1 − 1e-9 at that end, as the fan does with 1 − 1e-12, before AC-25 freezes the set.

**The plan doesn't state the ray set.** Launch distance 200 mm, fan fractions, fields to 45° and 60°, range to 1.02, point sources at 5 to 1000 mm, all come from the lane. Other seeds at four times the random rays give the same values (capped ≤ 2.7e-13, uncapped 1.7e-9, 11 `--part d`), so the set isn't a lucky draw. What it doesn't reach is low cos i on the five files that test arithmetic.

## 4. Root rule: minimal repro and proposed change

Check 12: one surface, one ray in the local frame, roots proved by the sign of `g = z − sag` at 60 digits. Check 14 holds the proposed rule as running code.

| Case | Surface, range | Ray p; d (normalised) | Exact roots | `forward_roots` | Branch |
|---|---|---|---|---|---|
| Gull wing | EVENASPH c 0.1, PARM2 −1.5e-3, r ≤ 6 | (12, 0, 0.2); (−1, 0, 0) | 6.2996, 9.8613, 14.1387, 17.7004 | 9.8613, 14.1387 | two seeds reach roots 2 and 3, no bracket search |
| Strong ripple | EVENASPH c 0.05, PARM2 −0.01, 3: 1.5e-3, 4: −8e-5, 6: 1e-8, r ≤ 5 | (10, 0, 0); (−1, 0, 0) | 7.1047, 12.8953, touches at 10 | 10, none | one on-branch seed, no bracket search |
| Same | same | (10, 0, −5); (−1, 0, 0.5) | 6.4308, 11.1803 | 11.1803, none | two distinct seeds, neither on root 1 |
| Cone on sphere | ODDASPHE c 0.02, PARM1 −0.2, r ≤ 10 | (0, 0, 0); (−0.5, 0.1, −0.1) | 0.3958 | none | the only root lost |
| Ripple | EVENASPH PARM 0.1, −0.02, 1.5e-3, −4e-5, r ≤ 4.5 | full precision in check 12 | 10.6375, 10.6401, 10.8686 | 10.8686, none | a pair shares a bin with a sign change |
| Same | same | full precision in check 12 | 6.7636, 9.7171, 9.7654, 9.9138 | 6.7636, 9.9138 | three roots in one bin |
| AX2510-A S2 (a copy) | its own cone, r ≤ 12.7 | full precision in check 12 | 9.99993313, 10.00006681 | 9.99993312, 9.99993314 | column 2 repeats root 1 |

In the tree (gull-wing lens, first ray): the rule goes REFRACT at 9.86, TIR, RIM. The true first crossing at 6.30 gets no node. The proposed rule stops there with MISMATCH, which is what the plan's table says for a ray in air arriving from the glass side.

**Proposed change** (`p0-v-nonseq_14_rootfix.py`, `forward_hits_fixed`, exact quadrics untouched except point 5):

1. Every non-monotonic ray goes to the bracket search. The two-seed and one-seed shortcuts go. The monotonic skip stays: `mono` gave 0 of 3000 rays with more than one root below the bound, and the skip changed no root value.
2. Both seeds stay as seeds, merged with the bracket roots. Without the second one, roots next to a sag-domain edge get lost.
3. A bin where a line from an end reaches zero inside the bin is split into 8, up to 3 times. This reaches a pair sharing a bin with a sign change.
4. Pairs under 1e-3 mm: two results within 1e-3 mm with the same slope sign are one root, keeping the seed's value. Two neighbouring simple roots have opposite slopes, so a true pair survives. The prototype's 1e-9 test can't do this, because Newton's stop grows as the slope falls.
5. Newton is held to its bracket (bisection if it leaves), and an off-surface result is dropped (the v1.1 defect below).

Results on the same rays (roots found by the own brute force, 04):

| Surfaces | Rays with roots | Plan rule missed (first root) | Prototype (first root) | Proposed (first root) |
|---|---|---|---|---|
| 16 synthetic non-exact | 55008 | 12389 (6649) | 2221 (1351) | 10 (4) |
| AX2510-A S2, 6 families | 3240 | 982 (543) | 94 (1) | 3 (1) |
| AL100200G, AL75150G S1 | 6864 | 0 | 0 | 0 |
| 11 exact-quadric surfaces of the copies, 35 conics | 58667 | same as prototype | 25 (24), all at rounding, see section 6 | same, minus off-surface hits |

The proposed rule's remaining misses: the 4 first-root ones are pairs with chords ≤ 1.7e-5 mm on a near-tangent cone or cylinder, where it returns one value within 5.1e-6 mm of the pair. The other 6 are a second root next to a sag-domain edge (3) and a spurious second column on a cone on a sphere (3); the first root is right in all 6. A further 37 rays return a second value within 1e-5 mm of the first with the opposite slope. They're counted apart because the reference merges below that; I didn't prove them exactly.

Whole tree against the own path (06, 5 ray sets × 600 rays, routes differing, well-conditioned ones in brackets):

| Lens | Prototype | Proposed |
|---|---|---|
| Strong ripple | 292 (284) | 0 |
| Gull wing | 72 (68) | 0 |
| Mild gull wing | 15 (13) | 0 |
| Cone on sphere | 16 (14) | 0 |
| Ripple | 1 (1) | 0 |
| Biconcave, strong meniscus | 0 | 0 |

**On the copies nothing moves:** E6's comparison with the proposed rule reads the same on AL100200G, AL75150G, AX2510-A and LA1131 (check 14). Cost on the lane's launch: 1.19, 1.25, 0.97, 0.98 of the prototype (provisional).

**What's not closed:** bins are still finite. A pair hidden with two more extrema in one sub-bin after 3 splits would pass. None showed up in 55008 rays; that isn't a proof. M1 should keep check 12's cases as tests and add a gull-wing lens to its test surfaces.

**v1.1 defect found (not fixed, report only):** `tracer.py:193-196`, and the copy in `proto/roots.py`. At an exact double root the slope is rounding: g = 3.3e-16, den = 2.2e-16, dt = −1.5 mm, while the floor, which divides by the same den, is 8.6 mm. So Newton calls it converged and takes the free last step. Repro in check 12, 45-940 S1, p = (1.1300103608584102, −1.5250416962863698, −1.639540476824879), d = (0.6941151794970548, 0.5622786121435276, 0.4494962512832779): `_intersect` returns fail = 0, t = 2.8780 against the exact double root at 4.3780, and a hit 0.349 mm off the surface. It needs a ray tangent within rounding: 2 of 800 grazing rays on 45-940 and 2 on the conics (section 6), with angles log-uniform from 1e-8 rad. No E6 ray reaches it, and E6 couldn't see it anyway, since both tracers share the step. The plan keeps `tracer.py` bit-identical, so M1's helper should check the result, and whether v1.1 changes is your or the user's call.

## 5. Claim table

확인 = confirmed, 반박 = refuted, 확인 불가 = could not check. "Fixed" = the lane's launch.

| # | Claim | Theirs | Mine | Status |
|---|---|---|---|---|
| C1 | Loadable copies | 21 | 21, same 10 rejected | 확인 |
| C2 | Uncapped position, plate_coordbrk20 | 1.678e-9 | identical in batch; 1.664e-9 with both tracers on the ray alone | 확인 |
| C3 | Uncapped direction, MPD124-M01 | 9.118e-16 | identical; own rays 4.2e-15; grazing cyl45 2.35e-12 | 확인 on fixed |
| C4 | Uncapped OPL | 1.673e-9 | identical | 확인 |
| C5 | Capped position, direction, OPL | 2.72e-13, 9.12e-16, 4.55e-13 | identical; other seeds ≤ 2.7e-13; own rays to 2.4e-11; dense to 1.4e-6 | 확인 on fixed, 반박 as a bound (R5) |
| C6 | rim_absorbed 0 | 0 | 0 on fixed, own 300k rays per file, any-side launch | 확인 |
| C7 | medium_mismatch 0 | 0 | same; below cos 3e-8 a false re-hit raises it (plate_scbd20, plate_coordbrk20, dense launch) | 확인 on fixed |
| C8 | Route order 0 | 0 | 0 on the three sets. Dense launch: mirror_fold 226, plate_scbd20 26, plate_coordbrk20 18, all at cos ≈ 2e-8 | 확인 on fixed |
| C9 | Least eligible rays per file | 13831 | identical | 확인 |
| C10 | Filter uses only `trace` and the ranges | | read and reproduced; own filter gives the same answers, own ranges equal theirs on all files | 확인 |
| C11 | Real surfaces only | 1.87e-13, 4.55e-13 | identical on fixed. Grazing rays, same filter: mirror_fold 4.3e-9 at cos 1e-5 to 1e-4, 4.4e-7 at 1e-7 to 1e-6 | 확인 on fixed |
| C12 | Cap took out 2073 rays, farthest 7.39e4 mm | 2073 | 2073 comparisons, not rays: those rays stay compared on real surfaces. 1787 are S1 dummies at 1000.2 mm reading exactly 0, 286 image planes; only 8 are nonzero | 확인, wording |
| C13 | The cap hides nothing but rounding | | 128 of the 2073 against exact: tracers differ only on plate_coordbrk20 (≤ 1.66e-9). No jump at 1000 mm on any file. A 1e-8 mm plane shift still reads 7.7e-7 capped | 확인 |
| C14 | Cause note | 1.67e-9, 8.04e-12 | R1 | 반박 |
| C15 | "trace's rounding, not the tree's" | | difference yes, 1.66e-9. Absolute error is shared, and inside the cap the tree can be the worse one (MPD124-M01: tree 1.41e-9, `trace` 3.9e-10) | 반박 in part |
| C16 | Trend and cap-edge notes | | R2, R3 | 반박 |
| C17 | T_EPS margin | 5.08e-9 at cos ≥ 1e-5, 5.15e-7 below | 5.04e-9 on 12 surfaces, exact 4.87e-9. Identity pose 1.48e-9, 10× farther pose 4.8e-8. At the lane's pose, past T_EPS only below cos 1e-6. F39's 3.9e-9 is low (R6) | 확인 |
| C18 | Smallest cos i of eligible rays | 1.04e-5 | own normals 1.038e-5 (45-940), outgoing 1.107e-5 | 확인 |
| C19 | Plan rule misses 7.8 % on AX2510-A tangent | 0.0782 | 0.0782 with their scan; 9.0 % with own truth on 3000 of the same rays; 62 % on own family. Depends on the family: theirs has no chord under 0.026 mm | 확인, family-specific |
| C20 | Prototype rule 0 misses | 0 | 0 on their rays with own truth. R4 otherwise | 반박 as stated |
| C21 | Monotonic skip 0.935 → 0.0001 | | 0.9353 → 0.0001, no root value changes. On AL100200G axial it raises the work, 0.0012 → 0.0121, because mono rays out of range go to the bracket search | 확인 |
| C22 | Axial family misses, both rules | 0, 0 | 0, 0 | 확인 |
| C23 | 22-155 wide beam | no loss | own path agrees on every ray of 22-155 | 확인 |
| C24 | Negative controls run the real code | 12 | read each one: all go through `trace_nonseq` or `root_survey` | 확인 |
| C25 | Verdict 복구 | | follows row 410 on the uncapped 1.68e-9 ≤ 1e-6 with counters at 0. But the distance cap isn't in the row's recovery list, and "measured × 2" isn't what's proposed. By preamble rule 3 that goes to the user unless the gate moves back inside the row | 확인, with this flag |
| C26 | Clean provenance | 429a31f, not dirty | code unchanged from it to a44b07b, only the JSON | 확인 |
| C27 | Speed | lead's message 0.21-0.35 vs 0.47-0.71 M/s | Those are from the older result 9cf4475. Merged JSON: 0.155-0.551 vs 0.367-0.569. Mine under load: 0.054-0.283 vs 0.131-0.302. Median ratio 2.28 (theirs 2.14, 2.07), so the ratio holds and absolute values follow the load. One-row files run faster than `trace` | 확인 ratio, absolute 확인 불가 until the drain |

Not in the lane's claims, for M1: tree cost grows faster than `trace`'s with rows. Ratio 2.0, 2.5, 4.9, 6.1, 7.6 at 2, 4, 8, 16, 32 rows (check 09). The copies stop at 3 rows.

Also noted: the `EXTREMUM_STEPS` comment says 24 nm; 0.4 mm / 2²⁴ is 0.024 nm. Harmless.

## 6. Do the zeros mean anything?

Yes, and now with exact counts rather than "> 0" (05 `--part c`):

| Planted on the tree | Predicted | Observed | Same rays? |
|---|---|---|---|
| 45-089 S3 range 5 % smaller | rim 556 | 556 | yes |
| 45-089 S2 n_before + 1e-12 | mismatch 24124 (all) | 24124 | yes |
| LA1131 S2 root dropped on an even-hash half | rim 12338 | 12338 | yes |
| LA1131 arrival side flipped on an even-hash half | mismatch 18941 | 18941 | yes |

So rim = 0 means no root `trace` found was missed, and mismatch = 0 means every arrival side was right. Near the limits: index + 1e-11 reads direction 1.8e-10; vertex + 1e-10 mm reads position 1.3e-10 and 1.9e-9 on a plane. Rim end points: on the section's sphere within 3.6e-15 mm, OPL within 5.3e-15.

On the 16 bit-sharing files, position, direction and OPL at 0.0 can't be anything else unless a different root or route is taken, so they say nothing about arithmetic. Against exact arithmetic, `trace` on ordinary rays is ≤ 6.7e-12 mm, 1.2e-14, 7.5e-12 mm (check 01).

What the filter does (05, parts a, b, d, e, g):

- **Removed rays disagree for a stated reason.** Only `virtual` rays on 22-155 (7) and 45-940 (81) keep the sequential route; there the plane lies behind the ray and the real surfaces agree exactly. The own path agrees with the tree on removed rays too (06), so the filter isn't hiding a tree defect.
- **Side launches don't get through:** a ray entering through the side with t > 0 refracts toward −z, and the next hop is virtual. 29 of 40000 passed the filter on a biconcave lens, with 0 mismatch. Any-side launches on all 21 files: order, rim and mismatch all 0.
- **The filter does keep rays that disagree on shapes the copies lack:** biconcave 228 of 75437, strong meniscus 3002 of 115351. These rays re-enter a surface `trace` doesn't list. The tree is right (own path agrees, 06). If AC-25 ever goes past the copies, it needs "no earlier crossing" as a fourth condition.
- **Not a filter issue:** a double-pass ZMX ends all 7104 rays in rim, as the lane says it isn't modelled.

The whole tree against the own non-sequential path on the copies (06, 19 files, 5 ray sets, 600 rays each, TIR, rim, mismatch and blocked all exercised): route differences only on 45-940 tangent (25, near the critical angle in a round rod, TIR or refraction by the last bit), MPD124-M01 tangent (7, cos below 1e-7, false re-hits in both) and AX2510-A tangent (1 route, 3 positions up to 7e-5 mm, a ray almost along a cone generator; I didn't adjudicate that ray). A range planted 1 % smaller trips it on every file (34 to 150 rays).

Exact quadrics, flagged by check 04: 25 rays of 58667 with roots. The closed-form roots at 60 digits (check 15) settle them: 10 have no real root at all, 14 have chords ≤ 8.3e-6 mm, and one (cyl45) has a chord of 3.7e-4 mm with the first root reported 2.1e-6 mm off. So no root above rounding is missed on an exact quadric. Four of the 25 show the free Newton step of section 4, returning a hit away from any root: t = 162.90 for 211.67, 8.14 for 24.14 (conics), 2.878 for 4.378, 2.587 for 3.087 (45-940).

T_EPS in the tree (08): mirror_fold grazing rays show no double hit down to cos 1e-7, 1417 of 20000 at 1e-8 to 1e-7, 8571 at 1e-9 to 1e-8. A planted T_EPS of 1e-12 gives 2046 to 3087 false roots per surface.

## 7. Ranges tried

- **Files:** all 21; the proto table's ranges equal my reading of plan line 158 on all rows except the stop's part disc.
- **Launches:** the lane's; other seeds at 4× rays; own front rays 300k per file to 90°; any side; dense to 90° − 1e-6°; low elevation over the first real surface 1e-7 to 0.1 rad.
- **Crossing distance:** to 1e6 mm and beyond. **cos i:** to below 1e-8.
- **Roots:** chords log-uniform 1e-5 mm to the range; grazing 1e-8 to 0.3 rad; starts on and just off the surface in any direction; sideways; through the axis. 14 surfaces of the copies, 35 conics (c ±0.2 to 0.01, k −5 to 2), 16 synthetic non-exact surfaces.
- **Own-reference checks:** own sag vs v1.1 3.6e-15 mm; frames 7.1e-15; brute force vs closed form 400 rays, 0 count mismatches, 2.7e-12; coarse grid without refinement finds 46 of 300 pairs, so the refinement is doing work.
- **A bug in my reference, found and fixed:** the first brute force was blind right next to a sag-domain edge, which falsely flagged 131 of 600 sideways rays on 45-940. Numbers here are from after the fix.

## 8. Not checked

GPU. Official timing. Own ray sets at wavelengths other than the primary (the lane's set runs all of them, reproduced). PARAXIAL in the tree. Fresnel, Jones and splitter branches. Several parts in one table. The 3w range rule. Obscurations. TOROIDAL with a rotation radius (the loader rejects it). Non-exact surfaces with a decentred aperture (`mono`'s bound there). The own path shares the lane's T_EPS rule, so it can't judge that rule, only check 08 and the exact roots can. Cost of the proposed rule on steep stray-light loads (only the lane's launch was timed). Second-order rounding beyond the jitter model: 2 ulps is a model, not a bound.

## 9. Rerun

Prefix per the preamble. `all.py` holds one CPU slot for several checks. Tables go to the system temp folder.

| Check | Command |
|---|---|
| 01 exact vs `trace` | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_01_exact.py` |
| 02 brute force, plan rule | `uv run python scripts/bench_p0/verify/p0-v-nonseq_02_truth.py` |
| 03 worst ray, what the cap removed | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_03_cause.py` |
| 04 roots, three rules | `uv run python scripts/bench_p0/verify/p0-v-nonseq_04_roots.py --part real\|conic\|synthetic --n 800` |
| 05 filter, planted defects | `uv run python scripts/bench_p0/verify/p0-v-nonseq_05_filter.py --n 100000` |
| 06 whole path | `uv run python scripts/bench_p0/verify/p0-v-nonseq_06_fullpath.py --n 600 [--synthetic] [--fixed]` |
| 07 cap, trend, exact on the lane's rays | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_07_cap.py` |
| 08 T_EPS | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_08_teps.py` |
| 09 speed | `uv run python scripts/bench_p0/verify/p0-v-nonseq_09_speed.py` |
| 10 over-limit and diverged rays | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_10_diverged.py --n 60000 --file MPD124-M01.zmx` |
| 11 reproduce E6, survey, skip, seeds, cos i | `uv run python scripts/bench_p0/verify/p0-v-nonseq_11_lane_rays.py --part abcde --n-truth 3000` |
| 12 minimal repro | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_12_examples.py` |
| 13 gap table, jitter, batch, gates | `uv run python scripts/bench_p0/verify/p0-v-nonseq_13_gap_table.py --part tjbgs` |
| 14 proposed rule, E6 unchanged, cost | `uv run python scripts/bench_p0/verify/p0-v-nonseq_14_rootfix.py` |
| 15 flagged quadric rays, jitter routes | `uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_15_adjudicate.py` |
