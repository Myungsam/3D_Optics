# E2 intensity against the dense reference, with and without the fitted scale

`e2_samples.score` fits a free scale before `세기 rel L2 (조밀 기준)`; the plan's limit, 5e-3, has none (`p0-v-finals.md` R2). This reads every listed frame's final combination both ways, against the driver's own reference. Run by the lead at 3f08390 on 2026-11-05: `e2_intensity_level.py`.

**No frame is over 5e-3 with no scale, so no verdict moves.** Worst with no scale: S-W′ 3.04e-3, S-EV′ 2.19e-3, S-S 1.73e-3 (from `p0-v-finals.md`, own reference, all 9 frames including far). The scale itself stays within 0.14 % of 1.

| Scene | Frame | Fitted | No scale | Scale |
|---|---|---|---|---|
| S-T | alpha_mrad=0 | 2.341e-04 | 3.648e-04 | 1.000280 |
| S-T | alpha_mrad=0.25 | 4.894e-04 | 5.317e-04 | 1.000207 |
| S-T | alpha_mrad=0.5 | 8.210e-04 | 8.494e-04 | 1.000217 |
| S-T | alpha_mrad=1 | 1.232e-03 | 1.251e-03 | 1.000217 |
| S-T | alpha_mrad=2 | 1.254e-03 | 1.272e-03 | 1.000215 |
| S-T | alpha_mrad=2,m1_offset_um=33 | 2.169e-04 | 3.027e-04 | 1.000211 |
| S-T | alpha_mrad=2,m1_offset_um=6 | 1.405e-03 | 1.421e-03 | 1.000211 |
| S-D | L_mm=1 | 2.338e-04 | 3.414e-04 | 1.000249 |
| S-D | L_mm=2 | 2.334e-04 | 3.155e-04 | 1.000212 |
| S-D | L_mm=5 | 2.325e-04 | 2.845e-04 | 1.000164 |
| S-D | L_mm=10 | 2.318e-04 | 2.590e-04 | 1.000115 |
| S-D | L_mm=10,alpha_mrad=2 | 1.702e-03 | 1.716e-03 | 1.000210 |
| S-D | L_mm=10,opd_offset_um=-213 | 2.320e-04 | 3.171e-04 | 1.000216 |
| S-TS | d_um=0 | 5.458e-04 | 9.515e-04 | 1.000779 |
| S-TS | d_um=133,delta_t_mm=0.0645 | 5.037e-04 | 5.528e-04 | 0.999772 |
| S-TS | d_um=1391,delta_t_mm=0.6955 | 4.593e-04 | 6.095e-04 | 0.999599 |
| S-TS | d_um=400,opd_um=4 | 4.422e-04 | 1.137e-03 | 1.001047 |
| S-TS | d_um=663,opd_um=2 | 8.421e-04 | 1.074e-03 | 1.000666 |
| S-EV′ | base | 1.716e-03 | 2.187e-03 | 1.001353 |
| S-W′ | base | 2.819e-03 | 3.036e-03 | 1.001119 |

S-L, S-L-B and S-LI have no reference in the driver, so this row doesn't apply to them: they're judged against the base point and brute force. S-S is left to `p0-v-finals.md` because its far frames take minutes here.

This only covers the listed frames. Dark frames, which none of them are, fail with no scale: `p0-v-finals.md` R1, R5, R6. M1's tests read with no scale.
