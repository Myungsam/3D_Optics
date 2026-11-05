# E2 finals against the job files at HEAD (evidence for `e2_samples.NO_NUMBER_CHANGE`)

Run by p0-samples on 2026-11-05 at ad43f79, one thread, short test queue, under other lanes' load. Every final's stored row and, where its base map survives, its change against the base were compared exactly. The run's script was the scratchpad's first form of `e2_finals_bits.py`, which read each result from the lane's worktree; S-S's results were then in `p0-e2-ss` at b35fc55. The committed form reads the merged results; only its `sts` plan has been run.

**16 rows, 0 differ.** S-W and S-EV have no base point, so "no base read": only their stored row is compared.

| Scene | Frame | Values | Change vs base (dI) | Wall (s) |
|---|---|---|---|---|
| S-L | base | 13 | 6.159e-04 | 0.5 |
| S-W-lowtilt | base | 17 | 2.415e-03 | 2.8 |
| S-EV-lowtilt | base | 21 | 8.502e-04 | 4.4 |
| S-S | d_um=0 | 21 | 2.215e-04 | 0.9 |
| S-S | d_um=132.5 | 21 | 5.474e-04 | 2.2 |
| S-S | d_um=397.5 | 21 | 8.339e-04 | 3.4 |
| S-S | d_um=1457.5 | 21 | 6.045e-07 | 6.1 |
| S-S | d_um=132.5,far=1 | 21 | 1.638e-04 | 88.3 |
| S-LI | base | 10 | 1.993e-03 | 7.9 |
| S-L-B | base | 11 | 8.377e-04 | 42.2 |
| S-W | base | 14 | no base read | 259.9 |
| S-EV | base | 18 | no base read | 377.0 |
| S-S | d_um=291.5,far=1 | 21 | 0.000e+00 | 112.8 |
| S-S | d_um=556.5,far=1 | 21 | 0.000e+00 | 149.8 |
| S-S | d_um=1616.5,far=1 | 21 | 0.000e+00 | 252.5 |
| S-S | d_um=2199.5,far=1 | 21 | 0.000e+00 | 296.2 |

S-T and S-D aren't here: `lead_regen.sh` regenerated them after the listed commits (`final_commit` 0761b96).

S-TS's finals are older than 5573af0 as well: its lane held 05f4b70, 17a3a2b and 2da2cd1, not 5573af0. Run by the lead with the committed form, at b31acb9, on 2026-11-05: **5 rows, 0 differ.**

| Scene | Frame | Values | Change vs base (dI) | Wall (s) |
|---|---|---|---|---|
| S-TS | d_um=0 | 21 | 3.714e-04 | 1.0 |
| S-TS | d_um=133,delta_t_mm=0.0645 | 21 | 6.426e-04 | 2.2 |
| S-TS | d_um=1391,delta_t_mm=0.6955 | 21 | 8.231e-06 | 6.3 |
| S-TS | d_um=400,opd_um=4 | 21 | 2.522e-04 | 3.7 |
| S-TS | d_um=663,opd_um=2 | 21 | 1.057e-05 | 4.0 |

Times are one-thread and under load, so they say nothing about the 60 s limit.
