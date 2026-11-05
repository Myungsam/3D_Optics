# p0-v-gpu: independent check of E4, E5, E9

Verifier for the optical-bench P0 run. Plan rows 408, 409, 413, lines 172-176, 343-346, 393, 770-771. Results checked:
`E5.json` (42446fd), `E9.json` (16415c8), `E4.json` (a4e0387). All three clean; nothing that bears on them changed since
(only `shaders/arith_f64.wgsl` was added).

The references were written and self-tested before any lane JSON or script was read: `p0-v-gpu_e5_ref.py` (mpmath sag and
slope, own ZMX parser, closed form against numeric differentiation at 40 digits, ≤ 7e-21) and `p0-v-gpu_trace_ref.py`,
`p0-v-gpu_tree_ref.py` (own Snell, own roots, f64 and 40 digits, branching, sections, ideal lens). `optray` is not imported by
any reference. `proto/fast_gpu.py` and the shaders are only the thing under test. Table numbers (poses, indices) are inputs,
cross-checked against my own ZMX parse (difference 0.0) and against the plan's parameters (my S-L-AL from plan lines 745 and
758 equals `bench_scenes` to 0.0 mm; the lens midpoint y = 250 is not in the plan, I took it from `bench_scenes`).

All timing here is provisional, on a PC with 86 % of the CPU used by others. No official timing, no visible window.

Rerun prefix for every command below: `uv run --with mpmath python scripts/bench_p0/verify/`. mpmath comes through `--with`;
`pyproject.toml` and `uv.lock` are untouched. First run `p0-v-gpu_e5_ref.py` once; it writes the reference points.

## 반박 (refuted)

| # | Claim | Theirs | Mine | Rerun |
|---|---|---|---|---|
| R1 | E5: the row's z ≤ 1e-4 mm passes on 45-940; only the slope fails | 3.67e-5 uniform, 7.05e-5 any stratum | **1.27e-4** one f32 ulp inside the rim, local frame, against 40 digits; **1.80e-4** on a plain 100k uniform seed at +100 mm tilted (1 of 12 seeds), same input | `p0-v-gpu_e5_gpu.py R`, `... S` |
| R2 | `ac27.max_normal_rad = 3.7e-5` bounds the normal error | 2.44e-5 uniform (their own rim stratum is already 4.70e-5) | 100k uniform, same input: 2 of 12 seeds over at +500 tilted (3.87e-5), 5 of 12 over at +100 tilted (1.20e-4). Rim, local: 8.48e-5. It is 1.5 × one sample's maximum of a heavy tail, so AC-27 would pass or fail by seed | `... S`, `... R` |
| R3 | Rim of 45-940: stating only the same-input numbers | z 3.67e-5, normal 2.44e-5 | Through a real f32 position at ±500 mm (end to end, plan's "±500 mm 포함"): normal **5.06e-3** rad (137 × the proposed limit), z 7.60e-3 mm, slope over 1e-4 from \|g\| ≈ 1.65, z over 1e-4 from \|g\| ≈ 4.8. Inside the proposed gate \|g\| ≤ 5: slope 1.7e-3, normal 7.1e-5. The lane states z end to end in a note (4.62e-3) but no criterion or constant covers it | `... B` |
| R4 | E5 Newton: no hit lost | 0 lost (limit 8 vs 32), five curved surfaces | **New defect, f32 tracer loses hits on flat surfaces.** Rays ≥ 30-45° off the normal, ≥ 500-1000 mm from the vertex: 7-55 % lost, one way (ray goes through). Cause: `newton` (intersect.wgsl:91) has a round-off floor of 0 on a plane, while the step is the round-off of `q.z + t d.z` over `d.z`, so it never converges; 8 and 32 lose it alike, so their limit test cannot see it. What-if in memory (floor includes that round-off): 0 lost everywhere; `newton_failed` 377 → 0; rod scene agreement 0.9922 → 1.0000. f64: 0 lost. No reference scene reaches it (detectors ≤ ±40 mm) | `p0-v-gpu_e5_plane.py` |
| R5 | E9: ≤ 1e-9 mm, escape end points are not physical hits | 1.83e-10 physical, 1.36e-8 escape, out of the gate | Same rays, same place, the detector only made wider (±2000 mm): **14 physical hits over against my f64, the worst 1.78e-8 mm against 40 digits**, OPL 1.77e-8 (54 worst roots checked at 40 digits). At 1000 mm: 27 over, 1.03e-8. Direction error ≤ 5.4e-12 rad on those roots; I did not isolate which surface starts it. My f64 is the same size (2.8e-8), so this is f64 conditioning, not a GPU defect, and harmless physically; but "≤ 1e-9" holds only because a ±40 mm detector misses these rays | `p0-v-gpu_e9.py far 0`, `far 1`, `far 2` |
| R6 | E4 verdict 합격: the gated worst branching is series splitters, recirculation only when a user builds a closed cavity | 4 × per generation; cavity not gated, flagged for the lead | A plain etalon (two parallel splitters, no ring) with the same 200k roots and buffers, GPU p50 by their clock: main 13.0, **R = 0.04: 16.1, R = 0.5: 34.9, R = 0.9: 50.7**, cavity 59.3 ms. Segments 560k, 1.72M, 2.62M against 400k capacity. Time goes with rays traced (about 1.5 ms per million). The row says "최악 분기 측정" beside the 16.7 ms; plan 345's early signal (worst branching over capacity) fires, and 346 makes the scene change a user decision. So: main scene passes, and this goes to the user | `p0-v-gpu_e4_method.py branch` |
| R7 | E9 code comment (line 2051): "a loaded PC cannot flatter the ratio" | 3.78-7.94 warm | At 86 % others: S-Mich-L 3.7 ×, demo_scene 3.9 × (theirs 3.78, 7.94; my CPU clock ran 100k roots, doubled here). Load moves the ratio by up to 2 ×, and not one way: the S-Mich-L GPU job is about half CPU work itself (219-250 of 396-498 ms), and demo_scene's GPU clock rose 3 × from theirs where the CPU clock rose 1.7 ×. Only the drain decides | `p0-v-gpu_e9_speed.py cpu`, `gpu` |

Lower weight, all stated as measured:

- **`ac26.max_pos_mm = 2.3e-4` has about 1.08 ×, not 1.5 ×, margin.** Their Gaussian rays give 1.51e-4; uniform over the same radius 2.12e-4; a beam filling the lens (r ≤ 35 of 50) 2.25-2.53e-4, over the limit in 2 of 4 seeds. (`p0-v-gpu_e9.py f32 0`, `f32 4`)
- **E9 note "no f64 implementation can reproduce this root" is too broad.** Against 40 digits at the origin, near tangent: GPU 1.74e-10 at cos i 1e-6..1e-5 where the CPU has 4.29e-8. At +500 mm tilted both are about 9e-8. (`p0-v-gpu_e9_tangent.py`)
- **E9's reference `cpu_first_forward` returns a wrong point very near tangent**: 239 of 60,000 tangent-biased rays, 0.3-3 mm from the true root; in the six I looked at, the ray was 1e-9 to 1e-8 rad off tangent. By reading the code (not run apart), a step is applied, then accepted under a floor that also scales with 1/den. The GPU is right on those rays. Their near-tangent filter computes cos i at the CPU's hit, so such a ray would count as clear. Not seen in their sample; `tracer.py` has a similar floor and I did not test it. (`p0-v-gpu_e9_tangent.py`)
- **E9 "Vulkan f64 division 1.000000 exact"**: 1 of 262,144 was 1 ulp off in mine. (`p0-v-gpu_e9_device.py`)

## Judgements the lead asked for

**E5: is the normal-angle reading the right one?** It is the right quantity: `trace.wgsl:186` builds the normal from (-ax, -ay, w) and never divides by q, and the ladder shows no NaN or infinity down to the last ulp and at y = 1.5 exactly (normal 1e-8). But the constants do not stand. (a) 3.7e-5 is not a bound (R2). (b) Same input leaves out the position rounding that dominates a real trace (R3). (c) Near the critical angle refraction amplifies a normal error by about cos i / cos t, so a normal bound does not bound the direction. Their own TO:S2 shows direction 6.9e-4; part of that is the position rounding of R3, and I did not separate the two.

**Do the constants hide anything?** Yes. The gate \|g\| ≤ 5 holds same-input (onset 8.8-16; theirs 8.1). End to end at ±500 mm it would have to be about 1.6. And no AC covers the two kinds that fail: `fast_gpu.reference_scenes()` holds **0 TOROIDAL and 0 ODDASPHE** surfaces (`p0-v-gpu_ac26_scope.py`), so AC-26 never traces the rod or the cone, and AC-27 reads them at same input with the rim gated off. On E4's own scene f32 is 60-166 × over the proposed position limit (1.39e-2 to 3.83e-2 mm, p99 2.44e-4) and 15-48 × over OPL max. The rod alone at -500 mm with an overfilled beam: position 0.325 mm, p99 0.0147, OPL RMS 9.42, max 535 waves, direction 7.7e-3.

**Does 0.66 waves violate "one displayed pixel"?** Not by the row's letter: nothing in the plan or spec displays f32 OPL (spec L62: display and preview only; fringes use f64), so OPL has no pixel. If a phase or fringe view ever read it, 0.66 waves is 0.66 of a fringe, over 1 px for any fringe wider than 1.5 px, so it must stay off those. Two things do follow: plan 393 puts it at the front of the report, and spec L62's stated evidence (RMS 0.005, max 0.019) is now 17-23 × below the measured 0.083 and 0.437. The seed scene itself still gives 0.0022 and 0.0126 (`f32 3`), so the spec's number is true only for a short path; the user should see that. Position: 2.3e-4 mm is 0.0014 px fitted, 0.083 px on the rod, 0.83 px on the S-LI detector, and reaches 1 px when the window shows 0.248 mm. **The plan states no window or zoom** (1080 px is the lane's assumption): a finding for the row.

**E9: do the exclusions hide real rays?** Near tangent: no. Against 40 digits, GPU is ≤ 7.7e-10 at cos i ≥ 1e-4 even at +500 mm tilted; over 1e-9 only below that (up to 3.8e-7 at < 1e-6, along the ray), and a beam almost never lands there. Their threshold 1e-3 is 10 × wider than needed and their reason (CPU noise) is right. Escape end points: yes, R5.

**E9: is 3 × on a fair clock?** Partly. Fair: both sides do the same job with full event readback; the CPU gets its fastest clock, the GPU its slowest. Not comparing `PreciseRays` hides nothing where it can be compared: `cpu_trace` takes 7-20 % less CPU time than `trace_nonseq` (1 thread, 100k roots, AL100200G and LA1131), so the ratio is conservative there. `trace_nonseq` holds one ZMX only, so the multi-part scenes cannot be compared. Not settled: the row states no job size, and the verdict hinges on it. S-Mich-L new job is 2.37 × at 200k, and by their own clocks 5 chunks (1 M roots) give (352 + 4 × 221) against 5 × 835 ms = 3.38 × (arithmetic, not a run). `복구` turns GPU f64 off for all bulk rays because of one case at one size, under a clock the lane added. Warm passes everywhere. Fresh process (0.65-2.33 ×) can stay ungated only if the self-check really runs at startup; its cold 1.2-1.4 s is then a startup cost that no row budgets.

**E4: GPU timestamps.** They measure GPU work: linear in dispatch count (0.82, 3.31, 13.16, 39.46 ms for 1, 4, 16, 48), tick 52.082-52.085 ns on every fit, which is 19.2 MHz. Under the lock they do not count gaps: on the GPU's own timeline, back-to-back submissions had gaps up to 172 ms (median 0.16), timeline over sum of spans 1.21-1.47. So timestamps alone cannot gate; the interval has to, as it does.

**E4: is "0 reads" proven?** Yes. `wgpuBufferMapAsync` has one call site, `map_sync`, `read_buffer` and `read_texture` all reach it through `map_async`. Counted at the C boundary offscreen: 0 reads per 40 frames with no wait and with the plan's clock, 40 per 40 on the fence. The real-window present path rests on their bitmap control.

**E4: private API.** One spot, two attributes (`shared_line_buffer`, lines 417-418), by my own AST walk, which also looks for `getattr`/`setattr` with private names.

**E4: `on_submitted_work_done`.** Broken as they say: all three entry points raise `TypeError`, `_api.py:4083` declares three arguments, `webgpu.h:1468` has four. New: only the wrapper is broken. A 4-argument callback passed directly works (status 1) with no map and no read, so the row's clock can run, at the price of a second private spot in the view. Offscreen, in 4 alternating runs of 40 frames each, that clock reads 2.0-2.5 ms above the GPU timestamps at p50, and the fence 1.5-1.6 ms above.

**E4: dropping the fence gate.** The method is sound and the process is a flag. Sound: a fence is a read (201 per 200 frames, against the row's 0) and serializes CPU and GPU, and under load its p95 is CPU scheduling more than GPU (mine 22-37 ms offscreen while GPU busy was 13-16). Flag: commit d30c1ee removed it minutes after two red runs (17.14, 16.78) on 7266690, and a4e0387 widened the replacement check by 1 ms. Their reason that the fence adds its own cost does not explain those runs: the repaired plan clock reads no lower than the fence (above). So on the nearest stand-in for the row's clock, 2 of 9 real-window runs were over, by at most 2.6 %, on a loaded PC. Keep it reported in the drain; if it is over in the exclusive drain, tell the user. Their note does ask for the lead's judgement but does not mention the red runs.

## 확인 (confirmed)

Mine beside theirs. Same order where the sample differs; exact where it says so.

| Claim | Theirs | Mine | Rerun |
|---|---|---|---|
| Sag z, LA1131 / AL100200G / AX2510-A, same input, uniform | 1.22e-6 / 4.01e-6 / 4.59e-7 | 1.29e-6 / 4.34e-6 / 4.86e-7 | `p0-v-gpu_e5_gpu.py B` |
| Slope, same three | 1.71e-7 / 1.07e-7 / 3.74e-8 | 9.3e-8 / 6.5e-8 / 3.2e-8 (local, origin) | `... A` |
| 45-940 slope fails, onset | 8.1 | 8.8-10.5 tilted, 15.1-16 untilted | `... B` |
| Half-ulp floor of the slope | \|g\| ≈ 13.6 | 13.5 by hand: (c/q³)(ulp/2) = 1e-4 | arithmetic |
| Normal at the exact rim, no NaN | stable | flag 2, 1e-8 rad; 0 NaN in every ladder | `... R` |
| Cone apex | r = 0 slope 0; r ≥ 1e-6 fine | fine down to r ≈ 1e-19, below that x² underflows; end to end up to 0.349 rad for rays at the rounding scale of the apex | `... A`, `... B` |
| Newton f32 evaluations at ≤ 30° | 1, 3, 3, 1 | 1, 3, 3, 1 (exact). 60°: 4 at most, 0 lost. 85°: 8, 45 lost on the cone, 1 on the asphere | `... C` |
| Newton f64 evaluations | 1, 6, 5, 1 | 1, 6, 5, 1 (exact) | `... F` |
| f64 sag z, 53-bit inputs | 2.7e-15 to 4.6e-13 | 4.4e-16 to 8.0e-13, against 40 digits | `... F` |
| AC-26 S-L-AL OPL RMS, max | 0.083, 0.437 | 0.087, 0.444 | `p0-v-gpu_e9.py f32 0` |
| AC-26 S-Mich-L position, OPL | 3.68e-5, 0.013, 0.089 | 3.49e-5, 0.013, 0.081 | `f32 1` |
| Seed scene | 4.46e-6, 0.0022, 0.0123 | 4.43e-6, 0.0022, 0.0126 | `f32 3` |
| demo_scene f32 p99 | 2.45e-4 | 2.44e-4 | `f32 1` |
| Signature agreement, reference scenes | 1.00000 | 1.0, 0 unmatched | `f32 0`, `f32 1` |
| E5 verdict 사용자 보고 | | follows from the row, and R1 adds z to it | |
| E9 f64 demo_scene physical position | 1.83e-10, 1.12e-10 | GPU vs own f64 1.01e-10, 9.87e-11; vs 40 digits 1.18e-10, 6.57e-11 (worst roots) | `p0-v-gpu_e9.py f64demo` |
| E9 f64 S-L-AL | 5.63e-13 | 1.21e-12; 9.3e-13 vs 40 digits | `f64scene` |
| Branching logic, GPU f64 | 0 unmatched | 0 unmatched in 1.05 M events per pose (demo; 4.2 M per pose in a first run at 200k roots) and 8.4 M (their cavity), etalons too | `f64demo`, `cavity` |
| Sign, f = 100 focuses at +100 both ways; lens OPL | | own tree -1.0e-16 mm; GPU matches it on COL; flipping the OPL sign in the shader shows 0.036 mm | `p0-v-gpu_tree_ref.py`, `p0-v-gpu_e9.py planted` |
| Adapters: f64 only on Vulkan; promise = fact | 4 agree | 4 agree | `p0-v-gpu_e9_device.py` |
| `required_features` refused, `preferred_features` works, drops silently on D3D12 | | ValueError; true; false | same |
| Shared device: f32 bits equal with the feature on and off | equal | d7b0b8f695bacc66 both | same |
| Driver: reassociates (a-b)-c, contracts to FMA, f32 and f64 | yes | 100 % both, own WGSL | same |
| E4 private spots, 0 reads, broken API | 1, 0, TypeError | same; see above | `p0-v-gpu_e4_method.py ast`, `clock`, `p0-v-gpu_e4_work_done.py` |
| E4 timestamp scale | 52.084 ns | 52.082-52.085 ns | `p0-v-gpu_e4_method.py scale` |
| Provisional E4 GPU p95 | 10.9 ms | offscreen 13.8-16.2 ms at 86 % others: same order, load-dependent | `clock` |

Negative controls: E5's I read in the script, and each plants its defect in the table or the shader text and goes through the same estimator; no fault found. E4's and E9's I read only in the result JSON (`확인 불가` as to their code), though I reproduced E4's fence control in kind.

## Ranges tried, past theirs

- Sag: to the last f32 ulp of the rim and y = 1.5 exactly (theirs: rim stratum 0.99-1.0, linear); r down to 1e-44 (theirs 1e-6); r up to and past the conic limit, LA1131 at 25.75 and 45-940 at 1.5, where a few ulps past the limit are accepted (never reached on LA1131, outside its aperture; z error there 1.40e-3).
- Placements: added +100 tilted and +1000 tilted to theirs. Worst same-input is at +100, because the finer global grid lets points land nearer the rim.
- Newton: 85° off axis, starts 0.001-10000 mm away. Flat surfaces at 0-88°, 1-1000 mm from the vertex.
- Beams: filling S-L-AL's lens; overfilling the rod. Detector widened, and moved to 1000 mm.
- Branching: closed cavity, etalon R = 0.04, 0.5, 0.9.

## Planted defects (my estimators fail on them)

- Reference: AL100200G without alpha_3 (1.08e-2), conic -0.99 for -1 (7.0e-3), 45-940 curvature 0.667 (9.7e-4) (`p0-v-gpu_e5_ref.py`). Inverted Snell ratio misses the BFL; Snell × (1 + 1e-9) shows 1.35e-7 mm (`p0-v-gpu_trace_ref.py`, `p0-v-gpu_tree_ref.py`).
- WGSL sag: factor 2 lost in EVENASPH (slope 1.2e-2); rim allowance removed (12 rim points lost); cone term dropped (slope 0.176); rod sag denominator + 1e-5 (rod z 1.9e-6 → 1.5e-5: visible, but below the z limit, so this one does not trip) (`p0-v-gpu_e5_gpu.py D`).
- WGSL trace, f64: Snell × (1 + 1e-10) (3.08e-8 mm against 1e-9); ideal lens OPL sign (0.036 mm) (`p0-v-gpu_e9.py planted`).
- Read count: a fence fires it, 40 of 40 frames (`p0-v-gpu_e4_method.py clock`).

## 확인 불가 (not checked)

- Real window: interval p95, vsync, dock, Qt event delay. A verifier must not open one. Frame numbers rest on the lane and the drain.
- Official timing, and whether S-Mich-L holds 3 × warm on an idle PC. NVIDIA, AMD.
- E9 self-check mutants (23) and false alarms (300 seeds): read, not rerun. 21 lens copies against sequential `trace`. f64 on the render device.
- `tracer.py` near tangent (see the lower-weight list). The f32 what-if floor is a diagnosis, not a tested fix: run only on the flat-surface grid and the rod.
- Sizes: all six CPU slots were held throughout, so runs are short, 30-200k rays, 40 frames per clock, 25 per branching case. mp checks run on the worst roots only, up to a deadline.

## Process note

An early version of `p0-v-gpu_e4_method.py scale` spun with no timeout inside `gpu_exclusive()` and held `gpu.lock` for about 5 minutes before I stopped it; `WorkDone.wait` now has a limit. Below-normal priority then starved two of my runs; removed.
