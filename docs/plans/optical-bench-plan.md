# 작업 계획: 광학 벤치 확장 (비순차·저결맞음 간섭)

Status: P0만 승인됨 (2026-11-04 사용자 승인: P0 실행, sub-agent 수 제한 없음). M1 이후는 별도 승인 대기. 진행 기록: `.omc/handoffs/team-exec-B0.md`, lane 표: `.omc/handoffs/bench-p0-lanes.md`
Mode: RALPLAN-DR SHORT + pre-mortem. Consensus 완료(6회차, Critic 최종 항목 반영, 독립 검증자 4명 포함, §13). ADR은 §11. 실행은 사용자의 별도 승인을 기다린다. 규칙을 바꿀 때마다 작은·중간·큰 범위를 수치로 확인하고 확인 범위를 §0에 적는다
입력: `.omc/specs/deep-interview-optical-bench.md` (이하 spec, 사양이 이 계획보다 우선)
기준 커밋: `main` = 08b0f6a, 태그 `v1.1` = f503f3a. 작성일 2026-11-04
규모 기준: v1.1은 `src/` 24,599줄, `tests/` 48,874줄, 커밋 887개 (2026-11-04 `wc -l`)

---

## 0. 계획 중 확인한 사실 (spec 정정·보완)

읽기 전용 확인과 메모리 안 시험(파일을 남기지 않은 인라인 Python, 이 PC, 비독점 실행)으로 얻었다. 시간 값은 참고값이고 공식 수치는 P0에서 다시 잰다. "(리뷰)"는 consensus 리뷰가 재현한 수치다.

| # | 사실 | 근거 | 계획에 미치는 영향 |
|---|------|------|-------------------|
| F1 | spec의 "79개 파일"은 `.pyc`를 포함한 수다. 실제 `.py`는 **34개**(src 15, tests 19) | `grep -rl --include=*.py` | 결정 (c) 비용 기준 |
| F2 | GUI 단위 테스트 6,325줄(spec 약 6,300줄과 일치) | `wc -l` | |
| F3 | 브리지 시제품이 동작한다. `Surface.before`/`after`로 만든 합성 `LensSystem`으로 Michelson 두 팔을 `WavePipeline`에 넣었다. frame 원점과 주광선 hit 차이 ≤ 2.8e-14 mm. 단, 거울과 공기만의 **쉬운 기하**다 | 인라인 시험 | 결정 (a), E1a 확대 |
| F4 | 무늬 간격 오차 −0.19 %(α 0.5, 1 mrad), +0.14 %(α 2 mrad). λ 0.6328 µm, w0 2 mm, 검출면 1024²·±6 mm. FFT 최대값 추정 | 인라인 시험 | AC-31 |
| F5 | 레이저 분석 구간은 Gouy 위상을 버린다(`wave/pipeline.py:1481-1497`, `:1499`). OPD = λ/4에서 cos Δφ = +0.00504, 분석 구간 길이 차 100 mm/zR(19,858 mm) = 5.04 mrad와 일치 | 인라인 시험 | 간섭은 `input_field`만 쓴다 |
| F6 | 1팔 빌드: 256² 0.10–0.12 s, 512² 0.31–0.37 s. replay: 256² 32 ms, 512² 147 ms | 인라인 시험 | §2.2 예산 |
| F7 | `sample_spectrum`(분위수, `sources/led.py:27`)은 n = 9에서 FWHM 지점 |γ| 0.4631(참값 0.5002). 벤치에 쓰지 않는다 | 수치 계산 | §3.3 |
| F8 | `resample_to_grid`는 주광선 중심 정사각 격자만 다룬다(`wave/resample.py:4-6`). 팔 정렬에 쓸 수 없다 | 코드 | §3.3 |
| F9 | `Decenter`에 dz가 없다(`contracts/zmx_types.py:307`). `vertex_s_mm`은 `|DISZ|` 누적(`geometry/frames.py:158`) | 코드, 시험 | §3.2 |
| F10 | 순차 `trace`는 음의 t를 허용한다(`trace/tracer.py:16-17`). 시험에서 BS 축 부호 오류가 OPL −200 mm로 조용히 나왔다 | 시험 | §3.2 전제 검사 |
| F11 | `MPD124-M01` 면 4 auto DIAM = 1.97e-14 mm(`ac_constants.toml:622`) | 상수 | §3.1 면 범위 |
| F12 | λ/(2 sin(θ/2))는 대칭 검출면에서만 맞다. 한 빔 법선 검출면은 λ/sin θ. θ = 20°에서 1.5 % 차이 | §6.1 | AC-31 |
| F13 | `docs/zmx_cad_render_handoff/`(커밋됨, 수정 금지, ruff 제외)는 STEP 코드 읽기 전용 참조, `cadquery-ocp==8.0.1.0.0` 검증판 | README | M5, E8 |
| F14 | `uv pip compile`(설치 없음): `pygfx==0.17.0` → `wgpu==0.32.0`, `pylinalg==0.6.8`, `rendercanvas==2.7.2`; `cadquery-ocp==8.0.1.1.0` → `vtk==9.6.2`; `mcp==2.3.0` → `pydantic==2.14.2` | 2026-11-04 | §10 |
| **F15** | **고정 표본은 가짜 결맞음을 만든다.** 530/30 nm(Δ_FWHM 8.264 µm)에서 Gauss–Hermite의 3Δ_FWHM 밖 최대 |γ|: N = 9 0.931(42.9 µm), N = 15 0.967(27.4 µm), N = 21 0.956(32.3 µm), N = 51 0.908(50.2 µm), 참값 0. α = 2 mrad Michelson은 12 mm 검출면에서 ±24 µm를 덮으므로 화면 안에 나온다. 유리 L = 2 mm 가짜 봉우리 0.841(N = 15) vs 참 0.8035, L = 10 mm 0.440(N = 51) vs 0.408 (리뷰) | 인라인 시험 | §3.3 표본 규칙 |
| **F16** | **이전 규칙 `δσ ≤ 1/(2D_max)`도 틀렸다(재현).** 범위 가장자리의 alias가 참값만큼 크고 N 하한이 없다. 530/30 nm, 최대 오차: D_max/Δ_FWHM = 0.24: 0.148, 0.36: 0.403, 0.48: 0.223, 0.6: 0.114, 0.73: 0.188, 1: 0.028, 1.5: 2e-4. 2 nm, 100 nm 폭에서도 같은 모양(0.36에서 0.40). α = 0.5 mrad·±6 mm는 D_max = 6 µm(비율 0.73)이므로 흔한 경우다 | 인라인 시험 | §3.3 |
| **F17** | **새 규칙 `δσ ≤ 1/(D_max + 3Δ_FWHM)`의 확인 범위.** 이론: 가장 가까운 alias까지 거리 ≥ 3Δ_FWHM, 거기서 |γ| ≈ 3e-10. 측정(|D| ≤ D_max, 조밀 FT 대비 최대 오차): **Δλ 1, 10, 30, 50, 100 nm × D_max/Δ_FWHM = 0~120**: 30 nm ≤ 3e-5(N 12~416), 1, 10, 50 nm ≤ 3e-5, 100 nm ≤ 6.4e-4(파장 Gaussian의 σ 쪽 비대칭, ±4.5 s_σ 절단). **유리 N-BK7 L = 0, 0.1, 1, 2, 5, 10, 50 mm**, D_max를 스캔점마다 `max_σ|군 OPD|`로 계산: 30 nm ≤ 1.6e-5(N 12~617), 2 nm ≤ 2.1e-6(N 12~34), 100 nm ≤ 3.1e-4(N 12~7,008). **주의**: D_max를 `spread + 6Δ_FWHM`로 낮춰 잡으면 L = 10 mm에서 오차 0.199로 깨진다. 스캔점별 정의가 필수다 | 인라인 시험 | §3.3, §6.3, §6.5 |
| **F17a** | **원거리 시험이 표본을 시험하지 못하는 이유와 음성 대조.** 결맞음 창(6Δ_FWHM)이 10×, 50×, 100×를 먼저 0으로 만든다. 창 가장자리 걸친 프레임 42~90 µm: 규칙 N = 48 최대 V 8.3e-6. **음성 대조: 고정 N = 21은 49.0 µm에서 V = 1.0, N = 35는 83.3 µm에서 V = 1.0.** γ 참값: 2Δ_FWHM 3.0e-5, 3Δ 3.1e-10, 6Δ 8.5e-13. 창 가장자리 V(L = 0~50 mm, 30 nm) ≤ 9.6e-13 | 인라인 시험 | AC-33 |
| **F17b** | **(3회차 기록, 계수는 F29의 18√u로 대체)** **발광면 규칙 `M ≥ max(15, ⌈13√u_max⌉, 2u_max+1)`의 확인 범위**(u ∈ [0, u_max] 전체 격자, 허용 `0.02·max(|sinc|, 0.2)`). u_max = 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 5.5, 7, 10, 10.5, 15, 20, 30, 30.5, 50, 60, 100, 150 **전부 통과**, 최대 오차 0.0004~0.00386. 필요 최소 M: 19(u 2.5), 25(5), 31(7), 37(10), 70(30), 96(50), 109(60), 155(100). 규칙 M: 21, 30, 35, 42, 72, 101, 121, 201. 이전 규칙 `max(15, 2u+1)`은 u > 2에서 실패. 2-D 곱 (1.5, 1.5), (2.5, 2.5), (5.5, 1.5) 통과. 낮은 축: u ≤ 0.05에서 M = 3 오차 4.6e-4, u ≤ 0.2에서 M = 5 오차 2.5e-3. 지터 M = 15의 u = 15: 0.248, M = 31의 u = 31: 0.155(참값 0), 그래서 무작위 기각 | 인라인 시험 | §3.3, §6.4 |
| **F18** | **비축 이상 렌즈 오류 재현.** f = 100 mm, 1 mm 편심, 뒤 50 mm: 주광선 y = −0.5 mm, 방향 −0.01 rad인데 필드 frame 원점 y = 0, z = (0, 0, 1). 연산자가 ρ를 필드 중심에서 재고 frame을 유지한다(`optics/paraxial_element.py:95-116`) | 인라인 시험 | §3.2, E1g |
| **F19** | 합성 가중치 비용(단순 numpy, 비최적화): 필드 256²→검출 256²: 가중치 19 ms, 적용 12.6 ms. 512²→512²: 134, 86 ms. 512²→1024²: 529, 343 ms. carrier + LUT: 2.8, 10, 33 ms | 인라인 시험 | §2.2 |
| **F20** | `Session`은 자기 `Scheduler`를 만든다(`engine/session.py:629`). 벤치 서비스가 따로 만들면 스레드 예산이 4 + 4를 넘는다 | 코드 | M2 |
| **F21** | 곡면 팔: R = 100 mm vs 평면 팔, 검출면 r = 6 mm에서 무늬 10.57 µm, 2048²·12 mm에서 1.80 px | 인라인 시험 | §3.3 Nyquist |
| **F22** | **기운 이상 렌즈(h = 0).** f = 100 mm, 광선 초점: 주광선 따라 θ = 5, 10, 20°에서 100.38, 101.54, 106.42 mm = f/cos θ(스티그매틱, x·y 팬 100.382/100.391, 101.543/101.560, 106.418/106.454). 현재 파동: 경로로 환산 100.02, 100.05, 99.94 mm(라벨 99.64, 98.53, 93.91). **파동에 f_eff = f/cos θ를 넣으면 라벨 99.95 mm(= 경로 f/cos θ − 약 0.05 mm), x·y 일치.** 잔차 0.05 mm는 θ = 0에도 있다(99.95). 확인 범위 0~20° | 인라인 시험 | §3.2 |
| **F23** | **S-TS는 지금 구성에서 도달 불가**: MZ 네 소자의 법선이 평행이라 전단 = OPD. V(Δ = d, d): d = 66, 133, 265, 400 µm 모두 0.00000. 독립 지연이 필요하다(§6.4b 트롬본) | 인라인 시험 | §6.4b |
| **F24** | `OPL_a(σ)` 체비쇼프 노드 수(위상 오차 ≤ 1e-3 rad, 띠 ±4.5 s_σ): L = 0.1~50 mm·30 nm: K = 4~6. L = 2, 10, 50 mm·100 nm: K = 8, 10, 10. 2 nm: K = 3 | 인라인 시험 | §3.3 |
| **F25** | LA1131 끝 구경 추가의 영향(s = 30 mm, w0 = 1 mm, 512²), 세기 rel L2: r/w = 2.5: 5.4e-5, 3: 1.1e-6, 3.5: 1.7e-8, 4: 3.4e-10, **≥ 5: 0(bit)**. 리뷰의 r = 3 mm 4.8e-5는 다른 평면 값. 거울 1장 경로 replay는 구경 유무·크기와 무관: 256² 14 ms, 512² 66~71 ms | 인라인 시험 | §3.2-6, §2.2 |
| **F26** | LA1131 색수차: s = 60 mm에서 `ref_R` 9.148, 9.068, 8.993 mm(515, 530, 545 nm). r = 0.4 mm에서 띠 양끝 위상차 약 1.8 rad. `G_a`는 λ 무관이 아니다 | 인라인 시험 | §3.3 L3 |
| **F28** | **N_σ 식 오타 수정**: `⌈9·s_σ·(D_max + 3Δ_FWHM)⌉ + 1`. D_max = 0, 3, 6, 12, 24, 90 µm에서 N = 12, 13, 14, 17, 21, 48(재계산 일치) | 인라인 | §3.3 |
| **F29** | **발광면 `⌈18√u⌉` 재확인**(F17b 대체). u = 0.25~300, 25개 값, 허용치 사용률 최대 **0.55**(u = 80, M = 161). 일반 범위 0.30~0.48. **이전 `⌈13√u⌉`는 u = 41.5, M = 84에서 오차 0.00424 > 0.004로 실패**(재현), 36.47~43.5 구간 탈락. M: u = 1 18, 1.5 23, 2.5 29, 5 41, 10 57, 30 99, 41.5 116, 80 161 | 인라인 | §3.3 |
| **F30** | **u는 모서리 차이가 아니라 모서리 기울기로.** a = 2 mm, f = 50 mm, OPD 1.2 mm(짝수 위상, 모서리 차 0): 참 V 0.6854. M = 3: 0.8304, 5: 0.7275, 15: 0.6894, 18: 0.6881, 기울기 u = 1.81의 규칙 M = 25: 0.6868(허용 ±0.0137 안) | 인라인 | §3.3, AC-34 |
| **F31** | **빔 이동·결상 모델**(`I = mean exp(−2(x − S·x_e)²/w²)`, **S = 양 모서리 사이 전체 이동**, x_e ∈ [−½, ½]). S/w = 0.1~50에서 `M = max(바닥, ⌈3S/w⌉)` rel L2 ≤ 3.7e-3. M = 3: S/w = 0.2 6.4e-4, 0.5 3.8e-3, 1 0.012, 5 0.27, 10 0.94, 20 1.68. M = 5: 0.5 1.4e-3, 1 4.4e-3, 2 9.5e-3. M = 15: 5 3.7e-3, 10 0.010, 20 0.097. **리뷰 수치(S/w = 5, M = 15 → 0.0026)는 S를 반폭으로 쓴 값에 가깝다. 반폭 정의면 S/w = 5(전체 10)에서 내 모델 0.010으로 5e-3 초과이므로 전체 폭 정의를 채택**(§13) | 인라인 | §3.3 |
| **F32** | **D_max 상한**: 창을 한쪽 D_spread로 정의하면 `|D| ≤ D_spread + 6Δ_FWHM`, `D_max ≤ 2D_spread + 6Δ_FWHM`. 30 nm L = 0~50 mm: 오차 ≤ 2.7e-5(N 32~441). 100 nm L = 0.1~10 mm: ≤ 4.6e-4(N 43~1105). 2 nm: ≤ 5.5e-6. 창 가장자리 V: 30 nm ≤ 4.1e-8, 100 nm ≤ 2.9e-6. 한쪽 D_spread: L = 2 mm 20.1, 10 mm 100.3, 50 mm 501.4 µm(§6.5의 18~182.4 µm는 전체 폭). 상한을 `spread + 6Δ`로 쓰면 오차 0.187~0.261(리뷰). | 인라인 + 리뷰 | §3.3 |
| **F33** | **검증자 추정기 시험**: FWHM은 alias를 못 잡는다(심은 N = 12: V 오차 0.706, FWHM 오차 0.000 %). 66 ± 24 프레임은 D_max를 프레임 중심만으로 잡아도 통과하므로 심은 결함 대조가 필요. 비 Gaussian: Lorentzian V 오차 0.176, FWHM +24.8 %, top-hat 0.24, 쌍봉 0.55. 중심 발광점 창(7Δ)은 200 nm 전단에서 참 V 0.00504, 300 nm에서 0.00794를 0으로 만든다(허용 0.004) | 독립 검증 | §6.3, AC-33 |
| **F34** | **검증자 비축 렌즈 시험**: 격자 유지 + C 블록은 h ≠ 0에서 비점: h = 5, θ = 10°, w = 1: x/y 초점 102.50/103.49(차 0.997, 허용 0.201). h = 10, θ = 0: 0.501. **`C·A⁻¹` 곡률로 차 0.000, 오차 ≤ 0.041.** 기준은 f/cos θ′ = 102.529(이전 f/cos θ = 101.543 아님). 기록된 PARAXIAL 빌드 149개 중 146개가 정확히 h = 0, θ = 0, 나머지 3개는 `test_led_section`의 1° h = 0으로 frame만 검사 | 독립 검증 | §3.2 |
| **F35** | **auto DIAM은 범위가 아니다.** `tests/data/zmx`에 구경 없는 auto 면 12개: `22-155` 유리면 2.7 mm, LA1131 이미지 0.358 mm, LA1116-AB 이미지 0.112 mm(`zmx_types.py:373`). 구경 규칙: r/w = 6.67, h = 9, 45°는 구경을 안 넣어 전력 1.000 vs 넣으면 0.818. r/w = 5, 중심, 80°: 0.914. LA1131은 이미 면 1, 2에 구경이 있어 v1.1도 자른다(0.91492 양쪽) | 독립 검증 | §3.1, §3.2 |
| **F36** | **F25 재확인**(LA1131 w0 1 mm, 세기 rel L2): r/w = 2.5: s = 10 3.8e-6, s = 30 1.3e-5(256²)·5.4e-5(512²), 초점 근처 s = 46.3 4.0e-4. 3: 2.5e-8, 2.6e-7·1.1e-6, 2.5e-5. 4: ≤ 3e-8. **5: 전 평면 0.** 리뷰의 3.2e-6과 내 5.4e-5는 평면·격자 차이다. r/w ≥ 5가 bit 동일이라는 결론은 256²·512², 세 평면에서 유지 | 인라인 | §3.2-6 |
| **F37** | **라벨**: MPD124-M01은 `|ΔV| ≠ |DISZ|`. 브리지 s 끝 127.603 vs 119.561, s = 119.5에서 w 0.319 vs 0.0051(B′가 같은 s에서 실패) | 독립 검증 | §3.2-3 |
| **F38** | **cyl45는 v1.1 결함 가능성**: 강체 포즈에서 유리 안 축이 바뀌어 rel L2 1.40, tz = 45 ± 1e-10°가 뒤집는다. tz = 0, s = 2.7에서 평평한 축 폭 1.178 vs 1.000. 원인 미추적 | 독립 검증 | E1i, Q12 |
| **F39** | **`forward_roots` 시험**: 보조 탐색이 일반 LA1131 광선의 100 %에서 돈다(분기 밖 시드가 무너짐, 20만 광선당 sag 124 ms). AX2510-A는 0.116 mm 현을 놓친다(1/241). 유지: T_EPS 자기 근 ≤ 3.9e-9(cos i > 1e-5), AL100200G·AX2510-A 서로 다른 근 | 독립 검증 | §3.1 |
| **F40** | **장면 검증**: S-L-B는 군 OPD 5.866 mm = 710 Δ_FWHM로 V ≡ 0(N-BK7 10.68 mm 상당, 재계산 일치). S-S, S-TS, S-L, Michelson + LA1131은 팔 방향이 같아 무늬 복조 불가. MZ 기울기 축: z면 Λ 316.4 µm, 면내 447.5 µm(재계산 일치). w0 7.9는 4.994 무늬. 트롬본 좌표 OPD = d − 2Δ_t, 추가 전단 없음 확인 | 독립 검증 + 인라인 | §7 |
| **F41** | **픽셀 V와 면적 V는 다르다(최종 패스 중 발견, 빔 중심 수정).** 기준식은 발광점 가중이 균일할 때의 값인데, 빔 이동이 있으면 픽셀마다 가중이 달라진다. 실제 빔 중심은 `c_e = x_e(1 − L/f)`다(`emission_weight`가 +z 기준, `sources/led.py:49-52`). Gaussian 모델 L = 300 mm, w = 2 mm. S-EV(a = 2, f = 50, OPD 1.2, S = 10 mm): 중심 픽셀 **0.9875**, 세기 가중 평균 0.888, 면적 적분 **0.6854**(기준 0.6854). a = 1, f = 100, u = 2.5, 5.5, 10.5: 중심 픽셀 0.0902, 0.0409, 0.0212, 면적 0.1273, 0.0579, 0.0303. a = 0.2, u = 0.5, 1.5: 중심 0.6384, 0.2097, 면적 0.6366, 0.2122. **규칙 M에서 픽셀별 조밀 기준 대비**(세기 ≥ 최대의 10 %): S-EV M = 25 최대 오차 0.0067, S-S ≤ 0.0030, 모두 §6.4 허용 안. 세기 rel L2: S-EV 0.0012, 균형 u = 0, S/w = 5, M = 15: 0.0034. **음성 대조**: 빔 이동 없음은 면적 V 통과(0.6868) + 픽셀 오차 0.30, 세기 1.39. M = 3은 면적 V 0.8304(S-EV), 균형 장면은 면적 V 1.0으로 통과 + 세기 0.27 | 인라인 | §6.4, AC-34 |
| **F27** | carrier 없는 LUT 선형 보간(Δ_FWHM/16): 최대 오차 L = 0: 0.0027, 0.1 mm: 0.0027, 2 mm: 0.0014, 10 mm: 0.0008. 3차: ≤ 3.8e-6. 선형 기본, 3차 선택 | 인라인 시험 | §3.3 L3 |

---

## 1. Requirements Summary

- **목표**: 단일 렌즈 프로그램을 벤치(부품 3D 배치) 중심 데스크톱 프로그램으로 확장한다(spec L37-47).
- **첫 시나리오**: 저결맞음 간섭계. 비순차 광선 60 fps → 멈춘 뒤 무늬 미리보기 ≤ 0.2 s → 완성 ≤ 60 s. 발광점 × 파장 × 팔을 합산한다(spec L41-45).
- **불변**: 물리 AC 허용치, 부품 하나 벤치의 물리 = v1.1 (spec L61). f32는 표시 전용 (spec L62-63). 폴더 탐색·manifest 금지 (spec L68). pygfx는 뷰 층, 버전 고정 (spec L69). 팀 규칙 (spec L70).
- **완화 가능**: 단일 렌즈 성능 기준(측정 + 사용자 보고), GUI 테스트·GUI AC (spec L61, L65).
- **실행 PC**: Intel Arc 140V 기준. NVIDIA·AMD는 사용자 실행 전까지 "미검증" (spec L66).
- **순서**: 간섭계 관통 → 기존 화면 흡수 → 나머지 (spec L67). 미룸 없음 (spec L26).

**Non-Goals** (spec L73-80): 클라우드·브라우저·계정·커뮤니티, 벤더 카탈로그·폴더 탐색·manifest, 펄스 시간 영역 해석, 코팅 박막, 최적화·공차, ZMX `MODE NSC`·미지원 표면, 끌기 중 실시간 무늬.

---

## 2. RALPLAN-DR 요약

### 2.1 Principles
1. **기존 물리는 재증명 없이 재사용한다.** `WavePipeline` 2,281줄을 기본적으로 고치지 않는다. 고칠 때는 gate 조건을 지킨다: (i) 기존 경로에서 bit-identical 증명 또는 전역 위상만 변경, (ii) v1.1 golden 통과, (iii) `src/optray/wave/**`, `optics/**` diff마다 근거 기록(§5 물리 잠금). 비축 이상 렌즈(F18)가 이 규칙으로 처리되는 첫 사례다.
2. **허용치보다 측정이 먼저다.** 정해지지 않은 값은 P0 측정으로 고정한다. 못 맞추면 측정값과 함께 보고한다.
3. **표본은 개수가 아니라 규칙이다.** 표본 수는 장면의 OPD와 전단 범위에서 계산한다. 규칙을 못 지키면 경고한다. 가짜 대비를 표시하지 않는다. 규칙에는 수치로 확인한 범위를 함께 적는다(§0).
4. **위험을 먼저 드러낸다.** P0 → 간섭계 관통 → 나머지.
5. **외부 엔진은 격리한다.** AST 테스트로 강제한다.
6. **완료는 검증 근거로 판단한다.** 표본 없는 항목은 "미검증"이다.

### 2.2 Decision Drivers와 예산
1. **두 팔의 절대 위상 정확도**: 무늬 간격 ±1 %, 가시도·포락선 ±2 %.
2. **60 s 예산**(아래 표).
3. **v1.1 동등성과 회귀 비용**.

추정 예산(F6, F19, 비독점, 단순 구현). 화살표 뒤는 4 스레드 선형 가정이며 낙관이다. 구경은 replay 비용을 바꾸지 않았다(F25). 표는 replay + 합성 곱만이고 빌드·LUT는 아래에 따로 적는다. 발광점 수는 `⌈18√u⌉` 기준(u = 1.5에서 M = 23).

| 필드→검출 | replay + 합성 | 225점×3×2 (1,350) | 529점(23×23)×21×2 (22,218) | 69점(23×3, L4)×21×2 (2,898) |
|-----------|---------------|-------------------|--------------------------|---------------------------|
| 256²→256² | 45 ms | 61 s → **15 s** | 1,000 s → **약 250 s** | 130 s → **약 33 s** |
| 512²→512² | 233 ms | 315 s → **79 s** | 5,177 s → **약 1,294 s** | 675 s → **약 169 s** |
| 512²→1024² | 490 ms | 662 s → 165 s | 10,887 s → 2,722 s | 1,420 s → 355 s |

- `map_coordinates` 직접(1024²)은 팔 필드당 240 ms로 L2 없이는 불가.
- 빌드: 팔 × N_env × 0.11 s(256²) 또는 0.35 s(512²). N_env = 21이면 4.6 s, 14.7 s.
- LUT: 픽셀 쌍당 2.8, 10, 33 ms. N_env > 1이면 노드별 LUT가 필요해 발광점 수의 3배 이상.

**솔직한 전망**: 60 s는 **S-T, S-S, S-D, S-TS에서 256²와 L4로 믿을 만하다**(23×23 전체는 약 250 s라 L4 없이는 안 된다). 512²는 L1′ 또는 L5가 먼저 통과해야 한다. **S-L(렌즈 팔)은 측정 전이다.** 어느 격자가 ±2 %를 맞추는지는 E2만 답한다. 규칙이 더 큰 표본을 요구하는 장면(큰 전단, 큰 OPD)은 더 걸린다. 60 s 보장은 `[ac38]`에 고정한 장면 한정이며 사용자 보고 항목이다(Q7).

### 2.3 결정별 옵션

#### (a) 임의 경로의 파동 계산

| 옵션 | 장점 | 단점 |
|------|------|------|
| **a1. 합성 `LensSystem` 브리지** (채택) | 기존 연산자·전파 재사용. AC-8~19 재증명 불필요. F3·F4. `replay`로 발광점 재사용 | 팔마다 빌드. PARAXIAL 비축·기울임(F18, F22) 수정 필요. 쉬운 기하만 시험됨(E1a가 확대). 비순차 범위와 파동 클리핑 불일치(§3.2) |
| a2. 새 경로 기반 파이프라인 | 공통 앞 구간 공유, 벤치 좌표 직접 | 2,281줄 재작성, AC-8~19 재증명 |
| a3. `_Build` 입력을 스테이션 목록으로 리팩터링 | Euler 없음, a2보다 작음 | 핵심 코드 수정, bit-identical 증명 필요 |
| a4. 광선 OPD + Gaussian만 | 빠름 | 회절 없음. spec의 파동 계산이 아님 |

**선택**: a1. **기각 근거**: a2·a3는 E1 불합격 때 사용자 보고와 함께만 검토(규모 약 +20 %, 측정값 아님). a4는 미리보기 예비로만.

#### (b) 벡터 장

| 옵션 | 장점 | 단점 |
|------|------|------|
| **b1. `VectorField`(스칼라 `Field` 2개) + Jones** (채택) | `Field` 불변. 균일 편광은 전파 1회 + 2×2 곱 | 소자 사이 회절 차이 근사, 집속면 근처 Jones 지도 조건 나쁨(§3.5), 벡터 집속 없음 |
| b2. `Field.u`를 (2, ny, nx)로 | 직접적 | `.u` 151줄·24파일, 검사 `wave_types.py:222` 변경 |
| b3. 광선 Jones만 | 추가 비용 없음 | spec R7, AC-42 위반 |

**선택**: b1. **기각 근거**: b2는 스칼라 AC 전체가 영향권, b3는 사양 위반.

#### (c) 기존 GUI 흡수

| 옵션 | 장점 | 단점 |
|------|------|------|
| **c1. `PathSession`이 `SessionProtocol` 구현, M2** (채택) | 패널 테스트 유지. 렌즈 하나면 원본 경로 그대로 | 스케줄러 공유 필요(F20). 경로 선택기는 창 쪽 |
| c2. 패널이 `BenchService` 직접 호출 | 구조 단순 | 6,325줄 대부분 재작성 |
| c3. M1부터 병행 | 초기 통합 | R17과 충돌 |

**선택**: c1, G1 후. **기각 근거**: c2 비용, c3 사용자 결정.

#### (d) 두 팔의 합

| 옵션 | 장점 | 단점 |
|------|------|------|
| **d1. 검출면 점 평가 + 분리된 OPD 지도** (채택) | 기준 구면을 격자에 굽지 않음. 픽셀별 OPD 지도 Δ_ab(P)로 조밀 위상을 싸게 계산(L3). 시제품 F4 | 점 비용(F19, 가중치 캐시 필요). 곡면 팔은 검출 격자 Nyquist 별도 필요(F21) |
| d2. 공통 격자 `plane`으로 변환 후 합 | `Field`로 표현 | 강한 구면을 Nyquist로 표본화, F8 |
| d3. `section_grid` 고정 | 기존 키워드 | 범위 끝 Fresnel 구간 전용(`wave/pipeline.py:1370`), 기울어진 면 불가 |

**선택**: d1. **기각 근거**: d2·d3는 기울어진 팔을 일반적으로 다루지 못한다.

---

## 3. 핵심 설계

### 3.1 비순차 광선 엔진

**`SurfaceTable`** (`bench/surface_table.py`): 면마다 `Surface`, 벤치 `Frame`, 부품 ID, 앞뒤 매질, 물리 모델, 범위.

| 규칙 | 내용 | 근거 |
|------|------|------|
| 면 범위 | 내장 부품은 치수. ZMX는 **요소의 물리 범위**: 명시 구경 경계, 비auto `semi_diameter`, 없으면 같은 유리 구간의 그 값, 구경 중심 기준. **auto DIAM은 범위가 아니다**(광선 높이일 뿐, F35, `zmx_types.py:373`, D20). 모두 없으면 **3w**(w = 그 면의 광원 pilot 1/e² 반경, 광원이 바뀌면 다시 계산). **ZMX 이미지 면과 구경 없는 공기-공기 면은 벤치 표와 규칙 6에서 제외**하고 E6/AC-25 비교에만 쓴다. 시험: `22-155`에 2.7 mm보다 넓은 빔을 넣어 전력 손실 0 | F11, F35 |
| 구경 있는 면 | 구멍 밖을 막되 막는 영역은 부품 경계 원판 안으로 한정 | `optics_types.py:23` |
| `COORDBRK` | 표에 넣지 않음 | `tracer.py:19` |
| 매질 | 지역 ±z 쪽 매질 저장. ZMX는 순차 주광선 진행 부호로 결정 | `zmx_types.py:368` |
| **매질 불일치** | 광선의 현재 매질 ≠ 그 면 도착 쪽 매질이면 광선 종료, `medium_mismatch` 계수와 경고 | 리뷰 |
| **림** | ZMX 렌즈는 옆면이 없다. 기하 벽을 만들지 않는다(비동축 PS810-A 쐐기 등에 정의가 어렵다). 규칙: **유리 안 광선의 다음 유효 교차가 같은 유리 구간의 면이 아니면**(또는 없으면) 그 광선을 흡수하고 `rim_absorbed`로 센다. 끝점은 구간 경계 구까지. 내장 `plate`에도 같은 규칙을 쓴다. 공기 구간(MPD124-M01)에는 없다. 양성 시험: LA1131 옆으로 나가는 광선 `rim_absorbed = 1`, PS810-A 뒷면 범위 밖, 양오목 렌즈 재진입은 `medium_mismatch`. **어떤 면도 안 지나는 유리 안 현은 모델링 안 함**(M4 미광에 기록) | 리뷰, F39 |
| 가까운 면 | `t > T_EPS`인 최소 t. **`T_EPS = 1e-7 mm`**: 림 round-off 하한 `8·eps·(|z|+|g·x|)/|den|`(`tracer.py:134`)이 z ~ 50, g·x ~ 100에서 2.7e-13/|den|이므로 |den| ≥ 3e-6까지 그 위다. 방금 맞힌 면 자체에만 적용. 다른 면이 `|t| ≤ T_EPS`(두께 0)면 부품 내 순서가 다음인 면을 택한다. 경계 구로 사전 필터 | |
| 분기 | 광선 트리(부모, 면, 상호작용, 진폭/Jones, f64 OPL). 깊이 32, 최소 전력 1e-6 | |
| 전반사 | 비순차는 반사, 순차는 실패(`tracer.py:315`) | |

**교차 헬퍼**: `_intersect`(`tracer.py:128`)는 그대로 쓸 수 없다. `:117-121`이 |t| 최소 근 하나를 고르고 광선 뒤도 포함하며, 면 위에서 시작하면 t ≈ 0을 돌려주고 같은 면의 두 번째 근을 주지 않는다. 그래서 **새 `rays/roots.py::forward_roots(surface, p, d) → (t1, t2)`**를 만든다. 2차 곡면 두 근에서 시작하되 **분기 밖 시드를 먼저 버린다**(안 그러면 일반 LA1131 광선의 100 %가 보조 탐색으로 간다, F39). 정확한 2차 곡면(`tracer._is_exact_quadric`)은 이 두 근뿐이다. **그 밖의 면은 현이 단조가 아닌 광선을 모두 괄호 탐색으로 보낸다.** 단조(`|d_z| > G·|(d_x, d_y)|`, G = 면 범위 안 sag 기울기 상한)이고 범위 안 근을 찾았으면 근이 하나뿐이므로 건너뛴다. 탐색은 현을 면 범위 안에서 16등분(ODDASPHE 64등분, AX2510-A 0.116 mm 현, F39)해 부호 변화와 **칸 안 극값 너머의 쌍 근**을 찾고, 끝점에서 그은 직선이 칸 안에서 0에 닿는 칸은 8등분을 3회까지 한다. 두 시드도 탐색 근과 합친다. 1e-3 mm 안의 두 결과는 기울기 부호가 같을 때만 한 근이다. Newton은 괄호 안에 묶고, 면에서 1e-6 mm 넘게 벗어난 결과는 버린다(`tracer.py:193-196`의 중근 자유 단계, 45-940 S1에서 0.349 mm. `tracer.py`는 그대로 두고 헬퍼가 검사한다). 실행 코드: `scripts/bench_p0/verify/p0-v-nonseq_14_rootfix.py::forward_hits_fixed`. 놓친 광선, 사본 밖 합성 비정확 면 16종 55008개 기준: 이전 규칙(두 시드가 한 근으로 모이거나 시드가 평면뿐일 때만 탐색) 12389개(첫 근 6649), E6 시제품(극값 탐색 + 단조 건너뛰기) 2221개(1351), `forward_hits_fixed` 10개(4). AX2510-A S2 3240개: 982, 94, 3. E6 비교 값은 AL100200G, AL75150G, AX2510-A, LA1131에서 그대로이고 비용은 시제품의 ≤ 1.25배(잠정). 칸이 유한하므로 증명은 아니다 (P0: E6, `p0-v-nonseq.md` §4). `t > T_EPS`만 택하고, **첫 근이 면 범위 밖이면 둘째 근으로 넘어간다.** Newton과 `_normals`(:219), `_refract`(:228), `_reflect`(:241)는 공유하되 `tracer.py`는 **bit-identical**이다(기존 `test_tracer.py` + golden). 시험: 한 면을 두 번 지나는 현(LA1131, AL100200G, AX2510-A에서 서로 다른 근 확인), 첫 근 범위 밖, 같은 면 TIR, 옆에서 들어오는 광선, **갈매기 날개(gull-wing) 렌즈**(EVENASPH c 0.1, PARM2 −1.5e-3, r ≤ 6, p (12, 0, 0.2), d (−1, 0, 0): 근 6.2996, 9.8613, 14.1387, 17.7004, 첫 근을 잃으면 탈락), `p0-v-nonseq_12_examples.py`의 최소 재현.

**`PreciseRays`** (`rays/precise.py`): numpy f64. 0.3~0.5 M rays/s(spec L161)는 순차 값이고 비순차 값은 E6이 잰다.

**`FastRays`** (`rays/fast/`): WGSL f32. 바운스마다 dispatch, 분기는 append 버퍼 + indirect **dispatch**. pygfx 0.17에는 indirect **draw**가 없다(리뷰, `line.wgsl:75-87`). 고정 용량 선분 버퍼 + 안 쓰는 칸은 NaN(선 끊김)으로 그린다. E4가 확인한다. 시제품은 무분기만 쟀다(`bench_gpu_trace.py`).

**장치**: `shader-f64`는 adapter에서 `preconfigure_default_device` **전에** 검사한다. 시제품은 별도 `dev64`를 썼다(`bench_gpu_trace.py:144`). 정책은 E9 결과로 고정한다: 한 장치를 렌더·계산이 공유하고 `preconfigure_default_device(..., adapter=adapter, preferred_features={"shader-f64"})`로 요청한다. 이 함수의 `required_features=["shader-f64"]`는 wgpu 0.32에서 ValueError다(`adapter.request_device_sync(required_features=[...])`는 동작). `preferred_features`는 없는 기능을 조용히 버리므로 사전 검사나 `device.features`로 분기한다. 공유해도 f32 결과는 비트가 같다. 대량 f64는 나눠 넣는다: 20만 광선 한 덩어리면 프레임 p95 230 ms(별도 장치 39.5), 2만 광선이면 30.7 ms(29.7) (P0: E9, 잠정). 뷰 층이 장치를 만들어 `rays.fast`에 주입한다. headless(MCP, 테스트)는 `rays/fast/device.py`가 만든다.

**GPU f64**: `shader-f64` + 시작 시 자기 검사(1,000광선, CPU f64와 ≤ 1e-9 mm) 통과 때만 대량 광선(조도·미광)에 쓴다. 아니면 CPU f64 + 표시(AC-29). **경로 서명은 항상 CPU f64에서만 나온다.**

### 3.2 경로 → `LensSystem` 브리지 (`paths/to_lens_system.py`)

1. **경로 좌표계**: 광원 축이 +z인 강체 `T_path`(`wave/pipeline.py:1435`, `source_imaging_types.py:12`).
2. **면 순서와 stop**: `SURF 0` → (선택) `SURF 1` 축 위 dummy → 경로 면 → 검출면.
3. **배치**: 부품 내부를 **정방향으로 지나는 구간은 원본 `thickness`, `before`, `after`를 그대로 복사**한다. 그래서 라벨이 원본과 같다(F37, `|ΔV| ≠ |DISZ|`). 진입 면의 `before`만 `Decenter(dx, dy, Euler(P_kᵀ F_k), order=0)`로 합성한다. 부품 사이와 역방향 구간은 `after` = 다음 꼭짓점 방향 회전, `thickness = |V_{k+1} − V_k|`(`geometry/frames.py:112-124`, `after`가 있으면 SCBD 규칙이 쓰이지 않는다). 그 구간 s는 경로 길이다.
4. **매질**: 경로 기준으로 `glass_name` 재계산. 역방향은 지역 −z 진행.
5. **거울·분할**: 반사면 `is_mirror=True`. 공기-공기 투과면은 규칙 6이 구경을 넣지 않으면 뺀다(`pipeline.py:1554-1556`). 구경이 있으면 iris 연산자가 된다.
6. **범위 → 구경**: 파동에서는 `Surface.apertures`만 자른다(`zmx_types.py:348`). `BenchOptions.extent_apertures`(기본 True, 벤치)이면 **`(R − |h|)·cos θ < 5·w`인 면에만** `Aperture`를 넣는다(R = 범위, h = 주광선 hit의 범위 중심 편차, θ = 입사각, w = 그 면의 pilot 1/e² 반경; F35의 h = 9, 45° 사례와 80° 사례가 이유다). F36에서 r/w ≥ 5는 세 평면·두 격자 모두 세기 차이 0(bit), 그 아래는 초점 근처에서 더 크다(r/w = 3: 2.5e-5). 따라서 넓은 부품은 구경·연산자가 없고(분할기는 규칙 5로 제거), 빔을 실제로 자르는 부품만 iris가 된다. 기존 ZMX 구경 **뒤에** 붙인다(`pipeline.py:1431`이 stop의 첫 구경을 조준점으로 읽는다). `extent_apertures=False`는 E1a, B′, AC-50 비교용이고 클리핑은 별도 시험(AC-46: 잘린 전력 vs `exp(−2a²/w²)`, `[ac10.clip].tol_rel_loss` ±5 %). LA1131은 면 1, 2에 이미 구경이 있어 v1.1도 같게 자른다(0.91492, F35). 명시 구경 없이 `semi_diameter`만 있는 ZMX(비auto)는 상태 B에서 v1.1과 다르게 잘린다(D20과 다름, 비순차와 맞추는 의도). spec L118과의 관계는 Q11.
7. **stop 결정** (읽어서 추적한 결과): stop은 세 곳에서 쓰인다. 점광원 주광선 조준(`pipeline.py:1430-1433`, `trace/aiming.py:76`), 측면도 팬 반경과 조준(`gui/adapters/side_view_real.py:154`), `_first_rim`은 쓰지 않음(`led_section.py:152`, 첫 면부터 순회). 레이저·평면파는 항상 +z 축이다(`pipeline.py:1435`). 규칙:
   - 경로에 `is_stop` ZMX 면이 있으면 **그 면을 stop으로 유지**하고 dummy를 넣지 않는다. 여러 개면 첫 면만 남기고 나머지 플래그를 끈다(`build_system`이 2개 이상 거부, `zmx_types.py:589`). 예: `landscape.zmx`(STOP r = 3 mm, V1 앞 20 mm)는 AC-16의 주광선을 그대로 얻는다.
   - 없으면 축 위 dummy를 `is_stop`으로 두고 `enpd_mm` 또는 dummy `semi_diameter`를 빔 크기로 넣는다(측면도 팬 반경).
   - **주광선 정의는 하나다**: `paths/chief.py::chief_ray(path_system, wl)`. 추출, `PathPhase`, 파이프라인 대조가 모두 이것을 쓴다(레이저·평면파는 축 광선, 점광원은 같은 인자의 `aim_chief_ray`). `compose`는 필드 frame 원점과 이 주광선의 차이 ≤ 1e-9 mm를 확인한다.
   - E1h가 `landscape.zmx`로 대조한다.
8. **주광선 없는 서명**: 광선 팬의 어떤 서명이 `chief_ray`를 포함하지 않으면(중앙 차폐 등) 브리지는 `BridgeRejected(reason)`을 돌려주고 작업은 계속된다. 그 팔은 합에서 빠지고 경고 `path_no_chief`와 뺀 전력을 표시한다. 뺀 전력 > 1 %면 결과 배지에 표시한다. 전제 검사(모든 구간 t > 0, F10)도 같은 경로로 처리한다. 예외로 작업이 죽지 않는다.
9. **경로 밖 부품에 의한 클리핑**: 주광선 서명에 없는 부품이 빔 일부를 막으면 파동 계산은 모른다. `PathExtractor`가 광선 팬(빔 가중)으로 같은 서명을 벗어난 전력을 계산해 `> [ENERGY_LOSS_WARN_REL = 1 %]`이면 경고 `off_path_clip`을 낸다. M1은 보고한다: 결과 배지, `FringeResult.off_path_power`(AC-56), G5 보고. **M4에서 모델링한다(기본, Q10)**: 벗어난 전력 ≥ 1 %인 팔은 그 부품의 범위를 경로 위치에서 `Aperture(obscuration=True)`로 합성 계에 끼워 iris 연산자로 잘라낸다(§5 M4 `off-path` lane, AC-63). 시험: 팔 옆에 거울을 빔에 5 % 걸치게 둔 장면.
10. **이상 렌즈**: 아래.
11. **결과**: `PathSystem(system, source, T_path, phase_reference)`.

**이상 렌즈의 권위 모델 (F18, F22)**. 부품을 끌거나 돌리면 비축·기울임이 일상적으로 생기므로 거부로 처리하지 않는다.
- **권위는 광선 모델이다**: `deflect`의 국소 기울기 `t′ = t − h/f`(`paraxial_element.py:53`). 평행광이 국소 z = f 평면 한 점에 스티그매틱하게 모인다(주광선 따라 f/cos θ). Zemax PARAXIAL 규약(`zmx_types.py:350-354`)이다. 지금 파동 연산자는 국소 위상을 필드 평면 ρ로 쓰므로 θ = 10°에서 1.5 mm, 20°에서 6.4 mm 어긋난다(F22). 파동을 광선에 맞춘다.
- **문턱 (둘 다 만족해야 옛 경로)**: `|h| ≤ 1e-12 mm` **그리고** 입사각 `θ ≤ 1e-9 rad`. 이때 지금 코드 그대로, bit-identical. 기존 PARAXIAL AC(AC-8, 9, 13, 14, 15)와 golden이 증명한다(기록된 빌드 149개 중 146개가 정확히 이 경우, 나머지 3개는 frame만 검사, F34). ZMX는 PARAXIAL을 만들지 않는다(`zmx_types.py:577`). θ에 대해 연속이므로 문턱값 자체는 민감하지 않다.
- **그 밖**: `surface_op/thin.py`처럼 동작한다(`:15-23`). 격자는 유지하고 frame z를 나가는 주광선으로, x, y는 `transport_basis`. 위상 곡률은 같은 `deflect`의 parabasal 4×4(`paraxial/parabasal.py`)에서 **`C·A⁻¹`**로 준다. 격자를 유지하면 A 배율이 없으므로 C만 쓰면 h ≠ 0에서 비점이 생긴다(F34: 차 0.997 → 0.000). h = 0, 기울임 θ에서 등방 `cos θ/f`이고 F22에서 일치를 확인했다. **기준 초점은 f/cos θ′**(나가는 각, h = 5, θ = 10°: 102.529). 파일럿도 같은 블록을 쓴다. **곡면 입력은 `Q⁻¹ + C·A⁻¹`로 더하지 않고 광선 규칙** `Q′⁻¹ = C·A⁻¹ + D·Re Q⁻¹·A⁻¹ + i·Im Q⁻¹`을 쓴다. 등방 곡률이면 둘째 항은 `(cos θ′/cos θ)·Re Q⁻¹`이고, 비등방에 h ∦ t면 이 스칼라 형식은 2.7e-5 /mm 틀린다. R = 301 mm, h = 5, θ = 10°에서 더하기는 초점이 0.765 mm 벗어나 한도 0.573을 넘고 광선 규칙은 0.001이다(두 렌즈 중계 0.358 vs 0.304, 광선 규칙 0.004, 중계는 검증자 미재현). 평행 입력에서는 두 규칙이 같다. M1 `paraxial-offaxis`가 적용한다 (P0: E1g, `p0-v-lens.md` #15, `E1G skew`). 구경 마스크는 **꼭짓점 중심 국소 좌표**로 다시 잡는다(지금은 필드 중심, `paraxial_element.py:99-100`).
- **한계와 경고 `paraxial_oblique`**: (i) 격자 배율 `ξ′ = ξ·cos θ′/cos θ`를 격자에 담지 않으므로 `|cos θ′/cos θ − 1| > 1e-3`이면 경고(θ = 0에서도 동작). (ii) 동결 빌드의 replay 입력 기울기 θ_r은 주광선이 아니라 잔차로 들어오므로 `ρ²θ_r²/(2f) > λ/31`이면 경고(S-S a = 1 mm, f = 100 mm, ρ = 6 mm: 4.5e-6 mm < 1.7e-5 mm). 이 경고는 위상만 본다: 격자에 D 블록(입사면 cos²θ′/cos²θ, 수직 cos θ′/cos θ)이 없어 기운 입력의 replay는 centroid가 광선과 최대 5.62 px 다르고(h = 5, θ = 10°, 5 mrad), h = 1, θ = 5°의 0.57 px는 (i), (ii) 모두 조용하다. h = 0, θ = 20°의 0.20 px는 D 블록으로 설명되지 않는 기울기 2차 항이다 (P0: E1g, `p0-v-lens.md` #17). (iii) `h⁴/(8f³) > λ/31`이면 `paraxial_large_h`.
- **ray OPL**: 주광선 값 `−h²/(2f)`만 쓴다. 이웃 광선 OPL 지도는 기울임에서 스티그매틱 모델과 맞지 않으므로(θ = 10°, ρ = 2 mm에서 약 1 파장, `zmx_types.py:355-359`) 비교와 T0 미리보기에 쓰지 않는다. T0는 `lens_ideal`이 기울면 배지 "대략"을 건다.
- 계약: `ParaxialOperatorFn(surface)`는 snapshot에 고정되어 있고 주광선·frame을 받지 않으므로 v1.16에서 키워드 `chief: ChiefAtSurface | None = None`을 추가한다(None이면 옛 경로). 문서 갱신: `wave_types.py:445-452`, `Surface` PARAXIAL 절.
- E1g, AC-62가 대조한다. 수정 병합 전까지 브리지는 h, θ가 문턱을 넘으면 `BridgeRejected`. 일치가 안 되면 경고 한도와 함께 사용자 보고(E1g).

### 3.3 두 팔의 합 (`coherence/compose.py`)

계약이 금지한 것은 서로 다른 frame의 `Field` 덧셈이다(`wave_types.py:39-41`). 이 모듈은 **검출면 점의 complex128 배열**을 더한다. 계약 문서에 추가(v1.16).

**공통 평면 = 검출면.** 팔 frame 지역 좌표 `(ξ, η, ζ) = F_a⁻¹ · P_ij`(f64).

```text
U_a(P; σ, c) = c_a(σ) · √cos θ_a · û_a(ξ′, η′) · exp(−i·2πσ·[n·G_a(ξ, η, ζ) + OPL_a(σ)])
I(P)         = Σ_c w_c Σ_σ w_σ |Σ_a U_a|²
```

| 항 | 정의 |
|----|------|
| `û_a` | 잔차 `f.u`를 (ξ′, η′)에서 보간. 창 밖 0. `plane`은 `ξ′ = ξ`. `sphere_exact`는 광선을 따라 축별 `ξ′ = ξ·R/(R+ζ)`, 진폭 `√|R_x R_y/((R_x+ζ)(R_y+ζ))|`. `sphere_quad`도 기준 광선을 따라 `r′ = (I + z·C)⁻¹ r`, 진폭 `1/√|det(I + z·C)|`, `C = Re(ref_Q⁻¹)`, `z = ζ/n`. 이 사상과 진폭 인자가 없으면 기운 검출면에서 ζ/R 1차의 빔 크기·진폭 오차가 난다(`concentric.py:14-16`도 같은 인자. `sphere_quad`는 사상이 있으면 정확한 Gaussian에 5~14배 가깝다) (P0: `proto/compose.py`, `tests/test_compose.py`) |
| `G_a` | 기준 표면까지의 기하 경로(아래 표). **`ref_Q`, `ref_R`, frame이 λ에 따라 변하므로 유리 뒤에서는 λ 의존**(F26). 공기 팔은 약한 의존 |
| `OPL_a(σ)` | `PathPhase`: 조밀 σ마다 f64 `trace`의 `opl[-1, 0]`. 공통 기준면에서 측정 |
| `c_a(σ)` | 분할 계수·Fresnel의 곱. M1은 이상 분할기 `r = i√R`, `t = √T` |
| `√cos θ_a` | 주광선과 검출면 법선 사이 각 |

| 표현 | `G_a(ξ, η, ζ)` |
|------|----------------|
| `plane` | `ζ` |
| `sphere_quad` | `½·rᵀ Re[(ref_Q + (ζ/n)·I)⁻¹] r / n + ζ` (자유 공간 Q′ = Q + d/n, `wave_types.py:18-20`) |
| `sphere_exact` | `sphere_exact_phase`의 F(`wave_types.py:331`)를 `(R_x+ζ, R_y+ζ)`에서 + ζ. **`R+ζ = 0`이면 `:346`이 예외를 던지므로** 그 픽셀 줄을 `plane` 경로로 처리하고 경고 `near_caustic`. |
| `pupil_dc` | 발생 안 함(`pipeline.py:184`) |

**잔차의 ζ 전파**: `ε_ζ = k0·n·ζ_max·θ_res²/2 > 0.05 rad`이면 ζ 구간마다 `propagator.asm`. 구간 > 8이면 `fringe_tilt_steep`.

**공통 위상 기준**: 레이저는 waist면. `OPL_a = OPL_chief(s0→검출면) + n0·(s0 − waist_s)`(`pipeline.py:1422`). **분석 구간 없이** `input_field`만 쓴다(F5, `pipeline.py:1091-1092`). 입력은 Gouy 위상을 곱한 TEM00(`sources/gsm_pipeline.py:251` `_gauss_mode`를 공개 이름으로). LED·점광원은 발광면 기준, 발광점은 `led_section.point_field`(:218)를 `replay`.

**OPD 지도**: 쌍 (a, b)의 픽셀별 기하 OPD `Δ_ab(P; σ_K) = n·(G_a − G_b)`를 성긴 노드 σ_K마다 계산한다. 공기 팔은 사실상 λ 무관이고 이 분리가 L3의 근거다. 유리가 있으면 조건부다(L3).

#### 표본 규칙 (값이 아니라 규칙, 확인 범위 F17, F17a, F28~F33)

**스펙트럼**: 균일 σ 사다리꼴. `w_σ ∝ S_λ(1/σ)·λ²`, 범위 σ₀ ± 4.5 s_σ, **`δσ ≤ 1/(D_max + 3·Δ_FWHM)`**. 띠가 유리 유효 범위를 넘으면 잘라서 재정규화하고 경고한다(`GlassRangeError` 방지).
- **`D_max = max_{a,b,P,e,σ} |d/dσ[σ·(OPL_ab(σ) + Δ_ab(P))]|`**, 스캔점(프레임)마다 계산한다. 발광점 e까지 최대화한다(a = 1 mm, f = 50 mm, d = 8 mm이면 α·d = 80 µm 추가). 곧 검출면 OPD 범위 + 군지연 퍼짐 + 중심 오프셋 + 발광점 항이다. **결맞음 창 때문에 `D_max ≤ 2·D_spread + 6Δ_FWHM`로 묶인다**(F32).
- `N_σ = ⌈9·s_σ·(D_max + 3Δ_FWHM)⌉ + 1`(s_σ는 파수 표준편차, 띠 폭 9 s_σ). 530/30 nm S-T에서 N = 12, 13, 14, 17, 22, 32 (D_max = 0, 3.0, 6.1, 12.3, 25.2, 49.5 µm). α = 2 mrad의 D_max는 주광선 OPD와 빔 이동까지 넣어 25.2이고(1차 근사 24면 21), 49.5는 창 상한 `2·D_spread + 6Δ_FWHM`이다(창 없는 90이면 48) (P0: E2.S-T, `p0-v-time.md` #2, #3).
- **`OPL_a(σ)`는 조밀하게 추적하지 않는다.** 체비쇼프 노드 K개에서 f64 주광선을 추적해 보간하고 중간점에서 위상 오차 ≤ 1e-3 rad를 확인, 넘으면 K를 두 배로(시작 6, 최대 24). F24에서 K ≤ 10이면 충분했다. LA1131 0.48 ms/λ(리뷰)로 2팔 6노드 약 6 ms. frame이 파장으로 움직이면 같은 노드로 보간한다.

**결맞음 창과 창 밖 응답**: **발광점마다, 픽셀마다** 군 OPD가 `|D − D_g| > D_spread + 6Δ_FWHM` 밖이면 그 간섭항을 0으로 둔다. `D_spread`는 σ₀ 기준 **한쪽** 최대(F32). 세기 합과 같고 참값 차이 ≤ 4.1e-8(30 nm), 2.9e-6(100 nm). 중심 발광점 하나로 창을 정하면 틀린다(F33). 레이저(fwhm = 0)는 N_σ = 1이고 창이 없다.

**스펙트럼 형태의 범위**: 이 규칙들은 **Gaussian 전용**이다. 계약 `Spectrum`은 Gaussian뿐이다(`source_imaging_types.py:44`). 다른 형태는 V 오차 0.176~0.55(F33). 형태를 추가하면 띠와 창을 S에서 수치로 유도해야 한다.

**발광면**: 축별 균일 중점. 단일 경로(팔 하나)도 간섭항 조건만 빠지고 같게 정의한다.
- **정의**: `u_i = a_i·max_{P,e}|∂Δ_ab/∂x_e,i|/λ_min`(**모서리 차이가 아니라 모서리에서의 기울기**, 짝수 OPD는 차이가 0, F30). `S_i` = 양 모서리 발광점 광선의 검출면 위치 차(전체 폭, f64), w = 검출면 빔 반경. `w_local` = 점 하나의 지역 폭(초점면에서 작아진다). 단일 경로는 u_i = 0.
- **규칙 (하나의 식)**:
  ```text
  M_quad = 3    if u ≤ 0.05 and S/w ≤ 0.2
           5    elif u ≤ 0.2 and S/w ≤ 0.5
           15   otherwise
  M = max( M_quad,
           ⌈2·a·max|∂ξ_det/∂x_e|/w_local⌉,
           ⌈18√u⌉ and ⌈2u⌉ + 1   only if u > 0.2,
           ⌈3S/w⌉                only if S/w > 0.5 )
  ```
- **확인 범위**: u = 0.25~300(F29), S/w = 0.2~50에서 최악 rel L2 3.4e-3(하한 15 포함, 리뷰). 하한이 없으면 S/w 0.6, M = 2: 1.2e-2, S/w 1, M = 3: 1.2e-2, S/w 2, M = 6: 6.3e-3으로 5e-3을 넘는다. L4도 이 식을 따른다. E2가 여유를 확인한다.

**상한**: `[ac38].m_cap = 161`/축(u = 80, |sinc| 포락선 ≤ 0.004 = 허용 하한), `[ac38].emitter_cap = 4096`. 간섭항 조건이 상한을 넘으면 **그 축의 간섭항을 0으로 두어**(되돌아오는 가짜 대비를 막음) 배지 "표본 부족"을 건다. 경고 `coherence_undersampled`, `FringeResult.undersampled = True`. 빔 이동·결상 조건이 상한을 넘으면 세기가 틀리므로 그대로 배지 + 경고만 내고 값을 믿을 수 없음을 표시한다. L5가 통과된 경우 그쪽으로 넘어간다.

**구적 선택 기록**: Gauss–Hermite, 무작위 지터는 쓰지 않는다(F15, F17b). 합성은 쌍별 상호항 `Σ w U_a U_b*`를 `FringeResult.mutual`로 내보낸다(무늬 없는 장면의 V 측정, §6.2). 사용자가 지정한 표본이 규칙보다 작아도 경고한다.

#### 검출 격자와 Nyquist (F21)

`fringe_aliased` 판정은 주광선 각도가 아니라 **픽셀별 위상 기울기 차**로 한다. 양쪽 팔 세기가 최대의 1e-3 이상인 곳만 본다.
- 기준 위상: `2πσ_max·|∇Δ_ab(P)|`는 해석식 미분(접힘 없음).
- 잔차 위상: **필드 픽셀 간격의 국소 차분** `arg(û(i+1)·û(i)*)`을 팔마다 구해 더한다(33×33 격자 위의 위상을 빼면 접힌다).
- 평가 위치: 33×33 지점의 필드 픽셀 이웃. **중심 발광점과 발광면 네 모서리에서** 각각.
- 조건: `max s_ab·max(dx, dy) ≤ π/2`(무늬당 4 px). 넘으면 자동 격자를 늘리고(최대 `GRID_N_MAX` 2048), 그래도 넘으면 경고. 시험: R = 100 mm vs 평면 팔(F21, 2048²에서 1.80 px → 경고), 큰 발광면 모서리에서만 넘는 장면.

#### 가속 단계

각 단계는 브루트포스 대비 `|I|` rel L2 ≤ 5e-3 + 해석 기준 ±2 %로 고정한다. **브루트포스 비교 장면에 S-TS를 반드시 포함한다.**

| 단계 | 내용 | 비고 |
|------|------|------|
| L0 | 전부 replay + 전부 합성 | 기준 |
| L1 | 조밀 위상 + 성긴 포락선: `û`, `G_a`는 N_env개 노드에서, `OPL_a`는 체비쇼프 보간으로 조밀 σ | **S-TS에서 그대로는 깨진다**: x_e = 0.5 mm, f = 50 mm, ξ = 2 mm에서 FWHM 밴드에 13.4 rad, ±4.5 s_σ에 51 rad. N_env = 3이면 alias. 아래 L1′ 필요 |
| L1′ | 발광점 기울기 제거 후 보간: `û_{a,e} = û′·exp(−i2π(σ−σ_K)·τ_{a,e}(ξ, η))`, τ는 발광점 주광선의 f64 추적과 선형·2차 맞춤 | E2가 잔차 측정 |
| L2 | 보간 가중치 캐시(`InterpMap`): 같은 frame이면 재사용. F19 | frame이 파장마다 움직이면(프리즘) 무효 |
| L3 | **carrier 없는 LUT**: `Γ̃_ab(Δ) = Σ_σ w_σ c_a c_b* exp(−i2πσ·OPL_ab(σ) − i2π(σ−σ₀)Δ)`, 격자 Δ_FWHM/16, 선형 보간(F27: ≤ 0.0027, 3차 선택). carrier `exp(−i2πσ₀Δ)`는 픽셀에서 해석식으로 곱한다. **N_env 노드마다 LUT 하나**. 유리·렌즈 팔에서 `2πσ·|Δ_ab(P;σ) − Δ_ab(P;σ_K)|`이 띠 안 픽셀에서 0.05 rad를 넘으면(F26: LA1131 1.8 rad) 노드를 늘리고, 노드 ≥ N_σ/2면 **L3를 끄고** 직접 합. **이 시험은 `Δ_ab`만 읽어 `û`의 위상을 못 본다**(`plane` 표현에서 항이 정확히 0). S-L-B 20 nm는 3.45 rad·`direct`, 15 nm는 0.0 rad·`ok`인데 그때 `û`는 띠 가장자리에서 2.19 rad(켜진 픽셀)를 담아 L1 V 사용률이 세기 1e-3에서 1.76이다. M1은 이 시험에 `û_a û_b*`의 위상을 더한다 (P0: `p0-v-time.md` R1) | 픽셀당 N_σ회 → 1회 보간 |
| L4 | 축별 적응 M: §3.3 식의 `M_quad` 3, 5 조건을 만족하는 축만 | 규칙 위반 불가, E2 확인 |
| L5 | (예비, 측정 조건부) 등평면 근사: `û_{a,e}(x) ≈ û_{a,0}(x − J·x_e)`, 해석적 기울기. `sources/led_section`의 J_eff와 같은 방식 | 오차 측정 후 허용 |
| L6 | (예비) 성긴 검출 격자 + 포락선만 상향, 무늬는 LUT로 고해상도 | |

**진행**: `FringeAccumulator`(`source_imaging_types.py:135`). 중심 발광점·중심 파장부터. `ProgressKind`에 `"fringe"`(`engine_api.py:55`), `_JOB_NAME`(`gui/status_panel.py:25`). 스레드 예산 4 + 4 고정(`engine/scheduler.py:84`).

**미리보기**: T1 = 파동 256², 중심 발광점·중심 파장 빌드, 두 팔 병렬. T0 = 광선 OPD 지도(2팔 × 64² = 8,192 f64 광선 ÷ 0.4 M rays/s ≈ 20 ms, 추정), 배지 "미리보기(광선 OPD)". E3이 선택. 둘 다 시간 대비는 표본 규칙의 LUT를 쓴다. **공간 대비도 반영한다**: 중심 발광점만 쓰면 큰 u에서 V ≈ 1이 되어 원칙 3을 어기므로 간섭항에 픽셀별 `sinc(u_x(P))·sinc(u_y(P))`를 곱하고(균일 직사각형 등평면 근사), 배지에 "공간 대비 근사"를 쓴다. S-S에서 완성의 면적 적분 V(§6.4)와 ±0.05 이내를 시험한다. 예산: S-D 포함(E3), `OPL_a`는 체비쇼프.

### 3.4 레이저 M²
GSM 모드도 결맞음 키. 모드별로 팔을 결맞게 더하고 세기를 더한다. AC-32 기준은 M² = 1.

### 3.5 벡터 장 (`physics/vector_field.py`)

- `VectorField(x: Field, y: Field | None)`. 균일 편광 입력은 스칼라 전파 1회 + 출력에서 Jones. 입력 x, y 진폭이 다르면 성분마다 1 replay.
- Jones 지도: 광선 팬(64²) f64 추적으로 `J(ξ, η)`. **정의 평면**: 경로의 마지막 "조건이 좋은" 평면, 곧 팬 착지 야코비안 `|det A| ≥ 1e-3·|det A|_max`인 마지막 면. 그 뒤 집속·초점 근처(검출면 포함)는 위치 대신 **광선 방향**으로 J를 대응시키고 경고 `jones_map_degenerate`를 낸다. 균일 소자는 주광선 값.
- 합: 전역 3D `E = E_x e_x + E_y e_y`, `I = Σ_{c∈X,Y,Z} |Σ_a E_{a,c}|²`. 기저는 `geometry/basis.py`.
- **스칼라 거울 부호**: 완전 도체 거울 `E′ = −reflect(E)`는 기저에서 `diag(−1, +1)`이다. 스칼라 모드는 v1.1처럼 거울 계수 +1이다. 그래서 **단일 팔은 bit 동일, 두 팔은 다를 수 있다**: 반사 횟수가 다른 팔, 비평면 경로에서 부호·투영이 달라진다. AC-42의 두 팔 일치는 "평면 경로 + 같은 반사 횟수 + x(s) 편광"으로 범위를 한정한다. 다른 경우는 벡터 결과가 물리이고 스칼라는 근사다(문서화).

### 3.6 벤치 상태와 흡수 (`engine/path_session.py`)

**벤치 상태 정의** (AC-50의 의미를 고정):

| 상태 | 무엇인가 | 경로 | 동등성 |
|------|----------|------|--------|
| **A. 렌즈 열기** | 사용자가 ZMX 하나를 연다. 광원은 ZMX 기본값 또는 Source 패널. 벤치 기하 없음 | `PathSession` → `Session` + **원본 `LensSystem`** | v1.1과 **bit 동일** (AC-50a, 통과 경로이므로 검증 내용은 golden으로 회귀 차단) |
| **B. 벤치 조립** | 레이저 + ZMX 부품 + 검출기를 벤치에 놓는다 | 브리지 → `WavePipeline`, 합은 `input_field` | v1.1 대비 측정 상한 **AC-50b**: `input_field` vs 분석 구간 차이를 두 경로 **한 격자 간격**(`GridSpec(dx_mm)`)에서 잰다. 표 20행 최악 세기 rel L2 2.53e-5(LA1131 w0 1 mm·waist −100, n 256), 제안 `[ac50].max_rel_l2_bridge` = 3.9e-5(측정 × 1.5). 이 상수는 E1a `ac50.max_rel_l2_bridge_table`의 20행과 "렌즈가 광원 zR 안" 조건에 묶인다. 이전 4.06e-4는 리뷰 스크립트의 `ratio**-2` 인자 탓이다(빼면 2.55e-5). 간격이 다르면 hard clip 경계 표본화 차이로 표 3.85e-4, 범위 3.21e-2까지 불연속이라 상한이 못 된다. 단일 부품 벤치를 v1.1 격자에 맞추려면 `GridSpec(dx_mm)`을 넘긴다(M2) (P0: E1a, `p0-v-bridge.md` R1). `fresnel=False` |
| **B′** | B를 `PathSession`으로 보기(측면도, 단면) | 브리지 + `Session`(분석 구간 유지) | 상태 A 대비 **같은 s에서**(F37, §3.2-3) 세기 rel L2 ≤ 1e-6, **규칙 6이 구경을 넣지 않는 경우에 한정**(`(R−|h|)cos θ ≥ 5w` 또는 `extent_apertures=False`). 넣는 경우는 구경 포함 직접 `Session`과 비교(≤ 1e-6)하고 v1.1과의 차이는 의도된 클리핑으로 기록 |

**강체 이동**: "벤치 전체를 옮긴다"는 부품과 광원을 함께 옮긴다. 그러면 경로 좌표계 시스템이 같아 결과가 round-off만 다르다. 부품만 옮기면 다른 광학계이고 비교 대상이 아니다.

`PathSession`: `set_path(path)`는 `Session.set_system(system, source=source)`(새 키워드, 세대 한 번만 증가)로 원자 교체. `open_lens`는 상태 A. 세대는 `inner` 것. `Session(scheduler=...)` 키워드로 `BenchService`와 **`Scheduler` 하나를 공유**(F20). 주입 안 하면 지금과 같고 소유 스케줄러만 종료.

### 3.7 계약 순서

| 버전 | 추가 | 시점 |
|------|------|------|
| **v1.16** | `contracts/bench_types.py`: `Pose`, `Interaction`, `PartKind = laser, led, mirror, splitter, lens_zmx, lens_ideal, aperture, detector, plate`, `BenchPart(id, kind, pose, params, source_file)`, `BenchDocument(schema_version, parts)`, `BenchOptions(fresnel, arm_power_min, extent_apertures)`, `PathSignature`, `PathPhase`, `SpectralSample`, `EmitterPoint`, `CoherenceSampling`, `DetectorSpec`, `FringeResult(…, undersampled, off_path_power, excluded_arms, mutual, visibility_area, visibility_map)`, `PathSystem`, `ChiefAtSurface`, `BridgeRejected`(예외 아님, 결과 타입), `BenchService`. `ParaxialOperatorFn`에 키워드 `chief`(§3.2). `ProgressKind` + `"fringe"`. `WarningCode` + `fringe_aliased`, `fringe_tilt_steep`, `coherence_undersampled`, `arm_low_overlap`, `path_no_chief`, `off_path_clip`, `paraxial_large_h`, `paraxial_oblique`, `medium_mismatch`(13 → 22개). (`near_caustic`은 기존 코드 재사용, `wave_types.py:111`.) `ENTRYPOINTS`: `bench.service`, `rays.precise`, `rays.fast`, `paths.extract`, `paths.to_lens_system`, `coherence.compose`, `coherence.fringe_job`, `gui.bench_window`. `wave_types.py` 절 "검출면 점 합산", PARAXIAL 비축 문서 | B1 |
| **v1.17** | `PanelName` + `bench_view`, `path_selector`(`engine_api.py:375`). `ENTRYPOINTS` + `gui.bench_view`, `gui.path_selector`(`tests/unit/contracts/test_contracts_import.py:867`이 `gui.{PanelName}` 전부 요구), `engine.path_session` | B4 |
| **v1.18** | `Breadboard`, `BenchDocument.breadboard`(기본 None), `LibraryEntry`, `ProjectSchema`, `PartKind` + `post`, `cage` | B5 |
| **v1.19** | `JonesState`, `VectorField`, `ScatterModel`, `AnalysisPlugin`, `PartKind` + `waveplate`, `polarizer`, `pbs`, `WarningCode` + `jones_map_degenerate` | B6 |
| **v1.20** | `CadRef`, `BenchPart.cad`(기본 None, `schema_version` 2와 이전 파일 변환), `StepAsset`, `MeshCacheKey`, `BomRow`, `CodeVImportResult` | B7 |

변경마다 lead만 수정, `scripts/contracts_snapshot.py --write`. **lead가 함께 고칠 시험**: `tests/unit/contracts/test_contracts_import.py:304`(`WarningCode` 개수 13), `:892`(`PanelName` 개수 7), `:21` `MODULES`에 `bench_types` 추가. `Field`, `SessionProtocol` 항목은 어느 버전에서도 변하지 않는다(snapshot 비교 테스트).

---

## 4. Pre-mortem

**시나리오 1: 위상이 route마다 달라, 공기 팔은 맞는데 렌즈 팔에서 무늬가 틀린다.**
- 경과: 공기 Michelson으로 G1 직전까지 통과. AC-36에서 V −5 %, 무늬 굽음. 원인은 pop4 route별 전역 위상과 a2 piston. 지금까지 AC는 세기만 봤다(F5가 같은 종류의 실제 사례).
- 조기 신호(수치): E1c 폐합 > 0.05 rad, E1e 위상 지도 RMS > λ/31, 파장 연속성에서 `arg û` 점프 > 0.05 rad.
- 대응: E1c를 영구 테스트로. 수정은 전역 위상만(세기 bit-identical). 안 되면 route 제한 + 격자 비용 측정. 그래도 안 되면 a3 → a2를 측정값과 함께 보고.

**시나리오 2: 규칙이 요구하는 표본에서 60 s를 넘는다.**
- 경과: §2.2 표. N_env = 21이면 15×15점은 256²에서 약 105 s, 512²에서 약 550 s. L4(15×3)로 약 21 s, 110 s. S-TS에서 L1이 깨지면 N_env가 N_σ까지 커진다. S-L은 측정 전이고 L3가 꺼질 수 있다(F26).
- 조기 신호: E2 S-TS에서 L0~L4 후 p95 > 60 s, 또는 256²로 ±2 % 불가.
- 대응: L1′, L5, L6 순서로 측정. **스레드 예산은 늘리지 않는다.** 그래도 초과하면 임의로 풀지 않고 표(격자, 표본, 시간, 오차)를 보고한다.

**시나리오 3: pygfx 0.17 + PySide6가 끌기에서 60 fps를 못 낸다.**
- 경과: 오프스크린(800k 삼각형 + 2만 광선, 8~10 ms)과 달리 Qt 임베딩, compute + render 동기화, 분기 광선 버퍼 관리로 30 ms. 공유 버퍼가 비공개 API에 의존.
- 조기 신호: E4 p95 > 16.7 ms, `_wgpu_object` 사용, Qt 이벤트 지연 > 16 ms, 분할기 2개 장면의 최악 분기 수가 버퍼 용량 초과.
- 대응: 뷰 층 격리와 버전 고정. 예비: (1) `queue.write_buffer`, (2) 표시 2만 → 1만(사용자 보고), (3) 기준 장면 재협상(사용자 결정).

---

## 5. Phases and Gates

실행 형식은 이전 계획 §4A와 같다. 통합 브랜치 `int/bench`, gate 태그 `bench-gN`, checkout은 gate 후 fast-forward. preamble은 `.omc/handoffs/bench-lane-preamble.md`로 새로 쓴다.

**공유 규칙**: 계약은 lead만. 재현 테스트 먼저. skip/xfail 금지. 시간 assert는 `perf`, `--perf`는 drain에서만. 공유 파일은 통합 lane 전용.

**AC-21 처리** (`tests/ac/test_ac21_coverage.py`, `ac_constants.toml:551-558`):
- wip를 쓰지 않는다(`:654`, `max_wip_markers = 0`). AC 테스트는 lane 브랜치에서 red로 시작해 green일 때 병합한다.
- `ac_last = 63`, 새 키 `[ac21].pending_acs`(gate마다 줄어듦). `:376`은 retired ∪ pending 제외. G5에서 `pending_acs = []` 강제.
- `:385`를 `headless_ac_last` + 새 키 `headless_acs`(AC-24~27, 29~50, 57~63)로 확장. `GUI_MODULES`(`:45`)에 `pygfx`, `rendercanvas` 추가.
- 각 AC에 `[acNN]` 표(`:395`).

**격리 테스트** `tests/unit/infra/test_import_isolation.py`(AST):
- `pygfx`, `rendercanvas`: `gui/bench/view3d/**`만. 이 패키지에 `view3d.py`, `scene_build.py`, `gizmo.py`, `picking.py`, `mount_mesh.py`, `table_shadow.py`를 둔다.
- `wgpu`: `rays/fast/**`, `gui/bench/view3d/**`, `scripts/verify_gpu.py`, `scripts/bench_p0/**`만. `pygfx`, `rendercanvas`, `OCP`도 `scripts/bench_p0/**` 허용(P0 시제품 전용, `src/`는 import 금지).
- `rays.fast`: `paths/`, `coherence/`, `analysis/`에서 import 금지. 예외는 `analysis/bulk_f64.py` 한 파일(GPU f64 대량 광선 전용).
- `OCP`: `integrations/step_child.py`, `integrations/step_export.py`만. `mcp`: `integrations/mcp_server.py`만.

**폴더 탐색 금지** `tests/unit/infra/test_no_folder_scan.py`(AST): `bench/`, `gui/bench/`, `integrations/`에 `rglob`, `Path.glob`, `iterdir`, `os.walk`, `os.listdir`, `os.scandir`, `glob.glob` 없음.

**물리 잠금** (수동 대신 자동):
- `tests/unit/infra/test_physics_lock.py` + `tests/data/physics_lock_v11.json`. `scripts/make_physics_lock.py`가 태그 `v1.1`에서 만들고 G0에 고정한다. 내용: AC-2~17 테스트 파일 sha256(AC-7은 GUI 부분을 뺀 AST 함수 단위), `[ac02]`~`[ac17]`, `[ac22].tol_rel`, `[operator.*]`, `[decisions.*]` 표의 정규화 해시. 어긋나면 실패. GUI 이유의 변경은 파일에 명시적 예외와 사유로만.
- **G0 기준선**: `tests/data/physics_lock_bench.json`. G0에서 AC-24~63의 물리 허용치를 고정한다. 이후 변경은 사용자 결정 기록만 허용.
- **v1.1 golden 매 gate 실행**: `tests/integration/test_v11_golden.py`, `Session` 대상, bit 비교, G0부터(M1의 tracer 변경 전에 켠다). golden에 numpy·scipy 버전을 기록하고 어긋나면 실패. `uv.lock`이 numpy, scipy를 고정한다(§10).
- **`src/optray/wave/**`, `optics/**` diff 근거**: gate마다 `scripts/check_wave_diff.py`가 v1.1 대비 diff 파일 목록을 뽑고 `.omc/handoffs/wave-diff-gN.md`의 근거(사유, bit-identical 증명 테스트)가 없으면 실패한다.
- G0에는 `bench-g(N−1)`이 없으므로 모든 비교는 `v1.1` 또는 잠금 파일 기준이다.

**저장소 수정**: `.gitignore:29`의 `*.npz`가 golden과 `gpu_reference.npz`를 숨기므로 `!tests/data/*.npz`를 추가한다(p0-infra).

**GPU 시험 정책**:
- 실제 렌더 측정(`perf`)은 실제 창에서. `QT_QPA_PLATFORM=offscreen` 기본 실행에서 뷰 시험은 `rendercanvas.offscreen`을 주입한다.
- `rays/fast/device.acquire_test_device()`: 실제 adapter → 소프트웨어 adapter(`force_fallback_adapter`). **adapter가 전혀 없으면 skip하지 않고 실패**하며 메시지로 이유를 말한다(공식 환경은 이 PC, 다른 PC 확인은 `verify_gpu.py`). 소프트웨어 adapter에서는 기능 assert만, 시간 assert 없음.
- GPU 시험은 `tests/_infra/locks.py`의 `gpu.lock`으로 직렬.
- **P0 측정 스크립트도 pytest 슬롯과 perf 잠금을 잡는다**(`acquire_perf_exclusive`, `gpu.lock`). 시간 측정 중 다른 lane은 대기한다(이전 wave의 lock 사고 재발 방지).

---

### P0. 위험 실험 (wave B0, gate G0)

**산출물**: `scripts/bench_p0/*.py`(재실행 가능, 먼저 `.omc/research/optical-bench/bench3d/`를 복사), `.omc/handoffs/bench-p0-report.md`, 상수 제안표, `physics_lock_v11.json`, `tests/data/bench_scenes.py`, `bench_v11_golden.npz`.

**`bench_v11_golden.npz` 내용** (`scripts/make_v11_golden.py`, 태그 `v1.1` worktree, 256², numpy·scipy 버전 포함): LA1131, 45-089, AL100200G, MPD124-M01 각각 5개 평면(렌즈 앞, 유리 안, 뒤, 초점, 끝)의 **`section_at` 세기**(`SectionResult.wave`는 세기다, `engine_api.py:135`)와 **`cache.at` complex**, LED 단면 1개, 마스크 결상 1개. **PARAXIAL 축 위 `cache.at` complex `Field`**: AC-8(f = 100, w = 1), AC-9(1), AC-13(f = 100), AC-14(2f-2f), AC-15(4f) 장면 각 2평면(h = 0, θ = 0 bit 증명용).

**판정 3종**: **합격** / **복구**(허용된 조치와 한도 안에서 통과, 보고서 기록) / **사용자 보고**(사용자 결정 대기). AC-25, AC-26 상한이 spec 목표보다 크면 복구여도 보고서 앞부분에 표시한다.

| 실험 | 내용 | 합격 | 복구(허용 조치) | 사용자 보고 |
|------|------|------|-----------------|-------------|
| **E1a** 브리지 기하 | `mirror_fold`, **MPD124-M01, PS810-A, plate_coordbrk20, 45-089, AL100200G**(cyl45는 E1i)를 브리지로 재구성(`extent_apertures=False`), 레이저 0.6328 µm, w0 = 1 mm(MPD124 2 mm, AL100200G 5 mm), waist −20 mm, 면마다 앞·뒤 평면과 끝 평면을 **같은 s에서** 원본과 비교 | frame ≤ 1e-11 mm, 주광선 OPL ≤ 1e-9 mm, 복소 `u` rel L2 ≤ 1e-6 | 브리지 코드 수정 | 파일별 2회 실패 |
| **E1b** 패리티 | Gaussian w0 1 mm, 축외 (0.5, 0.3) mm, 45° 평면 거울 1, 2, 3장(x축 기울임, 간격 50 mm, 반경 15), 마지막 뒤 50 mm 검출면 ±4 mm, a1·a2 | centroid vs 광선 ≤ 0.1 px | `compose` frame 규칙 수정 | 2회 실패 |
| **E1c** 위상 폐합 | route 4종: ASM(w0 1 mm, 10 mm), Fresnel(w0 0.2 mm, 100 mm), 동심(PARAXIAL f = 50, 뒤 30 mm), Debye(AL100200G, ENPD 85, 초점 근처). 구간 분할(1, 2, 5등분)로 같은 평면. `u·exp(iφ_ref)` 직접 비교. **절대 piston vs ABCD Gouy ±0.05 rad**(시드: f = 100 mm에서 ≤ 0.018 rad, 리뷰). **파장 연속성**: route가 바뀌는 λ에서 `arg û` 점프 ≤ 0.05 rad | piston·RMS ≤ 0.05 rad | 전역 위상만 수정(세기 bit-identical) | 수정 불가 또는 route 제한 필요 |
| **E1d** 두 팔 합 | §7 S-Mich-L 표. Michelson·MZ 레이저 α ∈ {0.1, 0.5, 1, 2} mrad, `input_field`. **`w0 = max(2 mm, 2.53Λ)`**(α = 0.1이면 8.0 mm, 5.06 무늬, α = 0.25면 3.2 mm, 반경·검출면은 §7), MZ 기울기는 **M_B를 z축으로**(§6.1), 추가로 위상 맞춤 추정기 | 간격 ≤ ±0.5 %, V ≤ ±1 %, λ/4 위상 ≤ 0.02 rad | 추정기·창 조정 | 2회 실패, a3/a2 판단 |
| **E1e** 렌즈 팔 | S-L(§7) + AL100200G 4f 변형(**4f = 800 mm이므로 L = 500 mm**) | 위상 지도 vs 광선 OPD RMS ≤ **λ/31**(V 손실 2 %에 해당, λ/20은 4.8 %라 ±2 %를 묶지 못함), V 편차 ≤ 2 % | | 불합격 |
| **E1f** 역방향 | LA1131 + 뒤 거울 왕복 vs 전개 합성계(시드: 왕복 rel L2 3.9e-6, 리뷰). **Michelson + LA1131**의 위상·V | `|u|²` rel L2 ≤ 1e-2, 전력 ±1 %, V ±2 % | | **불합격은 사용자 보고**, a3를 선택지로 |
| **E1g** 이상 렌즈 | PARAXIAL f = 100, w = 1, 2 mm: (i) h ∈ {0.1, 1, 5} mm, θ = 0. (ii) **h = 0, θ ∈ {5, 10, 20}°**. (iii) h = 1, 5, θ = 10°. (iv) 렌즈 앞 거울 기울기. (v) 구경이 꼭짓점 중심. 렌즈 뒤 z = f/cos θ′ ± 2 zR 주사. 쌍 위상은 f = 1000 mm, z = 100 mm(§7 AC-62) | h = 0·θ = 0 bit 동일. 그 밖: centroid ≤ 0.1 px, 초점 **f/cos θ′** ±(0.1 mm + 0.1 zR), x·y 초점 차 ≤ 0.1 zR, 방향 ≤ 1e-9, 위상 RMS ≤ λ/31 | **P0는 `scripts/bench_p0`에서 연산자 패치로 측정**, 수정 소유는 M1 `paraxial-offaxis`, 임시 거부 | 일치 불가: `paraxial_oblique` 한도와 함께 보고 |
| **E1h** stop | `landscape.zmx`, 점 광원 (0, 10) mm, 물체 V1 앞 100 mm(`[ac16]`). 브리지(자기 stop 유지) vs 직접 `Session` | 주광선 ≤ `[ac16].tol_chief_vs_oracle_mm` | 규칙 수정 | 불합격 |
| **E1i** cyl45 원인 | F38 재현과 원인 추적: `cyl45`의 강체 포즈, tz = 45 ± 1e-10°, tz = 0, s = 2.7 폭 1.178 vs 1.000 | 원인 규명 + v1.1 결함 아님 | v1.1 결함 아니면 브리지 수정 | **v1.1 결함이면 사용자 결정**(물리 AC 불변, Q12). 그 평면은 기록과 함께만 동등성에서 제외 |
| **E2** 표본·시간 | 장면 S-T, S-S, S-D, S-L, **S-L-B**(렌즈 + 광대역), **S-TS**(§7). 차원: 필드 {128, 256, 512}, **검출 {256, 512, 1024}**, δσ 배수, N_env, M, L0~L6. **`225점 × 3파장 × 2팔`과 `45점 × 21 × 2` 직접 측정** | ±2 %(§6) + 반정수 u와 창 걸침 시험(§6.3, §6.4)에서 완성 ≤ 60 s(5회 최대값), 독점, cold | L1′, L5, L6 순서 적용(브루트포스 대비 5e-3 확인) | **60 s 불가: 표와 함께 보고. 임의 완화 금지** |
| **E3** 미리보기 | T1, T0. **S-D L = 2, 10 mm 포함**, 체비쇼프 `OPL_a`. cold 20회 | p95 ≤ 0.2 s (T1) | T0 채택(배지 표시, 보고서 기록) | T0도 불합격 |
| **E4** pygfx·Qt | `QMainWindow` + dock 안 `rendercanvas`. 부품 10, 추적 20만, 표시 2만, **분할기 ≥ 2와 분기 세대**, 최악 분기 측정, NaN 끊김 선분 버퍼. 끌기 200프레임. 실제 GPU 시간은 제출마다 넣은 timestamp로 재고 끌기 뒤 한 번 읽는다(`on_submitted_work_done`은 wgpu 0.32 wrapper가 TypeError, 4인자 콜백을 직접 넘기면 돌지만 비공개 API가 한 곳 늘어난다). timestamp는 제출 사이 공백을 세지 않으므로 프레임 간격 p95도 함께 본다 (P0: E4, `p0-v-gpu.md`) | p95 ≤ 16.7 ms, 읽기 0회, 비공개 API ≤ 1곳(뷰 층) | `write_buffer` 경로 | 표시 수 축소, 장면 변경 |
| **E5** WGSL sag | 4종, 각 10만 점(LA1131, AL100200G, AX2510-A, 45-940), **부품 ±500 mm 위치 포함** | z ≤ 1e-4 mm, 기울기 ≤ 1e-4, Newton ≤ 8회, E4 기준 유지 | Newton 횟수·시드 조정, AC-26 상한을 측정 × 1.5로 | 상한이 표시 1 px를 넘음 |
| **E6** 비순차 = 순차 | 로드 가능한 사본 21개. **순차 등가 광선만**(범위 안, TIR 없음, t > 0) | 위치 ≤ 1e-9 mm, 방향 ≤ 1e-12, OPL ≤ 1e-9 mm, **`rim_absorbed = 0`, `medium_mismatch = 0`** | 파일별 원인 기록, 상한 = 측정 × 2, 1e-6 mm 이내 (보고서에 항상 표시) | 1e-6 mm 초과 |
| **E7** 벡터 비용 | S-S·S-TS: 스칼라, 전파 1회 + Jones, 2 replay | 1회 + Jones ≤ × 1.2, 2 replay ≤ × 2.2, 단일 팔 x = 스칼라 bit 동일, 직교 V ≤ 1e-3 | | 60 s 초과 |
| **E8** STEP | 자식 프로세스, 합성 + **사용자 실물 마운트 1개** | 2 MB STEP ≤ 10 s, ≤ 80만 삼각형, 캐시 ≤ 0.2 s, 왕복 ≤ 1e-6 mm | 공차 조정, 실물 없으면 합성만 + "미검증" | 합성 불합격 |
| **E9** GPU f64 | adapter 사전 검사, 장치 공유 결정, 비구면·분기 | ≤ 1e-9 mm, ≥ 3배 | CPU f64 + 표시 | 없음 |

**E2 프로토콜** (3,600조합 대신 일요인): 기준점 = 필드 512², 검출 1024², δσ 규칙 ÷ 2, N_env = N_σ, M 31 × 3(S-S·S-TS, 2-D 교차 확인은 별도 1회). 한 요인씩 낮춰 기준 대비 변화 > 허용치의 ¼이 되기 직전을 찾는다. 최종 조합을 함께 돌려 해석 기준과 다시 확인한다.
- **시간 계획**: S-TS 풀 격자 1회(961 × 21 × 2 ≈ 40k replay)는 512²→1024²에서 단일 스레드 19,800 s, 4 스레드 약 82 min(추정). 그래서 **브루트포스는 정확도 실행만**(비독점, 줄어든 M), **시간 측정은 최종 조합만** 독점으로 한다. 장면 6개 정확도 실행 합계 약 8 h(추정), drain에 묶지 않는다. 시간 측정 drain은 장면당 5회.
- 반복: 완성 5회(최대값), 미리보기 cold 20회(p95). 빌드, replay, 합성, LUT, 추적을 나누어 기록.

**Lane**:

| Lane | 소유 | 의존 | 병합 순서 |
|------|------|------|-----------|
| p0-infra | `scripts/make_v11_golden.py`, `make_physics_lock.py`, `check_wave_diff.py`, `tests/data/bench_scenes.py`(P0에서는 `BenchDocument`가 없으므로 **순수 데이터**, v1.16 뒤 infra가 변환), `tests/data/bench_v11_golden.npz`, `physics_lock_v11.json`, `tests/integration/test_v11_golden.py`, `tests/unit/infra/test_physics_lock.py`, `scripts/bench_p0/run_all.py`, `scripts/bench_p0/bench3d/*`, `.gitignore` | | 1 |
| p0-bridge | `scripts/bench_p0/e1_*.py`, 시제품 `to_lens_system` | p0-infra | 2 |
| p0-nonseq | `e6_nonseq.py` | p0-infra | 2 |
| p0-wgsl | `e5_sag.py`, `e9_f64.py`, `bench_p0/shaders/*`, `scripts/make_gpu_reference.py`, `tests/data/gpu_reference.npz`(CPU f64 기준값) | p0-infra | 2 |
| p0-view | `e4_view.py` | p0-wgsl (WGSL 일부) | 3 |
| p0-samples | `e2_samples.py`, `e3_preview.py` | p0-bridge | 3 |
| p0-vector | `e7_vector.py` | p0-bridge | 3 |
| p0-step | `e8_step.py` | p0-infra | 2 |

**G0 통과 조건**: 수치가 전부 보고서에 있다. 합격 또는 기록된 복구이면 사용자 대기 없이 M1을 시작하고 한국어로 보고한다. "사용자 보고" 판정이 하나라도 있으면 기다린다. 고정: AC-25, 26 상한, AC-28 장면, AC-38 장면별 표본 값, `physics_lock_bench.json`. v1.1 golden과 AC-1~23 green.

**계약 변경**: 없음. **테스트 영향**: 새 잠금·golden 테스트만.

---

### M1. 저결맞음 간섭계 관통 (waves B1–B3, gate G1)

**결과물**: 내장 부품 + 직접 고른 ZMX로 Michelson/MZ를 놓으면 광선이 60 fps, 멈추면 무늬. 기존 GUI는 그대로, 새 창은 `uv run optray --bench`.

**계약 v1.16** (B1). **canary lane 4개**: `canary-rays`(`rays/precise` 평면), `canary-bridge`(`paths/to_lens_system`), `canary-compose`(`coherence/compose` 두 평면파), `canary-view`(`gui/bench/view3d`). 코드는 B2 lane이 이어받는다.

| Lane (B2) | 소유 파일 | 테스트 | AC | 의존 | 병합 순위 |
|-----------|-----------|--------|-----|------|-----------|
| infra | `tests/ac/test_ac21_coverage.py`, `tests/unit/infra/test_import_isolation.py`, `test_no_folder_scan.py`, `tests/_infra/locks.py`, `tests/data/bench_scenes.py` | 자체 | AC-21 | v1.16 | 1 |
| model | `src/optray/bench/{document,pose,surface_table}.py`, `bench/parts/{laser,led,mirror,splitter,lens_zmx,lens_ideal,aperture,detector,plate}.py` | `tests/unit/bench/*` | | v1.16 | 1 |
| rays-prim | `src/optray/trace/primitives.py`, `trace/tracer.py`(함수 이동만), `src/optray/rays/roots.py` | `tests/unit/trace/*` + golden, `tests/unit/rays/test_roots.py` | | v1.16 | 1 |
| paraxial-offaxis | `src/optray/optics/paraxial_element.py`, `wave/pipeline.py`(paraxial 호출부만) | `tests/unit/optics/test_paraxial_offaxis.py` | | v1.16, golden, 근거 기록 | 1 |
| coh-sampling | `src/optray/coherence/{sampling,emitters,metrics}.py` | `tests/unit/coherence/test_sampling.py`, `test_metrics.py` | | v1.16 | 1 |
| coh-compose | `src/optray/coherence/{compose,interp_map,phase_lut}.py` (**`PathSystem` 계약과 가짜 필드 상대로 작성**) | `tests/unit/coherence/test_compose.py`, `test_route_phase_closure.py`, `test_nyquist.py` | | v1.16 | 1 |
| precise | `src/optray/rays/{precise,tree}.py` | `tests/unit/rays/test_precise.py` | | model, rays-prim | 2 |
| fast | `src/optray/rays/fast/{gpu,device,buffers}.py`, `rays/fast/shaders/*.wgsl` | `tests/unit/rays/test_fast.py` (`gpu_reference.npz` 읽기, AC-26의 실시간 `precise` 비교는 `ac-ray`) | | model | 2 |
| bridge | `src/optray/paths/{to_lens_system,chief,phase}.py`, `sources/gsm_pipeline.py`(`_gauss_mode` 공개) | `tests/unit/paths/test_bridge.py` | | model | 2 |
| extract | `src/optray/paths/extract.py` | `tests/unit/paths/test_extract.py` | | precise, bridge | 3 |
| coh-job | `src/optray/coherence/{fringe_job,accumulate}.py`, `engine/bench_service.py` | `tests/unit/coherence/test_fringe_job.py` | | coh-compose, coh-sampling, bridge | 3 |
| view3d | `src/optray/gui/bench/view3d/{view3d,scene_build,gizmo}.py` | `tests/unit/gui/bench/test_view3d.py` | | fast, model | 3 |
| gpu-script | `scripts/verify_gpu.py`(`gpu_reference.npz`를 읽기만 한다), `tests/data/verification_status.toml`, `tests/ac/test_ac30_gpu_script.py`(스크립트 부분) | | AC-30 | fast | 3 |
| bench-panels | `src/optray/gui/bench/{bench_window,properties,detector_panel,part_palette,verification_status}.py`(ZMX 파일 고르기 포함), `gui/app.py`(`--bench`), `gui/status_panel.py`(`_JOB_NAME`) | `tests/unit/gui/bench/test_{bench_window,properties,detector_panel,part_palette}.py`, `tests/ac/test_ac56_preview_badge.py`, `test_ac51_numeric_input.py`, `test_ac30_app_status.py` | AC-30(앱), 51(수치), 56 | view3d, coh-job | 4 |
| ac-ray | `tests/ac/test_ac24_path_discovery.py`, `test_ac25_nonseq_vs_seq.py`, `test_ac26_f32_f64.py`, `test_ac27_wgsl_sag.py`, `test_ac29_cpu_fallback.py` | | AC-24~27, 29 | precise, fast, extract | 4 |
| ac-31 / ac-32 / ac-33 / ac-34 / ac-35 / ac-36 (각각 별도 lane) | 각 `tests/ac/test_ac3N_*.py` | | AC-31~36 | v1.16에서 시작, 병합은 coh-job, extract 뒤 | 4 |
| ac-bs-parts | `tests/ac/test_ac39_splitter.py`, `test_ac46_builtin_parts.py`(클리핑 포함) | | AC-39, 46 | coh-job, bridge | 4 |
| ac-62 | `tests/ac/test_ac62_ideal_lens_offaxis.py` | | AC-62 | paraxial-offaxis, coh-job | 4 |
| ac-51-drag | `tests/ac/test_ac51_drag_update.py` | | AC-51(끌기) | view3d | 4 |
| ac-perf | `tests/ac/test_ac28_drag_fps.py`, `test_ac38_fringe_perf.py` | | AC-28, 38 | bench-panels | 5 |
| e2e | `tests/integration/test_bench_michelson_end_to_end.py` | | | coh-job, extract | 5 |

**B3**: 통합 lane 1, 리뷰 3(광선, 파동, GUI), verifier 2, drain 측정. 합계 lane 수는 §5.3.

**Fresnel 고정**: AC-31~36 픽스처는 `BenchOptions(fresnel=False)`를 명시한다. M4의 기본값 변경이 이 값들을 바꾸지 않는다.

**새 의존성**: §10. **기존 테스트 영향**: `test_ac21_coverage.py`와 `test_contracts_import.py`(lead) 변경. `tests/unit/trace/test_tracer.py`로 tracer 동일 확인.

**G1 통과 조건**:
1. M1 소속 AC(24~36, 38, 39, 46, 51, 56, 62)와 AC-1~23 green. `pending_acs`에 나머지만.
2. `test_bench_michelson_end_to_end.py`: 내장 부품 → 경로 2개 → 무늬 → Λ, V, 포락선 허용치 안, 원거리 V ≤ 0.02.
3. drain: AC-28, AC-38, 기존 perf.
4. 격리·폴더 탐색·물리 잠금·v1.1 golden·`check_wave_diff` green. PARAXIAL 수정 근거 기록.
5. 리뷰 3명, 사용자 한국어 보고. **보고에 Q13 포함**(가시도 두 값의 의미와 S-EV 값).

---

### M2. 기존 화면 흡수 (wave B4, gate G2)

**결과물**: `uv run optray`가 벤치 창을 연다. 기존 화면이 선택한 경로의 보기로 동작한다.

**계약 v1.17**.

| Lane | 소유 파일 | 테스트 | AC | 의존 | 병합 |
|------|-----------|--------|-----|------|------|
| path-session | `src/optray/engine/path_session.py`, `engine/session.py`(`scheduler=`, `set_system(source=)`, bit-identical), `engine/bench_service.py`(공유 스케줄러로 소유 이전) | `tests/unit/engine/test_path_session.py`, `tests/ac/test_ac50_single_part_v11.py` | AC-50 | | 1 |
| window | `src/optray/gui/main_window.py`, `gui/app.py`, `gui/bench/{path_selector,bench_window}.py` | `tests/unit/gui/test_main_window.py`(재작성 358줄), `test_main_module.py`, `tests/ac/test_ac55_path_views.py` | AC-55 | path-session | 2 |
| lens-parts | `src/optray/gui/lens_browser.py`(부품 추가 신호, `path-session` 불필요: `open_lens`만 호출) | `tests/unit/gui/test_lens_browser.py`, `tests/ac/test_ac20_lens_browser.py`(재작성 120줄) | AC-20 | | 1 |
| gui-ac | `tests/ac/test_ac07_sideview.py`(GUI 부분), `test_ac23_z_cursor.py` | | AC-7, 23 | window | 3 |
| perf-absorb | `scripts/bench_realtime.py`(`--provider path-session`), `tests/perf/*` | | R14 | window | 3 |

**다시 쓰지 않는 테스트**: 패널 단위 테스트(`MockSession` 상대)는 그대로. 재작성 추정 약 1,300줄.

**R14**: `Session` 직접 vs `PathSession` 비교. 초과 시 bit-identical 개선 → 기록 후 사용자 보고.

**G2 통과 조건**: AC-50, AC-55, 재작성 AC-7, 20, 23 green. 상태 A: `|Δu| = 0`(bit). 상태 B′: 세기 rel L2 ≤ 1e-6. 상태 B: `[ac50].max_rel_l2_bridge`. `bench_realtime` 12/12 또는 기록된 완화. 프로세스의 `Scheduler`가 1개임을 시험으로 확인. 리뷰 승인.

---

### M3. 벤치 모델·3D 화면 완성 (wave B5, gate G3)

**계약 v1.18**.

| Lane | 소유 파일 | 테스트 | AC | 의존 | 병합 |
|------|-----------|--------|-----|------|------|
| undo-pose | `src/optray/bench/history.py`, `gui/bench/{pose_editor,bench_window}.py` | `tests/ac/test_ac47_pose_undo.py` | AC-47 | | 1 |
| project-io | `src/optray/bench/project_io.py` | `test_ac48_project_file.py` | AC-48 | | 1 |
| library | `src/optray/bench/library.py`, `gui/bench/library_panel.py` | `test_ac49_library.py` | AC-49 | project-io | 2 |
| breadboard | `src/optray/bench/{breadboard,assembly}.py`, `bench/parts/{post,cage}.py` | `test_ac52_snap_assembly.py` | AC-52 | | 1 |
| picking | `src/optray/gui/bench/view3d/{picking,view3d,gizmo,scene_build}.py`, `gui/bench/selection_link.py` | `test_ac54_picking.py` | AC-54 | undo-pose | 2 |

세부: 프로젝트 파일 JSON `.optbench`, `schema_version`, 절대 경로 + sha256, 없어진 파일 `(파일 없음)`, `*.bad` 보존(f503f3a 규칙). 라이브러리 `%LOCALAPPDATA%\optray\library\parts.json`. 실행 취소 200단계. 스냅은 `docs/.../scene/assembly.py`(171줄) 규칙을 다시 쓴다. 구멍 간격 25 mm, 25.4 mm. 케이지 30, 60 mm.

**G3 통과 조건**: AC-47, 48, 49, 52, 54 green. 저장 → 재열기 후 문서 `==`, 무늬 bit 동일. 리뷰 승인.

---

### M4. 고급 물리·분석 (wave B6, gate G4)

**계약 v1.19**. `Field` 불변(snapshot).

| Lane | 소유 파일 | 테스트 | AC | 의존 | 병합 |
|------|-----------|--------|-----|------|------|
| fresnel | `src/optray/physics/fresnel.py` | `tests/ac/test_ac40_fresnel.py` | AC-40 | | 1 |
| jones-ray | `src/optray/physics/jones.py`, `bench/parts/{waveplate,polarizer,pbs}.py` | `test_ac41_jones.py` | AC-41 | | 1 |
| analysis-spot | `src/optray/analysis/spot.py`, `analysis/bulk_f64.py` | `test_ac37_spot.py` | AC-37 | | 1 |
| analysis-wave | `src/optray/analysis/{psf_mtf,wavefront_zernike}.py` | `test_ac37_psf_mtf.py`, `test_ac37_wavefront.py` | AC-37 | | 1 |
| phys-wiring | `rays/precise.py`, `rays/tree.py`, `rays/fast/gpu.py`, `paths/phase.py`, `paths/extract.py`, `rays/fast/shaders/interact.wgsl`, `bench/surface_table.py`(M4 동안 소유) | `tests/unit/rays/test_phys_wiring.py` | | fresnel, jones-ray | 2 |
| analysis-irr | `src/optray/analysis/irradiance.py` | `test_ac37_irradiance.py` | AC-37 | analysis-spot | 2 |
| vector-field | `src/optray/physics/vector_field.py`, `coherence/{compose,fringe_job}.py`(M4 동안 소유) | `test_ac42_vector_field.py`, `test_ac43_scalar_unchanged.py` | AC-42, 43 | phys-wiring | 3 |
| scatter | `src/optray/physics/scatter.py`(CPU, GPU 공통 표본), `rays/fast/shaders/scatter.wgsl` | `test_ac44_scatter.py` | AC-44 | phys-wiring | 3 |
| stray | `src/optray/analysis/stray_rank.py` | `test_ac45_stray_ghost.py` | AC-45 | phys-wiring, fresnel | 3 |
| off-path | `src/optray/paths/off_path.py`, `paths/to_lens_system.py`(M4 동안 소유) | `test_ac63_off_path_clip.py` | AC-63 | phys-wiring | 3 |
| analysis-ui | `src/optray/gui/bench/{analysis_panel,bench_window}.py` | `tests/unit/gui/bench/test_analysis_panel.py` | | analysis-* | 4 |

**경로 밖 클리핑 모델링 (off-path, Q10)**: 주광선 서명에 없는 부품 Q의 범위가 팔 a의 빔과 겹치면(광선 팬 전력 ≥ 1 %), Q의 평면과 주광선 경로의 가장 가까운 위치를 찾아 그 자리에 `Aperture(obscuration=True)` 공기-공기 면을 합성 계에 끼운다. 파이프라인 iris 연산자가 잘라낸다. 불투명으로 다룬다(유리 부품의 굴절은 무시, 경고 유지). 비순차 팬과의 전력 합 일치를 시험한다.

**Fresnel 기본값**: 새 벤치 켬, 상태 A는 끔(AC-50). 파트별 토글. M1 픽스처는 끔 고정. README §7 수정(Q2).
**고스트**: 전력 ≥ `arm_power_min = 1e-3`만 결맞게 더하고 뺀 전력을 표시. 평판 분할기로 V 영향 ≤ 0.5 % 확인 후 고정.

**G4 통과 조건**: AC-37, 40~45, **AC-63** green(Q10을 사용자가 수용으로 바꾸면 제한 기록으로 대체). 물리 잠금, golden, snapshot의 `Field` 불변. AC-38을 벡터 장 켠 상태로 측정·기록(초과 시 보고). 리뷰 승인.

---

### M5. 외부 연동·최종 (waves B7–B8, gate G5)

**계약 v1.20**.

| Lane | 소유 파일 | 테스트 | AC | 의존 | 병합 |
|------|-----------|--------|-----|------|------|
| step-child | `src/optray/integrations/{step_child,step_cache,step_import}.py` | `tests/ac/test_ac57_step_import.py`, `test_ac57_step_perf.py` | AC-57 | | 1 |
| step-export | `src/optray/integrations/step_export.py` | `test_ac58_step_export.py` | AC-58 | step-child | 2 |
| mounts | `src/optray/gui/bench/view3d/{mount_mesh,table_shadow}.py`, `gui/bench/{mount_attach,bench_window}.py` | `test_ac53_mounts_table.py`, `test_ac53_mounts_perf.py` | AC-53 | step-child | 2 |
| mcp | `src/optray/integrations/mcp_server.py` | `test_ac59_mcp.py` | AC-59 | | 1 |
| bom | `src/optray/integrations/bom_csv.py` | `test_ac60_bom.py` | AC-60 | | 1 |
| codev | `src/optray/integrations/codev_seq.py`, `tests/data/codev/synthetic_*.seq` | `test_ac61_codev.py` | AC-61 (부분) | | 1 |
| docs | `README.md`, `AGENTS.md` (통합 lane) | `tests/ac/test_readme_status.py` | AC-30(README) | 전부 | 3 |

세부: STEP은 handoff의 `io/step_reader.py`(765줄), `app/mesh_child.py`(166), `app/background_import.py`(536), `geometry/mesh_body.py`(134) 참조, 복사 금지. 캐시 `%LOCALAPPDATA%\optray\mesh_cache`. MCP는 표준 입출력만, 도구 `new_bench`, `add_part`, `set_pose`, `list_paths`, `run_fringe`, `get_result`, 호출자 경로만. CODE V는 `LEN`, `S`, `STO`, `DIM`, `WL`, `EPD`, `CIR`, `ASP`, `K`, `A~D`, 유리.

**G5 통과 조건**:
1. AC-53, 57~61 green(AC-61은 표본 없으면 미검증 고정). `pending_acs = []`, AC-21, wip·skip·xfail 0.
2. `verification_status.toml` 보고: `nvidia`, `amd`, `codev`, `step_real_mount`. 앱 표시는 M1(bench-panels, AC-30), **README 표시는 G5 docs lane**(별도 시험). 경로 밖 클리핑 결과(Q10)와 cyl45 결정(Q12) 기록.
3. 최종 drain, 물리 잠금, golden.
4. 리뷰 5명(광선, 파동, GUI, 보안, 계획 감사) + verifier. 태그 `v2.0`(미검증 항목은 태그 메시지에 명시).

---

### 5.1 파일 소유권 (wave별, 겹침 금지)

| 공유 파일 | B0 | B1–B3 | B4 | B5 | B6 | B7–B8 |
|-----------|-----|-------|-----|-----|-----|-------|
| `pyproject.toml`, `uv.lock`, `tests/conftest.py`, `__init__.py`, `README.md` | 통합 | 통합 | 통합 | 통합 | 통합 | 통합(docs) |
| `tests/data/ac_constants.toml`, `src/optray/contracts/*`, `tests/contracts/api_snapshot.json` | lead | lead | lead | lead | lead | lead |
| `tests/ac/test_ac21_coverage.py`, `test_import_isolation.py`, `test_no_folder_scan.py`, `tests/_infra/locks.py` | p0-infra | infra | 통합 | 통합 | 통합 | 통합 |
| `tests/unit/infra/test_physics_lock.py`, `physics_lock_*.json`, `scripts/{make_v11_golden,make_physics_lock,check_wave_diff}.py`, `bench_p0/run_all.py` | p0-infra | 통합 | 통합 | 통합 | 통합 | 통합 |
| `tests/integration/test_bench_michelson_end_to_end.py` | | e2e | 통합 | 통합 | 통합 | 통합 |
| `tests/data/bench_scenes.py`(장면 정의) | p0-infra | infra | 통합 | 통합 | 통합 | 통합 |
| `gui/bench/bench_window.py` | | bench-panels | window | undo-pose | analysis-ui | mounts |
| `gui/bench/view3d/{view3d,gizmo,scene_build}.py` | | view3d | | picking | | mounts |
| `rays/fast/gpu.py`, `paths/extract.py` | | fast / extract | | | phys-wiring | |
| `coherence/fringe_job.py` | | coh-job | | | vector-field | |
| `paths/to_lens_system.py` | | bridge | | | off-path | |
| `.gitignore`, `tests/integration/test_v11_golden.py` | p0-infra | 통합 | 통합 | 통합 | 통합 | 통합 |
| `scripts/make_gpu_reference.py`, `tests/data/gpu_reference.npz` | p0-wgsl | 읽기 전용(변경은 통합) | 통합 | 통합 | 통합 | 통합 |
| `gui/bench/verification_status.py` | | bench-panels | 통합 | 통합 | 통합 | 통합 |
| `rays/precise.py`, `rays/tree.py`, `bench/surface_table.py` | | precise / model | | | phys-wiring | |
| `paths/phase.py`, `rays/fast/shaders/interact.wgsl` | | bridge / fast | | | phys-wiring | |
| `coherence/compose.py` | | coh-compose | | | vector-field | |
| `gui/app.py` | | bench-panels | window | | | |
| `gui/status_panel.py` | | bench-panels | | | | |
| `engine/bench_service.py` | | coh-job | path-session | | | |
| `engine/session.py` | | | path-session | | | |
| `optics/paraxial_element.py`, `wave/pipeline.py`, `sources/gsm_pipeline.py` | | paraxial-offaxis, bridge | | | | |

한 파일은 wave마다 한 lane만 편집한다. `git diff --name-only`로 통합 때 검사한다.

### 5.2 상대 규모와 lane 수

달력 날짜는 넣지 않는다. 전체 = 100. 새 `src` 줄 수는 추정이다.

| 단계 | 상대 규모 | 새 src 줄(추정) | 작성 lane | 검토 + 검증 + 통합 | 주요 불확실성 |
|------|-----------|----------------|-----------|-------------------|---------------|
| P0 | 9 | 2,000 (`scripts/`) | 8 | 2 + 1 + 1 | 이 단계가 줄임 |
| M1 | 30 | 8,000 | 25 + canary 4 | 3 + 2 + 1 | E1, E2, E4 |
| M2 | 8 | 1,000 | 5 | 2 + 1 + 1 | R14 |
| M3 | 11 | 3,000 | 5 | 2 + 1 + 1 | 스냅 세부 |
| M4 | 24 | 6,500 | 11 | 3 + 2 + 1 | 벡터 비용, 분석 범위 |
| M5 | 18 | 4,000 | 7 | 5 + 1 + 1 | 실물 STEP, CODE V |

`scripts/`를 뺀 합계 약 22,500줄로 v1.1 `src` 24,599줄에 가깝다(spec L155).

### 5.3 병렬 실행표 (사용자 요청: sub-agent 최대 병렬)

한도: `scripts/team/scheduler.toml`의 author 24, reviewer + verifier 8, **pytest 6 슬롯**, `gpu.lock` 직렬, perf 배타. lane은 worktree에서 자기 파일만 고치므로 병합 순위가 같으면 동시에 돈다. 시험 우선 AC lane은 계약 뒤 바로 시작하고 구현이 병합되면 초록으로 만든다.

| Wave | 최대 폭(작성) | 임계 경로(순위 수) | 이전 | 같은 시간에 함께 도는 sub-agent lane |
|------|---------------|-------------------|------|--------------------------------------|
| B0 | 4 | 3: p0-infra → p0-bridge → p0-samples | 3 | 순위 2: p0-bridge, p0-nonseq, p0-wgsl, p0-step. 순위 3: p0-view, p0-samples, p0-vector. 시간 측정은 배타 |
| B1 | 4 | 1 | | canary 4개 |
| B2 | **순위 1: 6 + 시험 우선 AC 8 = 14**, 순위 2: 3 + 시험 우선 8, 순위 3: 4 + 8, 순위 4: 13 | **5**: model → bridge → coh-job → bench-panels → ac-perf (rays-prim → precise → extract → ac-ray도 4) | 8 | 순위 1: infra, model, rays-prim, paraxial-offaxis, coh-sampling, coh-compose + ac-31~36, ac-ray(작성), ac-62. GPU lane(fast, view3d, gpu-script, ac-perf)은 시험만 `gpu.lock` 직렬 |
| B3 | 6 | 1 | | 리뷰 3, verifier 2, 통합 1 |
| B4 | 2, 순위 2: 1, 순위 3: 2 | 3: path-session → window → gui-ac | 3 | 순위 1: path-session, lens-parts |
| B5 | 3 | 2 | 2 | 순위 1: undo-pose, project-io, breadboard. 순위 2: library, picking |
| B6 | **4 → 6** | **4**: fresnel → phys-wiring → vector-field 등 → analysis-ui | 5 | 순위 1: fresnel, jones-ray, analysis-spot, analysis-wave. 순위 3: vector-field, scatter, stray, off-path |
| B7–B8 | 4, 2, 1 + 리뷰 5 | 3 | 3 | 순위 1: step-child, mcp, bom, codev. 순위 2: step-export, mounts. 순위 3: docs. B8: 리뷰 5(광선, 파동, GUI, 보안, 계획 감사) + verifier + drain |

**실행 규칙**: wave가 끝나기 전에도 다음 순위 lane을 시작한다(gate 꼬리 겹침, 메모리 규칙). 작성 lane은 pytest 슬롯을 기다리며 대부분 시간을 슬롯 밖에서 쓴다. 정지 감시는 기존 방식(`project-lane-stall-check`). 합계 정의 lane: B0 8, B1 4, B2 25, B3 6, B4 5, B5 5, B6 11, B7 7, B8 7 = 78.

---

## 6. 해석 기준식 (가정 포함)

단위는 해당 `[acNN]` 표에 넣는다. 수치 예는 2026-11-04 번들 유리 DB로 계산했다.

### 6.1 무늬 간격 (AC-31)
두 평면파, 검출면 법선과의 각 θ₁, θ₂(같은 면): `Λ = λ/(n·|sin θ₁ − sin θ₂|)`. 대칭이면 `λ/(2n sin(θ/2))`(spec 기준식). 거울 기울기 α: θ = 2α, 대칭이면 `λ/(2 sin α)`. **MZ는 45° 거울을 z축(MZ 평면 법선)으로 기울인다**(α = 1 mrad, 0.6328 µm: Λ = 316.4 µm. 면내 축이면 447.5 µm, F40). 가정: 평면파(zR ≫ 경로). 비대칭은 일반식. 측정: ≥ 5무늬면 2-D FFT 최대 보간(≥ 4 px/무늬), 그보다 적으면 복조 위상의 선형 맞춤.

### 6.2 가시도 (AC-32)
`I = I₁ + I₂ + 2√(I₁I₂)|γ| cos φ`, `V = 2√(I₁I₂)/(I₁+I₂)·|γ|`. 50:50 Michelson은 R ≠ T여도 양 팔이 R·T. MZ(R₁ = 0.8, R₂ = 0.5), D1: 팔 A(BS1 T, BS2 R) I_A = 0.1, 팔 B(BS1 R, BS2 T) I_B = 0.4, V = 0.8. 어긋난 빔은 해석 Gaussian I₁, I₂로 지역 값. 측정: 복소 복조, 최대·최소 차 사용 금지. **팔 방향이 같은 장면(S-S, S-TS, S-L, Michelson + LA1131)은 무늬가 없으므로** `FringeResult.mutual`로 `V = 2|⟨U_aU_b*⟩|/(⟨|U_a|²⟩+⟨|U_b|²⟩)`를 구하고 4-step 위상(π/2 단계)으로 한 번 교차 확인한다.

### 6.3 시간 결맞음 (AC-33)
σ = 1/λ. `γ(Δ) = ∫S(σ) exp(i2πσΔ) dσ`. 파수 Gaussian이면 `|γ| = exp[−(πΔσΔ)²/(4 ln 2)]`, **`Δ_FWHM = (4 ln 2/π)/Δσ ≈ 0.8825 λ₀²/Δλ`**. 530/30 nm: **8.264 µm**.
- 입력은 파장 Gaussian(`source_imaging_types.py:44`). 차이는 (Δλ/λ)² 차수(0.3 %). **AC 기준은 실제 스펙트럼의 조밀 수치 FT**, 닫힌식은 교차 확인. **Gaussian 전용**(F33): 다른 형태는 이 절이 적용되지 않는다.
- 구적: §3.3 사다리꼴. 확인 범위 F17.
- **프레임**: M1을 기울여 α ∈ {0, 0.25, 0.5, 1, 2} mrad(검출면을 기울이는 것이 아니다. 검출면 기울임은 OPD를 주지 않는다). ±6 mm에서 D_max 0, 3, 6, 12, 24 µm. 이전 규칙은 3~8 µm에서 실패.
- **추정기**: 프레임마다 **픽셀별 V vs 조밀 FT**(§6.4 허용). FWHM은 보조(F33: alias N = 12에서 FWHM 오차 0, V 오차 0.706). α = 0.25는 반값이 8.26 mm로 ±6 mm 밖이므로(가장자리 |γ| 0.694) 픽셀 비교만.
- 원거리 {5, 10, 50, 100}×Δ_FWHM는 결맞음 창이 처리하므로 **창의 시험**이다(V ≤ 0.02). **표본의 시험은 창 걸침 프레임**: 중심 OPD 66 µm, ±24 µm, V ≤ 0.02. **음성 대조 2개**: 같은 프레임에 고정 N = 21이면 49 µm에서 V ≥ 0.9(F17a). D_max를 프레임 중심값만으로 잡은 심은 결함이 픽셀별 비교에서 잡히는지(F33).
- 금지 구적의 수치(F7, F15)는 기록으로 남긴다.

### 6.4 공간 결맞음 (AC-34)
직사각형 발광면 (a_x, a_y), 단색, 앞 초점면 f, 이상 렌즈 평행광화, MZ 전단 (d_x, d_y):
`|γ(d)| = |sinc(a_x d_x/(λf))·sinc(a_y d_y/(λf))|`.
- §6.4a 구성: MZ `BS1(0,0), M_A(L,0), M_B(0,L), BS2(L,L)`에서 M_A를 +x로 d 옮기면 팔 A는 측면 d, OPD d. 수치 기준: `V_ref = |(1/a)∫exp(i·k·d·(cos α + sin α)) dx_e|`, `α = x_e/f`. 가정 `k·d·α²_max/2 ≪ 1`(λ 0.53 µm, d 0.5 mm, α 1e-3: 3e-3 rad).
- 허용치: `|V − V_ref| ≤ 0.02·max(V_ref, 0.2)`. sinc 영점 근처 정의(Q1).
- 규칙: §3.3. 확인 범위 F29, F31. M = 15는 u ≤ 0.69 전용이고 그 위는 18√u가 지배한다.
- **곡선 시험**: u ∈ [0, 5.5] 격자(a = 0.2 mm, 필요 시 1 mm). **원거리 시험**: 반정수 u ∈ {2.5, 5.5, 10.5, 30.5, 41.5}에서 |sinc|(0.1273, 0.0579, 0.0303, 0.0104, 0.0077)와 §6.4 허용치로 비교. **짝수 OPD 사례**: §7 S-EV, a = 2 mm, f = 50 mm, OPD 1.2 mm에서 V 0.6854(F30).
- **V 두 가지 (F41)**: 기준식은 발광점 가중이 균일하다고 가정하므로 **VCZ 시험은 면적 V**로 한다. `V_area = |∫ Σ_e w_e U_aU_b* dA| / (½∫ Σ_e w_e(|U_a|²+|U_b|²) dA) / O(d)`, `O(d) = exp(−d²/(2w²))`는 빔 전단의 겹침 인자. 검출면은 `S/2 + 3w + |d|` 이상을 덮는다. **그러나 면적 V만으로는 화면 값을 시험하지 못한다**(빔 이동이 없는 결함, M = 3 결함이 통과, F41). 그래서 함께 시험한다.
  - **픽셀 V**: 조밀 픽셀 기준 `V_ref(P) = |Σ_e g_e(P) e^{iφ_e}| / Σ_e g_e(P)`, g_e는 **실제 빔 중심** `c_e = x_e(1 − L/f)`를 쓴다(`sources/led.py:49-52`). 세기 ≥ 최대의 10 %인 픽셀에서 §6.4 허용(E2가 안전을 보이면 문턱을 낮춘다).
  - **세기**: 조밀 발광점 합 대비 rel L2 ≤ 5e-3. u = 0, S/w ≥ 2인 균형 장면(S-W)에서는 빔 이동 규칙만이 M을 정한다.
  - **음성 대조**: 빔 이동을 끈 심은 결함, M = 3이 위 시험에 걸려야 한다. 정수 u는 sinc와 Dirichlet이 모두 0이라 아무것도 검출하지 못하고, `V ≤ 0.02`는 u ≈ 16 전에는 맞는 코드를 탈락시키므로 쓰지 않는다. 고정 M으로 `u = M`에서 V = 1이 나오는 회귀 시험은 유지(음성 대조).
- 격자 주의: 입력 기울기 `k·α_max·dx ≤ π/2`. a = 1 mm, f = 100 mm(α 5e-3), λ 0.53 µm이면 dx ≤ 26 µm, ±6 mm 창에 512².

### 6.4b 시간 + 공간 (S-TS, AC-33/34/38)
**구성(F23)**: S-MZ는 xy 평면, 소스 +x. 양 팔에 같은 U자 우회(트롬본): A 팔(M_A 뒤 +y 구간) `Ta1(100,35,0), Ta2(100,35,30), Ta3(100,65,30), Ta4(100,65,0)`, B 팔(M_B 뒤 +x 구간) `Tb1(35,100,0), Tb2(35,100,30), Tb3(65,100,30), Tb4(65,100,0)`. **이동 축 +z**: Tb2·Tb3만 함께 Δ_t 옮기면 OPD +2Δ_t, 전단 0(F40 확인). T2·T3의 법선이 이동 축과 45°라 경로만 변한다. 유리판은 분산 때문에 쓰지 않는다. M_A 이동이 전단 d와 OPD d를 주므로 `Δ = d − 2Δ_t`로 독립 스캔한다.
서명(AC-24): `(BS1:T, M_A:R, Ta1:R, Ta2:R, Ta3:R, Ta4:R, BS2:R, D1)`, `(BS1:R, M_B:R, Tb1:R, Tb2:R, Tb3:R, Tb4:R, BS2:T, D1)`.

**기준값은 조밀 적분만**(측정은 면적 적분 V, §6.4): `V(Δ, d) = |∫S_λ(λ) (1/a)∫exp(i2π(Δ cos α + d sin α)/λ) dx_e dλ|`, `α = x_e/f`. a = 0.2 mm, f = 100 mm, 530/30 nm(파장 Gaussian):

| 전단 d (µm) | u(σ₀) | Δ = 0 | 2 µm | 4 µm | 8 µm | 16 µm |
|-------------|-------|-------|------|------|------|-------|
| 0 | 0 | 1.0000 | 0.8496 | 0.5222 | 0.0769 | 0.0001 |
| 66 | 0.249 | 0.9009 | 0.7655 | 0.4707 | 0.0694 | 0.0001 |
| 133 | 0.502 | 0.6338 | 0.5388 | 0.3319 | 0.0493 | 0.0000 |
| 265 | 1.000 | 0.0000 | 0.0116 | 0.0143 | 0.0042 | 0.0000 |
| 400 | 1.509 | 0.2094 | 0.1784 | 0.1105 | 0.0168 | 0.0000 |
| 663 | 2.502 | 0.1250 | 0.1069 | 0.0669 | 0.0105 | 0.0000 |
| 1391 | 5.249 | 0.0395 | 0.0350 | 0.0241 | 0.0051 | 0.0000 |

규칙 표본 대조(§3.3의 `⌈18√u⌉`, u는 λ_min 기준, M은 x × y, 오차는 M_x의 1차원 적분): (d, Δ) = (0, 4): M 5 × 5, N 13, 오차 0.00000. (133, 4): M 15 × 5, N 13, 0.00061. (400, 4): M 24 × 5, N 13, 0.00072. (1391, 0): M 44 × 5, N 12, 0.00096. 모두 §6.4 허용치 안. 이전 M 17, 32(0.00144, 0.00184)는 폐기된 `⌈13√u⌉`, (0, 4)의 M 15는 옛 하한 값이다 (P0: `p0-v-space.md`, `p0-v-space_sts.py rule`, E2.core). 이전 표(0.0744 등)는 파수 Gaussian 근사였다. 이 표도 시험에 넣지 않고 조밀 적분으로 계산한다.

### 6.5 유리 분산 (AC-35)
두께 L, 수직 입사, 단일 통과(Michelson은 L → 2L). `Δ_peak = (n_g − 1)L`, `n_g = n − λ dn/dλ`. `β = 2πLλ³ d²n/dλ²`, `s = Δσ/(2√(2 ln 2))`. `W/W₀ = √(1 + (βs²)²)`, `V_peak = (1 + (βs²)²)^(−1/4)`. 가정: 3차 무시. AC 기준은 Sellmeier 조밀 FT. N-BK7 530 nm: n = 1.519584, n_g = 1.54926, d²n/dλ² = 0.3075 µm⁻².

| L (mm) | Δ_peak (µm, 닫힌식 / 조밀 FT) | βs² | W/W₀ | V_peak | 군지연 전체 폭 (µm, ±4.5 s, 조밀) |
|--------|-------------|-----|------|--------|-------------------------|
| 1 | 549.3 / 549.393 | 0.592 | 1.162 | 0.928 | 18.7 |
| 2 | 1098.5 / 1098.563 | 1.183 | 1.549 | 0.803 | 37.5 |
| 5 | 2746.3 / 2745.811 | 2.958 | 3.123 | 0.566 | 93.6 |
| 10 | 5492.6 / 5491.369 | 5.917 | 6.000 | 0.408 | 187.3 |

Δ_peak 닫힌식 − 조밀 FT는 −0.09, −0.06, +0.49, +1.23 µm다. L = 10의 +1.23 µm는 절대 허용 1.0 µm(아래)보다 크므로 봉우리 기준은 조밀 FT뿐이다. W/W₀, V_peak 열은 조밀 FT와 ≤ 0.4 % 차이다(조밀: 1.164, 1.549, 3.111, 5.976과 0.9269, 0.8036, 0.5669, 0.4091). 군지연은 **전체 폭**이고 이전 값 18, 36.5, 91, 182.4는 2.6~3.9 % 낮았다(L = 10은 1차 띠폭으로 187.1). 창에 쓰는 한쪽 값은 L = 1 mm 10.06, 2 mm 20.13, 5 mm 50.32, 10 mm 100.63 µm다(50 mm 501.4는 P0 결과에 없는 F32 값). L은 §7 S-D에서 유효 왕복 길이다 (P0: E2.S-D, `p0-v-time.md` #25~27, R8).
**약점(Q8)**: ±2 %는 L = 2 mm에서 ±22 µm, 곧 Δ_FWHM의 2.7배라 n_g − 1이 +1.5 % 틀려도 통과한다(F33 계열). 그래서 **절대 봉우리 허용 `[ac35].tol_abs_peak_um = 1.0`**(Δ_FWHM/8)을 추가한다. spec 허용치 ±2 %는 그대로다. 폭·V_peak는 ±2 %로 더 강하다. 표본 시험: 스캔점별 D_max(F17: L = 10 mm에서 낮춰 잡으면 오차 0.199), 유리 포함 창 걸침 프레임에서 V ≤ 0.02, **L = 10 mm, 봉우리에서 −213 µm 근처 프레임**(L = 1, 2로는 상한 결함이 안 보임), 가짜 봉우리 없음(F15).

### 6.6 Fresnel (AC-40)
`r_s = (n₁cosθᵢ − n₂cosθₜ)/(n₁cosθᵢ + n₂cosθₜ)`, `r_p = (n₂cosθᵢ − n₁cosθₜ)/(n₂cosθᵢ + n₁cosθₜ)`, `t_s = 2n₁cosθᵢ/(n₁cosθᵢ + n₂cosθₜ)`, `t_p = 2n₁cosθᵢ/(n₂cosθᵢ + n₁cosθₜ)`. `T = (n₂cosθₜ/n₁cosθᵢ)|t|²`. 수직 R, N-BK7 587.56 nm, n = 1.5168: 0.042165. Brewster `tan θ_B = n₂/n₁` = 56.60°, `R_p < 1e-12`.

### 6.7 Jones (AC-41)
D18 규약. 파장판 `J = R(φ) diag(1, e^{−iδ}) R(−φ)`. HWP: ψ → 2φ − ψ. QWP(φ = 45°), x 입력: S₃ = ±1. 편광기 Malus `I = I₀cos²θ`. PBS `I_t = cos²θ`, `I_r = sin²θ`. 기준 ±1e-12.

### 6.8 벡터 장 (AC-42)
§3.5 범위 안에서. 직교 V ≤ 1e-3. 상대각 Δψ에서 V = |cos Δψ|×§6.2(±2 %).

### 6.9 산란 (AC-44)
Lambertian: `cos²θ ~ U(0,1)`, `E[cos θ] = 2/3`, N = 1e6, KS p > 0.01. Gaussian: `tan θ_x ~ N(0, σ²)`, 폭 ±1 %. 시드 고정, CPU·GPU 각각.

### 6.10 평행 평판 고스트 (AC-45)
수직 입사, R = 0.042165, 비간섭.

| 순위 | 경로 | 세기 | 값 |
|------|------|------|-----|
| 1 | 투과 주경로 | (1−R)² | 0.91745 |
| 2 | 앞면 반사 | R | 0.042165 |
| 3 | 뒷면 반사 | (1−R)²R | 0.038684 |
| 4 | 투과 고스트 | (1−R)²R² | 0.0016311 |
| 5 | 반사 고스트 | (1−R)²R³ | 6.877e-5 |

급수 합 `T_tot = (1−R)/(1+R)`, `R_tot = 2R/(1+R)`. 순위 일치 + 세기 ±2 %.

### 6.11 빔 분할 (AC-39)
`r = i√R`, `t = √T`. Michelson 입력 포트 `(T − R)`, 검출 포트 `2i√(RT)`, 합 전력 1. 광선 ±1e-12, 파동 ±1 %.

### 6.12 분석 (AC-37)
| 항목 | 기준(같은 tracer가 아닌 독립 식) |
|------|-----------------------------------|
| Spot | 구면 거울 R, 평행광 높이 h, sinθ = h/R, 근축 초점면: `y = R sinθ + R(½ − cosθ) tan 2θ`. R = 200, a = 20 mm, 균일 동공: **max 0.10230 mm, RMS 0.05092 mm**, ±2 %. 포물 PARAXIAL 렌즈 평행광 ≤ 1e-9 mm |
| PSF | `[ac09.paraxial].r1_um` ±2 %, `[ac09.physics].r1_um` ±3 % |
| MTF | 회절 한계 `T(ν̂) = (2/π)(acos ν̂ − ν̂√(1−ν̂²))`: **0.25 fc 0.6850, 0.5 fc 0.3910, 0.75 fc 0.1443**, ±0.02 (`[ac15.incoherent].tol_abs_tcc`). 차단 ±5 % |
| OPD·Zernike | 초점 이동 δ: `W₀₂₀ = δ·NA²/2`, Noll Z₄ RMS = `W₀₂₀/(2√3)` ±2 %. `[ac09.physics].wavefront_rms_waves` 일치 |
| 조도 | 전력 ±1 %, Gaussian 폭 ±2 % |
| 미광 순위 | §6.10 |

---

## 7. 추적표와 합격 조건

**기준 장면** (`tests/data/bench_scenes.py`, P0는 순수 데이터). 모두 Fresnel 끔. 반경은 빔이 잘리지 않게 `≥ 5w`, 45° 면은 ×√2 + 이동량. 검출면은 ±3w 이상. 좌표 단위 mm.

**S-Mich**: 소스 +z, BS(0,0,0) 45°(법선 (0,−1,1)/√2), M1(0,100,0) 법선 −y, M2(0,0,100) 법선 −z, 검출면 D(0,−50,0) 법선 +y. 레이저 waist (0,0,−50).
**S-MZ**: 소스 +x, 레이저 waist (−50,0,0). `BS1(0,0,0), M_A(L,0,0), M_B(0,L,0), BS2(L,L,0)`, 법선 45°(xy 평면), L = 100. 출력: D1(L+50, L, 0) 법선 −x, D2(L, L+50, 0) 법선 −y. 기울임은 z축.
**광대역·LED 공통 시준기**: 발광면 → 이상 렌즈 f = 100(반경 ≥ 5w), 발광면과 렌즈 간격 f, 렌즈는 소스 앞 50 mm(S-Mich: 발광면 (0,0,−150), 렌즈 (0,0,−50)).

| 장면 | 구성 | 광원 | 부품 반경 | 검출면 | 검출 격자 | 필드 격자 | V 측정 |
|------|------|------|-----------|--------|-----------|-----------|--------|
| **S-Mich-L** α = 0.1 | S-Mich, M1 기움 | 0.6328 µm, w0 8 mm | BS 57, M 40 | ±24 | 256² | 256² | 복조 |
| S-Mich-L α = 0.25 | | w0 3.2 mm | BS 23, M 16 | ±10 | 256² | 256² | 복조 |
| S-Mich-L α = 0.5, 1, 2 | | w0 2 mm | BS 15, M 10 | ±6 | 512² (Λ 158 µm에 4 px) | 256² | 복조 |
| **S-MZ-L** α 동일 | S-MZ, M_B z축 기움. R₁·R₂ 변형은 AC-32 | S-Mich-L과 같음 | BS, M: 15(α ≥ 0.5) | ±6 | 512² | 256² | 복조 |
| **S-T** | S-Mich + 시준기, M1 기움 α | 530/30 nm, 점, Gaussian θ = 0.02 rad(w 2 mm) | BS 15, M 10, 렌즈 10 | ±6 | 512² | 256² | 복조, 픽셀별 |
| **S-S** | S-MZ + 시준기, M_A +x로 d | 0.2 × 0.2 mm(원거리 1 × 1), 0.53 µm, w 2 mm | M, BS 19, 렌즈 19 | ±8(원거리 ±9.5, §6.4 덮개) | 256² | 256², 원거리 512² | 면적 V, 픽셀 V, 세기 |
| **S-D** | S-T + N-BK7 판: M2 팔 (0,0,50), 법선 z, 판 두께 L/2(왕복 L), L = 1, 2, 5, 10. M1을 Δ_peak/2 옮겨 균형 | S-T | S-T + 판 12.7 | ±6 | 512² | 256² | 복조, 픽셀별 |
| **S-L** | S-MZ L = 250. A 팔 M_A 뒤 +y 구간에 LA1131 2장 4f(볼록면 마주봄, 간격 2·EFL 보정), B 팔 공기. 필요 시 M_B 기움 | 0.6328 µm, w0 1 mm | 렌즈 12.7, M, BS 8 | ±3 | 256² | 512² | `mutual` |
| **S-L-AL** | S-L, L = 500, AL100200G 2장 4f. **볼록면이 평행광 쪽(평면끼리 마주봄, 설계 방향)**. 볼록면 마주봄은 V ≈ 0.81, 1.9 px/무늬, r/w 4.68이라 비게이트 스트레스로만 | w0 5 mm | 렌즈 자체, M, BS 36 | ±15 | 256² | 512² | `mutual` |
| **S-ML** | S-Mich, M1 팔에 LA1131(볼록면 BS 쪽, (0,50,0)), M1을 그 파장의 초점(BFL, 0.6328 µm에서 46.467 mm. 46.3은 587.6 nm 공칭)에 두어 왕복 | 0.6328 µm, w0 1 mm | BS 8, M 8, 렌즈 12.7 | ±3 | 256² | 512² | `mutual` |
| **S-L-B** | S-L + 시준기 + **B 팔 트롬본 Δ_t = 2.933 mm**(군 OPD 5.866 mm 상쇄, F40), 양 팔 고정 트롬본 H = 30(§6.4b와 같은 형태, L = 250에 맞춰 좌표 이동) | 530/30 nm, 점, w 1 mm | 렌즈 12.7, M·T·BS 8 | ±3 | 256² | 512² | `mutual` |
| **S-TS** | §6.4b 트롬본 MZ + 시준기 | 0.2 × 0.2 mm, 530/30 nm, w 2 mm | M, T, BS 17, 렌즈 17 | ±8(§6.4 덮개) | 256² | 256² | 면적 적분 `mutual`, 4-step |
| **S-EV** (짝수 OPD, F30) | S-Mich + 시준기 f = 50(발광면 (0,0,−100), 렌즈 (0,0,−50)), **M1을 +y로 0.6 mm**(OPD 1.2 mm, 전단 없음) | 2 × 0.01 mm(긴 축 x), 0.53 µm, Gaussian θ = 0.04 rad(w 2 mm) | BS 18, M 12, 렌즈 12 | ±13(S = 10 mm, `c_e = x_e(1 − L/f)`, L = 300) | 256² | **2048²**(§6.4 입력 기울기 규칙: 256²는 k·α·dx = 11.1 rad. 이동한 빔까지 담는 창 ±10 mm에서는 2048²도 2.32 rad, N ≥ 3027이라 replay로 불가). 저기울기 변형 **S-EV′**(a = 1 mm, f = 100, w = 0.4 mm, S = 2 mm, OPD 19.2 mm, 같은 위상·S/w, 256². 기준 V: 이동 포함 Gaussian 0.681, 위상만 0.6854) | 면적 V 0.6854, 픽셀 V(중심 0.9875, 세기 가중 평균 0.888), 세기 |
| **S-W** (균형, 빔 이동만) | S-EV에서 M1 오프셋 0(OPD 0, u = 0) | S-EV | S-EV | ±13(S/w = 5) | 256² | **2048²**, 저기울기 변형 **S-W′**(S-EV′에서 OPD 0, 256²) | 세기: 규칙 M = 15, rel L2 ≤ 5e-3. 음성 대조 M = 3: 0.27 |
| **S-LI** (LED 결상 + 균형 Michelson) | S-Mich(M1 = M2 = 100), 발광면 (0,0,−150), **공통 이상 렌즈 f = 200을 (0,−50,0)**, 검출면 (0,−450,0)(1:1 결상, 경로 400 + 400 mm) | 0.1 × 0.1 mm, 0.53 µm, Gaussian θ = 0.01 rad(렌즈에서 w 4 mm), 점 상 크기 w_local = 16.9 µm, S/w = 5.9 | BS 27(되돌아올 때 w = 3.5 mm), M 15, 렌즈 20 | ±0.15 | 256²(1.17 µm, 점 상에 14 px) | 256² | 세기 비교. 규칙 M = 18 × 18. **기준: 브루트포스 M = 36 × 36(규칙의 2배)**, 교차 확인 해석식 `rect ⊗ exp(−2r²/w_local²)` |

| AC | spec 항목 | 단계 | 테스트 | 장면과 합격 조건 |
|----|-----------|------|--------|------------------|
| AC-24 | 경로 자동 발견 | M1 | `test_ac24_path_discovery.py` | S-Mich: 검출면 도달 서명이 **정확히** `(BS:R, M1:R, BS:T, D)`, `(BS:T, M2:R, BS:R, D)`. S-MZ D1: `(BS1:T, M_A:R, BS2:R, D1)`, `(BS1:R, M_B:R, BS2:T, D1)`, D2도 동일 형식. S-TS: §6.4b 서명. "경로" = 검출면 도달, 전력 ≥ `[ac24].path_power_min = 1e-3` × 최대. 부품 순서를 뒤섞어도 같은 집합 |
| AC-25 | 비순차 f64 = `trace` | M1 | `test_ac25_nonseq_vs_seq.py` | 21개 사본, 순차 등가 광선. 위치·방향·OPL ≤ `[ac25]`(목표 1e-9 mm, P0) |
| AC-26 | f32–f64 상한 | M1 | `test_ac26_f32_f64.py` | 기준 장면 같은 광선. 위치 max ≤ `[ac26].max_pos_mm`, OPL RMS ≤ `max_opl_rms_waves`(시드 0.005), max ≤ `max_opl_waves`(시드 0.019), 서명 일치 ≥ 99.9 % |
| AC-27 | WGSL sag | M1 | `test_ac27_wgsl_sag.py` | 4종 각 10만 점, ±500 mm 포함. z ≤ 1e-4 mm, 기울기 ≤ 1e-4 |
| AC-28 | 끌기 60 fps | M1 | `test_ac28_drag_fps.py` (`perf`) | `[ac28]` 장면, 200프레임, p95 ≤ 16.7 ms, 실제 GPU 시간 |
| AC-29 | CPU f64 대체 | M1 | `test_ac29_cpu_fallback.py` | `shader-f64` 없는 adapter 주입, 자기 검사 실패 주입 각각: backend = `cpu`, 상태 문자열 일치, 결과 = CPU f64 bit 동일 |
| AC-30 | GPU 스크립트 | M1 | `test_ac30_gpu_script.py`, `test_ac30_app_status.py`(앱), G5에 `test_readme_status.py`(README) | `verify_gpu.py --json` 이 PC에서 종료 0, 스키마(adapter, features, f32/f64 오차, 시간), 기준값 안. `nvidia`, `amd` = "미검증"이 앱에 표시(G1), README(G5) |
| AC-31 | 간격 ±1 % | M1 | `test_ac31_fringe_spacing.py` | S-Mich, S-MZ, α ∈ {0.1, 0.5, 1, 2} mrad, §6.1 |
| AC-32 | V ±2 % | M1 | `test_ac32_visibility.py` | S-Mich V = 1, S-MZ(R₁ 0.8, R₂ 0.5) V = 0.8, 평균 V ±2 %, 복조 |
| AC-33 | 포락선 폭 ±2 % | M1 | `test_ac33_temporal.py` | S-T. **측정**: (i) M1을 기울인(§6.3) **α ∈ {0, 0.25, 0.5, 1, 2} mrad** 프레임(0은 OPD 스캔과 합쳐서), (ii) 거울 OPD 스캔 41점. FWHM ±2 % vs 조밀 FT. **프레임마다 픽셀별 V vs 조밀 FT**, 프레임별 D_max. 원거리 {5, 10, 50, 100}×Δ_FWHM V ≤ 0.02. **창 걸침 프레임**(66 ±24 µm) V ≤ 0.02. **음성 대조**: 고정 N = 21 → OPD 49 µm 픽셀에서 |γ| ≥ 0.9(측정 |γ| 1.000, 참값 0. 그 픽셀의 V는 두 빔이 어긋나 0.51이고 프레임 중심을 49 µm에 두면 V 0.995, P0: E2.S-T, `p0-v-time.md` #12), 프레임 중심 D_max 심은 결함 검출 |
| AC-34 | VCZ ±2 % | M1 | `test_ac34_spatial.py` | S-S, §6.4 허용치. 곡선 u ∈ [0, 5.5]. **반정수 u ∈ {2.5, 5.5, 10.5, 30.5, 41.5} vs |sinc|**. **S-EV′**(`S-EV-lowtilt`, 짝수 OPD, F30, 필드 256²) 면적 V 0.6808 ±허용(조밀 기준, 위상만 0.6854), M = 25. `u > 80` 축은 간섭항 0과 배지. 곡선과 반정수 점의 기준은 **면적 V**(§6.4, F41). **S-S, S-EV′에 픽셀 V**(조밀 픽셀 기준, 세기 ≥ 10 %, 같은 허용. S-EV′ 조밀 기준 중심 0.9881, 세기 가중 0.8926)**와 세기**(rel L2 ≤ 5e-3), **S-W′**(`S-W-lowtilt`, u = 0, S/w 4.77, M = 15, 빔 이동 규칙만). S-EV, S-W는 2048²에서도 입력 기울기 규칙을 어겨(2.32 rad, S-EV `nyquist` 48/148회, 잠정 404 s, 238 s) 쓰지 않는다 (P0: E2x.answers, `p0-v-space.md`). **음성 대조**: 빔 이동 끔, M = 3이 픽셀 V 또는 세기에서 탈락. 음성 대조: 고정 M에서 u = M이면 V = 1. S-TS: 조밀 적분 ±2 %(floor 0.2) |
| AC-35 | 분산 ±2 % | M1 | `test_ac35_dispersion.py` | S-D L ∈ {1, 2, 5, 10}: Δ_peak, W, V_peak ±2 % vs 조밀 FT, **봉우리 절대 ≤ `[ac35].tol_abs_peak_um`**, 유리 포함 창 걸침, **L = 10 −213 µm 프레임** 픽셀별 |
| AC-36 | ZMX 렌즈 팔 | M1 | `test_ac36_lens_arm.py` | S-L: V ±2 %, 위상 RMS ≤ λ/31. **Michelson + LA1131 왕복**: V ±2 %, 위상 RMS ≤ λ/31. **S-L-B(광대역)**: 브루트포스(N_σ 전부 replay) 대비 세기 rel L2 ≤ 5e-3, 포락선 FWHM ±2 %. **S-LI**: 규칙 표본이 브루트포스 M = 36 × 36 대비 세기 rel L2 ≤ 5e-3, 해석 `rect ⊗` 점 상과 ±1 %(§3.3 결상 조건) |
| AC-37 | 분석 출력 | M4 | `test_ac37_{spot,psf_mtf,wavefront,irradiance}.py` | §6.12 |
| AC-38 | 미리보기·60 s·취소 | M1 (M4 재측정) | `test_ac38_fringe_perf.py` (`perf`) | `[ac38]` 장면별 표본. **"멈춤" = 버튼 놓기, 또는 포즈 변화 없는 `stop_debounce_ms = 100`. 시계는 그 판정 시점 시작.** 미리보기 p95 ≤ 0.2 s, 완성 ≤ 60 s, 취소 ≤ `[ac19].max_cancel_s` 1.0 s, 이벤트 간격 ≤ `[ac19].max_heartbeat_gap_ms` 100 ms |
| AC-39 | 빔 분할 | M1 | `test_ac39_splitter.py` | R ∈ {0.5, 0.3, 0.9}: 광선 비 ±1e-12, 파동 두 포트 합 ±1 % |
| AC-40 | Fresnel | M4 | `test_ac40_fresnel.py` | §6.6, 각도 0–85°, R + T = 1 ±1e-12, Brewster R_p < 1e-12 |
| AC-41 | Jones | M4 | `test_ac41_jones.py` | §6.7, ±1e-12 |
| AC-42 | 벡터 장 | M4 | `test_ac42_vector_field.py` | 단일 팔 x 단독, 그리고 **y를 None과 0 필드로** 각각 = 스칼라 bit 동일(세기). **45° 입력 기저**에서 세기 동일 ±1e-6. 두 팔: 평면 경로·같은 반사 수·s 편광에서 스칼라와 rel L2 ≤ 1e-3. 직교 V ≤ 1e-3 |
| AC-43 | 스칼라 유지 | M4 | `test_ac43_scalar_unchanged.py` | 물리 잠금, golden bit, snapshot `Field` 불변 |
| AC-44 | 산란 | M4 | `test_ac44_scatter.py` | §6.9 |
| AC-45 | 미광 순위 | M4 | `test_ac45_stray_ghost.py` | §6.10 |
| AC-46 | 내장 부품 | M1 | `test_ac46_builtin_parts.py`(ac-bs-parts) | 9종(+M3·M4 추가) 치수로 생성. 면 위치 ≤ 1e-12 mm, 구경 = 입력 치수, 이상 렌즈 EFL ±1e-12. 잘못된 치수 `ValueError`. 범위 클리핑: r/w = 1, 1.5에서 잘린 전력 vs `exp(−2a²/w²)` ±5 % (`[ac10.clip]`), r/w ≥ 5(오프셋·기울기 포함 식)에서 구경 없음과 bit 동일, h = 9, 45° 사례 전력 0.818. `lens_zmx`에 `MODE NSC` 파일(BSF2550) → 거부 메시지 `미지원: MODE NSC`. `22-155` 넓은 빔 손실 0 |
| AC-47 | 6자유도, 실행 취소 | M3 | `test_ac47_pose_undo.py` | 무작위 포즈 100개 왕복 ≤ 1e-9 mm. 50회 변경 후 취소·재실행으로 문서 `==` |
| AC-48 | 프로젝트 파일 | M3 | `test_ac48_project_file.py` | 왕복 `==`, 무늬 bit 동일. 파일 삭제 후 `(파일 없음)`. 깨진 파일 `*.bad` 보존. `schema_version` 낮은 파일 변환 |
| AC-49 | 라이브러리 | M3 | `test_ac49_library.py` | 저장 후 새 프로세스·새 문서에서 부품 `==`. 폴더 탐색 금지 테스트, `listdir` 호출 0 |
| AC-50 | 부품 하나 = v1.1 | M2 | `test_ac50_single_part_v11.py` | a: 상태 A bit 동일(golden). b: 상태 B ≤ `[ac50].max_rel_l2_bridge`(`fresnel=False`). B′ **같은 s에서** ≤ 1e-6, MPD124-M01 포함(F37) |
| AC-51 | 핸들·수치 이동 | M1 | `test_ac51_drag_update.py`(view3d), `test_ac51_numeric_input.py`(bench-panels) (`gui`) | 포즈 변경 → 광선 버퍼 갱신 **≤ 2 프레임**, 수치 입력도 같음. 값 일치 ≤ 1e-9 mm |
| AC-52 | 스냅, 포스트·케이지 | M3 | `test_ac52_snap_assembly.py` | 구멍 격자 스냅 ≤ 1e-9 mm, 포스트 높이, 케이지 축 공선 ≤ 1e-9 mm, 그룹 이동 유지 |
| AC-53 | 마운트·테이블·그림자 | M5 | `test_ac53_mounts_table.py` (`gui`), `test_ac53_mounts_perf.py` (`perf`) | 합성 STEP 장착 후 메시 정점 = 포즈 × 원본 ≤ 1e-6 mm. 오프스크린: 그림자 켠 렌더와 끈 렌더의 부품 아래 영역 평균 휘도 차 ≥ 10/255, 영역 밖 차 ≤ 2/255. `perf`: 800k 삼각형 + 2만 광선 p95 ≤ 16.7 ms |
| AC-54 | 3D 픽킹 | M3 | `test_ac54_picking.py` (`gui`) | 부품 투영 중심 클릭으로 해당 ID 선택 ≥ 99 %(100회), 속성·렌즈 데이터 표 내용 일치 |
| AC-55 | 경로 보기 | M2 | `test_ac55_path_views.py` (`gui`) | S-MZ 각 경로마다: `side_view.ray_paths`가 그 서명의 `PreciseRays` 트리와 ≤ 1e-9 mm(경로 좌표 → 벤치 변환 후). `section_at` centroid vs 광선 ≤ 0.1 px. **다른 팔을 고르면 결과가 달라진다**(M_A를 옮긴 팔만 centroid 이동). 프로파일: `section_at` 중심 선과 일치(bit). 마스크: 경로 길이 합 = 상면에서 centroid ≤ 1 px, 직접 `Session` 합성계와 bit. 렌즈 데이터: 행 수 = 경로 면 수, 곡률·두께·유리 일치. 상태 A는 직접 `Session`과 bit 동일 |
| AC-56 | 파동·미리보기 구별 | M1 | `test_ac56_preview_badge.py` (`gui`) | 미리보기(T0, T1), 완성, 표본 부족, 취소, **경로 밖 클리핑(`off_path_power > 1 %`), 제외된 팔** 상태별 배지 문자열과 `FringeResult` 필드 일치. **결과 패널이 표시 중인 V가 면적 V인지 픽셀 V인지 문구로 밝힌다**(Q13) |
| AC-57 | STEP 가져오기 | M5 | `test_ac57_step_import.py`, `test_ac57_step_perf.py` (`perf`) | 자식 프로세스(부모에 `OCP` 없음 확인), 삼각형 수·경계 상자 ≤ 1e-6 mm. `perf`: 2 MB 합성 ≤ 10 s, 2회째 캐시 ≤ 0.2 s |
| AC-58 | STEP 내보내기 | M5 | `test_ac58_step_export.py` | 재읽기 부품 수 동일, 위치 ≤ 1e-6 mm |
| AC-59 | MCP | M5 | `test_ac59_mcp.py` | 자식 프로세스 + 클라이언트로 Michelson, Λ, V 허용치 |
| AC-60 | BOM | M5 | `test_ac60_bom.py` | 부품 5종·수량 합성 장면: 행 수, 수량, 원본 파일 경로 정확히 일치, UTF-8 BOM, 한글 경로 |
| AC-61 | CODE V | M5 | `test_ac61_codev.py` | 합성 파일 LA1131 동등: EFL ±0.5 %. **표본 없으면 `verification_status.codev == "미검증"`을 시험으로 고정하고 G5 보고에 미완료로** |
| AC-62 | 이상 렌즈 비축·기울임 (spec B-MODEL·B-WAVE 보조, consensus 추가) | M1 | `test_ac62_ideal_lens_offaxis.py` | E1g 조건: f = 100, h ∈ {0.1, 1, 5} mm, θ ∈ {5, 10, 20}°, 렌즈 뒤 z는 초점 ± 2 zR 주사, 기준 **f/cos θ′**. **MZ 간섭은 약한 렌즈**: 한 팔에 편심 `lens_ideal` f = 1000 mm, h ∈ {0.1, 1, 5}, z = 100 mm, w 1 mm, 검출면 ±3 mm, 512²(전단 ≤ 0.5 mm, h = 5 가장자리 무늬 71 µm에 6 px. 256²는 h = 0 근처 190 µm, 8 px이지만 h = 5에서 3 px로 §6.1 미달. f = 100·z = 200은 N ≈ 5,433 > 2048이라 불가). V ±2 %. 구경 꼭짓점 중심: 잘린 전력 ±5 %. h = 0·θ = 0 golden bit |
| AC-63 | 경로 밖 클리핑 모델링 (Q10, consensus 추가) | M4 | `test_ac63_off_path_clip.py` | S-Mich-L α = 0.5에 M2 팔 옆 불투명 부품을 빔에 걸침(반평면, 차폐 5, 20, 45 %, 주광선이 차폐 가장자리에 오는 50 %는 `path_no_chief` 경계라 쓰지 않는다). 팔 전력 vs 해석 `½erfc(√2·x₀/w)` ±5 %, 비순차 팬 전력과 ±2 %, V는 지역 I₁, I₂로 ±2 %. 클리핑 없으면 bit 동일 |

AC-24~61의 38개는 spec의 B-RAY 7, B-WAVE 8, B-PHYS 7, B-MODEL 5, B-UI 6, B-INT 5와 일치한다. AC-62, 63은 consensus가 추가한 보조 AC다.

---

## 8. Risks and Mitigations

ID는 spec 라운드(R1–R17)와 겹치지 않게 RK로 쓴다.

| # | 위험 | 책임 | 수치 신호 | 대응 |
|---|------|------|-----------|------|
| RK1 | route별 전역 위상 불일치 | p0-bridge → bridge | E1c > 0.05 rad, E1e > λ/31 | §4 시나리오 1 |
| RK2 | 60 s 미달 | p0-samples → coh-job | E2 완성 > 60 s | §4 시나리오 2, 사용자 보고 |
| RK3 | pygfx·Qt 60 fps 미달 | p0-view → view3d | E4 p95 > 16.7 ms | §4 시나리오 3 |
| RK4 | 가짜 결맞음 재발 | coh-sampling | 원거리 V > 0.02 | 규칙 + 회귀 시험(F15, F17) |
| RK5 | 비순차 ≠ 순차(MPD124, 가상 구간) | precise | E6 > 1e-9 mm 파일 ≥ 1 | 면 범위 규칙, 파일별 기록 |
| RK6 | ζ 근사 오차 | coh-compose | `ε_ζ > 0.05 rad`, 구간 > 8 | ζ 구간 ASM, 경고 |
| RK7 | replay가 자기 격자 반환(`pipeline.py:116-121`) | coh-compose | E2에서 `nyquist` 비율 > 5 % | 해당 호출 직접 보간, 집계 |
| RK8 | 고스트로 팔 수 폭증 | extract | 경로 수 > 8 | `arm_power_min`, 뺀 전력 표시 |
| RK9 | GUI 재작성 증가 | window | M2 diff > 2,000줄 | 패널 수정 금지 |
| RK10 | 의존성·용량 | 통합 | `uv sync` 실패, numpy·scipy 버전 변경 | exact pin, golden 버전 검사 |
| RK11 | GPU 시험 충돌 | infra | 장치 손실 ≥ 1회 | `gpu.lock` |
| RK12 | `shader-f64` 변화 | fast | 자기 검사 실패 | CPU f64 + 표시 |
| RK13 | AC 해석 불일치 | lead | 리뷰 지적 ≥ 1건 | §6, Q1 |
| RK14 | 미검증을 완료 처리 | lead | G5 체크 | AC-61, 앱·README 표시 |
| RK15 | MCP 파일 표면 | mcp | 보안 리뷰 지적 | 표준 입출력, 호출자 경로만 |
| RK16 | 이상 렌즈 수정이 기존 경로 변경 | paraxial-offaxis | golden bit 차이 ≥ 1 | h = 0·θ = 0 경로 불변, 거부로 복귀 |
| RK21 | 비 Gaussian 스펙트럼 도입 시 규칙 무효 | coh-sampling | `Spectrum` 계약 변경 | §6.3 범위 제한, 수치 유도 후 재시험 |
| RK22 | 병렬 lane이 합성 계약(`PathSystem`) 변경 충돌 | lead | `ccr/` ≥ 3건 | canary 먼저, 변경은 wave 경계 |
| RK19 | 규칙이 검증 안 한 범위에서 또 실패(§13 교훈) | coh-sampling | 음성 대조 소실, 새 장면에서 조밀 대비 차이 > 허용 | 규칙마다 확인 범위 기록, 범위 밖 사용 시 경고 |
| RK20 | 렌즈 + 광대역에서 L3 꺼져 시간 초과 | coh-job | S-L-B 완성 > 60 s | 사용자 보고(F26) |
| RK17 | 경로 밖 부품 클리핑 미반영 | extract → off-path | 뺀 전력 > 1 % | M1 `off_path_clip` 배지, M4 모델링(AC-63) |
| RK18 | 공유 스케줄러 전환이 AC-19 변경 | path-session | perf 기준 초과 | 주입 안 하면 동작 동일, bit-identical |

---

## 9. Verification Steps

| 단계 | 명령 또는 절차 | 기대 결과 |
|------|----------------|-----------|
| 모든 gate | `uv run pytest -n 6`, `uv run ruff check src tests`, `scripts/contracts_snapshot.py --check` | 실패 0 |
| 모든 gate | `test_physics_lock.py`, `test_v11_golden.py`, `scripts/check_wave_diff.py` | 잠금 일치, bit 동일, 근거 존재 |
| G4, G5 | AC-63 경로 밖 클리핑(Q10이 수용으로 바뀌면 제한 기록으로 대체) | 합격 또는 기록 |
| G0 | `scripts/bench_p0/run_all.py` | §5 P0 표의 수치 |
| G1, G2, G4, G5 | `scripts/team/drain.ps1 on` 후 `uv run pytest --perf -m perf -n 0` | AC-18, 19, 23, 28, 38 |
| G2 | `scripts/bench_realtime.py --provider session --enforce`, `--provider path-session` | 12/12 또는 기록된 완화 |
| GUI 실물 | `QT_QPA_PLATFORM` 없이 `uv run optray`로 Michelson(수동, gate별) | 화면 기록 |
| NVIDIA·AMD | 사용자가 `verify_gpu.py` 실행, `%LOCALAPPDATA%\optray\reports\gpu_<adapter>.json` 제공 | `verification_status.toml` 갱신 |

perf 규칙: cold FFT 경로, 스레드 4 + 4 고정, bit-identical 또는 정확도 고정 수정.

### 사용자 입력과 "미검증"

| 입력 | 언제 | 없으면 |
|------|------|--------|
| 의존성 설치 승인 | P0 시작 | 진행 불가 |
| 실물 마운트 STEP 1~3개 | E8, AC-53, 57 | 합성만, `step_real_mount = "미검증"` |
| CODE V `.seq` | AC-61 | 합성만, `codev = "미검증"`, 완료 아님 |
| NVIDIA·AMD 실행 | AC-30 | "미검증" |
| E1f, E2 등 "사용자 보고" 판정 | G0 | M1 시작 안 함 |
| Q1, Q2, Q3, Q7, Q8, Q9, Q10, Q11, Q12, Q13 확인 | 승인 때 | 기본값 진행(Q12는 E1i 결과 후 결정) |

---

## 10. 의존성

정책: 1.0 이전 패키지는 `==` 고정. `uv.lock` 커밋, **numpy·scipy 포함 전체 고정**(golden이 bit 비교하므로). 올릴 때는 해당 AC와 E4 재실행. 2026-11-04 `uv pip compile` 값(F14), 설치 시 다르면 P0 보고서에 기록.

| 패키지 | 고정 | 단계 | import 허용 위치 |
|--------|------|------|------------------|
| `pygfx` | `==0.17.0` | P0 | `gui/bench/view3d/**` |
| `wgpu` | `==0.32.0` | P0 | `rays/fast/**`, `gui/bench/view3d/**`, `scripts/verify_gpu.py` |
| `rendercanvas` | `==2.7.2` | P0 | `gui/bench/view3d/**` |
| `pylinalg` | `==0.6.8` | P0 | pygfx 의존 |
| `cadquery-ocp` | `==8.0.1.1.0`, E8 실패 시 `8.0.1.0.0` | P0, M5 | `integrations/step_child.py`, `step_export.py` |
| `mcp` | `==2.3.0` | M5 | `integrations/mcp_server.py` |

---

## 11. ADR (최종)

- **Decision**: 비순차 광선 트리에서 경로를 뽑아 합성 `LensSystem`으로 변환하고 `WavePipeline`을 재사용한다. 두 팔은 검출면 점의 complex128 배열로 더하고, 경로별 f64 OPL, 해석 기준 위상, 픽셀별 OPD 지도를 쓴다. 표본은 규칙(균일 σ 사다리꼴 `δσ ≤ 1/(D_max + 3Δ_FWHM)`, `M = max(M_quad, ⌈2·a·|∂ξ/∂x_e|/w_local⌉, [u > 0.2] ⌈18√u⌉, ⌈2u⌉+1, [S/w > 0.5] ⌈3S/w⌉)`, `M_quad` = 3(u ≤ 0.05, S/w ≤ 0.2), 5(u ≤ 0.2, S/w ≤ 0.5), 그 외 15)이다. 벡터 장은 `Field` 불변의 스칼라 2개 + Jones. 기존 GUI는 M2에 `PathSession`으로 흡수하며 `Scheduler`를 공유한다. 이상 렌즈는 광선 모델을 권위로 두고 비축·기울임만 게이트를 거쳐 연산자를 고친다.
- **Drivers**: 절대 위상 정확도, 60 s 예산, v1.1 동등성.
- **Alternatives**: a2, a3, a4, b2, b3, c2, c3, d2, d3, Gauss–Hermite(기각, F15), 무작위 발광점(기각, F17), 이상 렌즈 비축·기울임 거부(기각, 끌 때마다 발생).
- **Why chosen**: F3, F4, F17, F17b, F22가 근거. AC-8~19 재증명 없음. 패널 테스트 유지.
- **Consequences**: 팔마다 빌드. 표본 수는 장면 의존이고 60 s 보장은 고정 장면 한정. 벡터 장 근사. **경로 밖 클리핑은 M1이 보고하고 M4가 기본으로 모델링한다**(Q10, AC-63).
- **Follow-ups**: E1 불합격 시 a3 → a2. 유한 픽셀 적분. 큰 각도 평면 변환(Matsushima). Jones의 벡터 집속.

---

## 12. Open Questions

승인 후 통합 lane이 `.omc/plans/open-questions.md`에 옮긴다(이 단계는 이 파일만 작성).

- **Q1. ±2 % 영점**: `|V − V_ref| ≤ 0.02·max(V_ref, 0.2)`. 왜 중요: sinc 영점에서 상대 오차가 정의되지 않는다. 실제 의미: V_ref ≥ 0.2는 상대 ±2 %, 그 아래는 절대 ±0.004. u ≥ 1 이후 대부분의 점은 절대 기준이다. M은 u ≤ 300까지 확인(F29).
- **Q2. Fresnel 기본값**: 새 벤치 켬, 렌즈 열기 끔. AC-50과 사용자 기대.
- **Q3. M1 진입**: `--bench` 분리 후 M2 전환.
- **Q4. 실물 STEP**: 사용자가 경로를 지정해야 한다(남은 벤더 폴더를 뒤지지 않음).
- **Q5. CODE V 표본** 제공 여부(spec L154).
- **Q6. `docs/zmx_cad_render_handoff/`**: 커밋한다(사용자 결정 2026-11-04). 원본과 바이트까지 같아야 하므로 고치지 않고 `pyproject.toml`에서 ruff 대상에서 뺀다.
- **Q7. "최소 표본 수"의 의미 변경 (사용자 보고)**: spec R13의 "±2 % 되는 최소 표본 수"는 고정 개수로 불가능하다(F15, F17). **장면별 규칙**이 된다. 60 s는 `[ac38]`에 고정한 장면에 보장하고, 큰 전단·큰 OPD 범위 장면은 더 오래 걸리며 진행률을 표시한다. 표본을 임의로 줄이지 않는다. 비용 상승: M은 u = 1.5에서 23, 5에서 41, 30에서 99(처음 추정 15). 축마다 빔 이동·결상 조건도 더해진다(§3.3). 256² + L4는 고정 장면에서 믿을 만, 512²는 L1′·L5에 달려 있고, S-L은 미측정(§2.2).
- **Q8. AC-35 약점 (사용자 보고)**: ±2 %는 L = 2 mm에서 ±22 µm. n_g − 1 +1.5 %가 통과하므로 절대 봉우리 1.0 µm를 추가했다. 측정값을 같이 보고한다.
- **Q9. 멈춤 판정**: 버튼 놓기 또는 포즈 변화 없는 100 ms(시계는 판정 후 시작). 손만 멈춘 경우 미리보기는 체감상 약 0.3 s다. 버튼을 놓으면 0.2 s.
- **Q10. 경로 밖 클리핑**: 주광선 서명에 없는 부품이 빔 일부를 막는 경우를 파동이 모델링하지 않는다. M1은 전력 > 1 %이면 배지·`FringeResult`·G5 보고. spec에 미룸이 없고 사용자가 제한 문서화보다 구현을 택해 왔으므로 **기본은 M4에 넣기**(lane `off-path`, AC-63, 규모 포함). 그래도 사용자에게 묻는다: 그대로 구현 / v2.0 제한으로 수용.
- **Q11. 상태 B 클리핑과 spec L118**: 명시 구경 없는 ZMX는 벤치에서 물리 범위로 잘리고 v1.1은 안 자른다. spec의 "부품 하나 벤치 = v1.1"을 상태 A에 적용하고 상태 B는 측정 상한(`[ac50]`)과 클리핑 차이를 허용하는 해석이 맞는지 확인.
- **Q12. cyl45**: 강체 포즈에서 유리 안 축이 바뀌는 현상(F38)이 v1.1 결함이면 어떻게 할지. 물리 AC는 불변이므로 사용자 결정(E1i 결과와 함께 보고).

- **Q13. "가시도"의 의미 (사용자 보고)**: F41에 따라 물리 AC의 가시도가 **면적 V**(검출면 전체 적분)로 정의된다. 허용치는 그대로지만 뜻이 달라진다. S-EV에서 보고되는 V는 0.685인데, 무늬 지도 중심은 약 0.99, 세기 가중 평균은 약 0.89로 보인다. 공간 결맞음(van Cittert–Zernike) 기준은 발광점 가중이 균일할 때의 값이라 면적 V가 맞다. 결과 패널은 어느 V인지 문구로 밝히고, `FringeResult`는 `visibility_area`와 `visibility_map`을 둘 다 준다. 이 정의가 사용 목적에 맞는지 확인.

---

## 13. Changelog

### Iteration 8 (P0 측정 반영, 계획 정정, 2026-11-05)
p0-plan-fixes lane이 P0 결과(`scripts/bench_p0/results/`)와 독립 검증(`scripts/bench_p0/verify/p0-v-*.md`)대로 고쳤다. **물리 허용치는 바꾸지 않았다.** 스크립트와 보고서가 `plan 284`처럼 행 번호로 인용하므로 915행까지는 기존 행 안에서만 고쳤다.

| 행 | 바꾼 내용 | 근거 |
|----|-----------|------|
| 168 | `forward_roots` 규칙: 비단조 광선 모두 괄호 탐색, 극값 탐색, 단조 건너뛰기, `forward_hits_fixed`. 시험 면에 gull-wing 렌즈 | E6, `p0-v-nonseq.md` §4 |
| 174 | `required_features` → `preferred_features` + `adapter=`. 장치 공유, 대량 f64는 나눠 넣기 | E9 |
| 199 | 곡면 입력: `Q⁻¹ + C·A⁻¹` → 광선 규칙 `D·Re Q⁻¹·A⁻¹` | E1g, `p0-v-lens.md` #15, `E1G skew` |
| 200 | 경고 (ii)는 위상만 본다. replay에 D 블록 없음(5.62 px) | E1g, `p0-v-lens.md` #17 |
| 218 | `û_a`: 구면 진폭 인자, `sphere_quad` 광선 사상 | `proto/compose.py`, `tests/test_compose.py` (p0-compose) |
| 241 | N_σ 수치: 21, 48 → 22, 32 | E2.S-T, `p0-v-time.md` #2, #3 |
| 284 | L3 노드 시험에 `û_a û_b*` 위상 추가 | `p0-v-time.md` R1 |
| 310 | AC-50b: 한 격자 간격, 2.53e-5, 제안 3.9e-5와 그 범위, 4.06e-4의 출처 | E1a, `p0-v-bridge.md` R1 |
| 408 | E4 GPU 시계: `on_submitted_work_done` → timestamp + 프레임 간격(행의 한도 불변) | E4, `p0-v-gpu.md` |
| 685 | S-TS 규칙 대조: `⌈13√u⌉`의 M → `⌈18√u⌉`의 M 5, 15, 24, 44 | `p0-v-space.md`, `p0-v-space_sts.py rule`, E2.core |
| 690~695, 697 | §6.5 표: Δ_peak에 조밀 FT 열, 군지연 전체 폭과 한쪽 값을 조밀 값으로 | E2.S-D, `p0-v-time.md` #25~27, R8 |
| 777 | AC-33 음성 대조: 49 µm의 V ≥ 0.9 → γ 크기 ≥ 0.9(문턱 문제는 G0) | E2.S-T, `p0-v-time.md` #12 |
| 778 | AC-34 장면: S-EV, S-W → S-EV′, S-W′와 그 조밀 기준값(허용치 불변) | E2x.answers, `p0-v-space.md` |

**G0에서 사용자 결정 대기 (여기에 적용하지 않음)**:
- AC-25 게이트: C(`cos i ≥ 0.1`은 1e-9, 전체는 행의 1e-6) 또는 B(측정 × 2).
- AC-26 상한과 `ac27.*` 상수.
- AC-33 문턱과 r⁴ 항을 넣은 기준.
- AC-36 판별력: S-L w0 1과 S-L-AL은 이상 렌즈로도 통과하고, S-ML w0 1도 신호가 0.048 rad로 작다.
- E1c(경계가 날카로운 빔), E1f(초점 근처 평면 거울), Q12(원통 렌즈) 선택지.
- E4 etalon 분기.
- 60 s를 넘는 E2 장면.

### Iteration 7 (P0 실행 중 장면 정정, 2026-11-04)
p0-scenes lane이 모든 장면을 적힌 수치로 다시 만들어 찾은 모순(`tests/data/bench_scenes.py`의 `PLAN_GAPS`). **물리 허용치는 바꾸지 않았다. 장면 치수와 격자만 고쳤다.** G0 보고에 포함한다.
- S-S 원거리 검출면 ±8 → ±9.5, S-TS ±6 → ±8: §6.4 덮개 `S/2 + 3w + |d|`(u = 41.5에서 9.20, d = 1391 µm에서 7.65)를 어겼다.
- S-LI BS 12 → 27: 되돌아오는 빔이 r/w = 2.35에서 잘렸다(규칙 ≥ 26.1).
- S-ML: BFL 46.3은 587.6 nm 값이다. 0.6328 µm 값(46.467)을 쓴다(광선 V 0.960 → 0.999, AC-36 ±2 %에 걸렸다).
- S-L-AL: 볼록면 마주봄은 평행광이 평면으로 들어가 설계 방향의 반대다(광선 V 0.811, 1.9 px/무늬, r/w 4.68). 평면끼리 마주봄을 기본으로 한다. S-L은 그대로이고(광선 V 0.985) 두 장면 모두 V 기준은 1이 아니라 독립 광선 OPD 추정이다.
- AC-62 검출 256² → 512²: h = 5 가장자리에서 3 px로 §6.1의 4 px 미달.
- S-EV, S-W 필드 256² → 2048²: §6.4 입력 기울기 규칙을 어겼다(11.1 rad, F41은 Gaussian 모델로만 확인했다). 그런데 이동한 빔까지 담는 창에서는 2048²도 부족하다(2.32 rad, N ≥ 3027 > `GRID_N_MAX`). 그래서 같은 위상·빔 이동의 저기울기 변형 S-EV′, S-W′를 추가했고 AC-34에 쓸 후보로 본다. E2x 실측 후 확정한다.
- AC-33 문구 "기울인 검출면"은 오타다(§6.3대로 M1을 기울인다).

### Iteration 6 (최종, Critic 마지막 2개 항목, 2026-11-04)

1. **AC-34가 화면 값을 시험하도록**: 면적 V는 VCZ 시험으로 유지하고, S-S·S-EV에 픽셀 V(조밀 픽셀 기준, 세기 ≥ 10 %)와 세기 rel L2 ≤ 5e-3, 새 장면 S-W(u = 0, S/w = 5), 음성 대조(빔 이동 끔, M = 3)를 추가. "쉬운 픽셀 V" 문구 삭제. 빔 중심 `c_e = x_e(1 − L/f)`로 F41과 S-EV 수정(S = 10 mm, 중심 0.9875). 수치 재확인 F41.
2. **사용자 보고**: Q13, §9 승인 행, G1 보고, 결과 패널 문구(AC-56), `FringeResult.visibility_area`, `visibility_map`.

### Iteration 5 (최종, Critic APPROVE 조건, 2026-11-04)

1. M 규칙을 식 하나로(`M_quad`, §3.3, ADR). 2. `gpu_reference.npz`와 생성 스크립트를 P0 `p0-wgsl`로, `gpu-script`는 읽기만. 3. S-LI 장면. 4. S-EV 장면. 5. AC-63 차폐 5, 20, 45 %. 6. G4에 AC-63, ADR Consequences, Follow-up 제거, §9 승인 행에 Q9~Q12. 7. `w0 = 2.53Λ`. 8. `test_readme_status.py`를 docs lane에.
**추가 (최종 패스에서 발견, F41)**: S-EV를 만들며 확인하니 픽셀 V는 VCZ 기준이 아니다(중심 픽셀 0.9938 vs 기준 0.6854). AC-34와 S-TS는 면적 적분 V를 쓰도록 정의를 바꿨다(§6.4). 허용치는 그대로다. §11 제목 최종, `open-questions.md`에 Q1~Q12 추가.

### Iteration 4 (소규모 수정 + 독립 검증자 4명, 2026-11-04)

재검사는 §0 F28~F40. 사용자 실행 대기, `Status: pending approval` 유지.

- **규칙**: N_σ 식(9·s_σ), 발광면 `⌈18√u⌉`, u = 모서리 기울기, 상한 초과 축 간섭항 0, 빔 이동·결상 조건과 바닥 조건, `D_spread` 한쪽 정의와 `D_max ≤ 2D_spread + 6Δ`, 창 발광점별, AC-33 픽셀별 V와 심은 결함 대조, tilted M1, AC-35 절대 봉우리, Gaussian 전용 명시.
- **이상 렌즈**: `C·A⁻¹`, 기준 f/cos θ′, 경고 `|cos θ′/cos θ − 1|`, AC-62 실행 가능한 매개변수(f = 1000), `ParaxialOperatorFn` 키워드, 안전 근거 146/149.
- **브리지**: auto DIAM 제외, 이미지 면·빈 면 제외, 구경 규칙 `(R−|h|)cos θ < 5w`, LA1131 예시 수정, F36 재확인, 라벨(부품 내 원본 복사), cyl45 E1i와 Q12, `forward_roots` 시드·양성 시험, `chief_ray` 표기.
- **장면**: 좌표·소스·렌즈·반경·검출면 표, S-L-B 트롬본, `mutual`과 4-step, 트롬본 좌표, S-L-AL L = 500, MZ 축, I_A/I_B 교정, `bench_scenes.py` 순수 데이터.
- **저장소·계약**: `.gitignore` 예외, `test_contracts_import.py` lead 수정, `PathSystem`, `medium_mismatch`, 격리 허용 목록, `frames.py` 인용 수정, 소유권 표, canary·B3·B8 정의, P0 측정 잠금, AC-55 항목, AC-50b `fresnel=False`, Q11, G5 목록, NSC 거부 시험, §2.2 수치, golden 내용.
- **Q10**: M4 lane `off-path`, 합성 차폐면 방법, AC-63, §9, G5.
- **병렬**: rays-prim 합침, bridge·extract 분리, compose를 `PathSystem` 상대로, AC lane 분할, M4 analysis 순위 1, lens-parts 순위 1, §5.3 표. M1 임계 경로 8 → 5, M4 5 → 4.

**거절·변경과 근거**:
- **`fast`가 `precise`에 의존**: 하지 않는다. AC-26, 29 시험을 `ac-ray` lane으로 옮기면 의존 이유가 사라지고 fast는 순위 2에 남아 병렬 폭이 유지된다(같은 목적, 임계 경로만 짧아짐).
- **`M_i ≥ ⌈3·S_i/w⌉`의 S**: 전체 폭으로 정의한다. 반폭이면 S/w = 5(전체 10)에서 M = 15, 내 모델 rel L2 0.010 > 5e-3(F31). 리뷰 수치 0.0026과 차이가 있어 보수적인 쪽을 택하고 E2가 재확인한다.
- **`w0 = 2.5Λ`**: 2.53Λ로 올렸다(7.9 mm는 4.994 무늬, 8.0 mm는 5.06; 5회차에 표와 맞게 2.6에서 수정).
- **`bridge`의 라벨 해결**: "z 투영 두께 + 나머지를 `before`" 대신 **부품 내부 원본 복사**를 택했다(더 단순, 원본과 bit 일치, 부품 사이는 경로 길이).

### Iteration 3 (consensus 리뷰 반영, 2026-11-04)

재검사 수치는 §0 F16, F17, F17a, F17b, F22~F27. 교훈: 규칙은 동기가 된 영역에서만 확인하지 않고 작은·중간·큰 범위를 수치로 확인해 범위를 기록한다(원칙 3, RK19).

1. **스펙트럼 규칙**: `δσ ≤ 1/(D_max + 3Δ_FWHM)`, D_max 스캔점별·발광점 포함·창으로 제한. 프레임 α ∈ {0, 0.25, 0.5, 1, 2} mrad, 창 걸침 + 음성 대조.
2. **기운 이상 렌즈**: 권위 = 광선(스티그매틱, f/cos θ), 문턱 h와 θ 모두, parabasal 블록(4회차에 `C·A⁻¹`), 꼭짓점 중심 구경, `paraxial_oblique`, E1g 확대, **AC-62 추가**, 임시 거부 확대.
3. **S-TS 도달 가능화**: 양 팔 트롬본, 서명, 조밀 적분 기준표.
4. **AC-34·발광면**: 반정수 u vs |sinc|, 음성 대조, `M ≥ max(15, ⌈13√u⌉, 2u+1)`(4회차에 18√u로 교체), `m_cap = 161`, Q7 비용.
5. 체비쇼프 `OPL_a`(F24), E3 S-D.
6. golden 내용 명시, PARAXIAL `Field`.
7. `extent_apertures`, `범위 < 5w`만 구경(F25), 광선 채움 반경 = 3w, 규칙 5·6 정합, 장면 표(반경, w0, 검출면, 격자), replay 재측정.
8. S-L-B, `G_a` λ 의존, L3 노드별·조건부 비활성(F26).
9. AC-55 트리 대조, 팔 선택 변화.
10. 소유권 이동(AC-30 표시, `bench_scenes.py`, AC-51 수치, `bench_window.py`).
11. `T_EPS = 1e-7`, 근 탐색 16등분, 범위 밖 첫 근, 림 규칙, E6 assert, `chief_ray` 단일화, 구경 순서.
12. Nyquist 국소 차분, 극단 발광점.
13. B′ 한정.
14. Q10, 배지, G5.
15. 예산 표와 전망, E2 시간 계획.
- Minor: T1 공간 대비 인자, AC-53·57 `perf` 분리와 픽셀 기준, AC-36 수치, §3.7 `BridgeRejected`·`near_caustic`, F16 수정, L3 3차 선택.

**거절·변경**:
- **림 기하**: 요청은 "비동축 구간의 림 기하 정의"였으나 기하 벽 대신 "유리 안 다음 교차가 같은 구간이 아니면 흡수" 규칙으로 대체(비동축에도 같은 규칙, E6로 확인).
- **M = 15 하한**: u ≤ 0.2 축은 3, 5로 낮췄다(측정 오차 ≤ 2.5e-3, L4와 일치). 그 외는 요청식 그대로.
- **AC-62 번호**: spec 38개와 구분해 보조 AC로 둔다.

### Iteration 2 (consensus 리뷰 반영, 2026-11-04)

재현한 수치는 §0 F15–F21.

1. **가짜 결맞음**: Gauss–Hermite·무작위 제거, 균일 σ 사다리꼴과 `M ≥ 2u_max` 규칙, 결맞음 창과 창 밖 응답, carrier 없는 LUT, `coherence_undersampled`, 원거리 시험(§3.3, §6.3–6.5, AC-33~35, E2), Q7.
2. **비축 이상 렌즈**: F18 재현. 연산자 수정(h = 0 bit 동일, h ≠ 0 frame 회전), E1g, 계약 문서, Principle 1 수정.
3. **Nyquist**: 픽셀별 위상 기울기(F21, §3.3), 곡면 팔 시험.
4. **비순차→파동 격차**: 범위 → `Aperture`, `off_path_clip`, `BridgeRejected`, 림 벽, 매질 불일치. **stop 추적 결과와 규칙**(§3.2-7), E1h.
5. **`forward_roots`** 헬퍼, tracer bit 동일, 시험 3종(§3.1).
6. **E1 확대**: E1a 7개 파일, E1d w0 규칙, E1e λ/31, E1f Michelson + LA1131과 사용자 보고, Gouy·왕복 시드, 파장 연속성, 구면 축척, `R+ζ = 0`.
7. **S-TS** 장면, 수치 기준(§6.4b), L1 붕괴 기록과 L1′.
8. **예산과 E2**: §2.2 표(검출 격자, 합성, 빌드 포함), 일요인 프로토콜, 반복 횟수, memo 문구 삭제, L5·L6.
9. **벤치 상태 정의**(A, B, B′), AC-50a/b, 강체 이동, AC-42 45° 기저와 0 필드, 스칼라 거울 부호, Jones 정의 평면, AC-37 독립 기준(§6.12).
10. **§7 합격 조건** 전 AC. AC-24 서명, AC-26 지표, AC-33 측정, AC-38 멈춤·취소·heartbeat, AC-51 프레임, AC-55 비교, AC-61 미검증 시험, 앱·README 표시. Q8, Q9.
11. **위험표**: RK 번호, 책임, 수치 신호.
12. **판정 3종**(합격/복구/사용자 보고), 상한 보고.
13. **물리 잠금 자동화**, G0 기준선, 매 gate golden, wave diff 근거, numpy·scipy 고정.
14. **격리 재배치**(`gui/bench/view3d/`), `rays.fast` 금지 규칙, 경로 서명 f64, 폴더 탐색 금지 확대.
15. **계약 순서표**(§3.7).
16. **lane 의존·병합 순서, §5.1 소유권 표**, 겹침 제거, 스케줄러 공유, 세대 한 번 증가.
17. **GPU 세부**: NaN 끊김 버퍼, 분기 세대, `shader-f64` 사전 검사, 장치 공유, 오프스크린 정책, adapter 없음 정책, `bench3d` 복사, ±500 mm.
18. **M1 범위**: `part_palette` ZMX 고르기, AC-31~36 Fresnel 끔 고정.

**거절·변경한 항목**:
- **무작위 발광점**(1번의 "또는"): 측정 결과 M = 15에서 잡음 0.248로 V ≤ 0.02를 못 맞춘다(F17). 균일 `M ≥ 2u_max`만 쓴다.
- **AC-34 "u = 2M까지"**: 고정 M으로는 u = M에서 V = 1이 수학적 결과이므로, 규칙으로 M을 키운 뒤 `2M₀`까지 시험한다. 상한을 넘으면 경고를 시험한다.
- **E1g의 "브리지 거부"**: 부품을 끌 때마다 h ≠ 0이 생기므로 영구 거부는 쓰지 않고, 수정 병합 전 임시로만 쓴다.
- **경로 밖 클리핑 모델링**: M1은 경고만(리뷰가 허용한 "report").

### Iteration 1
초안.
