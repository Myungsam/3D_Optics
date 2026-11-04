# Open Questions

## optical-ray-simulation-plan - 2026-10-21 (iteration 4 갱신)

### iteration 4에서 추가·변경
- [ ] OQ-8 동시 활성 lane 기본값 — `max_active_lanes = 24`(author), `max_active_review = 8`, `pytest_slots = 6`, perf는 배타(`scripts/team/scheduler.toml`). 정의된 lane 수(202 실행)에는 상한이 없다. 사용자가 값을 올리거나 거부할 수 있다. 104개를 한꺼번에 돌리면 CPU, 메모리, blast radius 위험이 있다(Architect 권고 약 30, Critic 권고 16~24)
- [ ] AC-1 분모 확정 규칙 — "로드 가능 6,339개 − alias·proxy 적용 뒤에도 미해결 유리가 남은 고유 파일 수"로 정한다. missing 추정치는 83(Critic, 이름 9종) 또는 87(___BLANK placeholder 4 포함)이고, M1의 resolution_report.csv 값이 우선한다
- [x] OQ-4와 lane venv의 관계 — setx venv는 원본 checkout 전용이다. 각 lane은 worktree별 venv로 덮어쓴다(B1)

### 해결됨 (계획에 반영)
- [x] AC-6 AL100200G 공칭 EFL — 200 mm다. AL100200G.pdf에 "EFL = 200.0 mm @532 nm"가 있다. spec과 AGENTS.md 수정은 승인 뒤 orchestrator가 맡는다
- [x] LA1131 공칭값 — LA1131.pdf에서 f = 49.8 mm, bf = 46.3 mm @587.6 nm로 확인했다. 계산값과의 차이는 +0.05%/+0.01%다. 2회차의 "633 nm" 추정은 철회한다
- [x] AC-15 판정 타깃 — 근축 4f 텔레센트릭계와 주기 정현 격자를 쓴다. USAF는 정성 확인에만 쓴다
- [x] EC03 이진 13개 — ZOS 계열 LZW 아카이브이므로 거부한다(디코딩은 Non-goal)
- [x] ZIP 12개 — 6개는 내부가 NSC `.ZMX`, 6개는 ZMX가 없다. 모두 거부한다
- [x] SCBD 면 뒤 좌표 규칙 — M2의 자동 DIAM oracle로 확정하는 절차를 두었다

### 잠정
- [ ] AC-1 분모 6,339 — missing 유리 10종 / 87파일의 처리(아래 OQ-3)와 M1 `resolution_report.csv`·파장 범위 보고서에 따라 바뀐다. 거부하면 최대 87개가 줄어든다

### 기본값을 채택했으나 사용자가 거부할 수 있음
- [ ] OQ-3 missing 유리 보충 — 대상은 ECO550, ECO550_E, ECO550M(33), SLW-1.8(19), BAFN11(11), SK5(7), VIG06(6), PTFE(5), FD10(2), ___BLANK nd = 0(4)이다. 기본값은 출처를 인용한 제조사 데이터시트 계수이고, 넣지 못하면 로드 오류다
- [ ] OQ-4 venv 위치 — 기본값은 `setx UV_PROJECT_ENVIRONMENT "$env:LOCALAPPDATA\optray\venv"`(PowerShell)다
- [ ] OQ-6 복굴절 재료(QUARTZ, QUARTZ-E, MGF2, SAPPHIRE, BIREFRINGENT1) — 기본값은 정상광 굴절률과 경고다. 거부하지 않는다
- [ ] OQ-7 실행 방식 — 기본값은 team mode 병렬이다(§4A). lane은 상한 없이 정의하고, 동시 활성 수는 OQ-8 기본값을 따른다. W0 canary dry-run 5개를 먼저 돌린다
- [ ] proxy 유리(C79-80 → Malitson, D-ZK3M → D-ZK3 등)의 오차를 정량화하지 못한다 — report-only EFL 테스트로만 감시한다. 허용할지 결정해야 한다

### 사용자 승인 필요 (실행 단계)
- [ ] [승인 0] `setx UV_PROJECT_ENVIRONMENT` — 사용자 환경을 영구히 바꾼다
- [ ] [승인 1] `git init` — `.gitignore`를 먼저 쓰고, `uv init`은 `--vcs none`으로 한다
- [ ] [승인 2] `uv sync` 패키지 설치 (네트워크)
- [ ] [승인 3] `build_glass_db.py` 다운로드 — refractiveindex.info-database 고정 커밋 c5c2f188e848453def5970e347399d653df2ffc2

### 데이터 불일치 (Follow-up)
- [ ] AL100200G의 A6 값이 PDF(6.696119e-13)와 ZMX(6.9611893658e-13)에서 약 4% 다르다 — 계산에는 ZMX 값을 쓴다. 제조사에 문의할지 결정해야 한다

## 광학 벤치 확장 (optical-bench-plan) - 2026-11-04
승인 전 사용자 확인 항목. 본문: `.omc/plans/optical-bench-plan.md` §12.

- [ ] **Q1. ±2 % 영점**: `|V − V_ref| ≤ 0.02·max(V_ref, 0.2)`. 왜 중요: sinc 영점에서 상대 오차가 정의되지 않는다. 실제 의미: V_ref ≥ 0.2는 상대 ±2 %, 그 아래는 절대 ±0.004. u ≥ 1 이후 대부분의 점은 절대 기준이다. M은 u ≤ 300까지 확인(F29).
- [ ] **Q2. Fresnel 기본값**: 새 벤치 켬, 렌즈 열기 끔. AC-50과 사용자 기대.
- [ ] **Q3. M1 진입**: `--bench` 분리 후 M2 전환.
- [ ] **Q4. 실물 STEP**: 사용자가 경로를 지정해야 한다(남은 벤더 폴더를 뒤지지 않음).
- [ ] **Q5. CODE V 표본** 제공 여부(spec L154).
- [x] **Q6. `docs/zmx_cad_render_handoff/`**: 커밋한다(사용자 결정 2026-11-04). 원본과 바이트까지 같아야 하므로 고치지 않고 ruff 대상에서 뺀다.
- [ ] **Q7. "최소 표본 수"의 의미 변경 (사용자 보고)**: spec R13의 "±2 % 되는 최소 표본 수"는 고정 개수로 불가능하다(F15, F17). **장면별 규칙**이 된다. 60 s는 `[ac38]`에 고정한 장면에 보장하고, 큰 전단·큰 OPD 범위 장면은 더 오래 걸리며 진행률을 표시한다. 표본을 임의로 줄이지 않는다. 비용 상승: M은 u = 1.5에서 23, 5에서 41, 30에서 99(처음 추정 15). 축마다 빔 이동·결상 조건도 더해진다(§3.3). 256² + L4는 고정 장면에서 믿을 만, 512²는 L1′·L5에 달려 있고, S-L은 미측정(§2.2).
- [ ] **Q8. AC-35 약점 (사용자 보고)**: ±2 %는 L = 2 mm에서 ±22 µm. n_g − 1 +1.5 %가 통과하므로 절대 봉우리 1.0 µm를 추가했다. 측정값을 같이 보고한다.
- [ ] **Q9. 멈춤 판정**: 버튼 놓기 또는 포즈 변화 없는 100 ms(시계는 판정 후 시작). 손만 멈춘 경우 미리보기는 체감상 약 0.3 s다. 버튼을 놓으면 0.2 s.
- [ ] **Q10. 경로 밖 클리핑**: 주광선 서명에 없는 부품이 빔 일부를 막는 경우를 파동이 모델링하지 않는다. M1은 전력 > 1 %이면 배지·`FringeResult`·G5 보고. spec에 미룸이 없고 사용자가 제한 문서화보다 구현을 택해 왔으므로 **기본은 M4에 넣기**(lane `off-path`, AC-63, 규모 포함). 그래도 사용자에게 묻는다: 그대로 구현 / v2.0 제한으로 수용.
- [ ] **Q11. 상태 B 클리핑과 spec L118**: 명시 구경 없는 ZMX는 벤치에서 물리 범위로 잘리고 v1.1은 안 자른다. spec의 "부품 하나 벤치 = v1.1"을 상태 A에 적용하고 상태 B는 측정 상한(`[ac50]`)과 클리핑 차이를 허용하는 해석이 맞는지 확인.
- [ ] **Q12. cyl45**: 강체 포즈에서 유리 안 축이 바뀌는 현상(F38)이 v1.1 결함이면 어떻게 할지. 물리 AC는 불변이므로 사용자 결정(E1i 결과와 함께 보고).
- [ ] **Q13. "가시도"의 의미 (사용자 보고)**: F41에 따라 물리 AC의 가시도가 **면적 V**(검출면 전체 적분)로 정의된다. 허용치는 그대로지만 뜻이 달라진다. S-EV에서 보고되는 V는 0.685인데, 무늬 지도 중심은 약 0.99, 세기 가중 평균은 약 0.89로 보인다. 공간 결맞음(van Cittert–Zernike) 기준은 발광점 가중이 균일할 때의 값이라 면적 V가 맞다. 결과 패널은 어느 V인지 문구로 밝히고, `FringeResult`는 `visibility_area`와 `visibility_map`을 둘 다 준다. 이 정의가 사용 목적에 맞는지 확인.
