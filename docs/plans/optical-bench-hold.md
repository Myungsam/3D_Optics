## Handoff: 광학 벤치 확장, 구현 보류 (2026-11-04)

STATUS: **P0 진행 중, M1 이후는 보류**(2026-11-04 사용자 승인. 진행 기록은 `.omc/handoffs/team-exec-B0.md`). 처음에는 사용자가 구현을 잠시 보류하고 plan 저장을 요청했다. 사용자가 승인하기 전에는 M1 이후를 시작하지 않는다. 코드는 바뀌지 않았다. plan의 기준 커밋은 08b0f6a이고, 그 뒤 `main`에는 `docs/plans/` 사본 커밋만 있다(태그 `v1.1` = f503f3a).

### 저장된 것
| 파일 | 내용 |
|------|------|
| `.omc/plans/optical-bench-plan.md` | 합의 plan (1,005줄, `Status: pending approval`). P0, M1–M5, gate G0–G5, AC-24~63, ADR은 §11, 질문은 §12 |
| `.omc/specs/deep-interview-optical-bench.md` | 사양 (인터뷰 17회, 모호성 13%) |
| `.omc/plans/open-questions.md` | Q1~Q13 |
| `.omc/research/optical-bench/` | 측정·검증 스크립트. `bench3d/`(GPU, pygfx, CPU 측정, plan P0의 시작점), `verify_a~c/`(표본 규칙, 장면 기하, 파동 엔진 검증), `arch/`(Architect 실험), `lanes.py`, `refs.py`, `bench_reqs.in`, `req_all.in` |

`.omc/`는 `.gitignore` 대상이다. plan, 사양, 질문, 이 문서의 사본은 `docs/plans/`에 커밋되어 있다(2026-11-04). **원본은 `.omc/`이고, 재개 뒤 plan을 고치면 `docs/plans/` 사본도 함께 갱신한다.** 스크립트(`.omc/research/optical-bench/`)는 `docs/plans/research/optical-bench-scripts.zip`으로 커밋되어 있다. 폴더가 없으면 이 zip을 풀어 복원한다. 원격: 비공개 https://github.com/Myungsam/3D_Optics.

### 재개 절차
1. `git diff --stat 08b0f6a main -- src tests scripts pyproject.toml uv.lock`로 코드가 기준 커밋 그대로인지 확인한다(`pyproject.toml`의 ruff 제외 한 줄은 예상된 차이다). 그 밖에 바뀌었으면 plan의 기준 커밋과 §0의 인용을 먼저 다시 확인한다.
2. 사용자에게 Q1~Q13 확인을 받는다. 특히 Q10(경로 밖 클리핑), Q12(`cyl45`, E1i 결과 후), Q13(가시도의 의미).
3. 의존성 설치 승인을 받는다(plan §10, P0 시작 조건).
4. 사용자 입력 가능 여부를 묻는다: 실물 STEP 마운트 1~3개, CODE V `.seq` 표본, NVIDIA·AMD PC 실행. 없으면 해당 항목은 "미검증"으로 남는다.
5. `Skill("oh-my-claudecode:team")`에 plan 경로를 넘겨 P0부터 시작한다. 사용자는 sub-agent 최대 병렬을 요청했다(plan §5.3).
6. `scripts/bench_p0/`를 만들 때 `.omc/research/optical-bench/bench3d/`를 복사한다.

### 재개 전에 알아 둘 것
- P0 예상 12~16시간, 수정이 필요하면 1~2일(추정, 측정 아님). 가장 긴 것은 E2 정확도 계산 약 8시간(추정). 시간 측정 구간은 PC 단독 사용.
- 최종본 전체를 다시 독립 검토하지는 않았다. Critic의 마지막 판정은 "남은 두 수정을 반영하면 승인"이었고, 반영 여부는 lead가 해당 줄로 확인했다.
- `docs/zmx_cad_render_handoff/`는 커밋되어 있다(사용자 결정 2026-11-04, Q6). `zmx_optics3d`의 읽기 전용 참조로 원본과 바이트까지 같아야 하므로 고치지 않는다. `pyproject.toml`의 `extend-exclude`로 ruff 대상에서 뺐다. 파일 해시는 그 폴더의 `MANIFEST.md`로 대조한다.
