<!-- Generated: 2026-10-21 | Updated: 2026-10-21 -->

# Optical_Ray_Simulation

## Purpose
Zemax `.zmx` 렌즈 파일을 읽어 가상 광원(레이저, LED)에 대해 **파동 광학을 고려한 Ray profile 단면**을
시뮬레이션하는 프로그램을 만들기 위한 작업 폴더다. 목표 기능:

1. `.zmx`에서 렌즈 사양(표면 곡률, 두께, 비구면 계수, 구경, 유리 material)을 읽어 렌즈 **내부와 외부** 모두에서 ray 경로를 확인할 수 있게 정밀 추적
2. Ray tracing과 ray-transfer(ABCD) matrix 방법에 파동 광학(Gaussian beam, 회절)을 더해 빔 단면 계산
3. 대상 이미지가 렌즈를 통과한 뒤 어떻게 변형되는지(왜곡, 흐림, PSF) 재현

현재(2026-10-28) git 저장소이고 소스는 `src/optray/`에 있다. 합의 계획(`.omc/plans/optical-ray-simulation-plan.md`)의 wave W0–W7을 모두 마쳤다: 태그 `v1.0` = `wave-7`(게이트 I7 통과: W7 최종 리뷰 5명 승인, drain #9 전부 통과). 그 뒤 사용자 결정(2026-10-28)으로 벤더 아카이브를 삭제하고 렌즈는 ZMX 파일을 직접 골라 여는 방식으로 바꿨다(계약 v1.15, AC-1 폐기, AC-20 재작성). 사용법과 알려진 제한은 `README.md`. 최신 상태는 `.omc/handoffs/gate-I*.md`와 `team-exec-W*.md`를 본다.
**확정 사양: `.omc/specs/deep-interview-optical-ray-simulation.md`** (deep-interview 2026-10-21, ambiguity 15.2%). 요약:
- Python 3.12 + uv, PySide6 데스크톱 GUI, numpy/scipy (CPU; CUDA 없음)
- ZMX `MODE SEQ`, 표면 STANDARD·EVENASPH·ODDASPHE·COORDBRK·TOROIDAL만 지원 (그 외는 이유 표시 후 거부)
- 유리 굴절률: refractiveindex.info 공개 DB 번들 (Zemax·AGF 없음)
- 파동 계산: 면별 파동 전파(렌즈 내부 포함) + 근축 ABCD/Gaussian q 이상 기준 비교
- 광원: 레이저(Gaussian, M²), LED(비간섭 점광원 × 파장 합산). 광원이 ZMX 물체면을 대체(ZMX 물체 거리·파장은 초기값). 대상 이미지 = 광원이 비추는 투과 마스크
- UI: 측면도 중심 단일 화면 (z 커서 + 면별/ABCD 단면 + x/y 프로파일), 마스크 결상·렌즈 데이터 탭
- 성능: 레이저 단면 ≤ 0.2 s, LED·마스크는 미리보기 후 점진 개선
- 검증: 제조사 공칭 EFL ±0.5%, 해석해(Gaussian w0, Airy, 차단 주파수) ±2~5%

## Key Files
| File | Description |
|------|-------------|
| `Ray_and_Matrix_Optics.pdf` | Mondal, *Classical and Quantum Optics* (AIP 2022) 1장. 26쪽. 매트릭스 방법의 기준 문헌 (아래 요약 참조) |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `src/optray/` | 프로그램 소스 |
| `tests/` | pytest. 대표 렌즈 ZMX 사본과 합성 파일은 `tests/data/zmx/` (`MANIFEST.csv`에 출처·sha256) |
| `data/glass/` | 번들 유리 DB (refractiveindex.info) |

벤더 아카이브(`thorlabs/`, `edmundoptics/`, `lightconversion/`, 약 190 GB)는 사용자가 2026-10-28에 삭제했다. 남은 벤더 폴더는 사용자 데이터이며 `.gitignore`로 제외되고, 프로그램과 테스트는 읽지 않는다.

## For AI Agents

### Working In This Directory
- 사용자가 남겨 둔 벤더 폴더(`thorlabs/` 등)는 사용자 데이터다. 이동·이름변경·삭제하지 말고, 재귀 탐색하지 않는다(경로가 260자를 넘을 수 있다).
- 렌즈를 찾는 코드(폴더 구조 탐색, manifest 색인)를 다시 넣지 않는다. 사용자 결정(2026-10-28): 렌즈는 GUI에서 ZMX 파일을 직접 골라 열고, 연 파일은 Lens browser 목록에 쌓인다.
- 프로젝트 폴더는 `C:\Users\watqd\Optical_Ray_Simulation`이다(사용자 결정 2026-10-28: OneDrive `문서` 아래에서 옮김). 대용량 출력물(시뮬레이션 결과 이미지·캐시)은 별도 출력 폴더에 두고 무시 목록에 넣는다.
- git 저장소다(벤더 폴더와 출력물은 `.gitignore`로 제외). 대용량 출력은 `%LOCALAPPDATA%\optray\`에 둔다(venv, worktree).
- 사용자가 고르는 ZMX 파일 경로에는 한글이 있을 수 있다. 파일 I/O는 항상 UTF-8 / `pathlib`로 처리한다.

### Team 실행 규칙 (W0–W3에서 확정)
- lane은 `%LOCALAPPDATA%\optray\worktrees\<lane>`(브랜치 `lane/<lane>`)에서만 작업한다. **프로젝트 폴더의 checkout(통합 브랜치)을 직접 고치지 않는다.** 환경 변수 prefix는 `.omc/handoffs/lane-preamble.md`.
- `wip` 마커는 `tests/ac/`와 wip 결정 테스트 2개에만 쓴다(`tests/unit/infra/test_no_wip_outside_ac.py`가 강제). unit 테스트에 wip를 달면 기본 실행에서 빠져 버그를 숨긴다.
- `--perf`는 다른 lane이 돌지 않을 때만(W6 drain) 실행한다. 중단된 perf 실행이 lock을 잡아 모든 lane을 멈춘 적이 있다. 시간 측정 assert는 `perf` 마커.
- 계약(`src/optray/contracts/`)은 lead만 고친다. 바꾸면 `scripts/contracts_snapshot.py --write`로 snapshot을 갱신한다. lane은 `ccr/<lane>.md`로 요청한다.
- 버그 수정은 재현 테스트(red) 먼저. skip/xfail 금지.
- 사용자 결정(2026-10-22): 대체 유리 6종(BAFN11→Hoya BAF11, SK5→N-SK5, FD10→E-FD10, ECO550_E/ECO550M→ECO550, VIG06→Vitron IG6, 모두 proxy), PTFE 거부 → (v1.0 당시) 아카이브 ok 6,334 / 거부 166. BD-2는 원본(3–14 µm) 유지(v1.0 아카이브에서 알려진 범위 오류 78건). AC-11은 w = 1 mm 유지, 파동 반경의 BFL±zR 평면만 ±3%(`[ac11].tol_rel_wave_focus_pm_zR`; LA1131 실제 구면수차로 초점 22 µm 이동), 나머지는 ±2%. LED 발광면은 모든 모듈에서 **직사각형**(emitter_mm = x/y 전체 크기; 마스크 결상의 Abbe 광원도 직사각형, AC-15 Hopkins/점 개수는 이에 맞춰 수정).
- 사용자 결정(2026-10-23):
  - **렌즈 내부 단면**은 유리 간격 입사면까지 a2를 계산한 뒤 같은 매질에서 파동 전파(hop)한다. 회절이 반영되고, 기하 a2 단면과의 차이(LA1131 ≈ 4e-4, AL100200G ≈ 1.6e-3, 45-089 ≈ 2.7e-2 complex rel L2)는 물리로 본다. 렌즈별 상한은 테스트에 고정한다.
  - **LED 미소 구간 생략**: 위상 효과가 1e-2 rad 미만인 ASM 구간은 건너뛴다(LED 전체 단면 rel L2 ≈ 3.4e-4, 테스트 상한 5e-4). 경고는 바뀌지 않고, waist를 지나는 구간은 생략하지 않는다.
- 사용자 결정(2026-10-28): 벤더 아카이브 삭제. 렌즈 검색 대신 ZMX 파일을 직접 골라 로드하고 Lens browser 목록에 쌓는다. 사용자 결정(2026-10-30): 목록은 다음 실행 때도 기억한다(`%LOCALAPPDATA%\optray\lens_browser.json`, 복원 시 렌즈는 자동으로 열지 않음, 없어진 파일은 `(파일 없음)` 표시). v1.1 태그. 아카이브 코드·테스트는 삭제했다(`src/optray/archive/`, batch 스크립트, AC-1 → `[ac01].retired`, `[ac21].retired_acs`). 사본이 있는 렌즈 테스트는 `tests/data/zmx/`로 옮겼고, 사본이 없는 부품의 테스트(proxy EFL 보고 등)는 지웠다.
- Zemax 규약: SCBD 면 뒤 좌표는 `keep`; PARAXIAL f>0은 진행 방향과 무관하게 수렴; COORDBRK는 앞 매질을 유지; 거울 뒤 횡단 기저 x′=reflect(x), y′=z′×x′.

### ZMX 파일 사실 (2026-10-21, 6,500개 전수 조사)
- 인코딩: UTF-16 LE + BOM 4,197개, 나머지 2,303개는 ASCII/UTF-8 계열. BOM을 보고 디코딩을 고른다. 줄바꿈은 CRLF.
- 모드: `MODE SEQ` 6,347개, `MODE NSC`(non-sequential) 61개.
- 표면 `TYPE` 빈도: STANDARD 22,082 / TOROIDAL 1,498 / EVENASPH 939 / COORDBRK 171 / ODDASPHE 139 /
  NONSEQCO 61 / BIRE__IN·BIRE_OUT 각 48 / BLACKBOX 20 / GRINSUR9 19 / FRESNELS 8 / QED_TYPE 6.
  `TYPE` 줄이 없는 SURF는 STANDARD다.
- 주요 키워드: `UNIT`(보통 MM), `ENPD`(입사동 지름), `WAVM n λ[µm] weight`, `GCAT`(유리 카탈로그 목록),
  `SURF n` 블록 안의 `CURV`(곡률 = 1/R, mm⁻¹), `DISZ`(다음 면까지 두께, `INFINITY` 가능), `GLAS`(유리 이름, `MIRROR` 포함),
  `CONI`(conic), `PARM i`(비구면 계수 등), `DIAM`(반구경), `STOP`, `COAT`, `CLAP`/`FLAP`(구경).
- `GLAS` 이름 113종. 많이 쓰는 것: N-BK7, F_SILICA, C79-80, CAF2, D-ZK3M, N-SF6HT, BK7, N-BAF10, ZNSE.
  `GCAT`: SCHOTT, INFRARED, MISC, OHARA, CORNING, LIGHTPATH, HOYA, CDGM 등.
- **Zemax 유리 카탈로그(`.agf`)는 이 PC에 없다.** 굴절률 분산식(Sellmeier 등) 데이터 출처를 따로 마련해야 한다.

### 매트릭스 방법 기준 (`Ray_and_Matrix_Optics.pdf` 요약)
- Ray 벡터 `[y, θ]`, 근축 근사, 시스템 행렬은 역순 곱 `M = Mₙ ⋯ M₂ M₁`.
- 자유 공간 전파 `[[1, d], [0, 1]]`
- 곡면 굴절 (반지름 R, n→n′, Δn = n′−n) `[[1, 0], [−Δn/(n′R), n/n′]]` — 이 책은 θ를 굴절률로 축약하지 않은 형식을 쓴다 (det ≠ 1).
- 얇은 렌즈 `[[1, 0], [−1/f, 1]]`, 두꺼운 렌즈 = 굴절·전파·굴절 행렬 곱.
- 예제: 빔 확대기(두 볼록렌즈), 빔 축소기(볼록-오목), 현미경 대물렌즈(반구 렌즈).
- 마지막 절: 수차와 wavefront(광경로차 `Δ = PAI − POI`)로 종·횡 수차를 정의. Gaussian beam q-parameter는 이 장에 **없다**.

### Testing Requirements
- 코드가 생기면 pytest 기준. 검증 기준 렌즈 예: Thorlabs `LA1131`(평볼록), Edmund `45-089`(색지움 이중렌즈),
  Thorlabs `AL100200G`(EVENASPH 비구면, EFL 200.0 mm @532 nm). 근축 초점거리를 **스펙 PDF**의 공칭값과, PDF에 적힌 설계 파장에서 비교한다(PDF는 아카이브와 함께 삭제됨; 공칭값은 v1.0 때 PDF에서 옮긴 `tests/data/nominal_values.csv`에 있다)
  (LA 구면 단렌즈 587.6 nm: LA1131 f = 49.8 / bf = 46.3 mm, AL 비구면 532 nm). ZMX `NAME` 줄은 틀릴 수 있다
  (예: `AL100200G.zmx`의 NAME은 "AL75150G-A f = 150 mm"이지만 렌즈 데이터와 PDF는 200 mm). ZMX 이미지면 `DISZ`는 근축 BFL이 아닐 수 있다 (LA1131: 44.20 vs 46.3).

## Dependencies

### External (2026-10-21 현재 설치 상태)
- Python 3.12.10 (`py -3.12`), uv 0.11.20, Node 24, git 2.54
- 전역 Python에 numpy/scipy/matplotlib 등 과학 패키지가 **설치되어 있지 않다**. 프로젝트 가상환경(uv)으로 설치한다.
- NVIDIA GPU 확인 안 됨 (`nvidia-smi` 없음) → CPU(numpy) 기준으로 설계.
- PDF 렌더링 도구(poppler) 없음. PDF 텍스트가 필요하면 `uv run --with pypdf`로 추출한다(프로젝트 의존성에는 없음).

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
