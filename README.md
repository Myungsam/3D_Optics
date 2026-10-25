# optray

Zemax `.zmx` 렌즈 파일을 읽어 레이저·LED 광원의 빔이 렌즈 **내부와 외부**에서 어떻게 진행하는지
광선 추적과 파동 광학으로 계산하는 Windows 데스크톱 프로그램이다. Zemax OpticStudio는 필요 없다.

## 1. 개요

할 수 있는 일:

- 렌즈 아카이브(Thorlabs, Edmund Optics)에서 부품을 검색해 연다.
- 측면도에서 광선 다발과 빔 포락선을 보고, z 커서를 끌어 원하는 위치의 빔 단면을 본다.
- 같은 위치에서 **파동 계산 단면**(면별 회절 전파, 렌즈 내부 포함)과 **이상 기준 단면**(근축 ABCD / Gaussian q)을 나란히 비교한다.
- x/y 세기 프로파일, 빔 반경을 읽는다.
- 투과 마스크(이미지 파일 또는 내장 USAF·격자)를 광원으로 비추고 렌즈를 지난 상을 계산한다.
- 렌즈 데이터(면 표, 유리 굴절률, 근축 주요점, 요소 행렬)를 확인한다.

범위:

| 항목 | 지원 |
|------|------|
| ZMX 모드 | `MODE SEQ`만. `MODE NSC`는 거부 |
| 표면 `TYPE` | `STANDARD`, `EVENASPH`, `ODDASPHE`, `COORDBRK`, `TOROIDAL`. 그 외(`BIRE__IN`, `BLACKBOX`, `GRINSUR9` 등)는 이유를 표시하고 거부 |
| 유리 굴절률 | 저장소에 번들된 refractiveindex.info 데이터(`data/glass/glass_db.json`). Zemax 카탈로그(`.agf`)는 필요 없다 |
| 광원 | 레이저(Gaussian, x/y별 w0·M²), LED(비간섭, 직사각형 발광면 × 스펙트럼) |
| 계산 장치 | CPU만(numpy/scipy). GPU를 쓰지 않는다 |

거부된 파일은 `미지원: TYPE BLACKBOX (SURF 3)`, `미지원: MODE NSC`, `유리 미해결: <이름> (SURF n)`처럼 이유를 보여 준다.

## 2. 설치

### 준비물

- Python 3.12 (`py -3.12`)
- [uv](https://docs.astral.sh/uv/)

### 설치 명령

저장소 루트(이 `README.md`가 있는 폴더)에서 실행한다.

```powershell
uv sync
```

`uv sync`는 numpy, scipy, PySide6, pyqtgraph 등 의존 패키지를 가상환경에 설치한다. `main`을 새로 받은 뒤에도 다시 실행한다.

가상환경 위치는 환경 변수 `UV_PROJECT_ENVIRONMENT`가 정한다. 이 PC에는 사용자 환경 변수로
`%LOCALAPPDATA%\optray\venv`가 설정되어 있어, OneDrive 폴더 안에 `.venv`가 생기지 않는다.

### 렌즈 아카이브 위치

렌즈 브라우저는 다음 두 manifest CSV를 읽어 부품 목록을 만든다. ZMX 파일 경로는 CSV의 `ZmxPath` 열에서 온다.

```
<데이터 루트>\thorlabs\download_manifest.csv
<데이터 루트>\edmundoptics\download_manifest.csv
```

데이터 루트는 `src/optray/config.py`의 `data_root()`가 정한다.

| 조건 | 데이터 루트 |
|------|-------------|
| 환경 변수 `OPTRAY_DATA_ROOT`가 있음 | 그 폴더 |
| 없음 (기본) | 저장소 루트 |

OneDrive의 `Optical_Ray_Simulation` 폴더에서 실행하면 `thorlabs\`, `edmundoptics\`가 저장소 루트에 있으므로 따로 설정할 것이 없다.
저장소를 다른 곳에 두었다면 벤더 폴더가 있는 곳을 지정한다.

```powershell
$env:OPTRAY_DATA_ROOT = "C:\Users\watqd\OneDrive\문서\Optical_Ray_Simulation"
```

아카이브를 찾지 못해도 프로그램은 뜬다. 이때 렌즈 브라우저에 `렌즈 목록을 열 수 없음: <오류>`가 표시된다.
벤더 폴더(`thorlabs\`, `edmundoptics\`, `lightconversion\`)는 읽기만 하며 수정하지 않는다.

### 출력 위치

큰 출력물은 OneDrive 밖의 `%LOCALAPPDATA%\optray` 아래에 둔다(가상환경, `scripts/batch_load_archive.py`의 batch 보고서 등).
GUI는 계산 결과를 파일로 저장하지 않는다.

## 3. 실행

```powershell
uv run optray
```

같은 프로그램을 모듈로도 실행할 수 있다.

```powershell
uv run python -m optray
```

창 제목은 **Optical Ray Simulation**이다. 창을 닫으면 실행 중인 LED·마스크 계산이 취소되고 프로그램이 끝난다.

## 4. 화면 사용법

창은 한 화면으로 되어 있다.

| 위치 | 내용 |
|------|------|
| 왼쪽 dock **Lens browser** | 렌즈 검색과 열기 |
| 오른쪽 dock **Source** | 광원 설정 |
| 가운데 탭 **Simulation** | 범위·격자 막대, 측면도, 단면, 프로파일 |
| 가운데 탭 **Mask imaging** | 마스크 결상 |
| 가운데 탭 **Lens data** | 렌즈 데이터 표 |
| 아래 상태 막대 | 캐시 상태, 작업 진행률, **Cancel** |

### 빠른 시작

1. **Lens browser** 검색창에 `LA1131`을 입력한다.
2. 결과 줄을 더블클릭(또는 Enter)한다. 아래에 `Opened LA1131`이 뜬다.
3. **Source**에서 광원을 고른다(기본은 ZMX의 주 파장과 입사동 지름으로 만든 레이저).
4. 측면도의 빨간 세로선(z 커서)을 끌어 단면과 프로파일을 본다.
5. **Mask imaging** 탭에서 내장 USAF 표적으로 결상을 해 본다(아래 "Mask imaging 탭" 참조).

### Lens browser (렌즈 열기)

- 검색창(`Part number or keyword (e.g. LA1131)`)에 부품 번호나 키워드를 입력하면 바로 목록이 갱신된다.
- 각 줄은 `부품번호    벤더 / 분류` 형식이다. 줄 위에 마우스를 올리면 ZMX 경로가 보인다.
- 결과는 최대 200개다. 더 많으면 `(limit reached, refine the search)`가 붙는다.
- 줄을 더블클릭하거나 Enter를 누르면 렌즈가 열린다.
  - 성공: `Opened <부품>`. 경고가 있으면 `(n warning(s))`가 붙고, 경고 내용은 **Lens data** 탭에 나온다.
  - 거부: `Cannot open <부품>: <이유>`. **Lens data** 탭에도 `⛔ Load rejected [코드]: 이유`가 표시되고, 이전에 열린 렌즈는 그대로 남는다.
- 렌즈를 열면 광원, 물체 거리, 파장이 그 ZMX의 기본값으로 돌아가고, z 범위 끝이 **자동**으로 돌아간다.

렌즈는 이 브라우저(아카이브 manifest)로만 연다. 임의 위치의 `.zmx`를 여는 파일 대화상자는 없다.

### Source (광원)

값을 바꾸면 바로 적용된다(Apply 버튼 없음). 잘못된 값은 적용되지 않고, 빨간 글씨로 이유가 표시된다(예: `M² must be at least 1 (x and y).`).

| 컨트롤 | 설명 |
|--------|------|
| **Source** | `Laser (Gaussian, M²)` 또는 `LED (incoherent)` |
| **Preset** | `Custom`, `CARBIDE CB3-120W`(1030 nm, 지름 5 mm, M² 1.2), `PHAROS PH2-10W`(1030 nm, 3.3 mm, M² 1.2), `HeNe 632.8 nm (generic)`, `Green LED 530 nm (generic)`. 툴팁에 값의 출처가 있다. 값을 직접 고치면 `Custom`으로 바뀐다 |
| **Reset to ZMX defaults** | ZMX 주 파장, 빔 지름 = `ENPD`, waist 위치 0, M² = 1인 레이저로 되돌린다. 물체 거리도 ZMX 값으로 되돌린다 |

레이저 페이지:

| 컨트롤 | 설명 |
|--------|------|
| **Wavelength** | 파장 (nm) |
| **Waist radius w0x** / **w0y** | 1/e² waist 반경 (mm). `y = x`가 켜져 있으면 y가 x를 따른다. y를 직접 고치면 `y = x`가 꺼진다 |
| **Beam diameter 2·w0x** | x 방향 1/e² 지름. w0x와 연동 |
| **Waist position s** | waist 위치 (mm). 0 = 첫 면(SURF 1) 꼭짓점, 음수 = 그 앞쪽 |
| **M² x** / **M² y** | 빔 품질 인자 (≥ 1). `y = x` 연동은 w0와 같다 |
| **Object distance** + **∞** | 물체(마스크) 면의 거리, SURF 1 꼭짓점 기준 (mm). **∞**를 켜면 물체가 무한대에 있다. 레이저 자체의 waist 위치는 바뀌지 않고, 근축 요약과 마스크 위치에 쓰인다 |

LED 페이지:

| 컨트롤 | 설명 |
|--------|------|
| **Emitter size X** / **Y** | 직사각형 발광면의 x/y 전체 크기 (mm) |
| **Centre wavelength**, **FWHM** | 스펙트럼 중심 파장과 반치폭 (nm) |
| **Emission pattern** | `Lambertian cos^m θ`(파라미터 **Exponent m**) 또는 `Gaussian`(파라미터 **Divergence θ (rad)**). 패턴마다 파라미터 값을 따로 기억한다 |
| **Illumination** | `Direct` 또는 `Köhler`. `Köhler`이면 **Condenser f**(콘덴서 초점거리)가 켜진다 |
| **Distance to V1** | 발광면에서 SURF 1 꼭짓점까지 거리 (mm) |

물체 거리는 레이저 페이지의 **Object distance**와 LED의 **Distance to V1**이 함께 쓰는 값이며, **마지막으로 쓴 쪽이 이긴다**.
패널 아래 문구가 현재 값과 누가 썼는지 알려 준다(예: `Object distance 50 mm, written by the LED source (last write wins).`).

### 범위·격자 막대 (Simulation 탭 맨 위)

| 컨트롤 | 설명 |
|--------|------|
| **z 끝 (mm)** | z 범위의 끝(첫 면 꼭짓점 기준 s, mm). 측면도와 z 커서가 이 위치까지 간다 |
| **자동** | 켜져 있으면(기본) z 끝을 자동으로 정한다: 마지막 면, 또는 광원의 근축 상점(레이저는 출력 waist) 뒤에 여유를 더한 위치 중 먼 쪽. 끄면 **z 끝 (mm)**에 값을 직접 입력할 수 있다 |
| **격자 크기** | 파동 계산 격자 `256`, `512`(기본), `1024`, `2048`. 클수록 정확하지만 느리다. `2048`은 매우 느리다(캐시 한 번에 수십 초, 메모리 사용 큼) |
| **자동 확대** | 켜져 있으면(기본) 나이퀴스트 조건을 어길 때 격자를 두 배로 늘린다(최대 2048) |

z 끝을 범위 시작보다 앞에 두는 등 잘못된 값은 빨간 글씨(`z 끝 설정 실패: …`)로 알려 주고 이전 값을 유지한다.
ZMX 이미지면이 근축 초점보다 앞에 있는 렌즈(예: LA1131의 이미지면 `DISZ` 44.20 mm vs 근축 BFL 46.3 mm)도 **자동**이면 초점까지 볼 수 있다.

### 측면도 (z 커서)

- 가로축 `s (mm)`는 펼친 광로 좌표(s = 0이 SURF 1 꼭짓점), 세로축은 `y (mm)`다. 측면도는 y–z 평면을 보여 준다.
- 렌즈 단면(유리 영역은 색칠), 광선 다발(필드마다 색이 다름), 점선으로 그린 빔 포락선이 보인다.
- 렌즈 구경 등에서 막힌 광선은 마지막 위치에 `x` 표시가 붙는다.
- **빨간 세로선이 z 커서**다. 끌면 단면과 프로파일이 그 s로 따라간다. 커서는 z 범위 밖으로 나가지 않는다.
- 왼쪽 위 오버레이:
  - **Fan**: `Meridional`(자오면 부채, 광선 수는 항상 홀수로 맞춤) 또는 `Spiral`.
  - **Rays**: 광선 수(1–201, 기본 11).
  - **Fields**: 필드 목록 `x, y; x, y`. 유한 물체면 물체면 위치(mm), 무한 물체면 각도(도). 잘못 입력하면 테두리가 빨갛게 되고 툴팁이 이유를 알려 준다.

### 단면 (per-surface wave와 ABCD)

z 커서 위치의 세기 단면 두 개가 나란히 나온다.

| 패널 | 내용 |
|------|------|
| **Wave** | 면별 파동 전파 결과(렌즈 내부 포함, 회절 반영) |
| **Ideal (ABCD / Gaussian q)** | 근축 ABCD 행렬과 Gaussian q로 계산한 이상 기준. LED이면 `Ideal: no ABCD reference for LED` |

- 위쪽 머리글: `s = … mm · full (512×512)   w wave … × … mm   w ideal … × … mm` 형식으로 위치, 계산 단계, x/y 빔 반경을 보여 준다.
- 커서가 유리 안에 있으면 유리 영역이 색으로 겹쳐 그려진다.
- 미리보기 단계이면 `preview`(LED이면 `LED preview`) 배지가 붙고, 전체 격자 결과가 나오면 자동으로 바뀐다.
- 계산 중이면 `Building section…`, 경고(예: 나이퀴스트, caustic 근처)는 아래 노란 글씨로 나온다.

### x/y 프로파일

- 위아래 두 그래프 `I(x) (a.u.)`, `I(y) (a.u.)`. 주광선 픽셀을 지나는 x/y 단면이다.
- `wave`(실선)와 `ideal (ABCD)`(점선)를 겹쳐 그린다. LED이면 ideal 곡선이 없다.
- 아래 문구: `s = … mm`, `w_wave = (wx, wy) mm`, `w_ideal = (wx, wy) mm`.

### 상태 막대와 취소

- 왼쪽: `Cache: <상태>, <경과 시간> s`. 상태는 `Idle`, `Building preview`, `Preview ready`, `Building full grid`, `Ready`, `Build failed`, `Build cancelled`.
  레이저 광원·렌즈·범위·격자를 바꾸면 256² 미리보기 캐시를 먼저 만들고 이어서 전체 격자 캐시를 만든다.
- 가운데: 실행 중인 작업(`LED section`, `Mask imaging`)과 `n_done/n_total`, 진행 막대. 미리보기 단계이면 `(preview)`가 붙는다.
- **Cancel**: 표시 중인 작업을 취소한다. 작업이 없으면 진행 중인 캐시 빌드를 취소한다. 취소할 것이 없으면 비활성.

### Mask imaging 탭

광원이 비추는 투과 마스크가 렌즈를 지나 어떤 상이 되는지 계산한다.

| 컨트롤 | 설명 |
|--------|------|
| **파일** + **열기...** | 마스크 이미지(png, jpg, bmp, tif). 회색조/RGB 밝기 I를 진폭 투과율 t = √(I / I_max)로 바꾼다 |
| **마스크 폭** | 마스크 가로 전체 폭 (mm, 기본 5). 바꾸면 사용 중인 마스크가 그 폭으로 맞춰진다 |
| **내장** + **내장 마스크 생성** | `USAF 1951`, `격자 (진폭 정현)`, `격자 (세기 정현)`. 격자는 주기 수(1–128)를 정한다 |
| **출력 위치 s** + **근축 상면** | 상을 계산할 위치 s (mm). 처음에는 근축 상면을 따라가고, 값을 직접 입력하면 고정된다. **근축 상면**을 누르면 다시 따라간다 |
| **Abbe 점 수** | 부분 간섭 조명의 광원 점 개수(기본 500) |
| **결상 시작** / **다시 시작**, **취소** | 계산 시작·재시작·취소 |

- 아래 두 그림: `마스크 |t|²`와 `결상 세기`. 결과는 미리보기부터 나와 점점 정밀해지고, 진행 막대와 상태 문구가 함께 갱신된다.
- 레이저로 비출 때 마스크는 물체 거리 위치에 놓인다. 물체 거리가 무한대면 계산을 시작하지 않고 다음 안내를 띄운다.

  > 물체 거리가 무한대입니다. 마스크 결상에는 유한한 물체 거리가 필요합니다. Source 패널의 Object distance에서 ∞를 해제하고 거리를 입력하세요.

- LED로 비출 때는 **Distance to V1**이 마스크 거리다.
- 경고는 `경고 [코드] 내용` 형식으로 표시된다.

### Lens data 탭

| 영역 | 내용 |
|------|------|
| 면 표 | `#`, `Type`, `R (mm)`, `Thickness (mm)`, `Glass`, `Match`, `n`, `Semi-dia (mm)`, `Conic`, `Stop`. 평면 반지름과 무한 거리는 `∞` |
| **Match** 배지 | `exact`, `alias`, `proxy !`(가까운 대체 유리), `model !`(nd/vd로 만든 모델 유리), `missing !!`(해결 안 됨), `range !`(현재 파장이 데이터 범위 밖; 외삽하지 않음) |
| **Paraxial summary** | 축별 `EFL`, `BFL`, `FFL`, 주점 `H (s)`, `H′ (s)` |
| **Element matrices — Mondal [y, θ] form (e1)** | 요소별 A, B, C, D와 `det`(= n/n′). Mondal 교재와 같은 형식 |

경고는 `⚠`로, 로드 거부는 `⛔ Load rejected [코드]: 이유`로 표시된다.

## 5. 정확도와 검증

시험 기준값은 `tests/data/ac_constants.toml`에 있다.

| 항목 | 기준 |
|------|------|
| 근축 EFL vs 제조사 공칭값(스펙 PDF의 설계 파장) | ±0.5 % |
| Gaussian 빔 초점 반경 w0 (해석해) | ±2 % |
| Airy 패턴 (해석해) | ±2–3 % |
| 결상 차단 주파수 (해석해) | ±5 % |
| 에너지 보존 | ±1 % |
| 파동 vs ABCD 빔 반경 | ±2 % (LA1131 구면수차 때문에 BFL ± z_R 평면만 ±3 %) |

성능 목표:

| 항목 | 목표 |
|------|------|
| 레이저 단면 표시 (z 커서 이동) | ≤ 0.2 s (p95) |
| 설정 변경 후 256² 미리보기 캐시 | ≤ 0.2 s, 512² 전체 격자 ≤ 1.0 s |
| LED·마스크 | 0.2 s 안에 미리보기를 먼저 보여 주고 점진적으로 개선 |

## 6. 데이터 결정

- **아카이브**: ZMX 6,500개 중 6,334개를 읽고 166개를 거부한다(NSC, 미지원 표면 등). 거부 이유는 화면에 표시된다.
- **대체 유리 (proxy)**: 번들 DB에 없는 이름은 가까운 유리로 대신한다. **Lens data**의 Match가 `proxy !`로 표시된다.

  | ZMX 유리 | 대체 |
  |----------|------|
  | BAFN11 | Hoya BAF11 |
  | SK5 | N-SK5 |
  | FD10 | E-FD10 |
  | ECO550_E, ECO550M | ECO550 |
  | VIG06 | Vitron IG6 |

- **PTFE**: 거부한다.
- **BD-2**: 벤더 파일의 데이터(3–14 µm)를 그대로 쓴다. 범위를 벗어나는 알려진 오류 78건은 `tests/data/ac01_known_range_errors.csv`에 있다.
- **LED 발광면**: 모든 계산에서 직사각형이다(**Emitter size X/Y** = 전체 크기).
- **AL100200G**:
  - ZMX의 `NAME` 줄은 `AL75150G-A … f = 150.0000 mm`로 다른 부품의 이름이 복사되어 있다. 렌즈 데이터와 스펙 PDF는 EFL 200 mm(532 nm)이고, 검증은 PDF 값으로 한다. 이 파일을 열면 경고 `NAME 초점거리 불일치: NAME f = 150 mm, 계산 EFL = … mm (…%)`가 나온다.
  - 비구면 계수 A6가 다르다. PDF에 인쇄된 값은 6.696119e-13, ZMX `PARM 3`은 6.9611893658e-13이다(자릿수 전치로 보이며 약 4 % 차이). 계산에는 ZMX 값을 쓴다.
- **대체·별칭 유리의 EFL 오차** (공칭값 대비, 모두 ±0.5 % 이내):

  | 유리 | 사용 데이터 | 부품 | EFL 오차 |
  |------|-------------|------|----------|
  | D-ZK3M | CDGM D-ZK3 | 354060 / C220TMD-A / C240TMD-A | −0.462 % / −0.460 % / −0.460 % |
  | C79-80 | Malitson (용융 실리카) | ASL10142 | −0.040 % |
  | ZNSE | Connolly | AL72512-E1 | +0.281 % |

## 7. 알려진 제한

- **Fresnel 반사·코팅 손실 없음**: 면에서의 반사 손실을 계산하지 않는다. ZMX `COAT`는 무시한다.
- **스칼라 모델**: 편광을 다루지 않는다. NA > 0.5에서는 경고(`na_gt_0p5`)가 붙는다.
- **복굴절 재료**: 정상광(o) 굴절률만 쓴다.
- **M² ≠ 1 레이저로 비춘 마스크 결상**: 결맞음 조명(M² = 1)으로 계산하고 경고(`m2_not_modelled`)를 표시한다.
- **레이저로 비춘 마스크의 첫 상**: 레이저 캐시 빌드(미리보기 + 전체 격자)가 끝난 뒤에 계산을 시작한다. 레이저 설정을 바꾼 직후에는 첫 상이 약 1.5 s 뒤에 나온다.
- **마스크 미리보기 격자**: 256² 미리보기에서 조리개 수용 밖 빛을 손실로 세는 방식 때문에 512²로 자동 확대되는 경우가 있다(손실 계산 방식 개선은 보류).
- **ASM 위상 정밀도**: ASM 전달 함수의 위상을 float32로 계산하므로 위상 오차가 최대 2.4e-4 rad(장 기준 약 5e-5 상대)다.
- **PARAXIAL(이상 얇은 렌즈) 면**: ZMX에서는 나오지 않고 시험용 합성 렌즈에만 쓴다. 광선 OPL은 O(h⁴/f³)까지만 맞고, 파동 연산자는 주광선이 축 위에 있을 때만 정확하다.
- **경고 코드**: `proxy_glass`, `molded_glass`, `birefringent_o_only` 경고 코드는 단면 경고로 나오지 않는다. 대체·모델 유리는 **Lens data**의 Match 배지와 로드 경고 문구로 확인한다.
- **표면 모델**: 기본값 `ray`를 쓰며 GUI에서 바꾸는 컨트롤은 없다.
- **LED 단면의 좌표계**: LED 단면은 항상 항등(축 정렬) 좌표계로 보고된다.
- **캐시 비우기**: 캐시 정리는 프로세스 전체에 적용된다. 한 프로세스에 세션 하나(GUI 창 하나)를 전제한다.
- **기본 빔 취소**: 큰 FFT 한 번(약 1 s)은 중간에 끊을 수 없어 취소가 그만큼 늦을 수 있다.
- **상면 너머의 단면**: LED와 레이저(M²>1 포함) 모두 상면 너머 구간은 실제 파동 전파로 계산된다. 이미지면을 z 끝까지 옮긴 렌즈와 같은 계산이다.
- **상면 너머 LED 미리보기 속도**: LED 단면을 상면 너머(z 끝 쪽)에서 볼 때는 연장 구간 계산이 더해져 첫 미리보기가 상면 앞보다 느리다(예: 25 mm 연장에 약 +70 ms). 상면 앞에서는 영향이 없다.
- **측면도의 상면 너머 광선**: 마지막 면(이미지면)을 지난 광선은 마지막 구간을 z 끝까지 직선으로 연장해 그린 것이다. 그리기만 할 뿐 광선 추적은 하지 않으며, 상 공간이 공기일 때 정확하다. 막힌 광선은 연장하지 않는다.

## 8. 개발자용

```powershell
uv run pytest                                    # 기본: wip, archive, perf 마커 제외
uv run pytest -n 6                               # pytest-xdist 병렬
$env:QT_QPA_PLATFORM = "offscreen"; uv run pytest tests/unit/gui
uv run pytest tests/ac/test_ac15_cutoff.py       # 하나의 AC
uv run pytest --archive -m archive               # 전체 아카이브 (벤더 데이터 필요)
uv run pytest --perf -m perf -n 0                # 성능 (다른 작업이 없는 유휴 PC에서만)
uv run ruff check src tests
```

- 테스트 폴더: 수용 기준 `tests/ac/`(`test_ac01_archive_load.py` … `test_ac23_z_cursor.py`), 단위 `tests/unit/<모듈>/`, 결정 기록 `tests/decisions/`, 성능 `tests/perf/`, 계약 `tests/contracts/`.
- `--archive` 테스트는 데이터 루트에 벤더 폴더가 있어야 한다(`OPTRAY_DATA_ROOT` 참조).
- `--perf`는 `-n 0`으로, 다른 무거운 작업이 없을 때만 실행한다. 시간 측정 assert는 모두 `perf` 마커 아래에 있다.
- 계약은 `src/optray/contracts/`에 있다. 바꾸면 `uv run python scripts/contracts_snapshot.py --write`로 snapshot을 갱신한다.

### 개발자용 알려진 제한

- 계획의 `test_usaf_qualitative`(결상한 USAF 요소 대비가 단조 감소하는지 보는 시험)가 없다. `tests/unit/imaging/test_usaf.py`는 표적 형상만 검사한다. AC 게이트 항목은 아니다.
- lane 시절의 선택적 import shim이 남아 있다. `src/optray/gui/main_window.py`는 `LedFeed`를 선택적으로 import한다. 실패하면 로그만 남기고 LED 경로를 끄므로 import 오류가 가려질 수 있다. `src/optray/sources/gsm_pipeline.py`는 `PipelineCache.replay`에 `memo` 인자가 있는지 확인한다. 둘 다 동작에는 해가 없는 죽은 분기다.
- AC-21의 headless 분류기(`tests/ac/test_ac21_coverage.py`)는 시험 본문과 fixture만 보고, GUI를 늦게 import하는 모듈 수준 helper 함수(예: `_qapp()`)는 따라가지 않는다. 그런 helper를 부르는 시험도 headless로 세어진다. 지금 영향받는 시험은 없다(잠재 문제, lead가 수용).
