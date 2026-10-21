<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-10-21 | Updated: 2026-10-21 -->

# thorlabs

## Purpose
Thorlabs 공개 카탈로그의 부품별 CAD(STEP/SLDPRT), Zemax 광학 모델(ZMX), PDF 문서 아카이브(2026-10-08 수집 완료).
부품 29,644개, 약 180 GB. 시뮬레이터 입장에서는 **ZMX 5,684개가 핵심 입력 데이터**이고 PDF(스펙 시트)는 공칭값 검증용이다.

## Key Files
| File | Description |
|------|-------------|
| `README.md` | 자료 사용 안내 (폴더 구조, 카테고리, 파일 명명 규칙). 먼저 읽을 것 |
| `download_manifest.csv` | 부품 인덱스: `PartNumber, CategoryPath, FamilyUrl, CadType, CadPath, ZmxPath, Status, Message, UpdatedUtc` |
| `pdf_manifest.csv` | PDF별 종류, 원본 URL, 경로, SHA-256 |
| `pdf_coverage.csv` | 부품별 PDF 개수 |
| `DOWNLOAD_README.md` | 수집 스크립트 운영 문서 (시뮬레이터와 무관) |
| `*.ps1` | 수집·재분류·검증 스크립트 (자료 아님, 수정 금지) |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `Optics/` | 렌즈, 미러, 편광 광학 등 (부품 12,538개). 렌즈 ZMX 대부분이 여기 있다 (예: `Optics/Optical_Elements/Lenses/...`) |
| `Fiber/` | 파이버 콜리메이터 등 (예: `CFC*`, `F0*` 시리즈 ZMX) |
| `Light/` | 광원(레이저, LED 등 `Incoherent_Sources`) — 광원 사양 PDF 참고 가능 |
| `Imaging/`, `Light_Analysis/`, `Motion_Control/`, `Optomechanics/`, `Applications/` | 대부분 CAD만 있음 |
| `Uncategorized/` | 비어 있음 |
| `.download_state/` | 캐시·로그·분류 계획 (자료 아님) |

## For AI Agents

### Working In This Directory
- 읽기 전용. 부품 폴더 이동·삭제 금지.
- 부품 경로: `<Top>/<Sub>/.../<Family>/<PartNumber>/<PartNumber>.zmx`. `/` 같은 문자는 `_`로 바뀜 (`EDU-AFM1/M` → `EDU-AFM1_M`).
- ZMX 찾기: `download_manifest.csv`에서 `ZmxPath`가 비어 있지 않은 행을 필터한다. 재귀 탐색보다 훨씬 빠르다.
- 일부 경로가 260자를 넘는다. PowerShell 대신 Python `pathlib`(긴 경로 지원) 또는 Git Bash를 쓴다.
- ZMX는 대부분 UTF-16 LE(BOM). 상위 `AGENTS.md`의 "ZMX 파일 사실" 참조.
- Thorlabs ZMX는 표면별 `PARM`, `CONI`, 그리고 여러 개의 `WAVM`(같은 값 반복) 줄을 가진다. 가중치·중복 파장을 처리해야 한다.

### Common Patterns
- 검증용 대표 부품: `LA1131`(N-BK7 평볼록), `AL100200G`(EVENASPH 비구면, 532 nm 회절한계), `CFC11A-A`(파이버 콜리메이터).
- 주의: ZMX `NAME` 줄은 제조사 복사 오류가 있을 수 있다. 예: `AL100200G.zmx`의 `NAME`은 `AL75150G-A, f = 150 mm`이지만
  렌즈 데이터(R = 103.895 mm, N-BK7)와 `AL100200G.pdf`는 EFL 200.0 mm @532 nm다. 공칭값은 **부품 폴더의 PDF 도면**을 기준으로 삼는다
  (PDF는 `<Part>.pdf`, 단일 페이지, 텍스트 추출 가능. 설계 파장이 함께 적혀 있다: LA 계열 587.6 nm, AL 계열 532 nm).
- 13개 `.zmx`는 텍스트가 아니라 `EC 03 00 00`으로 시작하는 OpticStudio 바이너리 컨테이너다 (RC 반사 콜리메이터 9개, MVL7002, LMUL-10X-UVB, TTL200-UVB, TTL200MP).
  12개는 실제로 ZIP(`PK`)이다. 둘 다 텍스트 파서로 읽을 수 없다.
- `LA1131.zmx`처럼 ASCII(CRLF) 인코딩인 파일도 있다. BOM으로 판별한다.

## Dependencies

### Internal
- 상위 시뮬레이터의 ZMX 파서가 이 폴더의 `.zmx`를 읽는다.

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
