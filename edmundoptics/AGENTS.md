<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-10-21 | Updated: 2026-10-21 -->

# edmundoptics

## Purpose
Edmund Optics 한국 사이트의 부품별 STEP CAD와 Zemax 광학 모델(ZMX) 아카이브(2026-10-13 수집 완료).
부품 11,607개, STEP 8,255개, **ZMX 816개**, 약 11.4 GB. PDF·스펙 표는 없다.

## Key Files
| File | Description |
|------|-------------|
| `README.md` | 자료 사용 안내 (수집 현황, 알려진 문제, 폴더 구조). 먼저 읽을 것 |
| `download_manifest.csv` | 부품 인덱스: `Top, RelativePath, PartID, PartNumber, Status, StepPath, ZmxPath, Message, CompletedUtc`. 11,753행 중 146행 중복 — `PartNumber`로 중복 제거하고 마지막 행을 쓴다 |
| `DOWNLOAD_README.md` | 수집 스크립트 운영 문서 |
| `*.ps1`, `*.py` | 수집·재확인 스크립트 (자료 아님, 수정 금지) |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `Optics/` | 렌즈(`Optical_Lenses/Achromatic_Lenses/...` 등) — ZMX 대부분 |
| `Imaging_Lenses/`, `Laser_Optics/`, `Microscopy/` | 결상 렌즈, 레이저 광학, 대물렌즈 |
| `Lasers/`, `라이트_and_조명/` | 광원 (대부분 파일 없음) |
| `Cameras/`, `Test_Targets/`, `Testing_and_Detection/`, `Lab_and_Production/`, `Optomechanics/`, `Imaging_Lens_Accessories/` | 대부분 STEP만 있거나 없음 |
| `Stereo_Cameras/` | 비어 있음 |
| `.download_state/` | 전체 부품 목록 `products.csv`, 로그 (자료 아님) |

## For AI Agents

### Working In This Directory
- 읽기 전용. 부품 경로: `<Top>/<Sub>/.../<PartNumber>/<PartNumber>.zmx`.
- 3,348개 부품 폴더는 비어 있다 (제조사가 파일 미제공).
- Edmund ZMX는 `VERS 171115` 형식이 많고, `TYPE` 줄 없이 STANDARD 면을 쓰며, `COAT`(코팅 이름), `MEMA`/`OEMA`(기구 반경) 줄이 섞여 있다.
  파서는 모르는 키워드를 무시해야 한다.

### Common Patterns
- 검증용 대표 부품: `Optics/Optical_Lenses/Achromatic_Lenses/45-089` (3 mm × 6 mm 색지움 이중렌즈, N-BAF10/N-SF10, λ = 0.5876 µm).

## Dependencies

### Internal
- 상위 시뮬레이터의 ZMX 파서가 이 폴더의 `.zmx`를 읽는다.

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
