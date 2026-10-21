<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-10-21 | Updated: 2026-10-21 -->

# lightconversion

## Purpose
Light Conversion 펨토초 레이저·OPA·OPCPA·분광 시스템의 공개 사양, 도면 이미지, 성능 그래프, 데이터시트 PDF 아카이브(2026-10-08 수집).
광학 모델(ZMX)이나 CAD는 없다. 시뮬레이터에서는 **레이저 광원 파라미터(파장, 빔 지름, M², 발산각, 펄스 폭)의 참고 자료**로 쓴다.

## Key Files
| File | Description |
|------|-------------|
| `README.md` | 자료 사용 안내 |
| `index.csv` | 전체 파일 목록: `collected, category, family, is_option, model, product_url, asset_type, title, file, source_url, status`. 먼저 볼 것 |
| `index.md` | 제품별 요약 (사람용) |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `Femtosecond_Lasers/` | CARBIDE, PHAROS, FLINT 와 `_Options/` (하모닉 발생기 등) |
| `Wavelength-Tunable_Sources/` | I-OPA, ORPHEUS 계열, TOPAS 계열 |
| `OPCPA_Systems/` | ORPHEUS-OPCPA, OPCPA-HE |
| `Spectroscopy_Systems/` | HARPIA 계열 |
| `Lasers_for_Microscopy/` | CRONUS-2P, CRONUS-3P |
| `_catalogs/` | 여러 제품이 공유하는 카탈로그 PDF 10개 |
| `_tools/` | 수집 스크립트 (자료 아님) |

## For AI Agents

### Working In This Directory
- 읽기 전용. 모델별 사양은 `<Category>/<Family>/<Model>/specs.csv`(기계 판독용)에 있다.
- 광원 프리셋을 만들 때 `specs.csv`에서 중심 파장, 빔 지름, M² 값을 가져올 수 있다. 값과 단위는 표마다 다르니 직접 확인한다.

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
