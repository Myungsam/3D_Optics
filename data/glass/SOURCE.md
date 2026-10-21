# 유리 굴절률 DB 출처

- 저장소: https://github.com/polyanskiy/refractiveindex.info-database
- 고정 커밋: `c5c2f188e848453def5970e347399d653df2ffc2` (main, 2026-09-04)
- 라이선스: CC0-1.0 (퍼블릭 도메인 헌정). 재배포 제약 없음.
- 내려받은 날: 2026-10-21 (사용자 승인 3). 아카이브 sha256, 파일 수는 캐시의 `FETCH_INFO.json`에 있다.
- 사용 경로: `database/data/{main,glass,specs,other,organic}`, `database/catalog-nk.yml`.
  (`data-nk/`는 이 커밋에 없다.)
- `specs/<제조사>/optical/<이름>.yml` 항목은 제조사가 배포한 Zemax AGF 유리 카탈로그(Sellmeier 등 formula 2)에서
  옮겨 온 값이다. 이 PC에는 AGF가 없으므로 이 DB가 AGF의 간접 대용이다.
- 원본(raw) 공유 캐시: `%LOCALAPPDATA%/optray/glassdb-raw/c5c2f188/` (git과 OneDrive 밖, 읽기 전용으로 취급,
  모든 lane이 공유). 위치는 `OPTRAY_GLASSDB_RAW`로 바꿀 수 있다.
- 재현: `uv run python scripts/fetch_glass_db.py` (멱등, 커밋 검증, 오프라인이면 오류 종료).
- 이 폴더의 변환 결과(`parts/*.json` 등)는 W1 변환 lane이 만든다.
