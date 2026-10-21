# optray

Zemax `.zmx` 렌즈 파일을 읽어 레이저·LED 광원에 대한 광선 추적과 파동 광학(Gaussian beam, 회절) 빔 단면을 계산하는 Python 데스크톱 시뮬레이터.

- 렌즈 내부·외부 ray 경로 정밀 추적, 근축 ABCD/Gaussian q 비교
- 면별 파동 전파로 빔 단면, PSF, 마스크 결상 재현
- Python 3.12, uv, PySide6, numpy/scipy (CPU)

## 설치

```powershell
uv sync
uv run python -c "import optray, numpy, scipy, PySide6, pyqtgraph"
```

## 환경 변수

| 변수 | 의미 |
|------|------|
| `OPTRAY_DATA_ROOT` | 벤더 데이터(`thorlabs/`, `edmundoptics/`, `lightconversion/`)가 있는 폴더. 없으면 저장소 루트 |
| `OPTRAY_WORKTREE` | lane worktree 경로. 테스트가 `optray` import 위치를 검사한다 |
| `UV_PROJECT_ENVIRONMENT` | venv 위치 (worktree마다 하나) |
| `UV_CACHE_DIR`, `UV_LINK_MODE` | 공유 uv 캐시와 `hardlink` |
| `OMC_STATE_DIR` | OMC 상태·handoff 공용 폴더 |
| `LOCALAPPDATA` | 출력·캐시는 `%LOCALAPPDATA%\optray` 아래에 둔다 (OneDrive 밖) |

## 테스트

```powershell
uv run ruff check src tests
uv run pytest -q -n 6 tests/unit tests/decisions tests/ac -m "not slow and not perf and not archive"
uv run pytest -q -m slow tests/imaging/test_cutoff.py
$env:QT_QPA_PLATFORM = "offscreen"; uv run pytest -q tests/gui
uv run pytest --archive -m archive -q
uv run pytest --perf -m perf -q
uv run optray
```

기본 실행(`uv run pytest`)은 `wip`, `archive`, `perf` 마커를 제외한다.

## 주의

벤더 폴더는 읽기 전용이며 재귀 탐색하지 않는다. 부품은 `download_manifest.csv`로 찾는다.
