"""사용자 설정 JSON (v0.7 플랜 §3.9).

- 기본값: 패키지의 `default_settings.json`. 사용자 파일
  `%APPDATA%\\zmx_optics3d\\settings.json`이 있으면 그 값이 항목별로 기본값을 덮는다.
- `library_root`(OneDrive): 벤더 STEP/ZMX, `_meta/`(사용자 확정 메타), `_policy/`(크롤 정책)만 둔다.
- `cache_root`(`%LOCALAPPDATA%\\zmx_optics3d`): 카탈로그 인덱스·페이지 스냅샷·메시 캐시·크롤 상태.
  여기는 OneDrive로 동기화되지 않으므로 다른 PC에서는 다시 저장·수집해야 한다(재생성 가능한 자료만 둔다).
- 경로 문자열의 `%VAR%`·`~`는 읽을 때 펼친다.
- `glass_catalogs`: 앱이 시작할 때 백그라운드로 읽는 재질 AGF 목록(파일 또는 폴더 — 폴더면 안의 `*.agf` 전부).
  상대 경로는 `library_root` 기준이고 기본값은 `_materials` 폴더다. 메뉴 "재질"에서 더하고 뺀다 (v0.7.1 AC-A).
- `observation`·`wave`(v0.20 §1.5): 관측면 자동 계산(U4, 기본 켜짐)·자동 예산·LED 정지 규칙과 파동 격자 상한.
- `view`(v1.1 §3.6): "보기" 메뉴의 도크 9개 보임·빔 튜브·광선 표시와 표시 광선 상한(1–100000). 도크 위치는 저장하지 않는다.
- 모르는 키와 잘못된 값은 `SettingsError`로 거부한다. 하위 계층(L0–L2)은 이 모듈을 import하지 않고
  여기서 채운 값을 인자로만 받는다.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from zmx_optics3d.scene.step_align import CrossCheckTolerances
from zmx_optics3d.scene.tolerance_model import PLAY_MODELS
from zmx_optics3d.sources.virtual import LED_CHUNK

SCHEMA_VERSION = 1
MIN_WAVE_GRID = 256  # wave.max_grid 하한
MIN_RAYS_M = 17  # wave.rays_m 하한
MAX_RAY_LIMIT = 100_000  # view.ray_limit 상한 (하한 1)
DEFAULTS_PATH = Path(__file__).with_name("default_settings.json")
CACHE_WARNING = (
    "%LOCALAPPDATA% 아래 페이지 스냅샷·캐시는 OneDrive로 동기화되지 않습니다 — "
    "다른 PC에서는 다시 저장·수집해야 합니다."
)


LLM_API_KEY_ENV = "ANTHROPIC_API_KEY"  # LLM 키는 환경변수로만 — 설정 파일에는 두지 않는다
LLM_DISABLED_MESSAGE = "LLM 경로 비활성, 수동 입력 템플릿(JSON/CSV)"


class SettingsError(ValueError):
    """설정 JSON 형식 오류."""


def llm_status(environ=None) -> tuple[bool, str]:
    """LLM 사용 가능 여부와 사유(v0.19 LLM 양식이 쓴다). SDK는 import하지 않고 설치 여부만 본다.

    앱(L6)은 tools를 import할 수 없어(같은 계층) 상태 표시는 여기서 한다.
    """
    import importlib.util

    environ = os.environ if environ is None else environ
    if not environ.get(LLM_API_KEY_ENV):
        return False, f"{LLM_DISABLED_MESSAGE} — 환경변수 {LLM_API_KEY_ENV}가 없음"
    if importlib.util.find_spec("anthropic") is None:
        return False, f"{LLM_DISABLED_MESSAGE} — anthropic 패키지 없음 (pip install -e .[llm])"
    return True, "LLM 추출 사용 가능"


@dataclass(frozen=True)
class CrossCheckSettings:
    """STEP ↔ ZMX 교차검증 허용오차 (§3.3, §7). 곡률 반경은 max(상대, 절대)."""

    radius_rel: float
    radius_abs_mm: float
    center_thickness_mm: float
    diameter_mm: float
    axis_tilt_mrad: float


@dataclass(frozen=True)
class AsphereFitSettings:
    max_sag_residual_um: float


@dataclass(frozen=True)
class MeshLevel:
    """삼각화 선형·각도 편차와 몸체별 삼각형 예산 (§3.1)."""

    linear_deflection_mm: float
    angular_deflection_rad: float
    triangle_budget: int


@dataclass(frozen=True)
class MeshSettings:
    fine: MeshLevel
    coarse: MeshLevel


@dataclass(frozen=True)
class SnapSettings:
    """지름 틈새 c ≤ max_diametral_clearance_mm면 자동 장착, ≤ candidate_window_mm면 확인 후 장착 (§3.5).

    `max_shoulder_gap_mm`: 보어 끝에서 안착 턱까지 허용하는 최대 축 거리(나사 끝 홈 등,
    `scene.mechanical.SEAT_MAX_GAP_MM`의 조정 가능한 기본값). `scene`은 `io`를 import하지 않으므로
    호출자가 `find_seat_candidates`·`seat_from_face_click`의 인자로 넘긴다.
    `play_model`(v0.17): 스냅 틈새·보어 폭으로 만드는 렌즈 dx·dy 놀이의 모델 — `io.tolerance_library.build_spec(play_model=)`.
    """

    max_diametral_clearance_mm: float
    candidate_window_mm: float
    max_shoulder_gap_mm: float
    play_model: str  # v0.17: 렌즈 보어 안 놀이 모델 `PLAY_MODELS`(disk 기본 · ring · square = v0.16) — 라이브러리 사양 만들기에 넘긴다


@dataclass(frozen=True)
class CollisionSettings:
    """드래그 간섭 검사 부분 스텝·이분·프레임 예산 (§3.6)."""

    substep_mm: float
    max_bisections: int
    frame_budget_ms: float
    catch_up_ms: float


@dataclass(frozen=True)
class LlmSettings:
    model: str


@dataclass(frozen=True)
class CrawlSettings:
    """정책 파일에 crawl_delay_s가 없을 때 쓰는 요청 간 지연."""

    default_delay_s: float


NonNegativeFloat = float  # 0 이상 실수 (0 = 끔) — `_check_scalar`가 형 이름으로 가른다
FractionFloat = float  # 0과 1 사이 (양 끝 제외)
SignedInt = int  # 음수도 되는 정수 (예: fft_workers −1 = 모든 코어)


@dataclass(frozen=True)
class ObservationSettings:
    """관측면 계산 (v0.20 §1.5): 자동 계산(U4)·자동 크기 p(U5)·자동 예산·LED 정지 규칙."""

    auto_recompute: bool
    auto_debounce_ms: int
    auto_led_ray_cap: int
    auto_budget_s: float
    auto_max_mm: float
    auto_power_fraction: FractionFloat
    led_sigma_target: NonNegativeFloat
    led_time_budget_s: NonNegativeFloat


@dataclass(frozen=True)
class WaveSettings:
    """파동 전파 격자 (v0.20 §1.2): 전체 실행의 격자 상한, 광선 격자 M, FFT 작업자 수."""

    max_grid: int
    rays_m: int
    fft_workers: SignedInt


@dataclass(frozen=True)
class DockVisibility:
    """"보기" 메뉴 도크 9개의 보임(v1.1 §3.6). 필드 순서 = 메뉴 순서. 조합 비교 도크는 없다(늘 숨김)."""

    scene: bool
    pose: bool
    results: bool
    warnings: bool
    spec: bool
    analysis: bool
    report: bool
    tolerance: bool
    observation: bool


@dataclass(frozen=True)
class ViewSettings:
    """"보기" 메뉴 상태(v1.1 §3.6): 도크 보임, 빔 튜브·광선 표시, 뷰포트에 그릴 광선 수 상한(1–`MAX_RAY_LIMIT`)."""

    docks: DockVisibility
    beam_tubes: bool
    rays: bool
    ray_limit: int


@dataclass(frozen=True)
class Settings:
    schema_version: int
    library_root: str
    cache_root: str
    cross_check: CrossCheckSettings
    asphere_fit: AsphereFitSettings
    mesh: MeshSettings
    snap: SnapSettings
    collision: CollisionSettings
    llm: LlmSettings
    crawl: CrawlSettings
    glass_catalogs: tuple[str, ...]
    observation: ObservationSettings
    wave: WaveSettings
    view: ViewSettings

    @property
    def library_path(self) -> Path:
        return _expand(self.library_root)

    @property
    def cache_path(self) -> Path:
        return _expand(self.cache_root)

    @property
    def policy_dir(self) -> Path:
        return self.library_path / "_policy"

    @property
    def meta_dir(self) -> Path:
        return self.library_path / "_meta"

    @property
    def mesh_cache_dir(self) -> Path:
        return self.cache_path / "mesh_cache"

    @property
    def index_dir(self) -> Path:
        return self.cache_path / "index"

    @property
    def pages_dir(self) -> Path:
        return self.cache_path / "pages"

    @property
    def crawl_state_dir(self) -> Path:
        return self.cache_path / "crawl_state"

    @property
    def library_pages_dir(self) -> Path:
        """사용자가 브라우저로 저장한 제조사 페이지 `<library>/pages/<vendor>/` (수동 경로, M4)."""
        return self.library_path / "pages"

    def glass_catalog_path(self, entry: str) -> Path:
        """`glass_catalogs` 항목 → 경로(상대 경로는 라이브러리 기준)."""
        path = _expand(entry)
        return path if path.is_absolute() else self.library_path / path

    def glass_catalog_files(self) -> list[Path]:
        """읽을 AGF 파일들(목록 순서, 폴더는 이름순, 중복 제거). 없는 폴더는 건너뛰고 없는 파일은 그대로 둔다(읽을 때 오류로 알린다)."""
        files: list[Path] = []
        for entry in self.glass_catalogs:
            path = self.glass_catalog_path(entry)
            if path.is_dir():
                found = sorted((p for p in path.iterdir() if p.suffix.lower() == ".agf" and p.is_file()), key=lambda p: p.name.lower())
            elif path.suffix.lower() == ".agf" or path.exists():
                found = [path]
            else:
                found = []
            files.extend(p for p in found if p not in files)
        return files

    def page_roots(self) -> dict[str, Path]:
        """저장 페이지 뿌리 이름 → 폴더. 이름은 `io.spec_library.ROOT_LIBRARY`·`ROOT_CACHE`·`ROOT_ARCHIVE`와 같다.
        "archive"(v0.11)는 라이브러리 뿌리 — 제조사 아카이브(thorlabs/·edmundoptics/·lightconversion/)가 그 밑에 있다."""
        return {"library": self.library_pages_dir, "cache": self.pages_dir, "archive": self.library_path}


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(path)))


def user_settings_path() -> Path:
    """사용자 설정 파일 위치 `%APPDATA%\\zmx_optics3d\\settings.json`."""
    base = os.environ.get("APPDATA", os.path.expanduser("~"))
    return Path(base) / "zmx_optics3d" / "settings.json"


def _build(cls, data, where: str):
    if not isinstance(data, dict):
        raise SettingsError(f"{where}: 객체여야 한다")
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise SettingsError(f"{where}: 모르는 키 {unknown}")
    missing = sorted(names - set(data))
    if missing:
        raise SettingsError(f"{where}: 빠진 키 {missing}")
    values = {}
    for f in fields(cls):
        value = data[f.name]
        key = f"{where}.{f.name}" if where else f.name
        # from __future__ annotations라 f.type은 형 이름 문자열이다
        if f.type in _TYPES:
            value = _build(_TYPES[f.type], value, key)
        else:
            value = _check_scalar(f.type, value, key)
        values[f.name] = value
    return cls(**values)


_TYPES = {
    cls.__name__: cls
    for cls in (
        CrossCheckSettings,
        AsphereFitSettings,
        MeshLevel,
        MeshSettings,
        SnapSettings,
        CollisionSettings,
        LlmSettings,
        CrawlSettings,
        ObservationSettings,
        WaveSettings,
        DockVisibility,
        ViewSettings,
    )
}


def _check_scalar(type_name, value, key: str):
    if type_name in ("tuple[str, ...]",):
        if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) and item for item in value):
            raise SettingsError(f"{key}: 빈 문자열이 아닌 문자열의 목록이어야 한다")
        return tuple(value)
    if type_name in ("bool", bool):
        if not isinstance(value, bool):
            raise SettingsError(f"{key}: true 또는 false여야 한다")
        return value
    if type_name == "SignedInt":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SettingsError(f"{key}: 정수여야 한다")
        return value
    if type_name == "NonNegativeFloat":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
            raise SettingsError(f"{key}: 0 이상의 실수여야 한다")
        return float(value)
    if type_name == "FractionFloat":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
            raise SettingsError(f"{key}: 0과 1 사이의 실수여야 한다")
        return float(value)
    if type_name in ("int", int):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SettingsError(f"{key}: 0 이상의 정수여야 한다")
        return value
    if type_name in ("float", float):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise SettingsError(f"{key}: 양의 실수여야 한다")
        return float(value)
    if type_name in ("str", str):
        if not isinstance(value, str) or not value:
            raise SettingsError(f"{key}: 빈 문자열이 아닌 문자열이어야 한다")
        return value
    raise SettingsError(f"{key}: 지원하지 않는 형 {type_name}")


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def settings_from_dict(data: dict) -> Settings:
    """완전한 설정 딕셔너리를 검증해 `Settings`로 만든다."""
    if not isinstance(data, dict):
        raise SettingsError("설정 최상위는 객체여야 한다")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise SettingsError(f"schema_version은 {SCHEMA_VERSION}이어야 한다: {data.get('schema_version')!r}")
    settings = _build(Settings, data, "")
    if settings.snap.candidate_window_mm < settings.snap.max_diametral_clearance_mm:
        raise SettingsError("snap.candidate_window_mm는 snap.max_diametral_clearance_mm 이상이어야 한다")
    if settings.snap.play_model not in PLAY_MODELS:
        raise SettingsError(f"snap.play_model: one of {PLAY_MODELS}: {settings.snap.play_model!r}")
    # v0.20 범위 (CP-C L7): LED 계산은 청크 단위, 파동 격자는 2의 거듭제곱, 광선 격자 M은 가드 8의 반 격자가 서야 한다
    if settings.observation.auto_led_ray_cap < LED_CHUNK:
        raise SettingsError(f"observation.auto_led_ray_cap: {LED_CHUNK} 이상이어야 한다")
    max_grid = settings.wave.max_grid
    if max_grid < MIN_WAVE_GRID or max_grid & (max_grid - 1):
        raise SettingsError(f"wave.max_grid: {MIN_WAVE_GRID} 이상인 2의 거듭제곱이어야 한다")
    if settings.wave.rays_m < MIN_RAYS_M:
        raise SettingsError(f"wave.rays_m: {MIN_RAYS_M} 이상이어야 한다")
    if not 1 <= settings.view.ray_limit <= MAX_RAY_LIMIT:
        raise SettingsError(f"view.ray_limit: 1 이상 {MAX_RAY_LIMIT} 이하여야 한다")
    return settings


def settings_to_dict(settings: Settings) -> dict:
    return asdict(settings)


def default_settings_dict() -> dict:
    return json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))


def default_settings() -> Settings:
    return settings_from_dict(default_settings_dict())


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    """기본값 위에 사용자 설정 파일(있으면)을 항목별로 덮어 읽는다.

    `path`가 None이면 `user_settings_path()`를 쓴다. 파일이 없으면 기본값이다.
    """
    path = Path(path) if path is not None else user_settings_path()
    data = default_settings_dict()
    if path.is_file():
        try:
            override = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SettingsError(f"{path}: JSON 오류 {exc}") from exc
        if not isinstance(override, dict):
            raise SettingsError(f"{path}: 최상위는 객체여야 한다")
        data = _merge(data, override)
    return settings_from_dict(data)


def cross_check_tolerances(settings: Settings) -> CrossCheckTolerances:
    """설정의 `cross_check`·`asphere_fit` → `scene.step_align.CrossCheckTolerances`(§3.3 — scene은 인자로만 받는다)."""
    check = settings.cross_check
    return CrossCheckTolerances(
        radius_rel=check.radius_rel,
        radius_abs_mm=check.radius_abs_mm,
        center_thickness_mm=check.center_thickness_mm,
        diameter_mm=check.diameter_mm,
        axis_tilt_mrad=check.axis_tilt_mrad,
        sag_residual_um=settings.asphere_fit.max_sag_residual_um,
    )


def save_settings(settings: Settings, path: str | os.PathLike | None = None) -> Path:
    """설정을 결정적 JSON(키 정렬, 들여쓰기 2, LF)으로 저장하고 경로를 돌려준다."""
    path = Path(path) if path is not None else user_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(settings_to_dict(settings), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path
