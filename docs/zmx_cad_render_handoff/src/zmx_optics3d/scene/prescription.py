"""순차 처방(Prescription) 데이터 타입.

ZMX 파일의 표면 처방을 mm 기준 단위 변환만 거친 형태로 담는다. 광학계 설정
(ENPD·필드·상면 등)은 시뮬레이션에 쓰지 않고 검증 참고용으로만 보관한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GlassSpec:
    """GLAS 행. name은 카탈로그 재질 이름(MIRROR 포함), numbers는 이름 뒤 숫자 토큰.

    Zemax 모델유리 행은 `GLAS ___BLANK <solve> <pickup> nd vd dPgF ...` 순서라서
    numbers[2]가 nd, numbers[3]이 vd다. 카탈로그 재질에서는 이 값이 남아 있는
    이전 모델값일 수 있으므로 재질 조회에 실패했을 때만 쓴다.
    """

    name: str
    numbers: tuple[float, ...] = ()

    @property
    def is_mirror(self) -> bool:
        return self.name.upper() == "MIRROR"

    @property
    def model_nd(self) -> float | None:
        return self.numbers[2] if len(self.numbers) > 2 else None

    @property
    def model_vd(self) -> float | None:
        return self.numbers[3] if len(self.numbers) > 3 else None


@dataclass
class Surface:
    """한 표면의 처방. 길이는 mm, 곡률은 1/mm, PARM은 표면 종류에 맞게 mm 기준."""

    index: int
    type: str = "STANDARD"
    curvature: float = 0.0
    conic: float = 0.0
    thickness: float = 0.0
    semi_diameter: float = 0.0
    glass: GlassSpec | None = None
    is_stop: bool = False
    parms: dict[int, float] = field(default_factory=dict)
    comment: str = ""
    unsupported: list[str] = field(default_factory=list)
    # SQAP 사각 조리개 반폭 (x, y) mm. 실린드리컬 렌즈처럼 원형이 아닌 유효경을 이걸로 적는다.
    square_aperture: tuple[float, float] | None = None
    # CLAP 원형 유효경 반경 mm. DIAM(반지름)과 다르면 실제로 쓰는 구경이 면 크기보다 작다는 뜻이다.
    clear_aperture: float | None = None
    # OBDC 조리개 이심 (x, y) mm. OAP 거울이 모포물면의 어느 부분을 쓰는지를 이걸로 적는다.
    aperture_decenter: tuple[float, float] | None = None
    # MEMA 기계 반경 mm(렌즈 외경의 절반). 없거나 0이면 None. 추적 기하에는 쓰지 않고 STEP 교차검증·장착 외경에만 쓴다.
    mechanical_semi_diameter: float | None = None

    def parm(self, n: int) -> float:
        return self.parms.get(n, 0.0)


@dataclass
class Prescription:
    """순차 처방 전체. surfaces는 SURF 번호 순서다."""

    name: str
    unit: str
    length_scale_to_mm: float
    surfaces: list[Surface]
    mode: str = "SEQ"
    wavelengths_um: dict[int, float] = field(default_factory=dict)
    primary_wavelength: int | None = None
    entrance_pupil_diameter: float | None = None
    unsupported_global: list[str] = field(default_factory=list)
    source: str | None = None

    @property
    def primary_wavelength_um(self) -> float | None:
        if self.primary_wavelength is None:
            return None
        return self.wavelengths_um.get(self.primary_wavelength)

    def unsupported_report(self) -> dict[int, list[str]]:
        """표면 번호 → 해석하지 않은 키워드 목록 (없는 표면은 제외)."""
        return {s.index: list(s.unsupported) for s in self.surfaces if s.unsupported}
