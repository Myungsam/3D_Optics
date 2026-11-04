"""관측면 (플랜 v0.20 §1.3, AC-16): 씬 객체지만 사용자 항목이 아니고 사용자 PackedScene에 들어가지 않는다 (O1).

좌표는 `Detector`와 같다: 부품 로컬 z = 0 평면, 픽셀 (0, 0)은 (−W/2, −H/2) 모서리, x·y로 증가한다. 양면 모두 센다 (A14).
`extent="auto"`이면 크기는 계산 결과(파워 p 상자, §1.3)가 정하고 `width`·`height`는 수동으로 돌아갔을 때의 값이다.
"""

from __future__ import annotations

from dataclasses import dataclass

EXTENT_AUTO = "auto"
EXTENT_MANUAL = "manual"
EXTENTS = (EXTENT_AUTO, EXTENT_MANUAL)
RESOLUTIONS = (256, 512, 1024)  # 화면에서 고르는 해상도 (U5). API는 1–4096 아무 값이나 받는다(시험의 120² 등)
LED_PIXELS = (128, 128)  # LED만 비추는 면의 기본값 (U5)
MAX_PIXELS = 4096
DEFAULT_PIXELS = (512, 512)


@dataclass(frozen=True)
class ObservationPlane:
    width: float = 10.0
    height: float = 10.0
    pixels: tuple[int, int] = DEFAULT_PIXELS  # (nx, ny)
    extent: str = EXTENT_AUTO

    def __post_init__(self):
        if not (self.width > 0.0 and self.height > 0.0):
            raise ValueError("관측면 크기는 양수여야 함")
        nx, ny = (int(p) for p in self.pixels)
        if not (1 <= nx <= MAX_PIXELS and 1 <= ny <= MAX_PIXELS):
            raise ValueError(f"관측면 픽셀 수는 1–{MAX_PIXELS}")
        if self.extent not in EXTENTS:
            raise ValueError(f"관측면 크기 방식은 {EXTENTS} 중 하나: {self.extent!r}")
        object.__setattr__(self, "pixels", (nx, ny))

    @property
    def is_auto(self) -> bool:
        return self.extent == EXTENT_AUTO

    @property
    def pixel_pitch(self) -> tuple[float, float]:
        return self.width / self.pixels[0], self.height / self.pixels[1]
