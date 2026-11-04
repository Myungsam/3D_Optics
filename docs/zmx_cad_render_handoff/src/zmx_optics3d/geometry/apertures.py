"""조리개 판정 (Numba 호환). 원형, 사각(검출면), 타원."""

import math

from zmx_optics3d.jitconfig import kernel

APERTURE_CIRCULAR = 1
APERTURE_RECT = 2
APERTURE_ELLIPSE = 3


@kernel
def inside_circle(x, y, radius):
    """원형 조리개 안(경계 포함)인지. hypot으로 반경을 계산해 경계 근처 반올림 오차를 줄인다."""
    return math.hypot(x, y) <= radius


@kernel
def inside_rect(x, y, half_width, half_height):
    """중심이 원점인 사각 조리개 안(경계 포함)인지."""
    return abs(x) <= half_width and abs(y) <= half_height


@kernel
def inside_ellipse(x, y, semi_x, semi_y):
    """중심이 원점이고 축이 x·y에 정렬된 타원 조리개 안(경계 포함)인지.

    (x/semi_x)² + (y/semi_y)² ≤ 1을 곱셈 꼴 x²·semi_y² + y²·semi_x² ≤ (semi_x·semi_y)²로 계산해
    반축이 아주 작을 때 나눗셈으로 오차가 커지는 것을 피한다.
    """
    a = x * semi_y
    b = y * semi_x
    limit = semi_x * semi_y
    return a * a + b * b <= limit * limit
