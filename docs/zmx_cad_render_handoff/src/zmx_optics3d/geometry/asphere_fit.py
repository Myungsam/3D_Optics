"""짝수 비구면 피팅 (v0.7 플랜 §3.4, AC-5).

STEP의 B-spline 광학면을 정렬 좌표 (r, z) 표본으로 `SagFace`식에 맞춘다(`geometry/faces.py` 머리말):
    z = z0 + c·r² / (1 + √(1 − (1+k)·c²·r²)) + Σₙ Aₙ·rⁿ   (n = 4, 6, …, 16)
`scipy.optimize.least_squares`로 z0(정점), c = 1/R, A4…A16을 푼다. 반환 계수 `coeffs`는
`SagFace.coeffs` 순서(a1 = r² 계수 … a8 = r¹⁶ 계수, EVENASPH PARM 1…8)이고 a1 = 0이다.

코닉 k와 A4는 함께 풀지 않는다: 코닉 급수의 첫 항 (1+k)·c³·r⁴/8이 A4·r⁴와 같은 꼴이라 둘을 같이 풀면
k가 정해지지 않고 큰 A 계수들이 서로 상쇄하는 해가 나온다 — 잔차는 작아도 처방이 유일하지 않고
표본 반경 밖에서 sag가 크게 벗어난다(√ 정의역 밖 NaN까지). 그래서
- 기본(`fit_conic=False`): k를 `conic` 인자 값(기본 0)으로 **고정**하고 z0, c, A4…A16을 푼다.
- `fit_conic=True`: k를 풀고 **A4를 0으로 뺀다**(z0, c, k, A6…A16).
수렴은 `least_squares`의 status로 확인한다 — 반복 한도에 걸리거나 실패하면 `converged=False`와 사유
(`message`)를 결과에 싣고 `AsphereFitWarning`을 낸다. 그런 결과는 잔차와 무관하게 `ok`가 아니다.

잔차 임계값(기본 sag 최대 0.5 µm)은 **인자로** 받는다 — 이 모듈은 설정을 읽지 않는다(L0).
정규화: 계수는 r/r_max 다항식으로 풀고(조건수) 끝에 r_max^(2n)으로 되돌린다.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

DEFAULT_MAX_RESIDUAL_UM = 0.5
ORDERS = (4, 6, 8, 10, 12, 14, 16)  # A4…A16
_DOMAIN_PENALTY_MM = 1.0  # 코닉 제곱근 정의역 밖 표본의 잔차(피팅이 그쪽으로 가지 않게)
DEFAULT_MAX_NFEV = 20000


class AsphereFitWarning(UserWarning):
    """비구면 피팅이 수렴하지 않았다 (`AsphereFit.message`에 사유)."""


@dataclass(frozen=True)
class AsphereFit:
    """피팅 결과. 길이 mm, 잔차 µm. `ok` = 수렴했고 최대 잔차 ≤ `threshold_um`."""

    z0: float
    curvature: float
    conic: float
    coeffs: tuple[float, ...]  # SagFace.coeffs 순서 (r², r⁴, …, r¹⁶), r² 계수 = 0
    max_residual_um: float
    rms_residual_um: float
    threshold_um: float
    samples: int
    converged: bool = True
    message: str = ""  # 수렴하지 않았을 때 사유 (least_squares 메시지)
    conic_fitted: bool = False  # True면 k를 풀었고 A4 = 0이다

    @property
    def ok(self) -> bool:
        return self.converged and self.max_residual_um <= self.threshold_um

    @property
    def radius(self) -> float:
        return math.inf if self.curvature == 0.0 else 1.0 / self.curvature


def even_asphere_sag(r, curvature: float, conic: float, coeffs=()) -> np.ndarray:
    """정점 기준 sag (numpy 벡터). `coeffs`는 `SagFace.coeffs` 순서. 정의역 밖은 NaN."""
    r2 = np.asarray(r, dtype=np.float64) ** 2
    q = 1.0 - (1.0 + conic) * curvature * curvature * r2
    with np.errstate(invalid="ignore"):
        z = curvature * r2 / (1.0 + np.sqrt(q))
    z = np.where(q >= 0.0, z, np.nan)
    power = r2.copy()
    for a in coeffs:
        z = z + a * power
        power = power * r2
    return z


def _initial(r: np.ndarray, z: np.ndarray, scale: float) -> tuple[float, float]:
    """(z0, c) 초기값: z ≈ z0 + (c/2)·r² + b·r⁴ 선형 최소제곱(근축)."""
    u2 = (r / scale) ** 2
    design = np.column_stack((np.ones_like(u2), u2, u2 * u2))
    solution, *_ = np.linalg.lstsq(design, z, rcond=None)
    return float(solution[0]), float(2.0 * solution[1] / scale**2)


def fit_even_asphere(
    r,
    z,
    *,
    max_residual_um: float = DEFAULT_MAX_RESIDUAL_UM,
    fit_vertex: bool = True,
    z0: float = 0.0,
    conic: float = 0.0,
    fit_conic: bool = False,
    max_nfev: int = DEFAULT_MAX_NFEV,
) -> AsphereFit:
    """(r, z) 표본 → `AsphereFit`.

    `fit_vertex=False`면 정점 z0를 인자 값으로 고정한다. `fit_conic=False`(기본)면 코닉을 `conic`으로 고정하고
    A4…A16을 풀며, `True`면 코닉을 풀고(`conic`은 시작값) A4를 뺀다(모듈 docstring).
    """
    r = np.abs(np.asarray(r, dtype=np.float64).ravel())
    z = np.asarray(z, dtype=np.float64).ravel()
    orders = ORDERS[1:] if fit_conic else ORDERS
    if len(r) != len(z) or len(r) < len(ORDERS) + 3:
        raise ValueError(f"표본이 부족하다: {len(r)}개 (최소 {len(ORDERS) + 3})")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(z))):
        raise ValueError("표본에 유한하지 않은 값(NaN·∞)이 있다")
    scale = float(r.max())
    if not scale > 0.0:
        raise ValueError("표본이 모두 축 위에 있다")
    u2 = (r / scale) ** 2
    powers = np.column_stack([u2 ** (n // 2) for n in orders])  # (N, 7 또는 6): (r/r_max)^n

    def unpack(x):
        head = 1 if fit_vertex else 0
        vertex = x[0] if fit_vertex else z0
        if fit_conic:
            return vertex, x[head], x[head + 1], x[head + 2 :]
        return vertex, x[head], conic, x[head + 1 :]

    def residual(x):
        vertex, c_scaled, k, b = unpack(x)
        c = c_scaled / scale
        q = 1.0 - (1.0 + k) * c * c * r * r
        base = c * r * r / (1.0 + np.sqrt(np.maximum(q, 0.0)))
        model = vertex + base + powers @ b
        return np.where(q >= 0.0, model - z, _DOMAIN_PENALTY_MM)

    start_z0, start_c = _initial(r, z, scale)
    start = [start_c * scale, *([conic] if fit_conic else []), *np.zeros(len(orders))]
    if fit_vertex:
        start = [start_z0, *start]
    solution = least_squares(
        residual, np.asarray(start, dtype=np.float64), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev
    )
    converged = bool(solution.status > 0 and np.all(np.isfinite(solution.x)))
    message = "" if converged else f"비구면 피팅이 수렴하지 않았다 (status {solution.status}, 평가 {solution.nfev}회): {solution.message}"
    if not converged:
        warnings.warn(message, AsphereFitWarning, stacklevel=2)
    vertex, c_scaled, k, b = unpack(solution.x)
    curvature = float(c_scaled / scale)
    by_order = dict(zip(orders, b))
    coeffs = (0.0, *(float(by_order.get(n, 0.0) / scale**n) for n in ORDERS))
    errors = z - (vertex + even_asphere_sag(r, curvature, float(k), coeffs))
    errors = np.where(np.isfinite(errors), errors, np.inf)
    return AsphereFit(
        z0=float(vertex),
        curvature=curvature,
        conic=float(k),
        coeffs=coeffs,
        max_residual_um=float(np.abs(errors).max() * 1e3),
        rms_residual_um=float(np.sqrt(np.mean(errors**2)) * 1e3),
        threshold_um=float(max_residual_um),
        samples=int(len(r)),
        converged=converged,
        message=message,
        conic_fitted=bool(fit_conic),
    )
