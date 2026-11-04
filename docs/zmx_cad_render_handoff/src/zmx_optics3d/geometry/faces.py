"""Face 수학: sag·기울기·법선·교점(Numba 호환 스칼라 함수)과 파이썬 face 기술자.

모든 좌표는 face 로컬 좌표다. Sag face는 정점이 원점, +z가 광축이고 z = sag(x, y)다.
    sag = c·r² / (1 + √(1 − (1+k)·c²·r²)) + Σₙ aₙ·r²ⁿ   (n = 1…8, EVENASPH PARM n)
법선은 Sag·Annulus에서 +z 쪽, Cylinder(림)에서 바깥쪽을 향한다. 광선 방향에 맞춘 법선
뒤집기는 상호작용 커널이 맡는다.

Sag 교점
- 비구면 항이 없는 코닉(평면·구면·포물면 포함): 코닉 sag 가지의 해석해 중 조리개 안의
  첫 근을 Newton으로 다듬는다.
- 비구면: 조리개 원기둥(r ≤ r_max)과 sag 범위 슬랩(z_lo ≤ z ≤ z_hi)으로 광선 구간을 좁히고,
  구간을 나눠 g(t) = z(t) − sag의 첫 부호 변화를 찾는다. 한 구간 안에서 g′의 부호가 바뀌면
  극값을 이분법으로 찾아 숨은 이중 교점도 잡는다. 찾은 구간에서는 코닉 해석해를 초기값으로
  구간 보호 Newton을 돌린다.
Newton 종료 조건은 |Δt| ≤ 1e-15·max(1, |t|)다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zmx_optics3d.jitconfig import kernel

FACE_SAG = 1
FACE_CYLINDER = 2
FACE_ANNULUS = 3
FACE_BICONIC = 4
FACE_ODD_ASPHERE = 5
FACE_TOROID = 6
# 기구물 흡수 메시(삼각형 BVH). 기술자 `MeshFace`와 교점 커널은 geometry/mesh_bvh.py에 있다 —
# solids가 이 모듈을 import하므로 여기서 BVH를 끌어오면 순환한다.
FACE_MESH = 7

ODD_VERTEX_RADIUS = 1e-9  # 이보다 r이 작으면 정점 극한식을 쓴다 (x/r이 불안정해지는 구간)

N_ASPHERE = 8
NEWTON_REL_STEP = 1e-15
NEWTON_MAX_ITER = 100
POLISH_MAX_ITER = 8
SIGN_SCAN_INTERVALS = 16
DEFAULT_T_MIN = 1e-9

STATUS_MISS = 0
STATUS_STEP = 1  # |Δt| ≤ NEWTON_REL_STEP·max(1, |t|)로 수렴
STATUS_BRACKET = 2  # 구간 폭 또는 반복 한도가 부동소수점 한계에 도달
STATUS_EXACT = 3  # 잔차가 정확히 0

_EPS = 2.220446049250313e-16
_TINY = 1e-300


@kernel
def sag_eval(x, y, c, k, coeffs):
    """(ok, z, ∂z/∂x, ∂z/∂y). 코닉 제곱근 인수 1 − (1+k)c²r²가 0 이하이면 ok=False."""
    r2 = x * x + y * y
    q = 1.0 - (1.0 + k) * c * c * r2
    if q <= 0.0:
        return False, 0.0, 0.0, 0.0
    s = math.sqrt(q)
    dz_dr2 = 0.5 * c / s  # d/d(r²) [c r² / (1 + s)] = c / (2s)
    poly = 0.0
    dpoly = 0.0
    for n in range(N_ASPHERE, 0, -1):
        a = coeffs[n - 1]
        poly = (poly + a) * r2
        dpoly = dpoly * r2 + n * a
    slope = dz_dr2 + dpoly
    return True, c * r2 / (1.0 + s) + poly, 2.0 * x * slope, 2.0 * y * slope


@kernel
def sag_normal(x, y, c, k, coeffs):
    """(ok, nx, ny, nz): +z 쪽을 향하는 단위 법선."""
    ok, _, zx, zy = sag_eval(x, y, c, k, coeffs)
    if not ok:
        return False, 0.0, 0.0, 0.0
    inv = 1.0 / math.sqrt(1.0 + zx * zx + zy * zy)
    return True, -zx * inv, -zy * inv, inv


@kernel
def sag_hessian(x, y, c, k, coeffs):
    """(ok, ∂²z/∂x², ∂²z/∂x∂y, ∂²z/∂y²).

    sag = f(ρ), ρ = r²이면 z_xx = 2f′ + 4x²f″, z_xy = 4xy·f″, z_yy = 2f′ + 4y²f″이고
    코닉 항은 f′ = c/(2s), f″ = (1+k)c³/(4s³), s = √(1 − (1+k)c²ρ)다.
    """
    r2 = x * x + y * y
    kk = 1.0 + k
    q = 1.0 - kk * c * c * r2
    if q <= 0.0:
        return False, 0.0, 0.0, 0.0
    s = math.sqrt(q)
    p1 = 0.0
    p2 = 0.0
    for n in range(N_ASPHERE, 0, -1):
        a = coeffs[n - 1]
        p1 = p1 * r2 + n * a
        if n >= 2:
            p2 = p2 * r2 + n * (n - 1) * a
    f1 = 0.5 * c / s + p1
    f2 = 0.25 * kk * c * c * c / (s * q) + p2
    return True, 2.0 * f1 + 4.0 * x * x * f2, 4.0 * x * y * f2, 2.0 * f1 + 4.0 * y * y * f2


@kernel
def toroid_eval(x, y, cy, ky, rotation):
    """(ok, z, ∂z/∂x, ∂z/∂y) — y-z 평면의 코닉 곡선을 y에 평행한 축 둘레로 돌린 토로이달.

    회전축은 정점에서 z로 rotation만큼 떨어져 있고, 암시식은 x² + (z − R)² = (R − z_c(y))²다.
    여기서 z_c는 y 방향 코닉 sag다. u = R − z_c, w = sign(u)·√(u² − x²)로 두면 z = R − w이고,
    부호 있는 w 덕분에 오목 토로이달(R < 0)도 같은 식으로 풀린다. x = 0에서 z = z_c(y)로 돌아온다.
    v0.2는 y 곡선의 비구면 다항식을 지원하지 않는다(파라미터 칸 16개를 넘는다).
    """
    qy = 1.0 - (1.0 + ky) * cy * cy * y * y
    if qy <= 0.0:
        return False, 0.0, 0.0, 0.0
    sy = math.sqrt(qy)
    zc = cy * y * y / (1.0 + sy)
    dzc = cy * y / sy  # dz_c/dy
    u = rotation - zc
    disc = u * u - x * x
    if disc <= 0.0:
        return False, 0.0, 0.0, 0.0
    w = math.copysign(math.sqrt(disc), u)
    return True, rotation - w, x / w, u * dzc / w


@kernel
def toroid_normal(x, y, cy, ky, rotation):
    """(ok, nx, ny, nz): +z 쪽을 향하는 단위 법선."""
    ok, _, zx, zy = toroid_eval(x, y, cy, ky, rotation)
    if not ok:
        return False, 0.0, 0.0, 0.0
    inv = 1.0 / math.sqrt(1.0 + zx * zx + zy * zy)
    return True, -zx * inv, -zy * inv, inv


@kernel
def toroid_hessian(x, y, cy, ky, rotation):
    """(ok, ∂²z/∂x², ∂²z/∂x∂y, ∂²z/∂y²).

    w² = u² − x²에서 w_x = −x/w, w_y = u·u_y/w이므로
    z_xx = u²/w³, z_xy = x·u·z_c′/w³, z_yy = (u·z_c″ − z_c′²)/w + u²·z_c′²/w³다.
    x = 0에서 각각 1/u, 0, z_c″로 돌아온다(회전원 곡률과 y 곡선 곡률).
    """
    qy = 1.0 - (1.0 + ky) * cy * cy * y * y
    if qy <= 0.0:
        return False, 0.0, 0.0, 0.0
    sy = math.sqrt(qy)
    zc = cy * y * y / (1.0 + sy)
    dzc = cy * y / sy
    d2zc = cy / (qy * sy)
    u = rotation - zc
    disc = u * u - x * x
    if disc <= 0.0:
        return False, 0.0, 0.0, 0.0
    w = math.copysign(math.sqrt(disc), u)
    w3 = w * w * w
    zxx = u * u / w3
    zxy = x * u * dzc / w3
    zyy = (u * d2zc - dzc * dzc) / w + u * u * dzc * dzc / w3
    return True, zxx, zxy, zyy


@kernel
def odd_sag(x, y, c, k, coeffs):
    """(ok, z) — 홀수차 비구면의 sag 값만. 정점이 첨점이어도 값 자체는 정의된다(z(0) = 0).

    첨점에서 정의되지 않는 것은 법선·Hessian이지 값이 아니다. 값과 기울기를 함께 거부하면
    축상 광선(모든 표본점이 r = 0)이 통째로 miss가 되는데, 그 광선이 바로 기준 광선이다.
    """
    r2 = x * x + y * y
    q = 1.0 - (1.0 + k) * c * c * r2
    if q <= 0.0:
        return False, 0.0
    r = math.sqrt(r2)
    poly = 0.0
    for n in range(N_ASPHERE, 0, -1):
        poly = (poly + coeffs[n - 1]) * r
    return True, c * r2 / (1.0 + math.sqrt(q)) + poly


@kernel
def odd_eval(x, y, c, k, coeffs):
    """(ok, z, ∂z/∂x, ∂z/∂y) — 코닉 + Σ aₙ·rⁿ (n = 1…8, 홀수차 포함).

    짝수 비구면(SagFace)이 r²의 다항식인 것과 달리 여기서는 r 자체의 다항식이라 r¹·r³ 항이 있다.
    r¹ 항이 있으면 정점에서 기울기가 방향마다 달라져(∂z/∂x = a₁·x/r) 법선이 정의되지 않으므로,
    r이 ODD_VERTEX_RADIUS보다 작고 a₁ ≠ 0이면 정의역 밖으로 돌려준다. a₁ = 0이면
    dP/dr ÷ r → 2·a₂ 극한이 유한해 정점에서도 매끄럽다.
    """
    r2 = x * x + y * y
    q = 1.0 - (1.0 + k) * c * c * r2
    if q <= 0.0:
        return False, 0.0, 0.0, 0.0
    s = math.sqrt(q)
    r = math.sqrt(r2)
    poly = 0.0
    dpoly = 0.0  # dP/dr
    for n in range(N_ASPHERE, 0, -1):
        a = coeffs[n - 1]
        poly = (poly + a) * r
        dpoly = dpoly * r + n * a
    if r > ODD_VERTEX_RADIUS:
        slope_over_r = dpoly / r
    elif coeffs[0] != 0.0:
        return False, 0.0, 0.0, 0.0  # r¹ 항이 있는 정점은 첨점이라 법선이 없다
    else:
        slope_over_r = 2.0 * coeffs[1]  # lim(r→0) (dP/dr)/r
    dz_dr2 = 0.5 * c / s  # 코닉 항의 d/d(r²)
    return True, c * r2 / (1.0 + s) + poly, x * (2.0 * dz_dr2 + slope_over_r), y * (2.0 * dz_dr2 + slope_over_r)


@kernel
def odd_normal(x, y, c, k, coeffs):
    """(ok, nx, ny, nz): +z 쪽을 향하는 단위 법선."""
    ok, _, zx, zy = odd_eval(x, y, c, k, coeffs)
    if not ok:
        return False, 0.0, 0.0, 0.0
    inv = 1.0 / math.sqrt(1.0 + zx * zx + zy * zy)
    return True, -zx * inv, -zy * inv, inv


@kernel
def odd_hessian(x, y, c, k, coeffs):
    """(ok, ∂²z/∂x², ∂²z/∂x∂y, ∂²z/∂y²).

    코닉 항은 sag_hessian과 같고(f′ = c/2s, f″ = (1+k)c³/4s³ — ρ = r²에 대한 미분),
    다항식 항은 P(r)이라 ∂²P/∂x² = P″·x²/r² + P′·y²/r³, ∂²P/∂x∂y = x·y·(P″/r² − P′/r³)다.
    정점에서는 a₁ = 0일 때 이 값들이 각각 2·a₂와 0으로 수렴한다.
    """
    r2 = x * x + y * y
    kk = 1.0 + k
    q = 1.0 - kk * c * c * r2
    if q <= 0.0:
        return False, 0.0, 0.0, 0.0
    s = math.sqrt(q)
    r = math.sqrt(r2)
    f1 = 0.5 * c / s
    f2 = 0.25 * kk * c * c * c / (s * q)
    dpoly = 0.0  # dP/dr
    d2poly = 0.0  # d²P/dr²
    for n in range(N_ASPHERE, 0, -1):
        a = coeffs[n - 1]
        dpoly = dpoly * r + n * a
        if n >= 2:
            d2poly = d2poly * r + n * (n - 1) * a
    if r > ODD_VERTEX_RADIUS:
        slope_over_r = dpoly / r
        pxx = d2poly * x * x / r2 + slope_over_r * y * y / r2
        pyy = d2poly * y * y / r2 + slope_over_r * x * x / r2
        pxy = x * y * (d2poly - slope_over_r) / r2
    elif coeffs[0] != 0.0:
        return False, 0.0, 0.0, 0.0
    else:
        pxx = pyy = 2.0 * coeffs[1]
        pxy = 0.0
    return True, 2.0 * f1 + 4.0 * x * x * f2 + pxx, 4.0 * x * y * f2 + pxy, 2.0 * f1 + 4.0 * y * y * f2 + pyy


@kernel
def biconic_eval(x, y, cx, cy, kx, ky):
    """(ok, z, ∂z/∂x, ∂z/∂y). 바이코닉 sag는 x·y 방향 곡률과 코닉이 따로다.

        S = cx·x² + cy·y²,  Q = 1 − (1+kx)·cx²·x² − (1+ky)·cy²·y²,  z = S / (1 + √Q)

    cy = ky = 0이면 y 방향으로 곧은 실린드리컬 면이고, cx = cy·kx = ky면 회전대칭 코닉과 같다.
    비구면 다항식 항은 v0.2 범위 밖이라 넣지 않는다(회전대칭 비구면은 SagFace를 쓴다).
    """
    xx = x * x
    yy = y * y
    a = (1.0 + kx) * cx * cx
    b = (1.0 + ky) * cy * cy
    q = 1.0 - a * xx - b * yy
    if q <= 0.0:
        return False, 0.0, 0.0, 0.0
    s = math.sqrt(q)
    u = 1.0 + s
    total = cx * xx + cy * yy
    # z = S/u, u_x = s_x = −a·x/s
    sx = -a * x / s
    sy = -b * y / s
    zx = 2.0 * cx * x / u - total * sx / (u * u)
    zy = 2.0 * cy * y / u - total * sy / (u * u)
    return True, total / u, zx, zy


@kernel
def biconic_normal(x, y, cx, cy, kx, ky):
    """(ok, nx, ny, nz): +z 쪽을 향하는 단위 법선."""
    ok, _, zx, zy = biconic_eval(x, y, cx, cy, kx, ky)
    if not ok:
        return False, 0.0, 0.0, 0.0
    inv = 1.0 / math.sqrt(1.0 + zx * zx + zy * zy)
    return True, -zx * inv, -zy * inv, inv


@kernel
def biconic_hessian(x, y, cx, cy, kx, ky):
    """(ok, ∂²z/∂x², ∂²z/∂x∂y, ∂²z/∂y²).

    z = S/u, u = 1 + √Q이므로 z_xx = S_xx/u − 2·S_x·u_x/u² − S·u_xx/u² + 2·S·u_x²/u³이고
    s_xx = −a/s − a²x²/s³, s_xy = −a·b·x·y/s³다 (a = (1+kx)cx², b = (1+ky)cy²).
    """
    xx = x * x
    yy = y * y
    a = (1.0 + kx) * cx * cx
    b = (1.0 + ky) * cy * cy
    q = 1.0 - a * xx - b * yy
    if q <= 0.0:
        return False, 0.0, 0.0, 0.0
    s = math.sqrt(q)
    u = 1.0 + s
    s3 = s * s * s
    total = cx * xx + cy * yy
    sx = -a * x / s
    sy = -b * y / s
    sxx = -a / s - a * a * xx / s3
    syy = -b / s - b * b * yy / s3
    sxy = -a * b * x * y / s3
    u2 = u * u
    u3 = u2 * u
    zxx = 2.0 * cx / u - 2.0 * (2.0 * cx * x) * sx / u2 - total * sxx / u2 + 2.0 * total * sx * sx / u3
    zyy = 2.0 * cy / u - 2.0 * (2.0 * cy * y) * sy / u2 - total * syy / u2 + 2.0 * total * sy * sy / u3
    zxy = -((2.0 * cx * x) * sy + (2.0 * cy * y) * sx) / u2 - total * sxy / u2 + 2.0 * total * sx * sy / u3
    return True, zxx, zxy, zyy


@kernel
def quadratic_roots(a, b_half, c0):
    """a·t² + 2·b_half·t + c0 = 0의 실근 (ok, t_small, t_large). |a| > 0이어야 한다."""
    disc = b_half * b_half - a * c0
    if disc < 0.0:
        return False, 0.0, 0.0
    q = -(b_half + math.copysign(math.sqrt(disc), b_half))
    if q == 0.0:
        return True, 0.0, 0.0
    t1 = q / a
    t2 = c0 / q
    if t1 <= t2:
        return True, t1, t2
    return True, t2, t1


@kernel
def conic_candidates(ox, oy, oz, dx, dy, dz, c, k):
    """코닉 sag 가지 교점 후보 (개수, t1, t2), t1 ≤ t2.

    sag 가지는 암시식 c(x² + y² + (1+k)z²) − 2z = 0 중 1 − (1+k)·c·z ≥ 0인 쪽이다.
    """
    kk = 1.0 + k
    a = c * (dx * dx + dy * dy + kk * dz * dz)
    b_half = c * (ox * dx + oy * dy + kk * oz * dz) - dz
    c0 = c * (ox * ox + oy * oy + kk * oz * oz) - 2.0 * oz
    if abs(a) <= _TINY:
        if abs(b_half) <= _TINY:
            return 0, 0.0, 0.0
        t = -c0 / (2.0 * b_half)
        if 1.0 - kk * c * (oz + t * dz) >= 0.0:
            return 1, t, 0.0
        return 0, 0.0, 0.0
    ok, t1, t2 = quadratic_roots(a, b_half, c0)
    if not ok:
        return 0, 0.0, 0.0
    on1 = 1.0 - kk * c * (oz + t1 * dz) >= 0.0
    on2 = 1.0 - kk * c * (oz + t2 * dz) >= 0.0
    if on1 and on2:
        return 2, t1, t2
    if on1:
        return 1, t1, 0.0
    if on2:
        return 1, t2, 0.0
    return 0, 0.0, 0.0


@kernel
def conic_root(ox, oy, oz, dx, dy, dz, c, k, t_min):
    """비구면 항을 뺀 코닉 sag 가지와의 첫 교점 (ok, t), t > t_min."""
    n, t1, t2 = conic_candidates(ox, oy, oz, dx, dy, dz, c, k)
    if n >= 1 and t1 > t_min:
        return True, t1
    if n == 2 and t2 > t_min:
        return True, t2
    return False, 0.0


@kernel
def cylinder_interval(ox, oy, dx, dy, radius):
    """광선이 z축 원기둥(반경 radius) 안에 있는 구간 (ok, t_enter, t_exit)."""
    a = dx * dx + dy * dy
    c0 = ox * ox + oy * oy - radius * radius
    if a <= _TINY:
        if c0 <= 0.0:
            return True, -math.inf, math.inf
        return False, 0.0, 0.0
    return quadratic_roots(a, ox * dx + oy * dy, c0)


@kernel
def sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t):
    """(ok, g, dg/dt), g(t) = z(t) − sag(x(t), y(t))."""
    ok, z, zx, zy = sag_eval(ox + t * dx, oy + t * dy, c, k, coeffs)
    return ok, oz + t * dz - z, dz - (zx * dx + zy * dy)


@kernel
def _all_zero(values):
    for i in range(values.shape[0]):
        if values[i] != 0.0:
            return False
    return True


@kernel
def _polish_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, t):
    """해석해 근처에서 Newton으로 다듬는다 (status, t, last_step)."""
    last_step = 0.0
    for _ in range(POLISH_MAX_ITER):
        ok, g, gp = sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t)
        if not ok or gp == 0.0:
            return STATUS_MISS, t, last_step
        if g == 0.0:
            return STATUS_EXACT, t, 0.0
        last_step = -g / gp
        t += last_step
        if abs(last_step) <= NEWTON_REL_STEP * max(1.0, abs(t)):
            return STATUS_STEP, t, last_step
    return STATUS_BRACKET, t, last_step


@kernel
def _refine_sag_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, a, b, ga, t_min):
    """g(a)와 g(b)의 부호가 다른 구간에서 구간 보호 Newton (status, t, last_step)."""
    ok_conic, t_conic = conic_root(ox, oy, oz, dx, dy, dz, c, k, t_min)
    t = t_conic if (ok_conic and a < t_conic < b) else 0.5 * (a + b)
    last_step = math.inf
    for _ in range(NEWTON_MAX_ITER):
        ok, g, gp = sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t)
        if ok:
            if g == 0.0:
                return STATUS_EXACT, t, 0.0
            if (g < 0.0) == (ga < 0.0):
                a = t
                ga = g
            else:
                b = t
            t_new = t - g / gp if gp != 0.0 else 0.5 * (a + b)
            if not (a < t_new < b):
                t_new = 0.5 * (a + b)
        else:
            t_new = 0.5 * (a + b)
        last_step = t_new - t
        t = t_new
        if abs(last_step) <= NEWTON_REL_STEP * max(1.0, abs(t)):
            return STATUS_STEP, t, last_step
        if b - a <= 4.0 * _EPS * max(1.0, abs(t)):
            return STATUS_BRACKET, t, last_step
    return STATUS_BRACKET, t, last_step


@kernel
def _slope_sign_change(ox, oy, oz, dx, dy, dz, c, k, coeffs, a, b, gpa):
    """[a, b]에서 g′의 부호가 바뀌는 점(g의 극값)을 이분법으로 찾는다."""
    for _ in range(200):
        m = 0.5 * (a + b)
        ok, _, gpm = sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, m)
        if not ok:
            break
        if (gpm < 0.0) == (gpa < 0.0):
            a = m
            gpa = gpm
        else:
            b = m
        if b - a <= 4.0 * _EPS * max(1.0, abs(m)):
            break
    return 0.5 * (a + b)


@kernel
def intersect_sag(ox, oy, oz, dx, dy, dz, c, k, coeffs, r_max, z_lo, z_hi, t_min):
    """Sag face와의 첫 교점 (status, t, last_step). status가 STATUS_MISS면 교점 없음."""
    if _all_zero(coeffs):
        n, t1, t2 = conic_candidates(ox, oy, oz, dx, dy, dz, c, k)
        for j in range(n):
            t_c = t1 if j == 0 else t2
            if t_c <= t_min or math.hypot(ox + t_c * dx, oy + t_c * dy) > r_max:
                continue
            status, t, last_step = _polish_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_c)
            if status != STATUS_MISS:
                return status, t, last_step
        return STATUS_MISS, 0.0, 0.0

    ok, ta, tb = cylinder_interval(ox, oy, dx, dy, r_max)
    if not ok:
        return STATUS_MISS, 0.0, 0.0
    if abs(dz) > _TINY:
        s0 = (z_lo - oz) / dz
        s1 = (z_hi - oz) / dz
        if s0 > s1:
            s0, s1 = s1, s0
        ta = max(ta, s0)
        tb = min(tb, s1)
    elif oz < z_lo or oz > z_hi:
        return STATUS_MISS, 0.0, 0.0
    ta = max(ta, t_min)
    if not (tb > ta) or math.isinf(tb):
        return STATUS_MISS, 0.0, 0.0

    step = (tb - ta) / SIGN_SCAN_INTERVALS
    t_prev = ta
    ok_prev, g_prev, gp_prev = sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev)
    for i in range(1, SIGN_SCAN_INTERVALS + 1):
        t_next = tb if i == SIGN_SCAN_INTERVALS else ta + i * step
        ok_next, g_next, gp_next = sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_next)
        if ok_prev and ok_next:
            if g_prev == 0.0 and t_prev > t_min:
                return STATUS_EXACT, t_prev, 0.0
            if g_prev != 0.0 and g_next != 0.0:
                if (g_prev < 0.0) != (g_next < 0.0):
                    return _refine_sag_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev, t_next, g_prev, t_min)
                if gp_prev != 0.0 and gp_next != 0.0 and (gp_prev < 0.0) != (gp_next < 0.0):
                    t_ext = _slope_sign_change(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev, t_next, gp_prev)
                    ok_ext, g_ext, _ = sag_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_ext)
                    if ok_ext and g_ext == 0.0 and t_ext > t_min:
                        return STATUS_EXACT, t_ext, 0.0
                    if ok_ext and g_ext != 0.0 and (g_ext < 0.0) != (g_prev < 0.0):
                        return _refine_sag_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev, t_ext, g_prev, t_min)
            if g_next == 0.0:
                return STATUS_EXACT, t_next, 0.0
        t_prev = t_next
        ok_prev = ok_next
        g_prev = g_next
        gp_prev = gp_next
    return STATUS_MISS, 0.0, 0.0


@kernel
def toroid_residual(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t):
    """(ok, g, dg/dt), g(t) = z(t) − sag(x(t), y(t))."""
    ok, z, zx, zy = toroid_eval(ox + t * dx, oy + t * dy, cy, ky, rotation)
    return ok, oz + t * dz - z, dz - (zx * dx + zy * dy)


@kernel
def _refine_toroid_root(ox, oy, oz, dx, dy, dz, cy, ky, rotation, a, b, ga):
    """g(a)와 g(b)의 부호가 다른 구간에서 구간 보호 Newton (status, t, last_step)."""
    t = 0.5 * (a + b)
    last_step = math.inf
    for _ in range(NEWTON_MAX_ITER):
        ok, g, gp = toroid_residual(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t)
        if ok:
            if g == 0.0:
                return STATUS_EXACT, t, 0.0
            if (g < 0.0) == (ga < 0.0):
                a = t
                ga = g
            else:
                b = t
            t_new = t - g / gp if gp != 0.0 else 0.5 * (a + b)
            if not (a < t_new < b):
                t_new = 0.5 * (a + b)
        else:
            t_new = 0.5 * (a + b)
        last_step = t_new - t
        t = t_new
        if abs(last_step) <= NEWTON_REL_STEP * max(1.0, abs(t)):
            return STATUS_STEP, t, last_step
        if b - a <= 4.0 * _EPS * max(1.0, abs(t)):
            return STATUS_BRACKET, t, last_step
    return STATUS_BRACKET, t, last_step


@kernel
def intersect_toroid(ox, oy, oz, dx, dy, dz, cy, ky, rotation, r_max, z_lo, z_hi, t_min):
    """토로이달과의 첫 교점 (status, t, last_step). STATUS_MISS면 교점 없음."""
    ok, ta, tb = cylinder_interval(ox, oy, dx, dy, r_max)
    if not ok:
        return STATUS_MISS, 0.0, 0.0
    if abs(dz) > _TINY:
        s0 = (z_lo - oz) / dz
        s1 = (z_hi - oz) / dz
        if s0 > s1:
            s0, s1 = s1, s0
        ta = max(ta, s0)
        tb = min(tb, s1)
    elif oz < z_lo or oz > z_hi:
        return STATUS_MISS, 0.0, 0.0
    ta = max(ta, t_min)
    if not (tb > ta) or math.isinf(tb):
        return STATUS_MISS, 0.0, 0.0

    step = (tb - ta) / SIGN_SCAN_INTERVALS
    t_prev = ta
    ok_prev, g_prev, gp_prev = toroid_residual(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t_prev)
    for i in range(1, SIGN_SCAN_INTERVALS + 1):
        t_next = tb if i == SIGN_SCAN_INTERVALS else ta + i * step
        ok_next, g_next, gp_next = toroid_residual(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t_next)
        if ok_prev and ok_next:
            if g_prev == 0.0 and t_prev > t_min:
                return STATUS_EXACT, t_prev, 0.0
            if g_prev != 0.0 and g_next != 0.0:
                if (g_prev < 0.0) != (g_next < 0.0):
                    return _refine_toroid_root(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t_prev, t_next, g_prev)
                if gp_prev != 0.0 and gp_next != 0.0 and (gp_prev < 0.0) != (gp_next < 0.0):
                    a = t_prev
                    b = t_next
                    gpa = gp_prev
                    for _ in range(200):
                        m = 0.5 * (a + b)
                        ok_m, _, gpm = toroid_residual(ox, oy, oz, dx, dy, dz, cy, ky, rotation, m)
                        if not ok_m:
                            break
                        if (gpm < 0.0) == (gpa < 0.0):
                            a = m
                            gpa = gpm
                        else:
                            b = m
                        if b - a <= 4.0 * _EPS * max(1.0, abs(m)):
                            break
                    t_ext = 0.5 * (a + b)
                    ok_ext, g_ext, _ = toroid_residual(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t_ext)
                    if ok_ext and g_ext == 0.0 and t_ext > t_min:
                        return STATUS_EXACT, t_ext, 0.0
                    if ok_ext and g_ext != 0.0 and (g_ext < 0.0) != (g_prev < 0.0):
                        return _refine_toroid_root(ox, oy, oz, dx, dy, dz, cy, ky, rotation, t_prev, t_ext, g_prev)
            if g_next == 0.0:
                return STATUS_EXACT, t_next, 0.0
        t_prev = t_next
        ok_prev = ok_next
        g_prev = g_next
        gp_prev = gp_next
    return STATUS_MISS, 0.0, 0.0


@kernel
def odd_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t):
    """(ok, g, dg/dt), g(t) = z(t) − sag(x(t), y(t)).

    값은 odd_sag로 구해 첨점 정점에서도 살린다. 기울기는 첨점에서 정의되지 않지만, 그 자리를
    지나는 광선은 축상(dx = dy = 0)이라 기울기 항이 0이므로 dg/dt = dz가 정확하다. 비축상으로
    첨점을 정확히 지나는 경우는 측도 0이고, 그때도 구간 보호 Newton이 이분법으로 되돌린다.
    """
    x = ox + t * dx
    y = oy + t * dy
    ok, z = odd_sag(x, y, c, k, coeffs)
    if not ok:
        return False, 0.0, 0.0
    ok_slope, _, zx, zy = odd_eval(x, y, c, k, coeffs)
    slope_term = zx * dx + zy * dy if ok_slope else 0.0
    return True, oz + t * dz - z, dz - slope_term


@kernel
def _refine_odd_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, a, b, ga):
    """g(a)와 g(b)의 부호가 다른 구간에서 구간 보호 Newton (status, t, last_step).

    홀수차 항이 있으면 코닉 해석해가 좋은 초기값이 아니므로 구간 중점에서 시작한다.
    """
    t = 0.5 * (a + b)
    last_step = math.inf
    for _ in range(NEWTON_MAX_ITER):
        ok, g, gp = odd_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t)
        if ok:
            if g == 0.0:
                return STATUS_EXACT, t, 0.0
            if (g < 0.0) == (ga < 0.0):
                a = t
                ga = g
            else:
                b = t
            t_new = t - g / gp if gp != 0.0 else 0.5 * (a + b)
            if not (a < t_new < b):
                t_new = 0.5 * (a + b)
        else:
            t_new = 0.5 * (a + b)
        last_step = t_new - t
        t = t_new
        if abs(last_step) <= NEWTON_REL_STEP * max(1.0, abs(t)):
            return STATUS_STEP, t, last_step
        if b - a <= 4.0 * _EPS * max(1.0, abs(t)):
            return STATUS_BRACKET, t, last_step
    return STATUS_BRACKET, t, last_step


@kernel
def intersect_odd(ox, oy, oz, dx, dy, dz, c, k, coeffs, r_max, z_lo, z_hi, t_min):
    """홀수차 비구면과의 첫 교점 (status, t, last_step). STATUS_MISS면 교점 없음.

    구조는 intersect_sag의 비구면 경로와 같다: 조리개 원기둥과 sag 슬랩으로 구간을 좁히고
    부호 변화를 스캔한 뒤, 한 구간에서 g′의 부호가 바뀌면 극값을 찾아 숨은 이중 교점도 잡는다.
    """
    ok, ta, tb = cylinder_interval(ox, oy, dx, dy, r_max)
    if not ok:
        return STATUS_MISS, 0.0, 0.0
    if abs(dz) > _TINY:
        s0 = (z_lo - oz) / dz
        s1 = (z_hi - oz) / dz
        if s0 > s1:
            s0, s1 = s1, s0
        ta = max(ta, s0)
        tb = min(tb, s1)
    elif oz < z_lo or oz > z_hi:
        return STATUS_MISS, 0.0, 0.0
    ta = max(ta, t_min)
    if not (tb > ta) or math.isinf(tb):
        return STATUS_MISS, 0.0, 0.0

    step = (tb - ta) / SIGN_SCAN_INTERVALS
    t_prev = ta
    ok_prev, g_prev, gp_prev = odd_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev)
    for i in range(1, SIGN_SCAN_INTERVALS + 1):
        t_next = tb if i == SIGN_SCAN_INTERVALS else ta + i * step
        ok_next, g_next, gp_next = odd_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_next)
        if ok_prev and ok_next:
            if g_prev == 0.0 and t_prev > t_min:
                return STATUS_EXACT, t_prev, 0.0
            if g_prev != 0.0 and g_next != 0.0:
                if (g_prev < 0.0) != (g_next < 0.0):
                    return _refine_odd_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev, t_next, g_prev)
                if gp_prev != 0.0 and gp_next != 0.0 and (gp_prev < 0.0) != (gp_next < 0.0):
                    a = t_prev
                    b = t_next
                    gpa = gp_prev
                    for _ in range(200):
                        m = 0.5 * (a + b)
                        ok_m, _, gpm = odd_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, m)
                        if not ok_m:
                            break
                        if (gpm < 0.0) == (gpa < 0.0):
                            a = m
                            gpa = gpm
                        else:
                            b = m
                        if b - a <= 4.0 * _EPS * max(1.0, abs(m)):
                            break
                    t_ext = 0.5 * (a + b)
                    ok_ext, g_ext, _ = odd_residual(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_ext)
                    if ok_ext and g_ext == 0.0 and t_ext > t_min:
                        return STATUS_EXACT, t_ext, 0.0
                    if ok_ext and g_ext != 0.0 and (g_ext < 0.0) != (g_prev < 0.0):
                        return _refine_odd_root(ox, oy, oz, dx, dy, dz, c, k, coeffs, t_prev, t_ext, g_prev)
            if g_next == 0.0:
                return STATUS_EXACT, t_next, 0.0
        t_prev = t_next
        ok_prev = ok_next
        g_prev = g_next
        gp_prev = gp_next
    return STATUS_MISS, 0.0, 0.0


@kernel
def biconic_residual(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t):
    """(ok, g, dg/dt), g(t) = z(t) − sag(x(t), y(t))."""
    ok, z, zx, zy = biconic_eval(ox + t * dx, oy + t * dy, cx, cy, kx, ky)
    return ok, oz + t * dz - z, dz - (zx * dx + zy * dy)


@kernel
def _refine_biconic_root(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, a, b, ga):
    """g(a)와 g(b)의 부호가 다른 구간에서 구간 보호 Newton (status, t, last_step).

    바이코닉은 일반적으로 해석근이 없어(암시식에 x²z² 항이 남는다) 코닉 해석해를 초기값으로
    쓸 수 없다. 구간 중점에서 시작해 Newton 스텝이 구간을 벗어나면 이분법으로 되돌린다.
    """
    t = 0.5 * (a + b)
    last_step = math.inf
    for _ in range(NEWTON_MAX_ITER):
        ok, g, gp = biconic_residual(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t)
        if ok:
            if g == 0.0:
                return STATUS_EXACT, t, 0.0
            if (g < 0.0) == (ga < 0.0):
                a = t
                ga = g
            else:
                b = t
            t_new = t - g / gp if gp != 0.0 else 0.5 * (a + b)
            if not (a < t_new < b):
                t_new = 0.5 * (a + b)
        else:
            t_new = 0.5 * (a + b)
        last_step = t_new - t
        t = t_new
        if abs(last_step) <= NEWTON_REL_STEP * max(1.0, abs(t)):
            return STATUS_STEP, t, last_step
        if b - a <= 4.0 * _EPS * max(1.0, abs(t)):
            return STATUS_BRACKET, t, last_step
    return STATUS_BRACKET, t, last_step


@kernel
def intersect_biconic(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, r_max, z_lo, z_hi, t_min):
    """바이코닉 face와의 첫 교점 (status, t, last_step). STATUS_MISS면 교점 없음.

    조리개 원기둥(r ≤ r_max)과 sag 범위 슬랩으로 광선 구간을 좁힌 뒤 부호 변화를 스캔한다.
    한 구간 안에서 g′의 부호가 바뀌면 극값을 이분법으로 찾아 숨은 이중 교점도 잡는다.
    """
    ok, ta, tb = cylinder_interval(ox, oy, dx, dy, r_max)
    if not ok:
        return STATUS_MISS, 0.0, 0.0
    if abs(dz) > _TINY:
        s0 = (z_lo - oz) / dz
        s1 = (z_hi - oz) / dz
        if s0 > s1:
            s0, s1 = s1, s0
        ta = max(ta, s0)
        tb = min(tb, s1)
    elif oz < z_lo or oz > z_hi:
        return STATUS_MISS, 0.0, 0.0
    ta = max(ta, t_min)
    if not (tb > ta) or math.isinf(tb):
        return STATUS_MISS, 0.0, 0.0

    step = (tb - ta) / SIGN_SCAN_INTERVALS
    t_prev = ta
    ok_prev, g_prev, gp_prev = biconic_residual(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t_prev)
    for i in range(1, SIGN_SCAN_INTERVALS + 1):
        t_next = tb if i == SIGN_SCAN_INTERVALS else ta + i * step
        ok_next, g_next, gp_next = biconic_residual(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t_next)
        if ok_prev and ok_next:
            if g_prev == 0.0 and t_prev > t_min:
                return STATUS_EXACT, t_prev, 0.0
            if g_prev != 0.0 and g_next != 0.0:
                if (g_prev < 0.0) != (g_next < 0.0):
                    return _refine_biconic_root(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t_prev, t_next, g_prev)
                if gp_prev != 0.0 and gp_next != 0.0 and (gp_prev < 0.0) != (gp_next < 0.0):
                    a = t_prev
                    b = t_next
                    gpa = gp_prev
                    for _ in range(200):
                        m = 0.5 * (a + b)
                        ok_m, _, gpm = biconic_residual(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, m)
                        if not ok_m:
                            break
                        if (gpm < 0.0) == (gpa < 0.0):
                            a = m
                            gpa = gpm
                        else:
                            b = m
                        if b - a <= 4.0 * _EPS * max(1.0, abs(m)):
                            break
                    t_ext = 0.5 * (a + b)
                    ok_ext, g_ext, _ = biconic_residual(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t_ext)
                    if ok_ext and g_ext == 0.0 and t_ext > t_min:
                        return STATUS_EXACT, t_ext, 0.0
                    if ok_ext and g_ext != 0.0 and (g_ext < 0.0) != (g_prev < 0.0):
                        return _refine_biconic_root(ox, oy, oz, dx, dy, dz, cx, cy, kx, ky, t_prev, t_ext, g_prev)
            if g_next == 0.0:
                return STATUS_EXACT, t_next, 0.0
        t_prev = t_next
        ok_prev = ok_next
        g_prev = g_next
        gp_prev = gp_next
    return STATUS_MISS, 0.0, 0.0


@kernel
def intersect_cylinder(ox, oy, oz, dx, dy, dz, radius, z0, z1, t_min):
    """z축 원기둥 옆면(반경 radius, z0 ≤ z ≤ z1)과의 첫 교점 (hit, t)."""
    ok, t_enter, t_exit = cylinder_interval(ox, oy, dx, dy, radius)
    if not ok or math.isinf(t_enter):
        return False, 0.0
    for t in (t_enter, t_exit):
        if t > t_min:
            z = oz + t * dz
            if z0 <= z <= z1:
                return True, t
    return False, 0.0


@kernel
def cylinder_normal(x, y):
    """원기둥 옆면의 바깥쪽 단위 법선 (ok, nx, ny, nz)."""
    r = math.hypot(x, y)
    if r == 0.0:
        return False, 0.0, 0.0, 0.0
    return True, x / r, y / r, 0.0


@kernel
def intersect_annulus(ox, oy, oz, dx, dy, dz, z0, r_inner, r_outer, t_min):
    """평면 z = z0 위 환형(r_inner ≤ r ≤ r_outer)과의 교점 (hit, t)."""
    if abs(dz) <= _TINY:
        return False, 0.0
    t = (z0 - oz) / dz
    if t <= t_min:
        return False, 0.0
    r = math.hypot(ox + t * dx, oy + t * dy)
    if r_inner <= r <= r_outer:
        return True, t
    return False, 0.0


def asphere_coefficients(values) -> np.ndarray:
    """PARM 1–8 값(짧으면 0으로 채움)을 길이 8 float64 배열로."""
    coeffs = np.zeros(N_ASPHERE)
    values = list(values)
    if len(values) > N_ASPHERE:
        raise ValueError(f"비구면 계수는 최대 {N_ASPHERE}개")
    coeffs[: len(values)] = values
    return coeffs


def _unit(vector) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64)
    return v / math.sqrt(float(v @ v))


@dataclass(frozen=True, eq=False)
class SagFace:
    """회전대칭 Sag face (Plane·Conic·EvenAsphere). semi_aperture는 원형 조리개 반경."""

    curvature: float
    conic: float = 0.0
    coeffs: tuple = ()
    semi_aperture: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "_coeffs", asphere_coefficients(self.coeffs))

    @property
    def coefficient_array(self) -> np.ndarray:
        return self._coeffs

    def sag(self, x: float, y: float) -> float:
        ok, z, _, _ = sag_eval(float(x), float(y), self.curvature, self.conic, self._coeffs)
        if not ok:
            raise ValueError(f"sag 정의역 밖: r = {math.hypot(x, y)}")
        return z

    def normal(self, x: float, y: float) -> np.ndarray:
        ok, nx, ny, nz = sag_normal(float(x), float(y), self.curvature, self.conic, self._coeffs)
        if not ok:
            raise ValueError(f"법선 정의역 밖: r = {math.hypot(x, y)}")
        return np.array([nx, ny, nz])

    def z_bounds(self, samples: int = 1025) -> tuple[float, float]:
        """조리개 안 sag 범위를 여유를 두고 감싼 슬랩 (z_lo, z_hi)."""
        radii = np.linspace(0.0, self.semi_aperture, samples)
        values = [self.sag(r, 0.0) for r in radii]
        lo, hi = min(values), max(values)
        margin = 1e-3 + 1e-3 * (hi - lo)
        return lo - margin, hi + margin

    def intersect(self, origin, direction, t_min: float = DEFAULT_T_MIN) -> tuple[int, float, float]:
        o = np.asarray(origin, dtype=np.float64)
        d = _unit(direction)
        z_lo, z_hi = self.z_bounds()
        return intersect_sag(
            o[0], o[1], o[2], d[0], d[1], d[2],
            self.curvature, self.conic, self._coeffs,
            self.semi_aperture, z_lo, z_hi, t_min,
        )


@dataclass(frozen=True)
class CylinderFace:
    """렌즈 림: z축 원기둥 옆면."""

    radius: float
    z0: float
    z1: float

    def intersect(self, origin, direction, t_min: float = DEFAULT_T_MIN) -> tuple[bool, float]:
        o = np.asarray(origin, dtype=np.float64)
        d = _unit(direction)
        return intersect_cylinder(o[0], o[1], o[2], d[0], d[1], d[2], self.radius, self.z0, self.z1, t_min)

    def normal(self, x: float, y: float) -> np.ndarray:
        ok, nx, ny, nz = cylinder_normal(float(x), float(y))
        if not ok:
            raise ValueError("원기둥 축 위에서는 법선이 정의되지 않음")
        return np.array([nx, ny, nz])


@dataclass(frozen=True)
class AnnulusFace:
    """평탄환: 평면 z = z0 위 r_inner ≤ r ≤ r_outer."""

    z0: float
    r_inner: float
    r_outer: float

    def intersect(self, origin, direction, t_min: float = DEFAULT_T_MIN) -> tuple[bool, float]:
        o = np.asarray(origin, dtype=np.float64)
        d = _unit(direction)
        return intersect_annulus(o[0], o[1], o[2], d[0], d[1], d[2], self.z0, self.r_inner, self.r_outer, t_min)

    def normal(self, x: float = 0.0, y: float = 0.0) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True, eq=False)
class ToroidFace:
    """토로이달: y-z 평면의 코닉 곡선을 y에 평행한 축 둘레로 돌린 면.

    radius_of_rotation은 정점에서 회전축까지의 z 거리다(ZMX 규약, 음수면 오목).
    curvature_y = 0이면 회전축 둘레 원기둥이고, curvature_y = 1/radius_of_rotation이며
    conic_y = 0이면 그 반경의 구면이다. y 곡선의 비구면 항은 v0.2 범위 밖이다.
    """

    curvature_y: float
    conic_y: float = 0.0
    radius_of_rotation: float = 0.0
    semi_aperture: float = 0.0

    def __post_init__(self):
        if self.radius_of_rotation == 0.0:
            raise ValueError("회전 반경 0은 정의되지 않음")

    def sag(self, x: float, y: float) -> float:
        ok, z, _, _ = toroid_eval(float(x), float(y), self.curvature_y, self.conic_y, self.radius_of_rotation)
        if not ok:
            raise ValueError(f"sag 정의역 밖: (x, y) = ({x}, {y})")
        return z

    def normal(self, x: float, y: float) -> np.ndarray:
        ok, nx, ny, nz = toroid_normal(float(x), float(y), self.curvature_y, self.conic_y, self.radius_of_rotation)
        if not ok:
            raise ValueError(f"법선 정의역 밖: (x, y) = ({x}, {y})")
        return np.array([nx, ny, nz])

    def hessian(self, x: float, y: float) -> tuple[float, float, float]:
        ok, zxx, zxy, zyy = toroid_hessian(float(x), float(y), self.curvature_y, self.conic_y, self.radius_of_rotation)
        if not ok:
            raise ValueError(f"Hessian 정의역 밖: (x, y) = ({x}, {y})")
        return zxx, zxy, zyy

    def z_bounds(self, samples: int = 65) -> tuple[float, float]:
        """조리개 안 sag 범위를 여유를 두고 감싼 슬랩. 회전대칭이 아니라 극좌표로 훑는다."""
        values = [0.0]
        for i in range(samples):
            r = self.semi_aperture * i / (samples - 1)
            for j in range(samples):
                angle = 2.0 * math.pi * j / samples
                ok, z, _, _ = toroid_eval(
                    r * math.cos(angle), r * math.sin(angle),
                    self.curvature_y, self.conic_y, self.radius_of_rotation,
                )
                if ok:
                    values.append(z)
        lo, hi = min(values), max(values)
        margin = 1e-3 + 1e-3 * (hi - lo)
        return lo - margin, hi + margin

    def intersect(self, origin, direction, t_min: float = DEFAULT_T_MIN) -> tuple[int, float, float]:
        o = np.asarray(origin, dtype=np.float64)
        d = _unit(direction)
        z_lo, z_hi = self.z_bounds()
        return intersect_toroid(
            o[0], o[1], o[2], d[0], d[1], d[2],
            self.curvature_y, self.conic_y, self.radius_of_rotation,
            self.semi_aperture, z_lo, z_hi, t_min,
        )


@dataclass(frozen=True, eq=False)
class OddAsphereFace:
    """회전대칭 홀수차 비구면: 코닉 + Σ aₙ·rⁿ (n = 1…8, Zemax ODDASPHE의 PARM 1–8).

    짝수 비구면(SagFace)은 r²의 다항식이고 여기서는 r의 다항식이라 r¹·r³ 항을 담을 수 있다.
    a₁ ≠ 0이면 정점이 첨점이라 그 자리에서 법선·Hessian이 정의되지 않는다.
    """

    curvature: float
    conic: float = 0.0
    coeffs: tuple = ()
    semi_aperture: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "_coeffs", asphere_coefficients(self.coeffs))

    @property
    def coefficient_array(self) -> np.ndarray:
        return self._coeffs

    def sag(self, x: float, y: float) -> float:
        ok, z = odd_sag(float(x), float(y), self.curvature, self.conic, self._coeffs)
        if not ok:
            raise ValueError(f"sag 정의역 밖: r = {math.hypot(x, y)}")
        return z

    def normal(self, x: float, y: float) -> np.ndarray:
        ok, nx, ny, nz = odd_normal(float(x), float(y), self.curvature, self.conic, self._coeffs)
        if not ok:
            raise ValueError(f"법선 정의역 밖: r = {math.hypot(x, y)}")
        return np.array([nx, ny, nz])

    def hessian(self, x: float, y: float) -> tuple[float, float, float]:
        ok, zxx, zxy, zyy = odd_hessian(float(x), float(y), self.curvature, self.conic, self._coeffs)
        if not ok:
            raise ValueError(f"Hessian 정의역 밖: r = {math.hypot(x, y)}")
        return zxx, zxy, zyy

    def z_bounds(self, samples: int = 1025) -> tuple[float, float]:
        """조리개 안 sag 범위를 여유를 두고 감싼 슬랩 (z_lo, z_hi).

        회전대칭이라 반경만 훑는다. 값만 필요하므로 odd_sag를 쓴다(첨점 정점도 값은 정의된다).
        코닉 제곱근 인수가 음이 되는 표본만 건너뛴다.
        """
        values = [0.0]
        for i in range(samples):
            r = self.semi_aperture * i / (samples - 1)
            ok, z = odd_sag(r, 0.0, self.curvature, self.conic, self._coeffs)
            if ok:
                values.append(z)
        lo, hi = min(values), max(values)
        margin = 1e-3 + 1e-3 * (hi - lo)
        return lo - margin, hi + margin

    def intersect(self, origin, direction, t_min: float = DEFAULT_T_MIN) -> tuple[int, float, float]:
        o = np.asarray(origin, dtype=np.float64)
        d = _unit(direction)
        z_lo, z_hi = self.z_bounds()
        return intersect_odd(
            o[0], o[1], o[2], d[0], d[1], d[2],
            self.curvature, self.conic, self._coeffs,
            self.semi_aperture, z_lo, z_hi, t_min,
        )


@dataclass(frozen=True, eq=False)
class BiconicFace:
    """x·y 방향 곡률과 코닉이 따로인 face. semi_aperture는 외접 원형 조리개 반경이다.

    curvature_y = conic_y = 0이면 y 방향으로 곧은 실린드리컬 면이고,
    curvature_x = curvature_y이고 conic_x = conic_y면 같은 값의 SagFace와 같은 면이다.
    """

    curvature_x: float
    curvature_y: float
    conic_x: float = 0.0
    conic_y: float = 0.0
    semi_aperture: float = 0.0

    def sag(self, x: float, y: float) -> float:
        ok, z, _, _ = biconic_eval(float(x), float(y), self.curvature_x, self.curvature_y, self.conic_x, self.conic_y)
        if not ok:
            raise ValueError(f"sag 정의역 밖: (x, y) = ({x}, {y})")
        return z

    def normal(self, x: float, y: float) -> np.ndarray:
        ok, nx, ny, nz = biconic_normal(float(x), float(y), self.curvature_x, self.curvature_y, self.conic_x, self.conic_y)
        if not ok:
            raise ValueError(f"법선 정의역 밖: (x, y) = ({x}, {y})")
        return np.array([nx, ny, nz])

    def hessian(self, x: float, y: float) -> tuple[float, float, float]:
        ok, zxx, zxy, zyy = biconic_hessian(float(x), float(y), self.curvature_x, self.curvature_y, self.conic_x, self.conic_y)
        if not ok:
            raise ValueError(f"Hessian 정의역 밖: (x, y) = ({x}, {y})")
        return zxx, zxy, zyy

    def z_bounds(self, samples: int = 65) -> tuple[float, float]:
        """조리개 안 sag 범위를 여유를 두고 감싼 슬랩 (z_lo, z_hi).

        회전대칭이 아니라서 반경만으로는 극값을 못 잡는다. 조리개 원판을 극좌표로 훑고
        정의역 밖(제곱근 인수 ≤ 0)인 점은 건너뛴다.
        """
        values = [0.0]
        for i in range(samples):
            r = self.semi_aperture * i / (samples - 1)
            for j in range(samples):
                angle = 2.0 * math.pi * j / samples
                ok, z, _, _ = biconic_eval(
                    r * math.cos(angle), r * math.sin(angle),
                    self.curvature_x, self.curvature_y, self.conic_x, self.conic_y,
                )
                if ok:
                    values.append(z)
        lo, hi = min(values), max(values)
        margin = 1e-3 + 1e-3 * (hi - lo)
        return lo - margin, hi + margin

    def intersect(self, origin, direction, t_min: float = DEFAULT_T_MIN) -> tuple[int, float, float]:
        o = np.asarray(origin, dtype=np.float64)
        d = _unit(direction)
        z_lo, z_hi = self.z_bounds()
        return intersect_biconic(
            o[0], o[1], o[2], d[0], d[1], d[2],
            self.curvature_x, self.curvature_y, self.conic_x, self.conic_y,
            self.semi_aperture, z_lo, z_hi, t_min,
        )
