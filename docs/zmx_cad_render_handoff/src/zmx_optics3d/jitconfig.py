"""Numba JIT 공통 규칙 (패키지 루트 공통 모듈: 모든 계층이 import할 수 있다).

- fastmath 금지: 교점·Fresnel 계산의 IEEE 동작(부호 있는 0, NaN 전파, 연산 순서)을 지킨다.
- error_model='python': 0 나눗셈 등이 JIT 끔·켬 모두 예외가 되게 해서, 도메인 가드가
  뚫린 경우를 조용한 NaN 대신 드러낸다.
- nogil=True: 비병렬 미리보기 커널을 다른 계산과 동시에 부를 수 있게 한다.
- cache=True: NUMBA_CACHE_DIR(%LOCALAPPDATA%\\zmx_optics3d\\numba_cache\\<커널 소스 해시>, `jitcache`)에 캐시한다.
"""

import numba

JIT_OPTIONS = {
    "fastmath": False,
    "nogil": True,
    "error_model": "python",
    "cache": True,
}


def kernel(func=None, **overrides):
    """패키지 규칙대로 numba.njit을 적용하는 데코레이터. fastmath는 켤 수 없다."""
    options = {**JIT_OPTIONS, **overrides}
    if options.get("fastmath"):
        raise ValueError("zmx_optics3d 커널은 fastmath를 쓰지 않는다")

    def decorate(f):
        return numba.njit(**options)(f)

    return decorate if func is None else decorate(func)


def parallel_kernel(func=None, **overrides):
    """prange 병렬 커널. 직렬 커널과 같은 규칙에 parallel=True만 더한다.

    병렬 루프는 광선마다 서로 다른 출력 칸에만 쓰므로 스레드 수와 무관하게 결과가 같다.
    """
    return kernel(func, parallel=True, **overrides)


def set_thread_count(count: int) -> int:
    """prange 커널 스레드 수를 정하고 실제 적용된 값을 돌려준다 (배치 16 · 대화형 15 등)."""
    numba.set_num_threads(max(1, min(int(count), numba.config.NUMBA_NUM_THREADS)))
    return numba.get_num_threads()


def thread_count() -> int:
    """지금 prange 커널이 쓰는 스레드 수."""
    return numba.get_num_threads()
