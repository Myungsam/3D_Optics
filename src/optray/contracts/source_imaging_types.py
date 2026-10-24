"""Light source and mask-imaging contract (contract v1).

Implements plan §3.1 ``sources`` and ``imaging`` blocks, M5 (GSM modes A7/R6,
LED isoplanatic convolution with the 2×2 ``J_eff`` of RC-5), M6 (Abbe
source-point sum, direct/Köhler illumination), §2.3(b) pilot initialisation
for non-Gaussian inputs, AC-12/13/15/17, and I0 decisions D12, D19, F-asm-2/9.

A source replaces the ZMX object surface (SURF 0); ZMX object distance and
wavelength are only initial values (AC-22, D12). Sources are frozen and
hashable so they can key caches. Units: mm, µm, rad. Positions along the axis
use the unfolded s of D19 (0 at the SURF 1 vertex, negative upstream).
v1.3: sources propagate along the global +z axis through the SURF 1 vertex (the frame arriving at
SURF 1 is the identity); a COORDBRK or SCBD at SURF 1 tilts or decenters the following surfaces,
not the source (CCR fix-ac-numerics 1, AC-11 tilt variant).
GSM modes, LED patches and Abbe points are summed as intensities (F-asm-2).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.wave_types import CancelToken, GridSpec
from optray.contracts.zmx_types import LensSystem

EmissionPattern = Literal["lambertian", "gaussian"]
Illumination = Literal["direct", "kohler"]
GratingProfile = Literal["sin_amp", "sin_int"]

GSM_POWER_CUT = 0.999
MAX_REALTIME_MODES = 16  # 2D GSM mode count handled on the interactive path
LED_PATCHES_DEFAULT: tuple[int, int] = (3, 3)
LED_SPECTRUM_SAMPLES = 9
ABBE_POINTS_DEFAULT = 500  # AC-19


@dataclass(frozen=True)
class Spectrum:
    """Gaussian spectrum given as entered in the GUI (AC-12: 530 nm, FWHM 30 nm);
    ``fwhm_um == 0`` is monochromatic. Sampling into ``n_samples`` wavelengths is ``sources/led.py``."""

    center_um: float
    fwhm_um: float
    n_samples: int = LED_SPECTRUM_SAMPLES


@dataclass(frozen=True)
class LaserSource:
    wl_um: float
    w0_mm: tuple[float, float]  # (x, y) 1/e² waist radius
    waist_s_mm: float  # waist position s (D19; negative = before the SURF 1 vertex)
    m2: tuple[float, float]  # (x, y) beam quality; (1, 1) = single mode


@dataclass(frozen=True)
class LedSource:
    emitter_mm: tuple[float, float]  # (x, y) full emitter size
    spectrum: Spectrum
    pattern: EmissionPattern
    pattern_param: float  # lambertian: m in cos^m θ; gaussian: 1/e² half-angle divergence θ (rad)
    distance_mm: float  # emitter to SURF 1 vertex (emitter at s = −distance_mm); synced with the session (D12)
    illumination: Illumination = "direct"
    f_condenser_mm: float | None = None  # required when illumination == "kohler"


@dataclass(frozen=True)
class PlaneWaveSource:
    """Uniform plane wave filling a circular aperture (AC-9 physical check, §2.3(b) "균일 구경")."""

    wl_um: float
    diameter_mm: float


@dataclass(frozen=True)
class PointSource:
    """Analytic spherical-wave point emitter filling ``na`` (AC-16 object points, pinholes)."""

    wl_um: float
    xy_mm: tuple[float, float]  # transverse position in the object plane
    distance_mm: float  # object plane to SURF 1 vertex; synced with the session (D12)
    na: float


Source = LaserSource | LedSource | PlaneWaveSource | PointSource


@dataclass(frozen=True)
class SourcePreset:
    """Named source for ``sources/presets`` and the GUI source panel (e.g. CARBIDE CB3-120W)."""

    name: str
    source: Source
    provenance: str  # file path / datasheet the values come from


@dataclass(frozen=True)
class Mode:
    """One Hermite–Gaussian mode of the truncated GSM expansion (A7)."""

    m: int  # x order
    n: int  # y order
    weight: float  # power weight after β renormalisation; weights sum to 1
    w_b_mm: tuple[float, float]  # basis width w0/√M² per axis


@dataclass(eq=False)
class LedPatch:
    """One isoplanatic patch: kernel = emitter samples mapped forward by ``j_eff`` and
    bilinearly splatted (no division by det J; J_eff → 0 gives a delta)."""

    center_mm: tuple[float, float]
    weight: float
    j_eff: NDArray[np.float64]  # (2, 2) ∂centroid/∂(x_p, y_p) at the query s


@dataclass(eq=False)
class Mask:
    """Transmission mask lit by the source. ``t`` is amplitude transmission (``√(I/I_max)`` for
    image files, AC-17), shape ``(ny, nx)``, centred like ``Field.u``."""

    t: NDArray[np.complex64] | NDArray[np.float64]
    dx_mm: float  # physical width / nx
    dy_mm: float
    periodic: bool = False  # periodic boundary (gratings, AC-15); allows GridSpec.pad = 1 (F-asm-9)
    name: str = ""


@runtime_checkable
class ProgressiveAccumulator(Protocol):
    """Running sum yielded by ``image_mask`` after each batch of Abbe source points.

    v1.10 (CCR imager): accumulators may carry ``warnings: list[WaveWarning]`` (de-duplicated, arrival
    order); consumers read it with ``getattr(acc, "warnings", [])``. It is deliberately not a Protocol
    member, so plain accumulators still satisfy ``isinstance``."""

    n_done: int
    n_total: int
    is_preview: bool

    def add(self, intensity: NDArray[np.float64], weight: float = 1.0) -> None: ...

    def image(self) -> NDArray[np.float64]:
        """Current normalised intensity estimate."""
        ...

    @property
    def progress(self) -> float:
        """Monotonic in [0, 1]."""
        ...


# --- Free-function signatures --------------------------------------------------


class GsmModesFn(Protocol):
    """``sources/laser.gsm_modes``: smallest K with 1 − β^K ≥ power_cut, then β renormalised
    so M²_eff = M²."""

    def __call__(self, laser: LaserSource, power_cut: float = GSM_POWER_CUT) -> list[Mode]: ...


class LedSectionFn(Protocol):
    """``sources/led_section.led_section``: isoplanatic convolution intensity at ``s_mm``.

    At exactly a surface's s the section is taken just AFTER that surface (post-operator,
    post-aperture), as ``FieldCache.at`` (v1.2, CCR ac13-led-coherent 2). v1.14: ``s_end_mm`` is the end of
    the z range (``SessionProtocol.set_s_end``); past the image surface the section equals the same lens with
    its image surface moved to ``s_end_mm``. ``None`` keeps the range at the image surface."""

    def __call__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        led: LedSource,
        s_mm: float,
        grid: GridSpec,
        patches: tuple[int, int] = LED_PATCHES_DEFAULT,
        *,
        s_end_mm: float | None = None,
    ) -> NDArray[np.float64]: ...


class LedSectionIterFn(Protocol):
    """v1.9 (C5) ``sources/led_section.led_section_iter``: the progressive form of ``led_section``.
    Yields the running accumulator after each (patch, λ) batch, preview first; ``cancel`` is
    checked per batch. ``led_section`` returns the drained iterator's final image. v1.14: ``s_end_mm`` as in
    ``LedSectionFn``."""

    def __call__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        led: LedSource,
        s_mm: float,
        grid: GridSpec,
        patches: tuple[int, int] = LED_PATCHES_DEFAULT,
        *,
        cancel: CancelToken | None = None,
        s_end_mm: float | None = None,
    ) -> Iterator[ProgressiveAccumulator]: ...


class ImageMaskFn(Protocol):
    """``imaging/imager.image_mask``: Abbe source-point sum; yields the accumulator per batch.

    v1.9 (C4): ``n_points=None`` uses the full source lattice (1/L spacing within the σNA/λ disc,
    AC-15); an int takes a stratified subset of that size (session, AC-19 = ``ABBE_POINTS_DEFAULT``)."""

    def __call__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        source: Source,
        mask: Mask,
        out_s_mm: float,
        grid: GridSpec,
        cancel: CancelToken | None,
        *,
        n_points: int | None = None,
    ) -> Iterator[ProgressiveAccumulator]: ...


class LoadMaskFn(Protocol):
    """``imaging/mask.load_mask``: 8/16-bit or RGB image -> amplitude ``t = √(I/I_max)``, shape
    preserved, ``dx_mm = dy_mm = width_mm / nx`` (AC-17). v1.2 (CCR ac17-mask-io): row 0 of ``t``
    is the first image row of the file; RGB is reduced to luminance with
    ``[ac17].luma_weights`` (Rec.709) before ``t = √(I/I_max)``."""

    def __call__(self, path: Path, width_mm: float) -> Mask: ...


class GratingMaskFn(Protocol):
    """``imaging/gratings.grating_mask``: periodic sinusoidal grating."""

    def __call__(self, freq_lpmm: float, n_periods: int, profile: GratingProfile) -> Mask: ...
