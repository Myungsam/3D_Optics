"""Named source presets (laser datasheets and generic LED) for the GUI source panel.

Vendor values were taken from ``lightconversion/.../specs.csv`` (the vendor archive was removed
on 2026-10-28; each preset's provenance string keeps the datasheet values). Beam diameter there is the full
1/e² width, so ``w0 = diameter / 2``. M² is the datasheet upper bound ("< 1.2" -> 1.2).
The waist is placed at the SURF 1 vertex (s = 0, D19); the user moves it in the GUI.
"""

from __future__ import annotations

from optray.contracts.source_imaging_types import LaserSource, LedSource, SourcePreset, Spectrum

_LC = "lightconversion/Femtosecond_Lasers"


def _laser(wl_um: float, diameter_mm: float, m2: float) -> LaserSource:
    w0 = diameter_mm / 2.0
    return LaserSource(wl_um=wl_um, w0_mm=(w0, w0), waist_s_mm=0.0, m2=(m2, m2))


_PRESETS: tuple[SourcePreset, ...] = (
    SourcePreset(
        "CARBIDE CB3-120W",
        _laser(1.030, 5.0, 1.2),
        f"{_LC}/CARBIDE/CB3-120W/specs.csv: 1030 nm, beam diameter 5 mm (FW 1/e2), M2 < 1.2",
    ),
    SourcePreset(
        "PHAROS PH2-10W",
        _laser(1.030, 3.3, 1.2),
        f"{_LC}/PHAROS/PH2-10W/specs.csv: 1030 nm, beam diameter 3.3 mm (FW 1/e2), M2 < 1.2",
    ),
    SourcePreset(
        "HeNe 632.8 nm (generic)",
        _laser(0.6328, 0.8, 1.0),
        "generic TEM00 HeNe: 632.8 nm, 0.8 mm waist diameter, M2 = 1 (typical, not a datasheet)",
    ),
    SourcePreset(
        "Green LED 530 nm (generic)",
        LedSource(
            emitter_mm=(1.0, 1.0),
            spectrum=Spectrum(center_um=0.530, fwhm_um=0.030),
            pattern="lambertian",
            pattern_param=1.0,
            distance_mm=50.0,
        ),
        "AC-12 reference LED: 530 nm, FWHM 30 nm, 1 x 1 mm Lambertian (typical, not a datasheet)",
    ),
)


def list_presets() -> tuple[SourcePreset, ...]:
    """All built-in presets, in display order."""
    return _PRESETS


def get_preset(name: str) -> SourcePreset:
    """Look up a preset by exact name; ``KeyError`` lists the valid names."""
    for p in _PRESETS:
        if p.name == name:
            return p
    raise KeyError(f"unknown source preset {name!r}; available: {[p.name for p in _PRESETS]}")
