import csv
import re

import pytest

from optray.config import data_root
from optray.contracts.source_imaging_types import LaserSource, LedSource
from optray.sources.presets import get_preset, list_presets


def _specs(rel: str) -> dict[str, str]:
    path = data_root() / "lightconversion" / "Femtosecond_Lasers" / rel / "specs.csv"
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r[0]: r[1] for r in csv.reader(fh) if len(r) >= 2}


def _first_float(text: str) -> float:
    return float(re.search(r"\d+(?:\.\d+)?", text).group())


@pytest.mark.parametrize("name,rel", [("CARBIDE CB3-120W", "CARBIDE/CB3-120W"), ("PHAROS PH2-10W", "PHAROS/PH2-10W")])
def test_laser_presets_match_datasheet(name, rel):
    specs = _specs(rel)
    wl_nm = _first_float(next(v for k, v in specs.items() if k.startswith("Center wavelength")))
    diam = _first_float(next(v for k, v in specs.items() if k.startswith("Beam diameter")))
    m2 = _first_float(next(v for k, v in specs.items() if k.startswith("Beam quality")))
    src = get_preset(name).source
    assert isinstance(src, LaserSource)
    assert src.wl_um == pytest.approx(wl_nm / 1000.0)
    assert src.w0_mm == pytest.approx((diam / 2, diam / 2))
    assert src.m2 == (m2, m2)


def test_names_unique_and_provenance_present():
    presets = list_presets()
    assert len({p.name for p in presets}) == len(presets)
    assert all(p.provenance for p in presets)


def test_led_preset_is_ac12_reference():
    src = get_preset("Green LED 530 nm (generic)").source
    assert isinstance(src, LedSource)
    assert src.spectrum.center_um == 0.530 and src.spectrum.fwhm_um == 0.030


def test_unknown_name_raises():
    with pytest.raises(KeyError, match="unknown source preset"):
        get_preset("nope")


def test_presets_hashable():
    assert len({hash(p.source) for p in list_presets()}) == len(list_presets())
