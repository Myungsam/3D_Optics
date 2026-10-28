import re

import pytest

from optray.contracts.source_imaging_types import LaserSource, LedSource
from optray.sources.presets import get_preset, list_presets

_DATASHEET = re.compile(r": (\d+(?:\.\d+)?) nm, beam diameter (\d+(?:\.\d+)?) mm \(FW 1/e2\), M2 < (\d+(?:\.\d+)?)$")


@pytest.mark.parametrize("name", ["CARBIDE CB3-120W", "PHAROS PH2-10W"])
def test_laser_presets_match_their_recorded_datasheet_values(name):
    # The lightconversion specs.csv datasheets left the data root (user decision 2026-10-28); the values copied
    # from them live in the preset provenance ("1030 nm, beam diameter 5 mm (FW 1/e2), M2 < 1.2").
    preset = get_preset(name)
    wl_nm, diam, m2 = map(float, _DATASHEET.search(preset.provenance).groups())
    src = preset.source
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
