from __future__ import annotations

import numpy as np
import pytest

from optray.contracts.source_imaging_types import ProgressiveAccumulator
from optray.imaging.accumulate import IntensityAccumulator


def test_satisfies_protocol():
    assert isinstance(IntensityAccumulator(3), ProgressiveAccumulator)


def test_weighted_mean_and_progress_monotonic():
    acc = IntensityAccumulator(4)
    a, b = np.full((4, 5), 2.0), np.full((4, 5), 6.0)
    seen = [acc.progress]
    acc.add(a, 1.0)
    seen.append(acc.progress)
    np.testing.assert_allclose(acc.image(), a)
    acc.add(b, 3.0)
    seen.append(acc.progress)
    np.testing.assert_allclose(acc.image(), (2.0 + 18.0) / 4.0)
    assert acc.n_done == 2
    assert seen == sorted(seen) and seen == [0.0, 0.25, 0.5]


def test_progress_reaches_one_and_clamps():
    acc = IntensityAccumulator(2)
    for _ in range(3):
        acc.add(np.ones((2, 2)))
    assert acc.progress == 1.0


def test_image_is_a_copy():
    acc = IntensityAccumulator(2)
    acc.add(np.ones((2, 2)))
    img = acc.image()
    img[:] = 99.0
    np.testing.assert_allclose(acc.image(), 1.0)


def test_input_not_mutated_and_float32_accepted():
    acc = IntensityAccumulator(2)
    x = np.ones((2, 2), dtype=np.float32)
    acc.add(x, 2.0)
    np.testing.assert_array_equal(x, 1.0)
    assert acc.image().dtype == np.float64


def test_zero_total_weight_gives_zeros():
    acc = IntensityAccumulator(2)
    acc.add(np.ones((2, 2)), 0.0)
    np.testing.assert_array_equal(acc.image(), 0.0)


def test_image_before_add_raises():
    with pytest.raises(ValueError):
        IntensityAccumulator(2).image()


@pytest.mark.parametrize("w", [-1.0, float("nan"), float("inf")])
def test_bad_weight_rejected(w):
    acc = IntensityAccumulator(2)
    with pytest.raises(ValueError):
        acc.add(np.ones((2, 2)), w)
    assert acc.n_done == 0


def test_shape_and_ndim_errors():
    acc = IntensityAccumulator(2)
    acc.add(np.ones((2, 3)))
    with pytest.raises(ValueError):
        acc.add(np.ones((3, 2)))
    with pytest.raises(ValueError):
        IntensityAccumulator(2).add(np.ones(4))
    with pytest.raises(ValueError):
        IntensityAccumulator(0)


def test_to_update_fields():
    acc = IntensityAccumulator(4, dx_mm=0.1, dy_mm=0.2, is_preview=True)
    hb = acc.to_update("mask", 7)
    assert hb.image is None and hb.progress == 0.0 and hb.is_preview
    acc.add(np.ones((2, 2)))
    upd = acc.to_update("mask", 7)
    assert upd.image is not None and upd.n_done == 1 and upd.n_total == 4
    assert (upd.kind, upd.generation, upd.dx_mm, upd.dy_mm) == ("mask", 7, 0.1, 0.2)
    assert not upd.done and not upd.cancelled
    beat = acc.to_update("mask", 7, with_image=False)
    assert beat.image is None and beat.n_done == 1
    fin = acc.to_update("mask", 7, done=True, cancelled=True)
    assert fin.done and fin.cancelled
