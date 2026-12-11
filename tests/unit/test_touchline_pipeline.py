import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "soccer"))

from broadcast import place_radar
from pipeline_io import batches


def test_prefetch_preserves_order_and_partial_batch():
    assert list(batches(iter(range(11)), 4)) == [list(range(4)), list(range(4, 8)), [8, 9, 10]]


def test_prefetch_propagates_decode_failure():
    def frames():
        yield 1
        raise ValueError("decoder failed")

    with pytest.raises(ValueError, match="decoder failed"):
        list(batches(frames(), 2))


def test_radar_is_small_centered_and_near_bottom():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = place_radar(frame, np.full((800, 1300, 3), 200, dtype=np.uint8))
    ys, xs = np.where(result.any(axis=2))
    assert abs((xs.min() + xs.max()) / 2 - 640) < 2
    assert xs.max() - xs.min() < 320
    assert ys.min() > 500
    assert result.shape == frame.shape
