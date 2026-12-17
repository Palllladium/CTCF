"""Coordinate conversions for OASIS fields."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from experiments.certificate.seqvp import ctcf_flow, native_flow, to_native


@pytest.mark.parametrize("shift", [(0, 0, 0), (1, -2, 3)])
def test_pullback_across_ras(shift):
    volume = np.arange(7 * 9 * 11).reshape(7, 9, 11)
    flow = np.broadcast_to(np.array(shift)[:, None, None, None], (3, *volume.shape))
    field = native_flow(flow)
    ras = to_native(volume)
    moved = map_coordinates(
        ras, np.indices(ras.shape) + field[..., ::-1].transpose(3, 0, 1, 2), order=0, mode="nearest"
    )
    np.testing.assert_array_equal(
        moved, to_native(map_coordinates(volume, np.indices(volume.shape) + flow, order=0, mode="nearest"))
    )
    np.testing.assert_array_equal(ctcf_flow(field), flow)
    np.testing.assert_array_equal(field[2, 3, 1], [-shift[0], shift[2], -shift[1]])
