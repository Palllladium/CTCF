import numpy as np
import torch

from experiments.contrast_morphology import fit_local_affine, interface_distance, normal_update
from utils.field import _warp


def test_normal_shift_and_identity():
    grid = torch.arange(25.0).view(1, 1, 25, 1, 1)
    fixed = torch.sigmoid((grid - 12) / 1.5).expand(1, 1, 25, 13, 13).contiguous()
    moving = torch.sigmoid((grid - 14) / 1.5).expand_as(fixed).contiguous()
    base = torch.zeros(1, 3, *fixed.shape[2:])
    weight = torch.ones_like(fixed)
    for operator in (normal_update, fit_local_affine):
        args = (weight, [1, 1, 1], 4)
        if operator is fit_local_affine:
            args += (12,)
        assert operator(fixed, fixed, base, *args).abs().max() < 0.001
        field = operator(moving, fixed, base, *args)
        assert field[0, 0, 12, 6, 6] > 0
        assert (_warp(moving, field) - fixed)[0, 0, 12, 6, 6].abs() < (moving - fixed)[0, 0, 12, 6, 6].abs()


def test_interface_spacing_and_absence():
    labels = np.ones((8, 7, 6), dtype=int)
    labels[3:] = 8
    other = labels.copy()
    other[3] = 1
    row = interface_distance(other, labels, 1, 8, [2, 1, 1])
    assert row["distance_mm"] == 2 and row["fixed_area_mm2"] == 42
    assert interface_distance(other, labels, 2, 8, [2, 1, 1])["distance_mm"] is None
