"""OASIS LIA to SeqVP RAS conversions. Not for IXI voxel-grid transfers."""

import numpy as np


def to_native(image):
    """BMORPH LIA voxel grid to RAS physical coordinates, stored z,y,x."""
    return np.ascontiguousarray(image[::-1, ::-1, :].transpose(1, 2, 0))


def native_flow(flow):
    return np.stack([to_native(-flow[0]), to_native(flow[2]), to_native(-flow[1])], axis=-1)


def ctcf_flow(field):
    xyz = field.transpose(2, 0, 1, 3)[::-1, ::-1]
    return np.stack([-xyz[..., 0], -xyz[..., 2], xyz[..., 1]]).astype(np.float32)
