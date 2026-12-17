"""SeqVP external-field admission (not optimization) and separate OASIS LIA/RAS helpers."""

import hashlib

import numpy as np


def to_native(image):
    """BMORPH LIA voxel grid to RAS physical coordinates, stored z,y,x."""
    return np.ascontiguousarray(image[::-1, ::-1, :].transpose(1, 2, 0))


def native_flow(flow):
    return np.stack([to_native(-flow[0]), to_native(flow[2]), to_native(-flow[1])], axis=-1)


def ctcf_flow(field):
    xyz = field.transpose(2, 0, 1, 3)[::-1, ::-1]
    return np.stack([-xyz[..., 0], -xyz[..., 2], xyz[..., 1]]).astype(np.float32)


def transfer(raw, moving, fixed, start_scale=1.0):
    """Admit an IXI voxel-grid seed; do not apply the OASIS orientation transform."""
    from jd_curl.three_d.grid import make_grid_3d
    from jd_curl.three_d.multiresolution import prepare_transfer_problem
    from jd_curl.three_d.preopt import boundary_taper
    from jd_curl.three_d.problem import Weights3D

    nz, ny, nx = moving.shape
    grid = make_grid_3d(nx=nx, ny=ny, nz=nz, hx=1, hy=1, hz=1, unit="voxel")
    xyz = raw[0].flip(0).permute(1, 2, 3, 0).double().numpy()
    for axis in range(3):
        np.swapaxes(xyz, 0, axis)[[0, -1]] = 0
    seed, _ = boundary_taper(xyz, grid, L=4)
    problem, field, report = prepare_transfer_problem(
        seed=seed,
        start_scale=start_scale,
        grid=grid,
        fixed_image=fixed.astype(np.float64),
        moving_image=moving.astype(np.float64),
        weights=Weights3D(0.01, 0.001, 0.001, 0.002),
    )
    if (problem is not None) != (report["status"] == "ready"):
        raise RuntimeError("Inconsistent SeqVP outcome")
    if problem is None:
        return report, None
    if hashlib.sha256(field.tobytes()).hexdigest() != report["attempts"][-1]["certificate"]["state_hash"]:
        raise ValueError("Accepted field differs from SeqVP proof")
    return report, field


def continue_transfer(raw, moving, fixed):
    # The pinned default run rejected 0.9**k, k=0..6 for every case.
    # Use disjoint official schedules relative to the original seed. Never select by Dice.
    history = []
    for k in (7, 14, 21):
        report, field = transfer(raw, moving, fixed, start_scale=0.9**k)
        if report["status"] != "rejected" or k == 21:
            return dict(report, preceding_blocks=history), field
        history.append(report)
