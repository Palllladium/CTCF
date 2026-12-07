"""Isolated entry point for the pinned Linux SeqVP environment."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def to_native(image):
    """BMORPH LIA voxel grid to RAS physical coordinates, stored z,y,x."""
    return np.ascontiguousarray(image[::-1, ::-1, :].transpose(1, 2, 0))


def native_flow(flow):
    return np.stack([to_native(-flow[0]), to_native(flow[2]), to_native(-flow[1])], axis=-1)


def ctcf_flow(field):
    xyz = field.transpose(2, 0, 1, 3)[::-1, ::-1]
    return np.stack([-xyz[..., 0], -xyz[..., 2], xyz[..., 1]]).astype(np.float32)


def native(work, arm, budget=90):
    sys.path.insert(0, os.environ["SEQVP_ROOT"])
    from jd_curl.three_d import preopt
    from scripts import run_stage_3d_e48_pg as engine

    data = work / "inputs" / "pair"
    task = dict(
        pair="pair", hierarchy="four", strength="weak", route="pg_weak", name="native", index=0, wall_seconds=budget
    )
    policy = ["legacy_q1_jd_affine_always_v1"] * 2 + ["image_shift_ggn_equilibrated_jd_affine_v3"] * 2
    cfg = dict(
        task=task,
        throughput="v41",
        resolution_exit=True,
        lean_commits=True,
        pg_metric_policy_levels=policy,
        level_shares=[0.020833, 0.0625, 0.145833, 1],
        curvature_weight_levels=[0.001, 0.001, 0.001, 0],
        geometry_weight_levels=[1, 1, 0.1, 0.03],
        export_reserve_seconds=1,
        pre_optimizer=engine.parse_pre_optimizer(
            "fp32-v1:iterations=50/50/100/60,lr=0.5,cap=0.5,sigma_grad=1,sigma_field=1,"
            "mu=1/1/0.01/0.003,alpha=1e-3/1e-3/1e-3/0,kappa_pre=10,j0=0.2,seconds=60,taper="
            + ("1" if arm == "rep" else "4")
        ),
    )
    tick = perf_counter()
    engine.enable_jit_cache("v41")
    engine.prewarm_jit("v41", None)
    registry, dry = engine.first_use_prewarm(work, cfg)
    warm = perf_counter() - tick
    mount = next(path for path in (work, *work.parents) if path.is_mount())
    original = preopt.preoptimize
    captured = []

    def proposal(*args, **kwargs):
        if arm == "native":
            field, record = original(*args, **kwargs)
        else:
            field = np.load(work / "b0.npy")
            # The upstream preoptimizer contract requires zero faces before its taper.
            for axis in range(3):
                faces = np.swapaxes(field, 0, axis)
                if arm == "rep" and np.any(faces[[0, -1]]):
                    raise ValueError("REP requires identity faces")
                faces[[0, -1]] = 0
            record = {"source": "saved_REP" if arm == "rep" else "B0_zero_faces"}
        captured.append(field)
        return field, record

    context = nullcontext() if arm == "reference" else patch.object(preopt, "preoptimize", proposal)
    with context:
        engine.worker(
            task,
            work / "native",
            data,
            device="cuda",
            task_started=perf_counter(),
            host_storage=str(mount),
            preverified=registry,
            **engine.worker_options(cfg),
        )
    if captured and arm == "native":
        np.save(work / "raw.npy", captured[0])
    engine.dump(work / "native" / "recipe.json", dict(config=cfg, warm_seconds=warm, dry=dry, arm=arm))


if __name__ == "__main__":
    native(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 90)
