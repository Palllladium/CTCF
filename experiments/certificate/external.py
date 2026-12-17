"""Load pinned IXI models in isolated processes and convert grids to voxel displacement."""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from tools.analysis.run_artifacts import atomic_write_json, sha256_file

OFFICIAL = {
    "CycleMorph": "b95937fd82ce92d0b952c985622986faad171f4e2e7acd148f87f8a5041aec17",
    "TransMorph-bspl": "3260306722da62af5223cfa346ec6f3a42a3415542b94d74d8d516c8fb442e34",
    "TransMorph-diff": "d14da53bf8c4436734aff808674f133a4030e574dfddeb66ed44703343f50020",
    "TransMorph": "edca028188481cff7fc56e22243555d533e06e9b2b7c31cb3a69178c2cef41b7",
    "VoxelMorph-diff": "b1c52397a97453a6275c3c67f5b8115e58030bfd1b986f87a13efdd684bd5362",
}


def build(name, root):
    # The authors use absolute imports of their own `models` package, not CTCF.models.
    source = root / "TransMorph" if name.startswith("TransMorph") else root / "Baseline_registration_methods" / name
    if not source.is_dir():
        raise RuntimeError(f"Need an isolated process and {source}")
    # Dedicated worker: do not let an already imported CTCF submodule shadow an upstream one.
    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    sys.path.insert(0, str(source.resolve()))
    mod = importlib.import_module("models")
    if not Path(mod.__file__).resolve().is_relative_to(source.resolve()):
        raise ImportError(mod.__file__)
    if name == "CycleMorph":
        from models import configs, networks

        c = configs.get_CycleMorphV0_config()
        return networks.define_G(c.input_nc, c.encoder_nc, c.decoder_nc, c.which_model_net, c.init_type, c.gpu_ids)
    if name == "VoxelMorph-diff":
        return mod.VoxelMorphMICCAI2019((160, 192, 224))
    mod = importlib.import_module("models." + name.replace("-", "_"))
    if name == "TransMorph-bspl":
        return mod.TranMorphBSplineNet(mod.CONFIGS["TransMorphBSpline"])
    if name == "TransMorph-diff":
        return mod.TransMorphDiff(mod.CONFIGS["TransMorphDiff"])
    return mod.TransMorph(mod.CONFIGS["TransMorph"])


def load(name, out):
    checkpoint = Path(os.environ.get("IXI_OFFICIAL", "IXI_official")) / (name + ".weights")
    digest = sha256_file(checkpoint)
    if digest != OFFICIAL[name]:
        raise ValueError(f"Unexpected checkpoint: {checkpoint}")
    net = build(name, Path(os.environ["TM_ROOT"]) / "IXI")
    # The pinned legacy checkpoints pickle float64 metrics outside state_dict under NumPy 1.x names.
    scalar = (np._core if hasattr(np, "_core") else np.core).multiarray.scalar
    legacy = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(legacy):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    keys = net.load_state_dict(state, strict=True)
    meta = dict(
        status="PASS",
        checkpoint=str(checkpoint),
        sha256=digest,
        ctcf_config=name,
        params=sum(v.numel() for v in net.parameters()),
        amp=False,
        load=dict(
            strict=True,
            torch_strict=True,
            missing_keys=keys.missing_keys,
            unexpected_keys=keys.unexpected_keys,
            state_key_count=len(state),
        ),
    )
    atomic_write_json(out / "preflight" / (name + ".json"), meta)
    return net.cuda().eval()


def from_grid(grid, aligned):
    """Absolute normalized DHW grid to voxel displacement; round once after subtracting the index."""
    result = []
    for i, n in enumerate(grid.shape[2:]):
        shape = [1, 1, 1]
        shape[i] = n
        coord = torch.arange(n, device=grid.device).view(shape)
        position = (grid[:, i].double() + 1) * ((n - 1 if aligned else n) / 2)
        result.append((position - (0 if aligned else 0.5) - coord).float())
    return torch.stack(result, dim=1)


def canonical(name, net, x, y):
    if name.endswith("-diff"):
        image, grid, _ = net((x, y))
        return image, from_grid(grid, True)
    if name == "TransMorph-bspl":
        from models.transformation import normalise_disp

        image, _, disp = net((x, y))
        axes = [torch.linspace(-1, 1, n).type_as(disp) for n in disp.shape[2:]]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)[None] + normalise_disp(disp)
        return image, from_grid(grid, False)
    return net(torch.cat((x, y), dim=1))
