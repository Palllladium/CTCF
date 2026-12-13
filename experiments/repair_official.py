"""Frozen external IXI implementations; one model per worker to isolate upstream imports."""

import importlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils.field import _warp

OFFICIAL = {
    "CycleMorph": "b95937fd82ce92d0b952c985622986faad171f4e2e7acd148f87f8a5041aec17",
    "TransMorph-bspl": "3260306722da62af5223cfa346ec6f3a42a3415542b94d74d8d516c8fb442e34",
    "TransMorph-diff": "d14da53bf8c4436734aff808674f133a4030e574dfddeb66ed44703343f50020",
    "TransMorph": "edca028188481cff7fc56e22243555d533e06e9b2b7c31cb3a69178c2cef41b7",
    "VoxelMorph-diff": "b1c52397a97453a6275c3c67f5b8115e58030bfd1b986f87a13efdd684bd5362",
}
METHODS = (*OFFICIAL, "ConvexAdam-IXI", "SyN")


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


def syn(moving, fixed):
    """Standalone single-channel SyN on the already aligned IXI lattice, unit spacing."""
    import ants

    def image(a):
        return ants.from_numpy(a.T.copy())

    with TemporaryDirectory() as tmp:
        result = ants.registration(
            image(fixed),
            image(moving),
            type_of_transform="SyNOnly",
            initial_transform="Identity",
            syn_metric="CC",
            syn_sampling=2,
            reg_iterations=(35, 25, 15),
            grad_step=0.12,
            flow_sigma=2,
            total_sigma=0.5,
            outprefix=str(Path(tmp) / "syn"),
            random_seed=0,
        )
        warp, *others = result["fwdtransforms"]
        if not warp.endswith("Warp.nii.gz"):
            raise ValueError(warp)
        for path in others:
            tx = ants.read_transform(path)
            for point in np.vstack((np.zeros(3), np.eye(3))):
                np.testing.assert_allclose(tx.apply_to_point(tuple(point)), point, atol=1e-6)
        w = ants.image_read(warp)
        np.testing.assert_allclose(w.direction, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(w.spacing, 1, atol=1e-6)
        np.testing.assert_allclose(w.origin, 0, atol=1e-6)
        field = w.numpy().transpose(3, 2, 1, 0)[::-1].copy()[None]
        return result["warpedmovout"].numpy().T.copy(), field


def forward(name, net, x, y):
    if name == "ConvexAdam-IXI":
        from tools.analysis.generate_external_fields import _reset_case_seed, _run_convexadam

        _reset_case_seed()

        # Optimizer differentiates an instance-specific parameter, unlike network inference.
        with torch.enable_grad():
            raw, info = _run_convexadam(y[0, 0].cpu().numpy(), x[0, 0].cpu().numpy(), x.device)
        return torch.from_numpy(raw).to(x.device), info
    if name == "SyN":
        moved, field = syn(x[0, 0].cpu().numpy(), y[0, 0].cpu().numpy())
        moved = torch.from_numpy(moved)[None, None].to(x.device)
        raw = torch.from_numpy(field).to(x.device)
    else:
        moved, raw = canonical(name, net, x, y)
    if (
        raw.shape != (1, 3, *x.shape[2:])
        or raw.dtype != torch.float32
        or not torch.isfinite(raw).all()
        or moved.shape != x.shape
        or not torch.isfinite(moved).all()
    ):
        raise ValueError(f"Invalid output of {name}")
    error = (_warp(x, raw) - moved).abs()
    if name == "SyN":
        # ITK and grid_sample use different padding outside the lattice.
        for axis, n in enumerate(x.shape[2:]):
            shape = [1, 1, 1]
            shape[axis] = n
            pos = torch.arange(n, device=x.device).view(shape) + raw[:, axis]
            error = error.masked_fill(((pos < 0) | (pos > n - 1))[:, None], float("nan"))
    valid = error[~error.isnan()] if name == "SyN" else error
    info = dict(max_abs=float(valid.max()), mean_abs=float(valid.mean()), fraction=valid.numel() / error.numel())
    if not (info["fraction"] > 0.5 and info["max_abs"] < 0.001 and info["mean_abs"] < 1e-5):
        raise ValueError(f"Warp mismatch {info}")
    return raw, info


def previous_panel(out):
    """Re-read flagged FFs only, from the frozen source, with hash checks against their reports."""
    import csv
    import hashlib
    import json

    from experiments.repair_cells import witness
    from utils.field_io import load_flow_npz

    panel = Path(os.environ.get("PANEL", "results/ElCon_panel_20261212T180758Z_330220"))
    if sha256_file(panel / "outputs.tsv") != "bd138497181b0a013ea8adf2d5e3633824d4a5939b1ad1eaa7ab4c45ea36c377":
        raise ValueError("Different panel")
    if (out / "datasets.tsv").read_bytes() != (panel / "datasets.tsv").read_bytes():
        raise ValueError("Different panel subjects")
    records = []
    with (panel / "outputs.tsv").open() as f:
        for entry in csv.DictReader(f, delimiter="\t"):
            path = Path(entry["relative_path"])
            if not path.match("*/subject_*.json"):
                continue
            if sha256_file(panel / path) != entry["sha256"]:
                raise ValueError(path)
            row = json.loads((panel / path).read_text())
            metrics = row["rows"]["FF"]
            if metrics["tri_min_det"] >= 0:
                continue
            raw = load_flow_npz(panel.parent / (panel.name + "_fields") / path.with_suffix("") / "FF.npz")
            sha = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
            if sha != row["proof"]["certificate_FF"]["sha256"]:
                raise ValueError("Array mismatch: " + str(path))
            records.append(
                dict(path=str(path), array=sha, central=metrics["j_leq0_central_percent"], result=witness(raw.cuda()))
            )
    if len(records) != 69 or sum(r["central"] == 0 for r in records) != 19:
        raise ValueError("Unexpected negative sample cohort")
    atomic_write_json(out / "witnesses.json", records, allow_nan=False)


@torch.no_grad()
def worker(out, lane):
    import csv
    import time

    from experiments.repair_cells import witness
    from experiments.repair_panel import audit, subject

    if lane == 7:
        return previous_panel(out)
    name = METHODS[lane]
    net = None
    source = {}
    if name in OFFICIAL:
        net = load(name, out)
    elif name == "ConvexAdam-IXI":
        from tools.analysis.generate_external_fields import _configure_numeric_policy, _convexadam_provenance

        _configure_numeric_policy(torch.device("cuda"))
        source = _convexadam_provenance()
    else:
        import ants

        source = dict(version=ants.__version__, method="SyNOnly", seed=0)
    with (out / "datasets.tsv").open() as f:
        data = list(csv.DictReader(f, delimiter="\t"))
    x, xs = subject(data[0]["path"])
    for item in data[1:]:
        y, ys = subject(item["path"])
        torch.cuda.synchronize()
        tick = time.perf_counter()
        raw, parity = forward(name, net, x, y)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        meta = dict(item, model=name, native=source, parity=parity, inference_seconds=elapsed, witness=witness(raw))
        audit(out, name, Path(item["path"]).stem, raw, xs, ys, meta)
