"""Atlas-to-subject IXI Val field audit and independent OASIS ConvexAdam replay."""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.core.field_scoring import repair_to_identity_boundary, score_saved_field, warp_labels
from experiments.core.inference_metrics import metric_profile_for
from experiments.core.inference_runtime import load_checkpoint_state
from experiments.core.model_adapters import get_model_adapter
from tools.analysis.certificate.field_audit import segs_for
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import SegNorm, dice_per_label, hd95_mean_labels, pkload
from utils.field import boundary_vertex_mask, legacy_sampling_displacement, trilinear_project
from utils.field_io import load_flow_npz

WEIGHTS = Path(os.environ.get("WEIGHTS", "results/elcon_inputs"))
IXI = Path(os.environ.get("IXI_ROOT", "../IXI_data"))
OASIS = Path(os.environ.get("OASIS_TEST", "../OASIS_L2R_2021_task03/Test"))
MODELS = {
    "VXM": ("ctcf", "CTCF-VM-solo"),
    "LKU8": ("ctcf", "CTCF-LKU8-solo"),
    "MAMBA": ("ctcf", "CTCF-Mamba-solo"),
    "VMAMBA": ("ctcf", "CTCF-VMamba-solo"),
    "CorrMLP": ("corrmlp", None),
    "DCA": ("tm-dca", "TransMorph-3-LVL"),
    "UTSR": ("utsrmorph", "UTSRMorph-IXI-Large"),
    "CTCF": ("ctcf", "CTCF-CascadeA"),
}


def freeze(out, mode):
    if mode in ("panel", "official"):
        subjects = sorted(
            (IXI / "Val").glob("subject_*.pkl"),
            key=lambda p: hashlib.sha256(("elcon-v1:" + p.name).encode()).hexdigest(),
        )
        if len(subjects) != 58:
            raise ValueError("Expected 58 IXI Val subjects")
        data = [IXI / "atlas.pkl", *subjects[:10]]
    else:
        data = sorted((WEIGHTS / "convexadam").glob("flow_*.npz"))
        if len(data) != 19:
            raise ValueError("Expected 19 original ConvexAdam fields")
    with (out / "datasets.tsv").open("x") as stream:
        stream.write("path\tsha256\n")
        for path in data:
            stream.write(f"{path}\t{sha256_file(path)}\n")


def subject(path):
    image, seg = pkload(path)
    if image.shape != (160, 192, 224) or seg.shape != image.shape:
        raise ValueError(str(path))
    labels = SegNorm()([image, seg])[1]
    return torch.as_tensor(np.ascontiguousarray(image), device="cuda", dtype=torch.float32)[
        None, None
    ], torch.as_tensor(np.ascontiguousarray(labels), device="cuda", dtype=torch.long)[None, None]


def repair(flow):
    local, info = repair_to_identity_boundary(flow)
    if not info["tri_proj_certified"]:
        local, extra = trilinear_project(
            local,
            eps=0.0011,
            max_iters=560,
            fixed_mask=boundary_vertex_mask(local),
            fixed_values=torch.zeros_like(local),
        )
        info.update(extra_iters=extra.iterations, extra_pass=extra.certified)
    return local, info


def audit(out, name, case, raw, xs, ys, meta):
    profile = metric_profile_for("OASIS" if name == "ConvexAdam" else "IXI")
    folder = out.parent / (out.name + "_fields") / name / case
    rows, proof = score_saved_field(raw, case, 0, xs, ys, folder, profile=profile, repair_fn=repair, cache=False)
    if proof["errors"]:
        raise RuntimeError(proof["errors"])
    for key in ("FF", "REP"):
        saved = load_flow_npz(folder / (key + ".npz")).cuda()
        if key == "FF" and not torch.equal(saved, raw):
            raise ValueError("Changed raw array")
        moved = warp_labels(xs, saved, "canonical").long()
        rows[key]["hd95_voxel"] = hd95_mean_labels(moved, ys, profile.labels)
        delta = torch.linalg.vector_norm(saved - raw, dim=1)
        rows[key].update(
            rms=float(delta.square().mean().sqrt()),
            max_change=float(delta.max()),
            over01=float((delta > 0.1).float().mean()),
            interior_rms=float(delta[:, 4:-4, 4:-4, 4:-4].square().mean().sqrt()),
        )
    atomic_write_json(out / name / (case + ".json"), dict(rows=rows, proof=proof, source=meta), allow_nan=False)
    print(name, case, rows["FF"]["dice_mean"], rows["REP"]["dice_mean"], proof["global_REP"]["status"], flush=True)


@torch.no_grad()
def worker(out, mode, lane):
    with (out / "datasets.tsv").open() as f:
        data = list(csv.DictReader(f, delimiter="\t"))
    if mode == "external":
        for row in data[lane::8]:
            path = Path(row["path"])
            xs, ys = segs_for(path.stem, str(OASIS))
            meta = dict(row, labels_sha256=sha256_file(OASIS / (path.stem.replace("flow_", "p_") + ".pkl")))
            audit(out, "ConvexAdam", path.stem, load_flow_npz(path).cuda(), xs.cuda(), ys.cuda(), meta)
        return
    name = list(MODELS)[lane]
    kind, config = MODELS[name]
    path = Path("results/CTCF_IXI_TUNED/ckpt/best.pth") if name == "CTCF" else WEIGHTS / (name + ".pth")
    adapter = get_model_adapter(kind)
    kwargs = {"config_key": config} if config else {}
    if name == "CTCF":
        kwargs["time_steps"] = 6
    model = adapter.build(**kwargs)
    load = load_checkpoint_state(model, str(path), strict=True)
    model = model.cuda().eval()
    meta = dict(
        status="PASS",
        checkpoint=str(path),
        sha256=sha256_file(path),
        load=load,
        ctcf_config=config,
        params=sum(p.numel() for p in model.parameters()),
        time_steps=kwargs.get("time_steps", 12),
        amp="fp16",
        map="legacy to canonical FP32",
    )
    if name == "CorrMLP":
        meta["source_sha256"] = sha256_file(Path("models/CorrMLP/networks.py"))
    atomic_write_json(out / "preflight" / (name + ".json"), meta)
    x, xs = subject(data[0]["path"])
    for item in data[1:]:
        path = Path(item["path"])
        y, ys = subject(path)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        native = adapter.forward(model, x, y, amp=True).float()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        if native.shape != (1, 3, 160, 192, 224) or not torch.isfinite(native).all():
            raise ValueError("Invalid native flow")
        legacy = warp_labels(xs, native, "legacy").long()
        raw = legacy_sampling_displacement(native)
        mismatch = float((legacy != warp_labels(xs, raw, "canonical").long()).float().mean())
        native_dice = float(dice_per_label(legacy, ys, metric_profile_for("IXI").labels).mean())
        audit(
            out,
            name,
            path.stem,
            raw,
            xs,
            ys,
            dict(item, model=name, native_dice=native_dice, label_mismatch=mismatch, inference_seconds=elapsed),
        )


def summary(out, mode):
    summary = {}
    names = ["ConvexAdam"] if mode == "external" else MODELS
    if mode == "official":
        from experiments.repair_official import METHODS

        names = METHODS
        records = json.loads((out / "witnesses.json").read_text())
        summary["previous_exact_negative"] = sum(row["result"]["status"] == "negative_exact" for row in records)
        summary["previous_hidden_exact"] = sum(
            row["central"] == 0 and row["result"]["status"] == "negative_exact" for row in records
        )
    for name in names:
        results = [json.loads(p.read_text()) for p in sorted((out / name).glob("*.json"))]
        if len(results) != (19 if mode == "external" else 10):
            raise ValueError("Incomplete: " + name)
        summary[name] = {}
        for key in ["FF", "REP"]:
            summary[name][key] = dict(
                n=len(results),
                global_pass=sum(r["proof"]["global_" + key]["global_homeomorphism"] for r in results),
                cell_pass=sum(r["proof"]["certificate_" + key]["certified"] for r in results),
                dice_all_candidates=float(np.mean([r["rows"][key]["dice_mean"] for r in results])),
            )
    atomic_write_json(out / "summary.json", summary, allow_nan=False)


if __name__ == "__main__":
    root, stage, action = sys.argv[1:]
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if action == "freeze":
        freeze(Path(root), stage)
    elif stage == "refine":
        from experiments import repair_refine, repair_transfer

        if action == "summary":
            repair_refine.summarize(Path(root))
        else:
            repair_transfer.worker(Path(root), int(action), refine=True)
    elif stage in ("transfer", "scaled"):
        from experiments import repair_transfer

        if action == "summary":
            repair_transfer.summary(Path(root), scaled=stage == "scaled")
        else:
            repair_transfer.worker(Path(root), int(action), scaled=stage == "scaled")
    elif action == "summary":
        summary(Path(root), stage)
    elif stage == "official":
        from experiments import repair_official

        repair_official.worker(Path(root), int(action))
    else:
        worker(Path(root), stage, int(action))
