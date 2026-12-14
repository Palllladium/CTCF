"""BC comparison: official SeqVP admission, cell audit and a paired repair pilot. No solver steps."""

import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments import repair_replay as bc
from experiments.repair_cells import all_ambiguous, hybrid_proof
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import IXI_VOI_LABELS, SegNorm, dice_per_label, pkload
from utils.cert_boundary import boundary_report, global_verdict
from utils.cert_exact import certify_flow_exact
from utils.field import _warp, boundary_vertex_mask, digital_project, identity_collar, trilinear_project
from utils.field_io import load_flow_npz, save_flow_npz_atomic

REPLAY = Path(os.environ.get("REPLAY", "results/ElCon_replay_20261212T180323Z_329622"))


def transfer(raw, moving, fixed, start_scale=1.0):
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


def native_scores(field, raw, xs, ys):
    # Nearest-neighbor evaluation in FP64 on the exact accepted xyz state, before FP32 export.
    flow = torch.from_numpy(field.transpose(3, 0, 1, 2)[::-1].copy())[None].cuda()
    moved = _warp(xs.double(), flow, mode="nearest").long()
    return dict(
        dice=float(dice_per_label(moved, ys, IXI_VOI_LABELS).mean()),
        rms=float(torch.linalg.vector_norm(flow - raw, dim=1).square().mean().sqrt()),
    )


def evaluate(field, path, raw, xs, ys, hybrid=False):
    save_flow_npz_atomic(path, field)
    stored = load_flow_npz(path)
    if not torch.equal(stored, field.cpu()):
        raise ValueError("Output serialization mismatch")
    if hybrid:
        proof = hybrid_proof(stored)
    else:
        cell = certify_flow_exact(stored, eps="1/1000")
        boundary = boundary_report(stored)
        proof = dict(base=cell, boundary=boundary, verdict=global_verdict(cell, boundary))
    saved = stored.cuda()
    moved = _warp(xs.float(), saved, mode="nearest").long()
    delta = torch.linalg.vector_norm(saved - raw, dim=1)
    return dict(
        proof=proof,
        file_sha=sha256_file(path),
        dice=float(dice_per_label(moved, ys, IXI_VOI_LABELS).mean()),
        rms=float(delta.square().mean().sqrt()),
        changed=int((delta > 0).sum()),
        over01=int((delta > 0.1).sum()),
    )


def pilot(raw, folder, xs, ys):
    field = identity_collar(raw, 4)
    mask = boundary_vertex_mask(field)
    zeros = torch.zeros_like(field)
    start, _, iters = digital_project(field, eps=0.0, damp=0.6, max_iters=80, fixed_mask=mask, fixed_values=zeros)
    rows = {"digital_iters": iters}
    for depth in (0, 1):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        candidate, info = trilinear_project(
            start, eps=0.0011, damp=0.6, max_iters=80, subdiv_depth=depth, fixed_mask=mask, fixed_values=zeros
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        row = evaluate(candidate, folder / f"depth{depth}.npz", raw, xs, ys, hybrid=bool(depth))
        row.update(tri_iters=info.iterations, tri_seconds=elapsed, working_pass=info.certified)
        rows[f"depth{depth}"] = row
    return rows


def read_pair(case, previous):
    items = []
    for subject, digest in zip(case.split("__"), previous["labels"], strict=True):
        path = bc.VAL / (subject + ".pkl")
        if sha256_file(path) != digest:
            raise ValueError(path)
        image, labels = pkload(path)
        seg = SegNorm()([image, labels])[1]
        items.append((image, torch.as_tensor(np.ascontiguousarray(seg), device="cuda")[None, None].long()))
    return items


@torch.no_grad()
def worker(out, lane, scaled=False, refine=False):
    with (out / "datasets.tsv").open() as f:
        jobs = list(csv.DictReader(f, delimiter="\t"))
    index = REPLAY / "outputs.tsv"
    if sha256_file(index) != "dca65755675b82b7a0dec5259d9f6261ee8f6ee89cc32eb450f2774a541bcf13":
        raise ValueError("Different replay")
    with index.open() as stream:
        hashes = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream, delimiter="\t")}
    # Four reciprocal pairs selected by IDs alone, never by geometry or Dice.
    pairs = sorted({tuple(sorted(j["case"].split("__"))) for j in jobs})[:4]
    if refine:
        from experiments import repair_refine

        jobs = repair_refine.selected(jobs)
    lanes = int(os.environ.get("ELCON_LANES", "8")) if scaled or refine else 8
    for job in jobs[lane::lanes]:
        case = job["case"]
        folder = out.parent / (out.name + "_fields") / case
        source = REPLAY / (case + ".json")
        if sha256_file(source) != hashes[source.name]:
            raise ValueError(source)
        previous = json.loads(source.read_text())
        path = bc.BC / case / "FF.npz"
        if previous["input"] != job or sha256_file(path) != job["ff_sha"]:
            raise ValueError(case)
        raw = load_flow_npz(path)
        if hashlib.sha256(raw.numpy().tobytes()).hexdigest() != previous["raw_array"]:
            raise ValueError(case)
        (moving, xs), (fixed, ys) = read_pair(case, previous)
        rows = dict(case=case, source=job, previous=sha256_file(source))
        gpu = raw.cuda()
        if refine:
            accepted = repair_refine.restored(case, rows)
            rows["refine"] = repair_refine.compare(
                job, accepted, moving, fixed, gpu, xs, ys, folder, case.split("__")[0] > case.split("__")[1]
            )
            atomic_write_json(out / (case + ".json"), rows, allow_nan=False)
            continue
        report, accepted = (continue_transfer if scaled else transfer)(raw, moving, fixed)
        rows["official"] = report
        if accepted is not None:
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / "accepted_xyz64.npy", accepted, allow_pickle=False)
            rows["native_sha"] = sha256_file(folder / "accepted_xyz64.npy")
            rows["native_scores"] = native_scores(accepted, gpu, xs, ys)
            field = torch.from_numpy(accepted.transpose(3, 0, 1, 2)[::-1].copy())[None].float()
            rows["rounded"] = evaluate(field, folder / "rounded.npz", gpu, xs, ys)
        if not scaled:
            rows["cells"] = all_ambiguous(gpu, previous["probe"])
        if not scaled and tuple(sorted(case.split("__"))) in pairs:
            rows["pilot"] = pilot(gpu, folder, xs, ys)
        atomic_write_json(out / (case + ".json"), rows, allow_nan=False)
        print(case, report["status"], report["accepted_alpha"], flush=True)


def summary(out, scaled=False):
    data = [json.loads(path.read_text()) for path in out.glob("subject_*.json")]
    cells = [c for r in data if not scaled for c in r["cells"]["rows"]]
    pilots = [r["pilot"] for r in data if "pilot" in r]
    if (len(data), len(cells), sum(c["reused"] for c in cells), len(pilots)) != (
        (58, 0, 0, 0) if scaled else (58, 5792, 1856, 8)
    ):
        raise ValueError("Unexpected cohort")
    accepted = [r for r in data if r["official"]["status"] == "ready"]
    # Report paired differences only on reciprocal pairs with two successful common checks.
    common = {r["case"]: r for r in accepted if r["rounded"]["proof"]["verdict"]["global_homeomorphism"]}
    paired = []
    for key in sorted(common):
        a, b = key.split("__")
        reverse = b + "__" + a
        if a >= b or reverse not in common:
            continue
        delta = [float(common[k]["source"]["rep_dice"]) - common[k]["rounded"]["dice"] for k in (key, reverse)]
        paired.append(dict(pair=key, local_minus_handoff_dice=sum(delta) / 2))
    results = dict(
        directions=len(data),
        common_pairs=len(paired),
        paired=paired,
        mean_local_minus_handoff_dice=float(np.mean([r["local_minus_handoff_dice"] for r in paired]))
        if paired
        else None,
        admission=Counter(r["official"]["status"] for r in data),
        rounded_global=sum(r["rounded"]["proof"]["verdict"]["global_homeomorphism"] for r in accepted),
        cells=Counter(c["adaptive"] + " / " + c["seq"] for c in cells),
        pilot_global={
            k: sum(r[k]["proof"]["verdict"]["global_homeomorphism"] for r in pilots) for k in ("depth0", "depth1")
        },
    )
    if scaled:
        del results["cells"], results["pilot_global"]
        results["initial_exponent"] = 7
    atomic_write_json(out / "summary.json", results, allow_nan=False)
    print(results)
