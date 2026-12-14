"""Exploratory paired full-resolution SeqVP steps, not four-level registration."""

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiments import repair_transfer as t


def solve(seed, moving, fixed, raw, xs, ys, folder):
    from jd_curl.three_d.backends.accelerated import AcceleratedHybridBackend
    from jd_curl.three_d.boundary import restrict_free
    from jd_curl.three_d.grid import make_grid_3d
    from jd_curl.three_d.multiresolution import prepare_transfer_problem
    from jd_curl.three_d.problem import Weights3D
    from jd_curl.three_d.sequential import SequentialConfig3D, solve_sequential
    from jd_curl.three_d.solvers.poisson_gradient import PGConfig3D

    nz, ny, nx = moving.shape
    grid = make_grid_3d(nx=nx, ny=ny, nz=nz, hx=1, hy=1, hz=1, unit="voxel")
    tick = time.perf_counter()
    problem, field, admission = prepare_transfer_problem(
        seed=seed,
        grid=grid,
        fixed_image=fixed.astype(np.float64),
        moving_image=moving.astype(np.float64),
        weights=Weights3D(0.01, 0.001, 0.001, 0.002),
    )
    row = dict(admission=admission, admission_seconds=time.perf_counter() - tick)
    if problem is None or admission["accepted_alpha"] != 1.0:
        row["status"] = "assigned_seed_not_admitted"
        return row  # Never silently change either assigned seed.
    if not np.array_equal(field, seed):
        raise ValueError("Different seed")
    row["start"] = t.native_scores(field, raw, xs, ys)
    tick = time.perf_counter()
    result = solve_sequential(
        problem,
        restrict_free(field, grid),
        solver="pg",
        backend=AcceleratedHybridBackend(),
        config=SequentialConfig3D(max_iterations=2),
        inner_config=PGConfig3D(max_iterations=3),
    )
    row.update(
        status=result.status,
        reason=result.reason,
        seconds=time.perf_counter() - tick,
        config=result.resolved_config,
        outer_records=len(result.history),
        inner_statuses=[step.get("inner_status") for step in result.history],
        success=result.success,
    )
    if result.final_state is None:
        return row
    state = result.final_state
    final = state.u
    if hashlib.sha256(final.tobytes()).hexdigest() != state.certificate.state_hash:
        raise ValueError("Final state hash mismatch")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "final.npy", final, allow_pickle=False)
    row.update(
        native_sha=t.sha256_file(folder / "final.npy"),
        native=t.native_scores(final, raw, xs, ys),
        updated=not np.array_equal(field, final),
    )
    flow = torch.from_numpy(final.transpose(3, 0, 1, 2)[::-1].copy())[None].float()
    row["rounded"] = t.evaluate(flow, folder / "rounded.npz", raw, xs, ys)
    return row


def selected(jobs):
    pairs = sorted({tuple(sorted(j["case"].split("__"))) for j in jobs})[:4]
    return [j for j in jobs if tuple(sorted(j["case"].split("__"))) in pairs]


def restored(case, rows):
    root = Path(os.environ["SCALED"])
    manifest = json.loads((root / "run_manifest.json").read_text())
    if manifest["status"] != "COMPLETE" or manifest["exit_code"] or not root.name.startswith("ElCon_scaled_"):
        raise ValueError("Need completed scaled run")
    index = root / "outputs.tsv"
    if t.sha256_file(index) != manifest["files"]["outputs_sha256"]:
        raise ValueError(index)
    with index.open() as stream:
        hashes = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream, delimiter="\t")}
    path = root / (case + ".json")
    if t.sha256_file(path) != hashes[path.name]:
        raise ValueError(path)
    saved = json.loads(path.read_text())
    if any(saved[k] != rows[k] for k in ("case", "source", "previous")):
        raise ValueError("Different source")
    rows.update(scaled=root.name, scaled_record=hashes[path.name], official=saved["official"])
    if saved["official"]["status"] != "ready":
        return None
    path = root.parent / (root.name + "_fields") / case / "accepted_xyz64.npy"
    if t.sha256_file(path) != saved["native_sha"]:
        raise ValueError(path)
    rows["native_sha"] = saved["native_sha"]
    return np.load(path, allow_pickle=False)


def compare(job, accepted, moving, fixed, gpu, xs, ys, folder, reverse):
    path = t.bc.BC / job["case"] / "REP.npz"
    if t.sha256_file(path) != job["rep_sha"]:
        raise ValueError(path)
    local = t.load_flow_npz(path)
    if hashlib.sha256(local.numpy().tobytes()).hexdigest() != job["array_sha"]:
        raise ValueError("Different repair")
    seeds = [("scaled", accepted), ("local", local[0].flip(0).permute(1, 2, 3, 0).double().numpy())]
    results = {}
    for key, seed in seeds[::-1] if reverse else seeds:
        print(job["case"], key, flush=True)
        results[key] = (
            solve(seed, moving, fixed, gpu, xs, ys, folder / key) if seed is not None else {"status": "no_seed"}
        )
    return results


def summarize(out):
    records = {p.stem: json.loads(p.read_text())["refine"] for p in out.glob("subject_*.json")}
    with (out / "datasets.tsv").open() as stream:
        expected = selected(list(csv.DictReader(stream, delimiter="\t")))
    if len(records) != 8 or set(records) != {j["case"] for j in expected}:
        raise ValueError("Incomplete pilot")
    delta = {}
    for case, arms in records.items():
        if all(
            (arms[k].get("success") or arms[k].get("status") == "outer_max_iterations")
            and arms[k].get("rounded", {}).get("proof", {}).get("verdict", {}).get("global_homeomorphism")
            for k in ("local", "scaled")
        ):
            delta[case] = arms["local"]["rounded"]["dice"] - arms["scaled"]["rounded"]["dice"]
    pairs = {
        k: (delta[k] + delta[rev]) / 2 for k in delta if k < (rev := "__".join(k.split("__")[::-1])) and rev in delta
    }
    t.atomic_write_json(
        out / "summary.json",
        dict(directions=8, paired_local_minus_scaled=pairs, common_directions=len(delta), exploratory=True),
        allow_nan=False,
    )
