"""ElCon E2: paired replay of canonical BC fields, not a SeqVP solver comparison."""

import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import IXI_VOI_LABELS, SegNorm, dice_per_label, hd95_mean_labels, pkload
from utils.cert_boundary import boundary_report, global_verdict
from utils.cert_exact import certify_flow_exact
from utils.field import _trilinear_cell_cert_bound, _trilinear_corner_targets, _trilinear_det_at, _warp, identity_collar
from utils.field_io import load_flow_npz, save_flow_npz_atomic

BC = Path(os.environ.get("BC_PAIRS", "results/contrasts/BC_20261118T105250Z/IXI/base/pairs"))
VAL = Path(os.environ.get("IXI_ROOT", "../IXI_data")) / "Val"


def labels(subject):
    path = VAL / (subject + ".pkl")
    image, seg = pkload(str(path))
    seg = SegNorm()([image, seg])[1]
    return torch.from_numpy(np.ascontiguousarray(seg))[None, None].long().cuda(), sha256_file(path)


def adaptive_probe(field):
    from jd_curl.three_d.feasibility import AdaptiveCertificateConfig, certify_cell

    # Diagnostic only. Sample coefficient failures with no nonpositive 27-node screen.
    flow = field.double()
    eps = 1 / 1024
    bounds = _trilinear_cell_cert_bound(flow)
    suspect = bounds < eps
    vertices = _trilinear_corner_targets(flow)
    sampled = torch.full_like(bounds, float("inf"))
    for i in np.ndindex(3, 3, 3):
        sampled = torch.minimum(sampled, _trilinear_det_at(vertices, *(v / 2 for v in i)))
    indices = torch.nonzero(suspect & (sampled > eps)).cpu().numpy()
    chosen = np.random.default_rng(20261212).choice(len(indices), min(len(indices), 32), replace=False)
    results = []
    for z, y, x in indices[chosen]:
        patch = field[:, :, z : z + 2, y : y + 2, x : x + 2].contiguous().cpu()
        exact = certify_flow_exact(patch, eps="1/1024")
        u = patch[0].flip(0).reshape(3, 8).T.double().numpy()
        seq = certify_cell(u, (1.0, 1.0, 1.0), config=AdaptiveCertificateConfig(delta=eps))
        results.append(dict(zyx=[int(z), int(y), int(x)], ours=exact["status"], seq=asdict(seq)))
    return dict(screen_bad=int(suspect.sum()), eligible=len(indices), sample=results)


def shrink(collar):
    # Descending grid; no monotonicity assumption and no claim of a continuous optimum.
    trace = []
    for alpha in sorted({i / 64 for i in range(65)} | {0.9**i for i in range(7)}, reverse=True):
        candidate = collar * alpha
        lower = float(_trilinear_cell_cert_bound(candidate).min())
        trace.append((alpha, lower))
        if lower >= 0.0011:
            return candidate, trace
    raise ArithmeticError("identity screen failed")


def measure(raw, local, xs, ys, folder, expected, hd=True):
    def score(f):
        moved = _warp(xs.float(), f, mode="nearest").long()
        dice = dice_per_label(moved, ys, IXI_VOI_LABELS)
        delta = torch.linalg.vector_norm(f - raw, dim=1)
        inner = delta[:, 4:-4, 4:-4, 4:-4]
        row = dict(
            dice=float(np.mean(dice)),
            per_label=dice.tolist(),
            rms=float(delta.square().mean().sqrt()),
            maximum=float(delta.max()),
            changed=float((delta > 0).float().mean()),
            over01=float((delta > 0.1).float().mean()),
            over05=float((delta > 0.5).float().mean()),
            interior_rms=float(inner.square().mean().sqrt()),
            interior_over01=float((inner > 0.1).float().mean()),
        )
        if hd:
            row["hd95_voxel"] = float(hd95_mean_labels(moved, ys, IXI_VOI_LABELS))
        return row

    rows = {"raw": score(raw), "local": score(local)}
    for method, key in [("raw", "ff_dice"), ("local", "rep_dice")]:
        if not abs(rows[method]["dice"] - float(expected[key])) <= 1e-6:
            raise ValueError(f"{method} Dice mismatch: {rows[method]['dice']} vs {expected[key]}")
    rows["identity"] = score(torch.zeros_like(raw))
    collar = identity_collar(raw, 4)
    rows["collar"] = score(collar)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    result, trace = shrink(collar)
    torch.cuda.synchronize()
    search = time.perf_counter() - tick
    path = folder / "global.npz"
    save_flow_npz_atomic(path, result)
    stored = load_flow_npz(path)
    if not torch.equal(stored, result.cpu()):
        raise ValueError("storage mismatch")
    tick = time.perf_counter()
    cell = certify_flow_exact(stored, eps="1/1000")
    boundary = boundary_report(stored)
    verdict = global_verdict(cell, boundary)
    seconds = time.perf_counter() - tick
    rows["global"] = score(stored.cuda())
    return dict(
        rows=rows,
        alpha=trace[-1][0],
        trace=trace,
        search_seconds=search,
        certificate_seconds=seconds,
        file_sha=sha256_file(path),
        cell=cell,
        boundary=boundary,
        verdict=verdict,
        probe=adaptive_probe(raw),
    )


@torch.no_grad()
def run(job, out):
    case = job["case"]
    raw, local = [BC / case / f"{name}.npz" for name in ("FF", "REP")]
    if sha256_file(raw) != job["ff_sha"] or sha256_file(local) != job["rep_sha"]:
        raise ValueError(f"BC archive mismatch {case}")
    raw, local = load_flow_npz(raw), load_flow_npz(local)
    if hashlib.sha256(local.numpy().tobytes()).hexdigest() != job["array_sha"]:
        raise ValueError("local certificate and array differ")
    (xs, h1), (ys, h2) = [labels(t) for t in case.split("__")]
    result = measure(raw.cuda(), local.cuda(), xs, ys, out.parent / (out.name + "_fields") / case, job)
    result.update(
        input=job,
        labels=[h1, h2],
        gpu=torch.cuda.get_device_name(),
        raw_array=hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
    )
    atomic_write_json(out / (case + ".json"), result, allow_nan=False)
    print(case, result["alpha"], result["verdict"]["status"], flush=True)


def summarize(out):
    import statistics
    from collections import Counter

    from scipy.stats import t

    with (out / "datasets.tsv").open() as stream:
        jobs = list(csv.DictReader(stream, delimiter="\t"))
    reports = {}
    probes = Counter()
    for job in jobs:
        case = job["case"]
        report = json.loads((out / (case + ".json")).read_text())
        if (
            report["input"] != job
            or report["verdict"]["sha256"] != report["cell"]["sha256"]
            or report["boundary"]["sha256"] != report["cell"]["sha256"]
        ):
            raise ValueError(case)
        reports[case] = report
        probes.update(s["ours"] + " / " + s["seq"]["status"] for s in report["probe"]["sample"])
    pairs = []
    for case in sorted(reports):
        a, b = case.split("__")
        if a >= b:
            continue
        both = [reports[case], reports[b + "__" + a]]
        if not all(r["verdict"]["global_homeomorphism"] for r in both):
            continue
        pairs.append(
            dict(
                pair=case,
                **{
                    method + "_" + metric: statistics.mean(r["rows"][method][metric] for r in both)
                    for method in ("raw", "identity", "collar", "local", "global")
                    for metric in ("dice", "hd95_voxel", "rms", "interior_rms", "over01")
                },
            )
        )
    if len(reports) != 58 or len({s for case in reports for s in case.split("__")}) != 58:
        raise ValueError("incomplete cohort")
    summary = dict(
        directions=len(reports),
        global_certified=sum(r["verdict"]["global_homeomorphism"] for r in reports.values()),
        local_certified_reused=len(reports),
        common_pairs=len(pairs),
        cell_sample=dict(probes),
        pairs=pairs,
    )
    if len(pairs) > 1:
        d = [r["local_dice"] - r["global_dice"] for r in pairs]
        mean = statistics.mean(d)
        half = t.ppf(0.975, len(d) - 1) * statistics.stdev(d) / len(d) ** 0.5
        summary.update(local_minus_global_dice=mean, descriptive_ci95=[mean - half, mean + half])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in summary.items() if k != "pairs"})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2] == "summary":
        summarize(out)
    else:
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(0)
        with (out / "datasets.tsv").open() as f:
            jobs = list(csv.DictReader(f, delimiter="\t"))
        if len(jobs) != 58:
            raise ValueError("wrong frozen cohort")
        for job in jobs[int(sys.argv[2]) :: 8]:
            run(job, out)
