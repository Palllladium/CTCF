"""One IXI model per process. Run via experiments.certificate.spectral_validation."""

import csv
import hashlib
import os
import pickle
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.certificate.comparison import relax
from experiments.certificate.external import canonical, load
from experiments.core.field_scoring import warp_labels
from tools.analysis.run_artifacts import atomic_write_json
from utils import SegNorm
from utils.cert_boundary import boundary_report, global_verdict
from utils.cert_exact import certify_flow_exact
from utils.spectral import bounds, correction, peaks, spectral_interval as si

from . import spectral_metrics as metrics


def read_ixi(inputs, row):
    path = inputs / Path(row["path"]).relative_to("../IXI_data")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"IXI input changed: {path}")
    image, mask = pickle.loads(data)
    seg = SegNorm()([image, mask])[1]
    return torch.as_tensor(image.copy()).float()[None, None], torch.as_tensor(seg.copy()).long()[None, None]


def predicate(tag):
    if tag in ("clate_10", "cblind_10"):
        return "C64"
    if tag in ("slate_10", "sblind_10"):
        return "C64/1"
    return "G27/1" if tag in ("glate_10", "gblind_10") else False


def smooth(a, tag, control, k):
    if tag in ("clate_10", "slate_10", "glate_10") or tag.startswith("late_"):
        b, step, left = correction.smooth_local(a, k, 64, False, control)
        if left:
            b, extra, left = correction.smooth_local(b, k, 448, True, control)
            step += extra
    else:
        assert tag == "halo_10"
        b, step, left = correction.smooth_local(a, k, 512, True)
    return b, step, left


PASS = "GLOBAL_HOMEOMORPHISM"


def geometry(normal, target):
    """Count both witness and undecided sets; edge probes are diagnostic only."""
    flow = normal[0].cuda()
    roi = torch.nn.functional.max_pool3d((target.cuda() == 0).float(), 2, 1)[0, 0].cpu().numpy() == 0
    data = np.concatenate(list(si.diagnostic(flow)))
    assert data.shape == (roi.size, 12)
    cells = np.lib.stride_tricks.sliding_window_view(normal[0].numpy(), (2, 2, 2), axis=(1, 2, 3))
    missed = []
    for i in np.flatnonzero(data[:, 7]):
        xyz = np.unravel_index(i, roi.shape)
        block = cells[(slice(None), *xyz)].reshape(3, 8)
        depth, point, value = si.edges(peaks.joint(block)[0])
        missed.append({"index": int(i), "labels": bool(roi[xyz]), "depth": depth, "point": point, "norm": value})
    ids = np.random.default_rng(20261220).choice(roi.size, 65536, replace=False)
    loc = np.unravel_index(ids, roi.shape)
    nodes = cells[(slice(None), *loc)].reshape(3, -1, 8).transpose(1, 0, 2)
    codes = peaks.integer_codes(nodes.astype(float))
    keys = ("inverse_only", "forward_only", "both", "G0", "G1", "C0", "C1", "miss", "unknown")
    result = {"hidden": missed}
    for name, mask in [("all", np.ones(roi.size, bool)), ("labels", roi.ravel())]:
        d = data[mask, :9]
        counts = dict(zip(keys, d.sum(0).tolist(), strict=True))
        for k, col in enumerate(keys[3:7], 3):
            counts[col + "_unknown"] = int((d[:, k] & d[:, 8]).sum())
        sample = codes[mask[ids]]
        result[name] = dict(n=len(d), sample=len(sample), **counts)
        for j, test in enumerate(("G27", "C64")):
            # Tight / above corner / invalid denominator / unknown. Never condition on validity.
            result[name][test] = np.bincount(sample[:, j], minlength=4).tolist()
    return result


def verify(u, tag, row):
    boundary = boundary_report(u, face_normal=True)
    assert row["sha256"] == boundary["sha256"]
    row["boundary"] = boundary["status"]
    row["image_box"] = boundary["image_box"]
    flow = u[0].cuda()
    if not flow.abs().max() <= 64:
        return "OUTSIDE_AUDIT_RANGE"
    row["det_referrals"] = si.audit(flow, 2, 0)["unresolved"]
    if row["det_referrals"]:
        # Never turn an inconclusive interval into a rejection or an admission.
        cert = certify_flow_exact(u)
        row["fallback"] = cert["status"]
        verdict = global_verdict(cert, boundary)
        if verdict["status"] != PASS:
            return verdict["status"]
    if not boundary["passed"]:
        return "NOT_ESTABLISHED"
    if tag != "normal":
        test = predicate(tag)
        row["working_left"] = int(bounds.scan(flow, 10, test).sum())
        row["interval"] = si.audit(flow, test == "C64/1", 1)
        if test == "C64/1":
            start = perf_counter()
            row["group_interval"] = si.audit(flow, False, 1)
            row["crosscheck_seconds"] = perf_counter() - start
        if row["interval"]["unresolved"] or row.get("group_interval", {}).get("unresolved", 0):
            return "SPECTRAL_UNRESOLVED"
        if row["working_left"] or row["left"]:
            return "PREDICATE_REJECT"
    return PASS


def field(folder, rows, tag, value, start, **meta):
    arr = np.ascontiguousarray(value)
    assert arr.shape == (1, 3, 160, 192, 224) and arr.dtype == np.float32
    row = rows[tag] = dict(seconds=perf_counter() - start, **meta)
    path = folder / (tag + ".npy")
    with path.open("xb") as f:
        np.save(f, arr, allow_pickle=False)
    saved = np.load(path, allow_pickle=False)
    row["sha256"] = hashlib.sha256(saved).hexdigest()
    assert hashlib.sha256(arr).hexdigest() == row["sha256"] and saved.shape == arr.shape and saved.dtype == arr.dtype
    u = torch.from_numpy(saved)
    t = perf_counter()
    if not torch.isfinite(u).all():
        row["status"] = "NONFINITE"
    else:
        row["status"] = "RAW" if tag == "raw" else verify(u, tag, row)
    row["verify_seconds"] = perf_counter() - t - row.get("crosscheck_seconds", 0)
    print(tag, row["status"], round(row["seconds"], 2), round(row["verify_seconds"], 2), flush=True)
    return u if row["status"] in (PASS, "RAW") else None


@torch.no_grad()
def correct(folder, rows, model, net, x, y):
    t = perf_counter()
    _, flow = canonical(model, net, x.cuda(), y.cuda())
    raw = field(folder, rows, "raw", flow.cpu().numpy(), t)
    del _, flow
    if raw is None:
        return {}
    fields = {"raw": raw}
    t = perf_counter()
    rep, info = relax(raw.cuda(), "normal", limit=720)
    normal = field(folder, rows, "normal", rep.cpu().numpy(), t, **info)
    if normal is None:
        return fields
    fields["normal"] = normal
    a = normal[0].cuda()
    for prefix in ("g", "s"):
        tag = prefix + "late_10"
        test = predicate(tag)
        t = perf_counter()
        v, step, left = smooth(a, tag, test, 10)
        late = field(folder, rows, tag, v[None].cpu().numpy(), t, step=step, left=left)
        if late is None:
            continue
        fields[tag] = late
        t = perf_counter()
        tag = prefix + "blind_10"
        out = correction.restore(late.numpy(), a.reshape(3, -1), test, 10)
        final = field(folder, rows, tag, out, t, step=1, left=0)
        if final is not None:
            fields[tag] = final
    return fields


def evaluate(fields, rows, xs, ys):
    target = ys.numpy()[0, 0]
    h, other = metrics.groups(fields["raw"].numpy(), target)
    for tag, u in fields.items():
        row = rows[tag]
        pred = warp_labels(xs, u, "canonical").long().numpy()[0, 0]
        wrong = pred != target
        labels = list(metrics.per_label(pred, target, torch.get_num_threads()))
        assert len(labels) == 30
        row.update(
            structures=labels,
            H=int(h.sum()),
            mixed=int(h.sum() + other.sum()),
            H_errors=int(wrong[h].sum()),
            other_errors=int(wrong[other].sum()),
            H_soft=metrics.soft_error(u.numpy(), xs.numpy()[0, 0], target, h),
        )
        for k in ("dice", "hd95"):
            row[k] = float(np.mean([r[k] for r in labels])) if all(r[k] is not None for r in labels) else None
        for k in ("raw", "normal"):
            if k in fields:
                row["vs_" + k] = dict(zip(("moved", "peak", "rms"), metrics.cost(u, fields[k]), strict=True))


def worker(out, store, model, lane, total):
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(IXI_OFFICIAL=os.environ["V1_WEIGHTS"], TM_ROOT=os.environ["V1_TM"])
    inputs = Path(os.environ["V1_IXI"])
    torch.set_num_threads(int(os.environ["V1_THREADS"]))
    print("CPU threads:", torch.get_num_threads(), flush=True)
    torch.manual_seed(20261220)
    # Match the FP32/TF32 backend policy of the A4 inference environment.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    with (out / "datasets.tsv").open() as f:
        atlas, *targets = csv.DictReader(f, delimiter="\t")
    x, xs = read_ixi(inputs, atlas)
    net = load(model, out / str(lane))
    print(
        model,
        torch.__version__,
        torch.cuda.get_device_name(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        flush=True,
    )
    si.kernel()
    bounds.kernel()
    if model == "TransMorph" or len(targets) == 1:
        si.selftest()
    for i, job in enumerate(targets[lane::total], 1):
        case = Path(job["path"]).stem.split("_")[1]
        folder = store / model / case
        folder.mkdir(parents=True)
        y, ys = read_ixi(inputs, job)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        rows = {}
        print("BEGIN", model, case, i, flush=True)
        fields = correct(folder, rows, model, net, x, y)
        report = {"model": model, "case": case, "lane": lane, "fields": rows}
        if "normal" in fields:
            t = perf_counter()
            report["geometry"] = geometry(fields["normal"], ys)
            report["geometry_seconds"] = perf_counter() - t
            print("DIAGNOSTICS", round(report["geometry_seconds"], 2), flush=True)
        if fields:
            t = perf_counter()
            evaluate(fields, rows, xs, ys)
            report["assessment_seconds"] = perf_counter() - t
        report["total_seconds"] = perf_counter() - start
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        atomic_write_json(out / model / (case + ".json"), report, allow_nan=False)
        print("DONE", model, case, round(report["total_seconds"], 2), flush=True)
        del fields


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
