"""Pre-specified C/G/R comparison. Only the common adjudication uses the scalar polynomial."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.certificate.atlas_transfer import SHAPE, subjects
from tools.analysis.run_artifacts import atomic_write_json
from utils.spectral import spectral_interval as si, subdivision as sub


def adjudicate(u, refusal):
    # Independent of the three spectral upper bounds. The common nine-point screen
    # proves a violation or verifies the forward corner bounds and an SPD anchor.
    flow = u[0].cuda()
    screen = torch.cat([si.probes(a) for a in si.slabs(flow)]).cpu().numpy()
    assert screen.max() < 4 and len(screen) == len(refusal)
    witness = screen > 0
    assert not (witness & ~refusal).any()
    population = np.flatnonzero(~refusal)
    sample = np.random.default_rng(20261223).choice(population, size=65536, replace=False)
    ids = np.concatenate((np.flatnonzero(refusal & ~witness), sample))
    assert np.isfinite(u.numpy()).all()
    # An interval with strictly positive lower endpoint proves the exact sign.
    # All other results are recomputed by integer interpolation and subdivision.
    exact = []
    for start in range(0, len(ids), 65536):
        part = ids[start : start + 65536]
        cells = torch.from_numpy(np.ascontiguousarray(sub.blocks(u, part))).cuda()
        exact.append(part[sub.quartic_refused(cells, 0).cpu().numpy()])
    exact = np.concatenate(exact)
    status = np.zeros_like(screen)
    status[witness] = 2
    for idx, cell in zip(exact, sub.blocks(u, exact), strict=True):
        status[idx] = 1 - sub.scalar(cell)
    return (
        status,
        sample,
        dict(
            screened=int(witness.sum()),
            scalar=len(ids),
            integer=len(exact),
            sample_unknown=int((status[sample] == 1).sum()),
        ),
    )


def compare(u, digest, index, dst):
    fixed, deep, timings = {}, {}, []
    for adaptive, outputs in ((False, fixed), (True, deep)):
        for rep in range(3):
            k = (index + rep) % 3
            for method in "CGR"[k:] + "CGR"[:k]:
                mask, stats = sub.measure(u, digest, method, adaptive)
                assert np.array_equal(mask, outputs.setdefault(method, mask))
                timings.append(dict(mode="adaptive" if adaptive else "one", rep=rep, method=method, **stats))
    refusal = fixed["C"][0] | fixed["G"][0] | fixed["R"][0]
    status, sample, stats = adjudicate(u, refusal)
    bad, safe, unknown = (status == k for k in (2, 0, 1))
    disagreement = (fixed["C"][1] != fixed["G"][1]) | (fixed["G"][1] != fixed["R"][1])
    stats.update(
        violations=int(bad.sum()),
        hidden=int(bad.sum()) - stats["screened"],
        safe=int(safe.sum()),
        unknown=int(unknown.sum()),
        disputed_unknown=int((unknown & disagreement).sum()),
    )
    suspect = np.flatnonzero(refusal | (status != 0))
    np.savez_compressed(
        dst.with_suffix(".npz"),
        ids=suspect.astype("i4"),
        reference=status[suspect],
        sample=sample.astype("i4"),
        **{m: a[:, suspect] for m, a in fixed.items()},
        **{"adaptive_" + m: a[suspect] for m, a in deep.items()},
    )
    assert not (fixed["G"] & ~fixed["C"]).any()
    counts = {}
    for m, f in fixed.items():
        assert f.shape == (2, int(np.prod(np.subtract(u.shape[2:], 1))))
        assert f[:, bad].all() and not (f[1] & ~f[0]).any()
        assert not ((deep[m] == 2) & safe).any() and not ((deep[m] == 0) & bad).any()
        assert not ((deep[m] == 2) & ~f[1]).any()
        counts[m] = dict(
            flags=f.sum(1).tolist(),
            excess=f[:, safe].sum(1).tolist(),
            unresolved=int((deep[m] == 1).sum()),
            witnesses=int((deep[m] == 2).sum()),
        )
    return dict(reference=stats, methods=counts, times=timings)


def main(root, reports, fields):
    # Non-study warm-up. Timings include boundary, floor, transfers and return to CPU.
    warm = torch.zeros(1, 3, 7, 9, 13)
    digest = hashlib.sha256(warm.numpy()).hexdigest()
    for m in "CGR":
        for deep in (False, True):
            sub.measure(warm, digest, m, deep)
    for i, key in enumerate(subjects(root)):
        row = json.loads((reports / "fields" / (key + ".json")).read_bytes())
        dst = reports / "audit" / (key + ".json")
        if dst.exists() or row["id"] != key:
            raise ValueError(key)
        report = dict(id=key, passed=row["pass"])
        if row["pass"]:
            a = np.load(fields / key / "normal.npy", allow_pickle=False)
            assert a.shape == (1, 3, *SHAPE) and a.dtype == np.float32
            assert hashlib.sha256(a).hexdigest() == row["normal"]
            report.update(sha256=row["normal"], **compare(torch.from_numpy(a), row["normal"], i, dst))
        atomic_write_json(dst, report, allow_nan=False)
        print(
            i + 1,
            key,
            report.get("reference"),
            round(sum(t["seconds"] for t in report.get("times", ())), 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reports", "fields"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    (args.reports / "audit").mkdir(exist_ok=True)
    main(args.root, args.reports, args.fields)
