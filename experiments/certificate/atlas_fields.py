"""Generate and persist a single field pair per eligible participant. No model selection."""

import argparse
import json
from pathlib import Path

import SimpleITK
import torch

from experiments.certificate.atlas_transfer import (
    atlas_grid,
    native_t1,
    normalize,
    realign,
    register,
    subjects,
)
from tools.analysis.generate_external_fields import _configure_numeric_policy
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils.cert_boundary import boundary_report
from utils.spectral import spectral_interval as si


def generate(root, reports, output):
    SimpleITK.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    _configure_numeric_policy(torch.device("cuda"))
    grid = atlas_grid(root)
    moving = normalize(grid)
    keys = subjects(root)
    rows = [json.loads((reports / "rigid" / (key + ".json")).read_bytes()) for key in keys]
    for name in ("native", "source", "aligned"):
        assert len(set(r[name] for r in rows)) == len(keys) == 43
    for key, row in zip(keys, rows, strict=True):
        assert row["id"] == key
        dst = reports / "fields" / (key + ".json")
        if dst.exists():
            raise FileExistsError(dst)
        if not row["pass"]:
            atomic_write_json(dst, {"id": key, "pass": False, "reason": "alignment"})
            continue
        path = root / "native" / (key + ".nii.gz")
        assert row["source"] == sha256_file(path)
        subject, native = native_t1(path)
        assert native == row["native"]
        fixed = realign(grid, subject, row)
        folder = output / key
        folder.mkdir(parents=True, exist_ok=False)
        normal, info = register(folder, fixed, moving)
        face = boundary_report(normal, face_normal=True)
        assert face["sha256"] == info["normal"]
        floor = si.audit(normal[0].cuda(), 2, 0)
        info.update(id=key, boundary=face, floor=floor)
        info["pass"] = bool(face["passed"] and not floor["unresolved"])
        atomic_write_json(dst, info, allow_nan=False)
        print(key, info["pass"], info["normal"], info["digital"], info["bernstein"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reports", "output"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    generate(args.root, args.reports, args.output)
