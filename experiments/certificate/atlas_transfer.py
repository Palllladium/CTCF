"""External fixed-grid spectral study: native T1 to the padded ICBM 2009c grid, no labels."""

import hashlib
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import SimpleITK
import torch

from experiments.certificate.comparison import relax
from tools.analysis.generate_external_fields import _reset_case_seed, _run_convexadam
from tools.analysis.run_artifacts import sha256_file

SHAPE = (198, 234, 198)
ATLAS = "ICBM152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-1_T1w.nii.gz"
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def native_t1(path: Path):
    n = nib.load(path)
    q, qc = n.get_qform(coded=True)
    s, sc = n.get_sform(coded=True)
    if n.ndim != 3 or n.header.get_xyzt_units()[0] != "mm" or not (qc or sc):
        raise ValueError(f"not a spatial T1 volume in mm: {path.name}")
    if qc and sc and not np.allclose(q, s, rtol=0, atol=1e-3):
        raise ValueError(f"inconsistent NIfTI transforms: {path.name}")
    im = SimpleITK.ReadImage(str(path), SimpleITK.sitkFloat32)
    a = np.eye(4)
    a[:3, :3] = np.reshape(im.GetDirection(), (3, 3)) @ np.diag(im.GetSpacing())
    a[:3, 3] = im.GetOrigin()
    np.testing.assert_allclose(LPS @ a, n.affine, rtol=0, atol=1e-3)
    v = SimpleITK.GetArrayViewFromImage(im)
    if not np.isfinite(v).all() or v.max() <= 0:
        raise ValueError("invalid intensities")
    return im, hashlib.sha256(v).hexdigest()


def atlas_grid(root):
    path = root / ATLAS
    assert sha256_file(path) == "0eccb9ade99842f6ccb88dfa7a6c9f5df7cb78637757084ec6372c85146e9b84"
    im, _ = native_t1(path)
    grid = SimpleITK.ConstantPad(im, [2] * 3, [3] * 3, 0.0)
    assert grid.GetSize() == SHAPE and grid.GetSpacing() == (1.0,) * 3
    np.testing.assert_allclose(np.reshape(grid.GetDirection(), (3, 3)), LPS[:3, :3])
    np.testing.assert_allclose(grid.GetOrigin(), (98.0, 134.0, -80.0))
    return grid


def normalize(im):
    a = SimpleITK.GetArrayFromImage(im).transpose(2, 1, 0).copy()
    a /= float(np.percentile(a[a > 0], 99.5))
    return np.clip(a, 0.0, 1.0, out=a)


def rigid(grid, subject):
    # ITK returns a pull: atlas physical point -> subject physical point (LPS mm).
    transform = SimpleITK.CenteredTransformInitializer(
        grid, subject, SimpleITK.Euler3DTransform(), SimpleITK.CenteredTransformInitializerFilter.GEOMETRY
    )
    r = SimpleITK.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(50)
    r.SetMetricSamplingStrategy(r.NONE)
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInterpolator(SimpleITK.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(2.0, 0.001, 200, 0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetInitialTransform(transform, inPlace=True)
    r.Execute(grid, subject)
    warp = SimpleITK.Resample(subject, grid, transform, SimpleITK.sitkLinear, 0.0, SimpleITK.sitkFloat32)
    a = np.eye(4)
    a[:3, :3] = np.reshape(transform.GetMatrix(), (3, 3))
    a[:3, 3] = transform.TransformPoint([0.0, 0.0, 0.0])
    ras = LPS @ a @ LPS
    # Geometric support only, not a brain mask. Count centres in the central half of the grid.
    support = SimpleITK.Image(subject.GetSize(), SimpleITK.sitkUInt8) + 1
    support.CopyInformation(subject)
    valid = SimpleITK.Resample(support, grid, transform, SimpleITK.sitkNearestNeighbor, 0)
    region = tuple(slice(n // 4, n - n // 4) for n in grid.GetSize()[::-1])
    frac = float(SimpleITK.GetArrayViewFromImage(valid)[region].mean())
    return warp, dict(
        pull_RAS_mm=ras.tolist(), coverage=frac, MI=-r.GetMetricValue(), stop=r.GetOptimizerStopConditionDescription()
    )


def register(folder, fixed, moving):
    _reset_case_seed()
    t = perf_counter()
    field, info = _run_convexadam(fixed, moving, torch.device("cuda"))
    info["registration_seconds"] = perf_counter() - t
    for name in ("raw", "normal"):
        path = folder / (name + ".npy")
        with path.open("xb") as f:
            np.save(f, np.ascontiguousarray(field), allow_pickle=False)
        array = np.load(path, allow_pickle=False)
        assert array.shape == (1, 3, *SHAPE) and array.dtype == np.float32 and np.isfinite(array).all()
        info[name] = hashlib.sha256(array).hexdigest()
        assert info[name] == hashlib.sha256(np.ascontiguousarray(field)).hexdigest()
        if name == "raw":
            t = perf_counter()
            with torch.no_grad():
                f, steps = relax(torch.from_numpy(array).cuda(), "normal", limit=720)
                field = f.cpu().numpy()
            info.update(steps, relax_seconds=perf_counter() - t)
    return torch.from_numpy(array), info


def subjects(root):
    assert sha256_file(root / "ids.tsv") == "7dd89d2a6d5e68de30148efe6d28b39a884c99295e1961ec186b9027e6fb45a0"
    assert sha256_file(root / "files.tsv") == "43c34cd17e09d4322047d85ea821fb3f405e6ca6b2df24f22d14b109a5191daf"
    return [s.split("\t")[0] for s in (root / "ids.tsv").read_text().splitlines()]


def align(root, reports, cohort):
    from tools.analysis.run_artifacts import atomic_write_json

    grid = atlas_grid(root)
    for key in subjects(root):
        if not key.startswith(cohort):
            continue
        out = reports / (key + ".json")
        if out.exists():
            raise FileExistsError(out)
        t = perf_counter()
        path = root / "native" / (key + ".nii.gz")
        subject, native = native_t1(path)
        fixed, row = rigid(grid, subject)
        row.update(
            id=key,
            native=native,
            source=sha256_file(path),
            dims=subject.GetSize(),
            spacing=subject.GetSpacing(),
            aligned=hashlib.sha256(normalize(fixed)).hexdigest(),
            seconds=perf_counter() - t,
        )
        row["pass"] = bool(row["coverage"] >= 0.99 and np.isfinite(row["MI"]) and row["MI"] > 0)
        atomic_write_json(out, row, allow_nan=False)
        print(key, row["coverage"], row["MI"], round(row["seconds"], 2), flush=True)


def realign(grid, subject, row):
    a = LPS @ row["pull_RAS_mm"] @ LPS
    warp = SimpleITK.AffineTransform(3)
    warp.SetMatrix(a[:3, :3].ravel())
    warp.SetTranslation(a[:3, 3])
    fixed = normalize(SimpleITK.Resample(subject, grid, warp, SimpleITK.sitkLinear, 0.0, SimpleITK.sitkFloat32))
    assert hashlib.sha256(fixed).hexdigest() == row["aligned"]
    return fixed


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reports", type=Path)
    p.add_argument("cohort", choices=["NKI", "MMRR"])
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    SimpleITK.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    align(args.root, args.reports, args.cohort)
