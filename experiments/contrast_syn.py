"""Residual dual-channel SyN on the frozen B0 fixed grid. Arrays are in DHW order."""

from pathlib import Path
from tempfile import TemporaryDirectory

import ants
import numpy as np
import SimpleITK as sitk  # noqa: N813
import torch
from scipy import ndimage

from experiments.contrast_readout import checked, read
from tools.analysis.preparation.prepare_ixi import processed_image


def coverage(row, t1, raw_root):
    folder = Path(row["t2"]).parent
    qc = read(folder / "qc.json")
    binding = qc["binding"]
    [(source, digest)] = [(p, h) for p, h in binding["sources"].items() if p.lower().endswith("-t2.nii.gz")]
    raw_path = raw_root / Path(source).name
    raw = sitk.ReadImage(checked(raw_path, digest))
    ones = sitk.Image(raw.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(raw)
    geom = binding["geometry"]
    transforms = [sitk.ReadTransform(str(folder / f"{name}.tfm")) for name in ("t1_to_t2", "processed_to_t1")]
    reference = processed_image(t1, geom)
    support = sitk.GetArrayFromImage(
        sitk.Resample(ones, reference, sitk.CompositeTransform(transforms), sitk.sitkNearestNeighbor, 0)
    ).astype(bool)
    brain = ndimage.binary_fill_holes(t1 > 0)
    if not np.isclose(support[brain].mean(), qc["qc"]["brain_coverage"], atol=1e-6):
        raise ValueError(f"Reconstructed T2 coverage differs from preparation for {row['id']}")
    return support, {k: geom[k] for k in ("origin", "direction", "spacing")}


def syn_residual(fixed, moving, fixed_extra, moving_extra, masks, geometry, directory, iterations=(35, 25, 15)):
    spacing = tuple(geometry["spacing"])
    direction = np.asarray(geometry["direction"]).reshape(3, 3)
    origin = tuple(geometry["origin"])

    def image(values):
        return ants.from_numpy(values.T.copy().astype(np.float32), spacing=spacing, origin=origin, direction=direction)

    fixed_mask, moving_mask = [image(m).clone("unsigned char") for m in masks]
    if any(not np.any(m) for m in masks):
        raise ValueError("Empty metric support")
    with TemporaryDirectory(dir=directory) as tmp:
        result = ants.registration(
            image(fixed),
            image(moving),
            type_of_transform="SyNOnly",
            initial_transform="Identity",
            syn_metric="CC",
            syn_sampling=2,
            reg_iterations=iterations,
            grad_step=0.12,
            flow_sigma=2,
            total_sigma=0.5,
            mask=fixed_mask,
            moving_mask=moving_mask,
            mask_all_stages=True,
            multivariate_extras=[("CC", image(fixed_extra), image(moving_extra), 1, 2)],
            outprefix=str(Path(tmp) / "syn"),
        )
        warp, *others = result["fwdtransforms"]
        if not warp.endswith("Warp.nii.gz"):
            raise ValueError(f"Unexpected SyN transform {warp}")
        for filename in others:
            tx = ants.read_transform(filename)
            for point in np.vstack([np.zeros(3), np.eye(3)]):
                np.testing.assert_allclose(tx.apply_to_point(tuple(point)), point, atol=1e-6)
        w = ants.image_read(warp)
        np.testing.assert_allclose(w.spacing, spacing, atol=1e-5)
        np.testing.assert_allclose(w.origin, origin, atol=1e-5)
        np.testing.assert_allclose(w.direction, direction, atol=1e-6)
        physical = w.numpy()
        if physical.shape != (*fixed.shape[::-1], 3) or not np.isfinite(physical).all():
            raise ValueError("Unexpected displacement grid or nonfinite displacement")
        xyz = physical @ np.linalg.inv(direction @ np.diag(spacing)).T.astype(np.float32)
        return torch.from_numpy(xyz.transpose(3, 2, 1, 0)[::-1].copy())[None]


def features(t1):
    """T1 intensity, local means and local contrast at two fixed spatial scales."""
    columns = [t1]
    for sigma in (1, 3):
        mean = ndimage.gaussian_filter(t1, sigma)
        variance = ndimage.gaussian_filter(t1 * t1, sigma) - mean * mean
        columns.extend([mean, np.sqrt(np.maximum(variance, 0))])
    return np.stack(columns, axis=-1)
