"""Directional protection of moving-image boundaries in certified IXI field pairs."""

import numpy as np
import torch
from scipy import ndimage

from experiments.contrast_readout import CORTEX, DEEP_GRAY
from experiments.core.field_scoring import warp_labels
from utils.field import _warp


def region_weight(labels, width=4):
    cortex = np.isin(labels.detach().cpu().numpy()[0, 0], (2, 22))
    distance = ndimage.distance_transform_edt(~cortex) if cortex.any() else np.full(cortex.shape, width)
    t = np.clip(distance / width, 0, 1)
    return torch.from_numpy((3 * t * t - 2 * t * t * t).astype(np.float32)).to(labels.device)[None, None]


def protected_weight(moving_labels, fixed_labels, first, second, width=4):
    """Conservative nearest-label protection along the entire straight field segment.

    Distance to a cortex voxel's Voronoi cube is bounded below by distance to its
    centre minus sqrt(3)/2. The actual sampler zero-pads; clamped positions here
    conservatively overprotect exterior points. Clamping is 1-Lipschitz. End-point
    label unions alone do not protect intermediate nearest-neighbour samples.
    """
    moving = torch.isin(moving_labels, moving_labels.new_tensor(CORTEX))[0, 0].cpu().numpy()
    fixed = torch.isin(fixed_labels, fixed_labels.new_tensor(CORTEX))[0, 0].cpu().numpy()
    shape = first.shape[2:]
    grid = np.indices(shape, dtype=np.float32)
    start = grid + first.detach().cpu().numpy()[0]
    start = np.clip(start, 0, np.asarray(shape)[:, None, None, None] - 1)
    centre = np.rint(start).astype(np.intp)
    if moving.any():
        distance = ndimage.distance_transform_edt(~moving)
        lower = distance[tuple(centre)] - np.linalg.norm(start - centre, axis=0) - np.sqrt(3) / 2
        length = (second - first).float().square().sum(1).sqrt()[0].cpu().numpy()
        protected = fixed | (lower <= length + 1e-4)
    else:
        protected = fixed
    distance = ndimage.distance_transform_edt(~protected) if protected.any() else np.full(shape, width)
    fraction = np.clip(distance / width, 0, 1)
    result = 3 * fraction**2 - 2 * fraction**3
    return torch.from_numpy(result.astype(np.float32))[None, None].to(first.device)


def moving_gradient(image, first):
    # Differentiate in moving voxel coordinates before pulling the vector back to the fixed grid.
    gradient = torch.cat(torch.gradient(image, dim=(2, 3, 4)), dim=1)
    return _warp(gradient, first)


def directional_change(delta, gradient, strength, ambiguous_full=False):
    norm = gradient.norm(dim=1, keepdim=True)
    normal = gradient / norm.clamp_min(1e-6)
    change = (delta * normal).sum(1, keepdim=True) * normal
    # Opposite walls can cancel at a medial axis. Retain BW's protection there.
    if ambiguous_full:
        change = torch.where(norm >= 0.25, change, delta)
    return strength * change


def candidates(x, xs, ys, a, b, names):
    delta = b - a
    if "fixed_only" in names:
        yield "fixed_only", a + region_weight(ys) * delta
    if {"two_sided", "oracle"} & names:
        free = protected_weight(xs, ys, a, b)
        if "two_sided" in names:
            yield "two_sided", a + free * delta
        if "oracle" in names:
            cortex = np.isin(xs[0, 0].cpu().numpy(), CORTEX)
            if not cortex.any() or cortex.all():
                raise ValueError("Missing moving cortex boundary")
            signed = ndimage.distance_transform_edt(~cortex) - ndimage.distance_transform_edt(cortex)
            smooth = ndimage.gaussian_filter(signed, 1, mode="nearest").astype(np.float32)
            gradient = moving_gradient(torch.from_numpy(smooth).to(a)[None, None], a)
            yield "oracle", b - directional_change(delta, gradient, 1 - free, ambiguous_full=True)
    if "t1" in names:
        yield from t1_candidates(x, a, b)


def t1_candidates(x, a, b):
    image = ndimage.gaussian_filter(x[0, 0].cpu().numpy(), 1, mode="nearest")
    image = torch.from_numpy(image).to(a)[None, None]
    gradient = moving_gradient(image, a)
    norm = gradient.norm(dim=1, keepdim=True)
    support = (_warp(x, a) > 0) & (_warp(x, b) > 0)
    strengths = norm[support & (norm > 1e-6)]
    if not strengths.numel():
        raise ValueError("No resolved T1 edges")
    # Only the strongest quartile of non-flat T1 edges, frozen without labels.
    cutoff = torch.quantile(strengths, 0.75)
    change = directional_change(b - a, gradient, support & (norm >= cutoff))
    yield "t1", b - change
    amount = change.norm(dim=1, keepdim=True)
    size = (b - a).norm(dim=1, keepdim=True)
    yield "location", b - (b - a) * (amount / size.clamp_min(1e-20))
    yield "constant", b - (b - a) * support * (amount.sum() / size[support].sum().clamp_min(1e-20))


def transition_geometry(xs, ys, a, b):
    """Count anatomical changes per ROI in fixed distance, angle and amplitude bins."""

    def labels(flow):
        return warp_labels(xs, flow, "canonical")[0, 0].cpu().numpy()

    first, second = labels(a), labels(b)
    fixed = ys[0, 0].cpu().numpy()
    mask = np.isin(xs[0, 0].cpu().numpy(), CORTEX)
    signed = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
    image = torch.from_numpy(signed.astype(np.float32)).to(a)[None, None]
    distance = _warp(image, a).abs()
    grad = moving_gradient(image, a)
    delta = b - a
    size = delta.norm(dim=1, keepdim=True)
    gn = grad.norm(dim=1, keepdim=True)
    cosine = (grad * delta).sum(1, keepdim=True).abs() / (gn * size).clamp_min(1e-10)
    angle = torch.where((gn < 0.25) | (size < 1e-6), 3, (cosine >= 0.33).int() + (cosine >= 0.67).int())
    bins = ((distance > 1).int() + (distance > 4).int()) * 12 + angle * 3 + (size > 0.5).int() + (size > 1).int()
    bins = bins[0, 0].cpu().numpy()
    return fixed, first, second, bins


def transition_bins(geometry, xs, field):
    fixed, first, second, bins = geometry
    current = warp_labels(xs, field, "canonical")[0, 0].cpu().numpy()
    result = {}
    for label in (*CORTEX, *DEEP_GRAY):
        truth = fixed == label
        hits = [(pred == label) == truth for pred in (first, second, current)]
        masks = {
            "b1_fixed_b0": ~hits[0] & hits[1],
            "b1_damaged_b0": hits[0] & ~hits[1],
            "gain_lost": ~hits[0] & hits[1] & ~hits[2],
            "harm_reversed": hits[0] & ~hits[1] & hits[2],
            "new_fp_vs_b0": hits[0] & ~hits[2] & ~truth,
            "new_fn_vs_b0": hits[0] & ~hits[2] & truth,
        }
        result[label] = {k: np.bincount(bins[v], minlength=36).tolist() for k, v in masks.items()}
    return result
