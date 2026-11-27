"""Fixed local T1 candidate sets and a detached, training-only T2 weight map."""

import torch
import torch.nn.functional as F

from utils.losses import stable_ncc_map

# Half-grid offsets translate the prewarped patch by two fixed-grid voxels.
OFFSETS = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
WINDOWS = (5, 7)
T1_TOLERANCE = 0.03
T2_MARGIN = 0.05
MIN_NCC = 0.35


def select_windows(t1, t2):
    """A unique T2 winner must resolve at least two plausible T1 candidates at both scales."""
    best_t1 = t1.amax(dim=1, keepdim=True)
    plausible = t1 >= best_t1 - T1_TOLERANCE
    top, indices = t2.topk(2, dim=1)
    best = indices[:, :1]
    accept = (
        (best_t1 >= MIN_NCC)
        & (plausible.sum(dim=1, keepdim=True) >= 2)
        & plausible.gather(1, best)
        & (top[:, :1] >= MIN_NCC)
        & (top[:, :1] - top[:, 1:] >= T2_MARGIN)
    )
    return accept, best


@torch.no_grad()
def t2_windows(moving_t1, fixed_t1, moving_t2, fixed_t2):
    """Inputs share the fixed grid after warping. Scores compare local patch translations."""
    with torch.autocast(device_type=fixed_t1.device.type, enabled=False):
        volumes = (moving_t1, fixed_t1, moving_t2, fixed_t2)
        common = (moving_t1 > 0) & (fixed_t1 > 0) & (moving_t2 > 0) & (fixed_t2 > 0)
        missing = F.max_pool3d((~common).float(), 2, 2, ceil_mode=True)
        images = [F.avg_pool3d(image.float(), 2, 2, ceil_mode=True) for image in volumes]
        moving_t1, fixed_t1, moving_t2, fixed_t2 = images
        # A whole search window must have common foreground. Reject zero-padding, wraparound and T2 holes.
        radius = max(WINDOWS) // 2 + 1
        outside = F.pad(missing, (radius,) * 6, value=1)
        support = F.max_pool3d(outside, 2 * radius + 1, stride=1) == 0
        shifted = [
            torch.cat([torch.roll(image, offset, (2, 3, 4)) for offset in OFFSETS], dim=1)
            for image in (moving_t1, moving_t2)
        ]
        shape = fixed_t1.shape
        accept = support
        previous = None
        for width in WINDOWS:
            scores = [
                stable_ncc_map(
                    a.flatten(0, 1).unsqueeze(1), b.expand_as(a).flatten(0, 1).unsqueeze(1), (width,) * 3
                ).reshape(shape[0], len(OFFSETS), *shape[2:])
                for a, b in zip(shifted, (fixed_t1, fixed_t2), strict=True)
            ]
            keep, best = select_windows(*scores)
            accept = accept & keep if previous is None else accept & keep & (best == previous)
            previous = best
        edge = sum((fixed_t1 - torch.roll(fixed_t1, 1, axis)).square() for axis in (2, 3, 4)).sqrt()
    return accept, support, edge


@torch.no_grad()
def shuffled_windows(mask, support, edge, magnitude, seed):
    """Permute inside each pair and within T1-edge and motion-magnitude strata."""
    if magnitude.shape != mask.shape:
        magnitude = F.avg_pool3d(magnitude.float(), 2, 2, ceil_mode=True)
    generator = torch.Generator(device=mask.device).manual_seed(seed)
    shuffled = torch.zeros_like(mask)
    for result, values, eligible, strength, motion in zip(shuffled, mask, support, edge, magnitude, strict=True):
        coords = eligible.flatten().nonzero().flatten()
        if not coords.numel():
            continue
        edge_values, motion_values = (image.flatten()[coords] for image in (strength, motion))
        strata = (edge_values > edge_values.median()).long() + 2 * (motion_values > motion_values.median()).long()
        for index in range(4):
            indices = coords[strata == index]
            order = torch.randperm(indices.numel(), generator=generator, device=mask.device)
            result.flatten()[indices] = values.flatten()[indices[order]]
    return shuffled


def full_window_mask(mask, size):
    return (
        mask.repeat_interleave(2, 2)
        .repeat_interleave(2, 3)
        .repeat_interleave(2, 4)[..., : size[0], : size[1], : size[2]]
    )


def weighted_ncc(ncc, moving, fixed, window=None):
    local = ncc.local_map(moving, fixed)
    if window is not None:
        local = local * full_window_mask(window, local.shape[2:])
    return -local.mean()
