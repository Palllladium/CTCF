"""IXI evaluation only: surfaces, mixed-label cells and raw corner violations."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import torch
from surface_distance import compute_robust_hausdorff, compute_surface_distances
from torch.nn import functional as F

from utils.spectral.peaks import derivatives


def cost(u, ref):
    d2 = (u.double() - ref).square().sum(1)
    return [int((d2 > 0).sum()), float(d2.max().sqrt()), float(d2.mean().sqrt())]


def blocks(a):
    return np.lib.stride_tricks.sliding_window_view(a, (2, 2, 2), axis=(-3, -2, -1))


def expand(c):
    return F.max_pool3d(F.pad(torch.from_numpy(c)[None, None].float(), (1,) * 6), 2, 1)[0, 0].numpy().astype(bool)


def groups(raw, target):

    labels = blocks(target)
    lo = labels.min((-1, -2, -3))
    mixed = (lo > 0) & (lo != labels.max((-1, -2, -3)))
    cells = np.argwhere(mixed)
    corners = blocks(raw[0])
    w = derivatives(product((0, 1), repeat=3))
    hit = np.zeros_like(mixed)
    for i in range(0, len(cells), 8192):
        ids = tuple(cells[i : i + 8192].T)
        nodes = corners[(slice(None), *ids)].reshape(3, -1, 8).transpose(1, 0, 2).astype(float)
        hit[ids] = (np.linalg.det(nodes[:, None] @ w + np.eye(3)) < 0).any(1)

    h = expand(hit)
    return h, expand(mixed) & ~h


def soft_error(u, xs, target, h):

    ids = np.argwhere(h)
    points = ids + u[0][:, h].T
    lo = np.floor(points).astype(int)
    frac = points - lo
    truth = target[h]
    mass = np.zeros(len(ids))
    for corner in product(range(2), repeat=3):
        j = lo + corner
        ok = ((j >= 0) & (j < xs.shape)).all(1)
        mass[ok] += (xs[tuple(j[ok].T)] == truth[ok]) * np.where(corner, frac, 1 - frac)[ok].prod(1)
    return 100 * (1 - mass.mean()) if len(mass) else None


def per_label(pred, y, threads=1):
    from utils import IXI_VOI_LABELS, SegNorm

    joint = np.bincount((46 * pred + y).ravel(), minlength=46**2).reshape(46, 46)

    def metric(i):
        m, n = int(joint[i].sum()), int(joint[:, i].sum())
        dice = 2 * joint[i, i] / (m + n + 1e-5)
        hd = None
        if m and n:
            sd = compute_surface_distances(y == i, pred == i, (1.0, 1.0, 1.0))
            hd = float(compute_robust_hausdorff(sd, percent=95.0))
        return {"fs_id": int(SegNorm.seg_table[i]), "predicted": m, "target": n, "dice": dice, "hd95": hd}

    # Each structure has independent masks. Preserve the serial label and reduction order.
    if threads == 1:
        yield from map(metric, IXI_VOI_LABELS)
    else:
        with ThreadPoolExecutor(min(threads, len(IXI_VOI_LABELS))) as pool:
            yield from pool.map(metric, IXI_VOI_LABELS)
