"""Exact witnesses and bounded rational de Casteljau diagnostics; no change to depth-0 acceptance."""

import hashlib
from fractions import Fraction as Q
from itertools import product

import numpy as np
import torch

from utils.cert_exact import _cell_corners_exact
from utils.field import (
    _trilinear_cell_min_det,
)


def exact_det(corners, point):
    columns = []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        column = [Q(0)] * 3
        for bits in product((0, 1), repeat=2):
            lo = [0, 0, 0]
            weight = Q(1)
            for other, bit in zip(others, bits, strict=True):
                lo[other] = bit
                weight *= point[other] if bit else 1 - point[other]
            hi = lo.copy()
            hi[axis] = 1
            column = [
                value + weight * (corners[tuple(hi)][i] - corners[tuple(lo)][i]) for i, value in enumerate(column)
            ]
        columns.append(column)
    a, b, c = columns
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def cell_coeffs_exact(corners):
    values = [exact_det(corners, pt) for pt in product((Q(0), Q(1, 2), Q(1)), repeat=3)]
    coeff = np.array(values, dtype=object).reshape(3, 3, 3)
    for axis in range(3):
        plane = np.moveaxis(coeff, axis, 0)
        plane[1] = 2 * plane[1] - (plane[0] + plane[2]) / 2
    return coeff


def witness(flow):
    """Locate a 5^3 sampled minimum, then prove its sign from the actual stored binary32 cell."""
    if flow.ndim != 5 or flow.shape[:2] != (1, 3) or flow.dtype != torch.float32 or not torch.isfinite(flow).all():
        raise ValueError("expected finite FP32")
    minima = _trilinear_cell_min_det(flow, samples=5)
    best = float(minima.min())
    if best >= 0:
        return dict(status="no_negative_sample", screen=best)
    idx = tuple(map(int, np.unravel_index(int(minima.argmin()), minima.shape)))
    z, y, x = idx
    u = flow[0, :, z : z + 2, y : y + 2, x : x + 2].contiguous().cpu().numpy()
    corners = _cell_corners_exact(u, (0, 0, 0))
    value, point = min((exact_det(corners, pt), pt) for pt in product([Q(i, 4) for i in range(5)], repeat=3))
    return dict(
        status="negative_exact" if value < 0 else "numerical_candidate_only",
        screen=best,
        cell=idx,
        position=list(map(str, point)),
        det=str(value),
        vertices_zyx=u.tolist(),
        patch_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
    )


def split(coeff, axis):
    a, b, c = np.moveaxis(coeff, axis, 0)
    ab = (a + b) / 2
    bc = (b + c) / 2
    mid = (ab + bc) / 2
    return np.stack((a, ab, mid), axis=axis), np.stack((mid, bc, c), axis=axis)


def adaptive(coeff, eps=Q(1, 1024), max_depth=48, budget=255):
    """A failure needs a corner value below eps. Exhaustion is inconclusive, never acceptance."""
    stack = [(coeff, 0)]
    boxes = 0
    deepest = 0
    while stack and boxes < budget:
        box, depth = stack.pop()
        boxes += 1
        deepest = max(depth, deepest)
        if min(box.flat) >= eps:
            continue
        if min(box[::2, ::2, ::2].flat) < eps:
            return "below_margin", boxes, deepest
        if depth >= max_depth:
            return "undecided", boxes, deepest
        stack.extend((part, depth + 1) for part in split(box, 2 - depth % 3))
    return ("undecided" if stack else "certified"), boxes, deepest


def hybrid_proof(stored, eps=Q(1, 1000)):
    """Use a complete base scan. A truncated failure list cannot justify a positive decision."""
    from utils.cert_boundary import boundary_report, global_verdict
    from utils.cert_exact import certify_flow_exact

    if stored.ndim != 5 or stored.shape[:2] != (1, 3):
        raise ValueError("Expected one stored [1,3,D,H,W] field")
    base = certify_flow_exact(stored, eps=eps)
    boundary = boundary_report(stored)
    refined = []
    status = base["status"]
    if base["n_failures"]:
        status = "INCONCLUSIVE_RESOURCE_LIMIT"
        if base["complete"] and len(base["failures"]) == base["n_failures"]:
            array = stored[0].cpu().numpy()
            for failed in base["failures"]:
                idx = tuple(failed["cell"])
                verdict, boxes, depth = adaptive(cell_coeffs_exact(_cell_corners_exact(array, idx)), eps)
                refined.append(dict(cell=idx, status=verdict, boxes=boxes, depth=depth))
            if all(x["status"] == "certified" for x in refined):
                status = "CERTIFIED"
            elif any(x["status"] == "below_margin" for x in refined):
                status = "NOT_CERTIFIED_BY_PREDICATE"
    hybrid = {k: base[k] for k in ("sha256", "shape", "dtype", "epsilon_fraction")}
    hybrid.update(status=status, predicate="base-plus-rational-midpoint-48-255")
    return dict(base=base, refined=refined, hybrid=hybrid, boundary=boundary, verdict=global_verdict(hybrid, boundary))
