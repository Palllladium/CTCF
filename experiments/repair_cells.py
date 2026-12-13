"""Exact witnesses and bounded rational de Casteljau diagnostics; no change to depth-0 acceptance."""

import hashlib
from fractions import Fraction as Q
from itertools import product

import numpy as np
import torch

from experiments.repair_diagnostics import exact_det
from utils.cert_exact import _cell_corners_exact
from utils.field import (
    _trilinear_cell_cert_bound,
    _trilinear_cell_min_det,
    _trilinear_corner_targets,
    _trilinear_det_at,
)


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


def all_ambiguous(flow, previous):
    from jd_curl.three_d.feasibility import AdaptiveCertificateConfig, certify_cell

    eps = Q(1, 1024)
    f = flow.double()
    bounds = _trilinear_cell_cert_bound(f)
    vertices = _trilinear_corner_targets(f)
    sampled = torch.full_like(bounds, float("inf"))
    for index in np.ndindex(3, 3, 3):
        sampled = torch.minimum(sampled, _trilinear_det_at(vertices, *(v / 2 for v in index)))
    indices = torch.nonzero((bounds < float(eps)) & (sampled > float(eps))).cpu().tolist()
    cache = {tuple(row["zyx"]): row for row in previous["sample"]}
    if len(indices) != previous["eligible"] or not set(cache).issubset(map(tuple, indices)):
        raise ValueError("Eligibility changed from replay")
    array = flow[0].cpu().numpy()
    rows = []
    for z, y, x in indices:
        patch = array[:, z : z + 2, y : y + 2, x : x + 2].copy()
        coeff = cell_coeffs_exact(_cell_corners_exact(patch, (0, 0, 0)))
        verdict, boxes, depth = adaptive(coeff, eps)
        old = cache.get((z, y, x))
        if old is not None:
            seq = old["seq"]["status"]
        else:
            pts = patch[::-1].reshape(3, 8).T.astype("float64")
            seq = certify_cell(pts, (1.0, 1.0, 1.0), config=AdaptiveCertificateConfig(delta=float(eps))).status
        if (verdict == "below_margin" and seq == "certified_feasible") or (
            verdict == "certified" and seq == "infeasible" and min(coeff.flat) > eps
        ):
            raise ValueError(f"Contradictory cell verdicts: {(z, y, x)}")
        rows.append(
            dict(
                zyx=[z, y, x],
                depth0=min(coeff.flat) >= eps,
                adaptive=verdict,
                boxes=boxes,
                depth=depth,
                seq=seq,
                reused=old is not None,
            )
        )
    return dict(eligible=len(indices), screen_bad=int((bounds < float(eps)).sum()), rows=rows)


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
