"""Repair controls, exact patch witnesses and field geometry. Recheck stored candidates before acceptance."""

import hashlib
from fractions import Fraction as Q
from itertools import product

import numpy as np
import torch

from experiments.core.field_scoring import repair_to_identity_boundary
from utils import IXI_VOI_LABELS
from utils.cert_cells import cell_coeffs_exact, exact_det, split
from utils.cert_exact import _cell_corners_exact, _min_bern_coeff_exact, certify_flow_exact
from utils.field import (
    _collar_ramp,
    _trilinear_bernstein_coeffs,
    _trilinear_cell_cert_bound,
    _trilinear_corner_targets,
    _values_to_bernstein_matrix,
    boundary_vertex_mask,
    digital_project,
    identity_collar,
    trilinear_project,
)

BITS = list(product(range(2), repeat=3))


def face_mask(f):
    mask = torch.zeros_like(f, dtype=torch.bool)
    for i in range(3):
        mask[0, i].transpose(0, i)[[0, -1]] = True
    return mask


def face_start(f):
    result = f.clone()
    for i, n in enumerate(f.shape[2:]):
        ramp = _collar_ramp(n, 4, f.device, f.dtype)
        result[0, i].transpose(0, i).mul_(ramp[:, None, None])
    return result


def relax(f, mode, eps=0.001, limit=160):
    slide = mode == "normal"
    x = face_start(f) if slide else identity_collar(f, 4)
    options = dict(
        fixed_mask=face_mask(x) if slide else boundary_vertex_mask(x), fixed_values=torch.zeros_like(x), damp=0.6
    )
    d = t = 0
    if mode in ("digital", "normal", "both"):
        x, _, d = digital_project(x, eps=0.0, max_iters=limit if mode == "digital" else 80, **options)
    if mode in ("normal", "bernstein", "both"):
        x, info = trilinear_project(x, eps=eps + 0.0001, max_iters=limit - (80 if slide else d), **options)
        t = info.iterations
    elif mode not in ("digital", "taper"):
        raise ValueError(mode)
    return x, dict(digital=d, bernstein=t)


def sparse_coeff(f, ids):
    # Derivatives at 27 tensor nodes for the active cells only, translated to the local origin.
    offsets = f.new_tensor(BITS)
    pts = f.new_tensor(list(product((0.0, 0.5, 1.0), repeat=3)))
    weights = torch.where(offsets.bool(), pts[:, None], 1 - pts[:, None])
    basis = torch.stack(
        [(2 * offsets[:, j] - 1) * weights[:, :, (j + 1) % 3] * weights[:, :, (j + 2) % 3] for j in range(3)], 1
    )
    z, y, x = (ids[:, None] + offsets.long()).unbind(2)
    p = f[0, :, z, y, x].permute(1, 2, 0) + offsets
    a, b, c = (basis.reshape(81, 8) @ p).view(-1, 27, 3, 3).unbind(2)
    vals = (a * torch.linalg.cross(b, c)).sum(-1)
    m = _values_to_bernstein_matrix(f.device, f.dtype).contiguous()
    return vals @ torch.kron(torch.kron(m, m), m).T


def penalty(f, steps=160):
    """Independent local squared-hinge competitor; keep the lowest-distance feasible iterate if seen."""
    start = identity_collar(f, 4)
    x = start.clone().requires_grad_()
    fixed = boundary_vertex_mask(x)
    opt = torch.optim.Adam([x], lr=0.05)
    best = None
    cost = float("inf")
    for i in range(steps + 1):
        if i % 8 == 0 or i == steps:
            with torch.no_grad():
                b = _trilinear_cell_cert_bound(x)
                active = torch.nonzero(b < 0.01)
                dist = float((x - start).square().sum())
                if bool((b >= 0.0011).all()) and dist < cost:
                    best, cost = x.detach().clone(), dist
                if not len(active) or i == steps:
                    break
        opt.zero_grad(set_to_none=True)
        ((x - start).square().sum()).backward()
        for ids in active.split(32768):
            violation = (0.005 - sparse_coeff(x, ids)).relu()
            (10 ** (1 + i // 40) * violation.square().sum()).backward()
        opt.step()
        with torch.no_grad():
            x.masked_fill_(fixed, 0.0)
    return (best if best is not None else x.detach()), dict(steps=i, working_pass=best is not None)


def stars(v):
    def volume(o, a, b, c):
        a, b, c = (v[i] - v[o] for i in (a, b, c))
        return sum(a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3]) for i in range(3)) / 2

    return volume(0, 3, 5, 6), -volume(7, 4, 2, 1)


def interior_negative(corners, coeff):
    # Bounded exact search. An exhausted budget is not a positivity decision.
    queue = [(coeff, [Q(0)] * 3, [Q(1)] * 3, 0)]
    for _ in range(96):
        if not queue:
            break
        box, lo, hi, depth = queue.pop()
        if min(box.flat) >= 0:
            continue
        for idx in BITS:
            if box[tuple(2 * i for i in idx)] < 0:
                point = [(lo, hi)[bit][j] for j, bit in enumerate(idx)]
                for n in (6, 12, 24, 48, 96, 192):
                    q = [max(Q(1, 2**n), min(v, 1 - Q(1, 2**n))) for v in point]
                    det = exact_det(corners, q)
                    if det < 0:
                        return dict(point=list(map(str, q)), det=str(det))
        axis = depth % 3
        mid = (lo[axis] + hi[axis]) / 2
        for side, part in enumerate(split(box, axis)):
            lower, upper = lo.copy(), hi.copy()
            (lower if side else upper)[axis] = mid
            queue.append((part, lower, upper, depth + 1))
        queue.sort(key=lambda t: min(t[0].flat), reverse=True)
    return None


def verify_patch(u, direction):
    corners = _cell_corners_exact(u, (0, 0, 0))
    coeff = cell_coeffs_exact(corners)
    ten = [*coeff[::2, ::2, ::2].flat, *stars([np.array(corners[i]) for i in BITS])]
    if direction == "direct" and min(ten) > 0:
        proof = interior_negative(corners, coeff)
    elif direction == "reverse" and min(ten) < 0 and min(coeff.flat) > 0:
        proof = dict(lower=str(min(coeff.flat)))
    else:
        return None
    if proof:
        return dict(proof, tests=list(map(str, ten)), vertices=u.tolist())


@torch.no_grad()
def search(field, target):
    result = {}
    f = field.double()
    coeff = _trilinear_bernstein_coeffs(f)
    low = coeff.flatten(0, 2).amin(0)
    corner = coeff[::2, ::2, ::2].flatten(0, 2).amin(0)
    p = _trilinear_corner_targets(f)
    star = torch.minimum(*stars([p[i] for i in BITS]))
    result["central_only"] = int(
        ((coeff[1, 1, 1] < 0.001) & (low < 0.001) & ((coeff < 0.001).sum((0, 1, 2)) == 1)).sum()
    )
    for name, mask, score in [
        ("direct", (corner > 0) & (star > 0) & (low <= 0), low),
        ("reverse", (low > 0) & (star < 0), star),
    ]:
        ids = torch.nonzero(mask)
        order = score[mask].argsort()[:64]
        row = dict(screened=len(ids), attempted=0, witness=None)
        for z, y, x in ids[order].tolist():
            row["attempted"] += 1
            patch = field[0, :, z : z + 2, y : y + 2, x : x + 2].cpu().numpy()
            proof = verify_patch(patch, name)
            if proof:
                row["witness"] = dict(
                    proof, zyx=[z, y, x], labels=target[0, 0, z : z + 2, y : y + 2, x : x + 2].flatten().tolist()
                )
                break
        result[name] = row
    return result


@torch.no_grad()
def geometry(f, seg):
    # FP64 center Jacobians; stratify by all eight target corners having a nonzero label.
    p = _trilinear_corner_targets(f.double())
    cols = [sum((2 * k[j] - 1) * p[k] for k in BITS) / 4 for j in range(3)]
    jac = torch.stack(cols, -1).movedim(0, -2).reshape(-1, 3, 3)
    det = (jac[:, :, 0] * torch.linalg.cross(jac[:, :, 1], jac[:, :, 2])).sum(-1)
    roi = torch.nn.functional.max_pool3d((seg == 0).float(), 2, 1).flatten() == 0
    # Batched small SVD is faster on CPU than a CUDA dispatch per 3x3 matrix.
    s = np.linalg.svd(jac.cpu().numpy(), compute_uv=False)

    def stats(d, v):
        if not len(d):
            return None
        pos = d[d > 0]
        return dict(
            n=len(d),
            nonpositive=int((d <= 0).sum()),
            j01_j99=np.quantile(d, [0.01, 0.99]).tolist(),
            sdlog_positive=float(np.log(pos).std()) if len(pos) else None,
            smin01=float(np.quantile(v[:, 2], 0.01)),
            singular=int((v[:, 2] == 0).sum()),
            cond99=float(np.quantile(v[v[:, 2] > 0, 0] / v[v[:, 2] > 0, 2], 0.99)) if (v[:, 2] > 0).any() else None,
        )

    d, m = det.cpu().numpy(), roi.cpu().numpy()
    return dict(all=stats(d, s), roi=stats(d[m], s[m]))


def scale(f, alpha):
    start = identity_collar(f, 4)
    # Refine the previous best 1/64 grid interval, not a monotone bisection.
    trace = []
    for i in reversed(range(16)):
        a = min(1.0, alpha + i / 1024)
        x = start * a
        bound = float(_trilinear_cell_cert_bound(x).min())
        trace.append((a, bound))
        if bound >= 0.0011:
            break
    return x, dict(alpha=a, trace=trace)


def check_candidate(stored, eps, screen):
    # One exactly failing base coefficient suffices for rejection, never for acceptance.
    loc = tuple(map(int, np.unravel_index(int(screen.argmin()), screen.shape)))
    if float(screen[loc]) < float(eps):
        corners = _cell_corners_exact(stored[0].numpy(), loc)
        b = _min_bern_coeff_exact(corners)
        if b < Q(eps):
            return dict(
                status="BASE_COEFFICIENT_BELOW_MARGIN",
                certified=False,
                complete=False,
                cell=loc,
                exact_min=str(b),
                epsilon_fraction=str(Q(eps)),
                shape=list(stored.shape),
                dtype="float32",
                sha256=hashlib.sha256(stored.numpy().tobytes()).hexdigest(),
            )
    return certify_flow_exact(stored, eps=eps)


def label_hd95(moved, target):
    """Area-weighted symmetric HD95 in voxels. Never give an absent surface a zero distance."""
    from scipy.ndimage import find_objects
    from surface_distance import compute_robust_hausdorff, compute_surface_distances

    pred, truth = (t[0, 0].cpu().numpy() for t in (moved, target))
    boxes = [find_objects(a, max_label=max(IXI_VOI_LABELS)) for a in (pred, truth)]
    distances = {}
    for label in IXI_VOI_LABELS:
        a, b = (group[label - 1] for group in boxes)
        if a is None or b is None:
            distances[str(label)] = None
            continue
        # Crop to the union, retaining both entire masks. surface_distance pads this box internally.
        roi = tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(a, b, strict=True))
        sd = compute_surface_distances(truth[roi] == label, pred[roi] == label, (1.0, 1.0, 1.0))
        distances[str(label)] = float(compute_robust_hausdorff(sd, percent=95.0))
    missing = [int(k) for k, v in distances.items() if v is None]
    return dict(
        hd95_per_label=distances,
        empty_labels=missing,
        empty_moved=[i for i in missing if boxes[0][i - 1] is None],
        empty_target=[i for i in missing if boxes[1][i - 1] is None],
        hd95=None if missing else float(np.mean(list(distances.values()))),
    )


def repair(flow):
    local, info = repair_to_identity_boundary(flow)
    if not info["tri_proj_certified"]:
        local, extra = trilinear_project(
            local,
            eps=0.0011,
            max_iters=560,
            fixed_mask=boundary_vertex_mask(local),
            fixed_values=torch.zeros_like(local),
        )
        info.update(extra_iters=extra.iterations, extra_pass=extra.certified)
    return local, info


def shrink(collar):
    # Descending grid; no monotonicity assumption and no claim of a continuous optimum.
    trace = []
    for alpha in sorted({i / 64 for i in range(65)} | {0.9**i for i in range(7)}, reverse=True):
        candidate = collar * alpha
        lower = float(_trilinear_cell_cert_bound(candidate).min())
        trace.append((alpha, lower))
        if lower >= 0.0011:
            return candidate, trace
    raise ArithmeticError("identity screen failed")
