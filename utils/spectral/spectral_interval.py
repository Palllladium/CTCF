"""Independent outward-rounded verification on the final FP32 bytes (K=10)."""

from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import torch


@cache
def kernel(name="audit"):
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    src = Path(__file__).with_suffix(".cu").read_text()
    return torch.cuda._compile_kernel(src, name, nvcc_options=["--fmad=false"])


def check_nodes(nodes):
    assert nodes.is_contiguous() and nodes.is_cuda and nodes.dtype == torch.float32 and nodes.shape[1:] == (3, 8)


def refused(nodes, separate, children=False):
    # 0 = grouped, 1 = independent, 2 = original determinant floor only.
    assert separate in (0, 1, 2)
    check_nodes(nodes)
    n = len(nodes) * (8 if children else 1)
    flags = torch.full((n,), 255, dtype=torch.uint8, device=nodes.device)
    if n:
        kernel()(
            grid=((n + 63) // 64, 1, 1),
            block=(64, 1, 1),
            args=[nodes, flags, n, int(separate), int(children)],
        )
    return flags.bool()


def slabs(flow):
    assert flow.ndim == 4 and flow.shape[0] == 3 and flow.dtype == torch.float32 and flow.abs().max() <= 64
    cells = flow.unfold(1, 2, 1).unfold(2, 2, 1).unfold(3, 2, 1)
    for slab in cells.split(4, 1):
        yield slab.reshape(3, -1, 8).transpose(0, 1).contiguous()


def audit(flow, separate, depth):
    assert depth in (0, 1)
    total = parent = left = 0
    for nodes in slabs(flow):
        bad = refused(nodes, separate)
        total += len(nodes)
        parent += int(bad.sum())
        if depth:
            bad = refused(nodes[bad], separate, True).view(-1, 8).any(1)
        left += int(bad.sum())
    assert total == np.prod(np.array(flow.shape[1:]) - 1)
    return {"cells": total, "parent": parent, "unresolved": left}


def orientation_counts(flow):
    """Count original cells, not children. A failed determinant floor is not a negative witness."""
    total = negative = unknown = 0
    for nodes in slabs(flow):
        total += len(nodes)
        cells = nodes[refused(nodes, 2)]
        if not len(cells):
            continue
        hit = torch.full((len(cells),), 255, dtype=torch.uint8, device=flow.device)
        kernel("negative")(grid=((len(cells) + 63) // 64, 1, 1), block=(64, 1, 1), args=[cells, hit, len(cells)])
        assert hit.max() <= 27
        negative += int(hit.count_nonzero())
        unknown += int(refused(cells[hit == 0], 2, children=True).view(-1, 8).any(1).sum())
    return {"cells": total, "negative": negative, "unknown": unknown}


def probes(nodes):
    check_nodes(nodes)
    n = len(nodes)
    status = torch.full((n,), 255, dtype=torch.uint8, device=nodes.device)
    kernel("nine")(grid=((n + 63) // 64, 1, 1), block=(64, 1, 1), args=[nodes, status, n])
    return status


def diagnostic(flow):
    from .peaks import exact_inverse

    for nodes in slabs(flow):
        sample = probes(nodes)
        assert (sample < 8).all()
        abstain = sample == 4
        sample = sample & 3
        witnessed = sample > 0
        masks = []
        for separate in (False, True):
            parent = refused(nodes, separate)
            refined = parent.clone()
            check = parent & ~witnessed
            refined[check] = refused(nodes[check], separate, True).view(-1, 8).any(1)
            masks.extend([parent, refined])
        g0, g1, c0, c1 = masks
        assert not ((witnessed & ~g0) | (g0 & ~c0) | (g1 & ~c1)).any()
        residual = g0 & ~witnessed & ~abstain
        verdict = torch.zeros_like(sample, dtype=torch.int8)
        answers = [exact_inverse(b, 10) for b in nodes[residual].cpu().numpy()]
        verdict[residual] = torch.tensor(answers, dtype=torch.int8, device=sample.device)
        assert not ((verdict < 0) & ~g1).any()
        # On accepted G27 cells its face subset also passes; genuine witnesses
        # cannot pass a sound face bound. Recompute just the residuals below.
        yield (
            torch.stack(
                [
                    sample == 1,
                    sample == 2,
                    sample == 3,
                    *masks,
                    verdict < 0,
                    (residual & (verdict == 0)) | abstain,
                    g0,
                    g1,
                    verdict,
                ],
                1,
            )
            .cpu()
            .numpy()
        )


def edges(data):
    """All odd dyadic points on the twelve edges through the first failing level (cap 3)."""
    from .peaks import margin, norms

    idx = np.array(list(product(range(3), repeat=3)))
    mid = idx[(idx == 1).sum(axis=1) == 1]
    uncertain = False
    for depth in (1, 2, 3):
        n = 2**depth
        t = np.arange(1, n, 2)
        w = np.stack(((n - t) ** 2, 2 * t * (n - t), t**2), axis=1)
        pts, mats = [], []
        for center in mid:
            step = center == 1
            stride = (9, 3, 1)[step.argmax()]
            row = center @ [9, 3, 1]
            mats.extend(w @ data[[row - stride, row, row + stride]])
            pts.extend(center // 2 + (t / n)[:, None] * step)
        signs = [margin(r, (10, 1)) for r in mats]
        if min(signs) < 0:
            # Rank actual violations with SVD, never use it to decide their signs.
            k = max((i for i, v in enumerate(signs) if v < 0), key=lambda i: norms(mats[i]))
            return depth, ":".join(map(str, pts[k])), float(norms(mats[k]))
        uncertain |= min(signs) == 0
    return (-1 if uncertain else 0), "", None


def reference(u):
    """Integer reference for dyadic test cells; no outward rounding or CUDA grouping."""
    from . import peaks
    from .peaks import integer_controls

    p = u.ravel().tolist()
    s = max(x.as_integer_ratio()[1] for x in p)
    v = [int(x * s) for x in p]
    f = [
        tuple(tuple(v[8 * d + j] - v[8 * d + i] + (d == k) * s for d in range(3)) for i, j in dim)
        for k, dim in enumerate(peaks._EDGES)
    ]
    c, d, t = integer_controls(u)
    # Full interpolation at the 27 nodes, not the CUDA grouping.
    grouped = 1000 * min(d) >= 8 * t**3 and all(
        peaks.margin((*row, den), (10, t)) > 0 for row, den in zip(c, d, strict=True)
    )
    cols = [(f[0][i], f[1][j], f[2][k]) for i, j, k in peaks._CHOICES]
    verts = [cols[z] for z in peaks._VERTICES]
    centre = tuple(tuple(map(sum, zip(*dim, strict=True))) for dim in f)

    def signs(jac, scale):
        a, b, c = jac
        cr = peaks.cross(b, c) + peaks.cross(c, a) + peaks.cross(a, b)
        det = sum(i * j for i, j in zip(a, cr[:3], strict=True))
        return det, peaks.margin((*cr, det), (10, scale))

    stretch = min(peaks.margin((*sum(mat, ()), s), (10, 1)) for mat in verts)
    cc = [signs(mat, s) for mat in cols]
    sep = all(1000 * det >= s**3 and q > 0 for det, q in cc)
    inv = min([cc[i][1] for i in peaks._VERTICES] + [signs(centre, 4 * s)[1]])
    assert stretch * inv != 0
    flags = int(inv < 0) + 2 * int(stretch < 0)
    return not (grouped and stretch > 0), not (sep and stretch > 0), 1000 * min(d) < 8 * t**3, flags


def selftest():
    """Check every parent and child against exact signs; exercise the K=10 boundary."""
    rng = np.random.default_rng(20261221)
    a = (
        rng.integers(-8192, 8193, (384, 3, 8))
        * np.repeat([1 / 65536, 1 / 16384, 1 / 8192, 1 / 1024], 96)[:, None, None]
    ).astype(np.float32)
    a[:96] += np.float32(48.0)
    vertices = np.array(list(product([0, 1], repeat=3)))
    W = np.stack(
        [
            np.prod(np.where(vertices, p, 1 - p), axis=1)
            for p in (vertices[:, None] + vertices[None, :]).reshape(-1, 3) * 0.5
        ]
    )
    children = (2 * a.astype(float) @ W.T).reshape(-1, 3, 8, 8).transpose(0, 2, 1, 3).reshape(-1, 3, 8)
    raw = torch.from_numpy(a).cuda()
    print("test", len(raw), len(children), flush=True)
    for i, nodes in enumerate([a, children]):
        exact = np.array([reference(u) for u in nodes])
        for separate in [0, 1, 2]:
            test = refused(raw, separate, bool(i)).cpu().numpy()
            assert np.array_equal(exact[:, separate], test), np.where(exact[:, separate] != test)
        if i == 0:
            assert np.array_equal(probes(raw).cpu().numpy(), exact[:, 3])
    # Affine, sign, near threshold compression/stretch and the analytic split between C64 and G27.
    x = torch.zeros((10, 3, 8), dtype=torch.float32, device="cuda")
    f = torch.tensor([-0.875, -0.9375, 9.0, 8.0, -2.0, -0.9, -0.9, 10.0], device=x.device)
    f[6] = f[5].nextafter(-torch.ones_like(f[5]))
    x[1:9, 0, 4:] = f[:, None]
    x[9, 0, 3::4] = 15 / 16
    x[9, 1, 4::2] = 15 / 16

    assert refused(x, 0).tolist() == [0, 0, 1, 1, 0, 1, 0, 1, 1, 0]
    assert refused(x, 1).tolist() == [0, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    assert probes(x).tolist() == [0, 0, 1, 4, 0, 0, 0, 1, 2, 0]
    delta = torch.zeros_like(x[:2])
    delta[:, 0, 4:] = -0.999
    delta[1, 0, 4:] = delta[0, 0, 4:].nextafter(torch.zeros(4, device=x.device))
    assert refused(delta, 2).tolist() == [1, 0]
    for t in (0, 1):
        for shape in ((3, 2, 2, 2), (3, 7, 9, 10)):
            y = torch.zeros(shape, dtype=torch.float32, device="cuda")
            y[0, 1, 1, 1] = torch.nextafter(y[0, 1, 1, 1], torch.ones((), device="cuda"))
            assert audit(y, t, 1)["parent"] == 0
    print("PASS: parents, all children, probe flags, boundary cases and slab layout")
