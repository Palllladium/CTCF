"""Working FP64 G27/C64 tests, including optional one-level subdivision.

These are correction predicates, not the independent final interval audit.
Nodes are voxel displacements in (batch, component, lexicographic vertex) order.
"""

from functools import cache
from itertools import product
from pathlib import Path

import torch

from .peaks import CORNERS, derivatives


def operators(dev):
    w = torch.as_tensor(derivatives(product((0, 0.5, 1), repeat=3)), device=dev)
    h = torch.tensor([[1.0, 0, 0], [-0.5, 2, -0.5], [0, 0, 1]], device=dev, dtype=torch.float64)
    h = torch.kron(torch.kron(h, h), h)
    eye = torch.eye(3, device=dev, dtype=w.dtype)
    return w, h, eye


def controls(nodes, w, h, eye):
    j = nodes[:, None] @ w + eye
    co = torch.linalg.cross(j.roll(-1, 2), j.roll(1, 2))
    d = (co[:, :, 0] * j[:, :, 0]).sum(-1) @ h.T
    c = h @ co.reshape(-1, 27, 9)
    return c, d


@cache
def kernel():
    src = Path(__file__).with_name("independent.cu").read_text()
    return torch.cuda._compile_kernel(src, "independent", nvcc_options=["--fmad=false"])


def reject(nodes):
    assert nodes.is_cuda and nodes.dtype == torch.float64 and nodes.shape[1:] == (3, 8)
    out = torch.empty(len(nodes), dtype=torch.uint8, device=nodes.device)
    if len(nodes):
        x = nodes.contiguous()
        kernel()(grid=((len(x) + 127) // 128, 1, 1), block=(128, 1, 1), args=[x, out, len(x)])
    return out.bool()


@cache
def child_weights(device):
    x = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5], [0.0, 1.0]], device=device, dtype=torch.double)
    t = torch.kron(torch.kron(x, x), x).view(2, 2, 2, 2, 2, 2, 8)
    return 2 * t.permute(0, 2, 4, 1, 3, 5, 6).reshape(64, 8).T


def children(nodes):
    # Subtract translation, then express child displacements in half-voxel units.
    v = (nodes - nodes[:, :, :1]) @ child_weights(nodes.device)
    return v.reshape(-1, 3, 8, 8).transpose(1, 2).reshape(-1, 3, 8)


def refine(nodes, op):
    bad = reject(nodes)
    subset = nodes[bad]
    if len(subset):
        x = subset - subset[:, :, :1]
        # Independent global verifier still requires the parent determinant floor.

        _, d = controls(x, *op)
        m = 2 + 2 * x.abs().amax((1, 2))
        floor = d.amin(1) - 2**-37 * m**3 >= 0.001
        bad[bad.clone()] = ~floor | reject(children(subset)).view(-1, 8).any(1)
    return bad


def minors(x, radius):
    # Classify ||x||_2 against radius via leading principal minors.
    # Scale the Gram test so every entry in the products is at most one.
    s = torch.maximum(x.abs().amax((-1, -2)), radius).clamp_min(1e-12)
    x = x / s[..., None, None]
    r = (radius / s).square()
    a, b, c = x.unbind(-2)
    u, v, w = [r - t.square().sum(-1) for t in (a, b, c)]
    p, q, z = [-(t * other).sum(-1) for t, other in ((a, b), (a, c), (b, c))]
    two = u * v - p.square()
    three = two * w + 2 * p * q * z - u * z.square() - v * q.square()
    return torch.minimum(torch.minimum(u, two), three)


def check(x, r, delta, upper):
    # Frobenius fast path; only form Gram tests near or outside the ball.
    good = r > delta
    index = (x.square().sum((-1, -2)) >= (r - delta).square()) | ~good
    if not upper:
        good = torch.zeros_like(good)
    if index.any():
        radius = (r - delta if upper else r + delta)[index]
        v = minors(x[index], radius)
        good[index] = (v > 1e-10) & (radius > 0) if upper else (v < -1e-10) & (radius >= 0)
    return good


def cells(nodes, op, k, detail):
    if detail in ("C64", "C64/1"):
        assert k == 10
        return reject(nodes) if detail == "C64" else refine(nodes, op)
    w, h, eye = op
    x = nodes - nodes[:, :, :1]
    m = 2 + 2 * x.abs().amax((1, 2))[:, None]
    ej = 2.0**-38 * m
    ec, ed = ej * m, ej * m.square()
    j = x[:, None] @ w + eye
    cof = torch.linalg.cross(j.roll(-1, 2), j.roll(1, 2))
    det = (cof[:, :, 0] * j[:, :, 0]).sum(-1)
    d = det @ h.T
    c = (h @ cof.flatten(2)).reshape_as(cof)
    fwd = j[:, CORNERS]
    safe_fwd = check(fwd, torch.full_like(d[:, :8], k), 6 * ej, True).all(1)
    safe_inv = check(c, k * d, 6 * ec + 2 * k * ed, True).all(1)
    fail = ~(safe_fwd & safe_inv) | (d.amin(1) - 2 * ed[:, 0] < 0.001)
    if detail == "G27/1":
        # Keep the original stretch and determinant tests. A witnessed corner
        # failure cannot be resolved by subdivision. Subdivide only the rest.
        candidates = fail & safe_fwd & (d.amin(1) - 2 * ed[:, 0] >= 0.001)
        idx = candidates.nonzero().flatten()
        if len(idx):
            v = check(c[idx][:, CORNERS], k * d[idx][:, CORNERS], 6 * ec[idx] + 2 * k * ed[idx], False).any(1)
            idx = idx[~v]
            for b in idx.split(4096):
                if len(b):
                    fail[b] = cells(children(nodes[b]), op, k, False).view(-1, 8).any(1)
        return fail
    if detail == "nine":
        samples = [*CORNERS, 13]
        ok = check(cof[:, samples], k * det[:, samples], 6 * ec + 2 * k * ed, True).all(1)
        return ~(safe_fwd & ok) | (d.amin(1) - 2 * ed[:, 0] < 0.001)
    if not detail:
        return fail
    assert (d.amin(1) > ed[:, 0]).all()
    stretch = check(fwd, torch.full_like(d[:, :8], k), 6 * ej, False).any(1)
    inv = check(cof, k * det, 6 * ec + 2 * k * ed, False)
    corner = inv[:, CORNERS].any(1)
    samples = [*CORNERS, 13]
    nine_ok = safe_fwd & check(cof[:, samples], k * det[:, samples], 6 * ec + 2 * k * ed, True).all(1)
    hidden = nine_ok & inv.any(1)
    # sigma_min >= lower(det) / max_corner(||J||_F)^2 * 2 by AM-GM.
    sq = fwd.square().sum((-1, -2)).amax(1)
    easy = safe_fwd & (2 * k * (d.amin(1) - 2 * ed[:, 0]) > (sq.sqrt() + 6 * ej[:, 0]).square())
    true = stretch | inv.any(1)
    assert not (true & (~fail | easy)).any()
    return torch.stack(
        [stretch, corner, inv[:, 13], stretch | corner | inv[:, 13], true, hidden, ~easy, ~safe_fwd | ~safe_inv, fail],
        1,
    )


def scan(a, k, detail=False):
    assert a.dtype == torch.float32 and a.abs().max() <= 64
    op = operators(a.device)
    shape = tuple(n - 1 for n in a.shape[1:])
    blocks = a.unfold(1, 2, 1).unfold(2, 2, 1).unfold(3, 2, 1)
    out = []
    for slab in blocks.split(4, 1):
        for chunk in slab.reshape(3, -1, 8).transpose(0, 1).split(32768):
            out.append(cells(chunk.double(), op, k, detail))
    return torch.cat(out).reshape(*shape, -1)
