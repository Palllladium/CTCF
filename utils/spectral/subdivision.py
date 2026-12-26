"""Fixed-threshold audit on a CPU (1,3,X,Y,Z) FP32 field. Each cube refers to the original bytes."""

from functools import cache
from itertools import product
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from utils.cert_boundary import boundary_report
from utils.spectral import spectral_interval as si
from utils.spectral.peaks import derivatives

BITS = np.array(list(product(range(2), repeat=3)))
# Exact independent check: det(100 J^T J - I) is at most quartic in each
# variable. A positive polynomial and one SPD point imply SPD everywhere.
T = np.array(
    [
        [36, 0, 0, 0, 0],
        [-39, 144, -108, 48, -9],
        [26, -128, 240, -128, 26],
        [-9, 48, -108, 144, -39],
        [0, 0, 0, 0, 36],
    ],
    dtype=object,
)
W = (16 * derivatives(product(np.arange(5) / 4, repeat=3))).astype(int).reshape(125, 8, 3)
LEFT = np.array([[comb(i, j) * 2 ** (4 - i) for j in range(5)] for i in range(5)], dtype=object)


@cache
def quartic_kernel():
    src = Path(si.__file__).with_suffix(".cu").read_text()
    return torch.cuda._compile_kernel(
        src + Path(__file__).with_name("quartic.cu").read_text(), "quartic", nvcc_options=["--fmad=false"]
    )


def quartic_refused(nodes, child):
    si.check_nodes(nodes)
    n = len(nodes) * (8 if child else 1)
    flags = torch.full((n,), 255, dtype=torch.uint8, device="cuda")
    if n:
        quartic_kernel()(grid=(n, 1, 1), block=(128, 1, 1), args=[nodes, flags, int(child)])
    return flags.bool()


def scalar_sign(c, depth=0):
    if c.min() > 0:
        return 1
    if c[::4, ::4, ::4].min() < 0:
        return -1
    if depth == 8:
        return 0
    blocks = [c]
    for d in range(3):
        blocks = [np.moveaxis(m @ np.moveaxis(a, d, 1), 1, d) for a in blocks for m in (LEFT, LEFT[::-1, ::-1])]
    return min(scalar_sign(b, depth + 1) for b in blocks)


def scalar(cell):
    values = cell.ravel().tolist()
    scale = max(x.as_integer_ratio()[1] for x in values)
    u = np.array([int(x * scale) for x in values], dtype=object).reshape(3, 8)
    s = 16 * scale
    j = u @ W + s * np.eye(3, dtype=object)
    h = 100 * (j.transpose(0, 2, 1) @ j) - s * s * np.eye(3, dtype=object)
    x, y, z = h[:, 0, 0], h[:, 1, 1], h[:, 2, 2]
    p, q, r = h[:, 0, 1], h[:, 0, 2], h[:, 1, 2]
    t = x * y - p * p
    w = t * z + 2 * p * q * r - x * r * r - y * q * q
    if min(x.min(), t.min(), w.min()) < 0:
        return -1
    if min(x[0], t[0], w[0]) == 0:
        return 0
    c = w.reshape(5, 5, 5)
    for d in range(3):
        c = np.moveaxis(T @ np.moveaxis(c, d, 1), 1, d)
    return scalar_sign(c)


@cache
def visitor():
    code = Path(si.__file__).with_suffix(".cu").read_text() + Path(__file__).with_suffix(".cu").read_text()
    return torch.cuda._compile_kernel(code, "visit", nvcc_options=["--fmad=false"])


def visit(nodes, method, level, roots=None, paths=None):
    si.check_nodes(nodes)
    scan = roots is None
    if scan:
        assert 0 <= level <= 1
        roots = paths = torch.empty(1, dtype=torch.int32, device=nodes.device)
        n = len(nodes) * 8**level
    else:
        assert 0 <= level <= 8 and roots.dtype == paths.dtype == torch.int32 and roots.shape == paths.shape
        n = len(roots)
    flags = torch.full((n,), 255, dtype=torch.uint8, device=nodes.device)
    if n:
        visitor()(
            grid=((n + 63) // 64, 1, 1),
            block=(64, 1, 1),
            args=[nodes, roots.contiguous(), paths.contiguous(), flags, n, level, "CGR".index(method), int(scan)],
        )
    return flags


def fixed(flow, method):
    masks = []
    for nodes in si.slabs(flow):
        p = visit(nodes, method, 0).bool()
        c = p.clone()
        c[p] = visit(nodes[p], method, 1).view(-1, 8).any(1).bool()
        masks.append(torch.stack([p, c]))
    return torch.cat(masks, 1).cpu().numpy()


def descend(nodes, method, counts):
    # Active queue is sorted by parent; siblings are contiguous in xyz order.
    ids = torch.arange(len(nodes), device=nodes.device, dtype=torch.int32)
    paths = torch.zeros_like(ids)
    total = torch.zeros_like(ids)
    result = torch.zeros(len(nodes), device=nodes.device, dtype=torch.uint8)
    octants = torch.arange(8, device=nodes.device, dtype=torch.int32)
    total.fill_(1)
    paths = (paths[:, None] + octants).flatten()
    ids = ids.repeat_interleave(8)
    for level in range(1, 9):
        if not len(ids):
            break
        counts[level] += len(ids)
        status = visit(nodes, method, level, ids, paths)
        result[ids[status == 2]] = 2
        total.index_add_(0, ids, torch.ones_like(ids))
        keep = (status == 1) & (result[ids] == 0)
        ids, paths = ids[keep], paths[keep]
        if not len(ids):
            break
        parents, need = torch.unique_consecutive(ids, return_counts=True)
        if level >= 3:
            limited = (total[parents] + 8 * need > 4096) | (level == 8)
            result[parents[limited]] = 1
            keep = result[ids] == 0
            ids, paths = ids[keep], paths[keep]
        ids = ids.repeat_interleave(8)
        paths = (paths[:, None] * 8 + octants).flatten()
    return result


def blocks(u, ids):
    cells = np.lib.stride_tricks.sliding_window_view(u[0].numpy(), (2, 2, 2), axis=(1, 2, 3))
    xyz = np.unravel_index(ids, cells.shape[1:4])
    return cells[(slice(None), *xyz)].reshape(3, len(ids), 8).transpose(1, 0, 2)


def adaptive(flow, u, method):
    counts = [0] * 9
    masks = []
    screened = 0
    for nodes in si.slabs(flow):
        mask = si.probes(nodes)
        assert not (mask & 4).any(), "ambiguous nine-point screen"
        visible = mask != 0
        screened += int(visible.sum())
        mask[visible] = 2
        # All parents get the cheap test once. Compact failures across this slab.
        ids = torch.where(~visible)[0]
        code = visit(nodes[ids], method, 0)
        counts[0] += len(ids)
        residual = ids[code != 0]
        if len(residual):
            for selected in residual.split(512):
                mask[selected] = descend(nodes[selected], method, counts)
        masks.append(mask)
    mask = torch.cat(masks).cpu().numpy()
    ids = np.flatnonzero(mask == 1)
    for idx, cell in zip(ids, blocks(u, ids), strict=True):
        mask[idx] = 1 - scalar(cell)
    return mask, dict(screened=screened, visits=counts, referrals=len(ids), unknown=int((mask == 1).sum()))


def measure(u, digest, method, deep):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    face = boundary_report(u, face_normal=True)
    assert face["passed"] and face["sha256"] == digest
    flow = u[0].cuda()
    assert not si.audit(flow, 2, 0)["unresolved"]
    mask, info = adaptive(flow, u, method) if deep else (fixed(flow, method), {})
    torch.cuda.synchronize()
    info.update(seconds=perf_counter() - start, peak_allocated=torch.cuda.max_memory_allocated())
    return mask, info
