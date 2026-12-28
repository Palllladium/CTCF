"""Normal-boundary local smoothing and label-free restoration on a voxel grid."""

from itertools import product

import torch

from .bounds import cells, operators, scan


def smooth_local(a, k, limit, halo, detail=False):
    b = a.clone()
    shape = a.shape[1:]
    bad = scan(a, k, detail)[..., 0]
    op = operators(a.device)
    offsets = torch.tensor(list(product((0, 1), repeat=3)), device=a.device)
    for step in range(1, limit + 1):
        if not bad.any():
            return b, step - 1, 0
        # Any cell sharing a vertex with a failed cell needs rechecking.
        bb = bad[None, None].float()
        if halo:
            bb = torch.nn.functional.max_pool3d(bb, 3, 1, 1)
        move = torch.nn.functional.max_pool3d(bb, 2, 1, 1)[0, 0].bool()
        region = torch.nn.functional.max_pool3d(bb, 3, 1, 1)[0, 0].bool()
        x = torch.nonzero(move).T
        old = b[(slice(None), *x)].double()
        nb = torch.zeros_like(old)
        for i, n in enumerate(shape):
            for s in (-1, 1):
                v = x.clone()
                t = x[i] + s
                v[i] = torch.where(t < 0, -t, torch.where(t == n, n - 2, t))
                samples = b[(slice(None), *v)]
                samples[i, (t < 0) | (t == n)] *= -1
                nb += samples.double()
        b[(slice(None), *x)] = (old / 2 + nb / 12).float()
        ids = torch.nonzero(region)
        flags = []
        for chunk in ids.split(32768):
            idx = (chunk[:, None, :] + offsets).movedim(2, 0)
            nodes = b[(slice(None), *idx)].transpose(0, 1).double()
            flags.append(cells(nodes, op, k, detail))
        bad[tuple(ids.T)] = torch.cat(flags)
        if step <= 4 or step % 8 == 0:
            print("local", step, len(ids), int(bad.sum()), flush=True)
    return b, limit, int(bad.sum())


def restore(late, normal, control, k, full_only=False):

    state = torch.as_tensor(late.reshape(3, -1), device="cuda")
    op = operators(state.device)
    active = (state != normal).any(0)
    ids = torch.arange(state.size(1), device=state.device).view(late.shape[2:])
    off = ids[:2, :2, :2].flatten()
    for bits in product(range(2), repeat=3):
        group = ids[tuple(slice(2 - b, -1, 2) for b in bits)].flatten()
        for v in group[active[group]].split(4096):
            for r in range(16, 15 if full_only else 0, -1):
                if not len(v):
                    break
                corners = (v[:, None, None] - off[None, :, None] + off[None, None, :]).view(-1, 8)
                old = state[:, v]
                state[:, v] = (old.double() + (normal[:, v].double() - old) * (r / 16)).float()
                blocks = state[:, corners].permute(1, 0, 2).double()
                reject = cells(blocks, op, k, control).view(-1, 8).any(1)
                state[:, v[reject]] = old[:, reject]
                v = v[reject]
    return state.cpu().numpy().reshape(late.shape)
