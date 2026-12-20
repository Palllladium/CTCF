"""Integer sign tests for Q1 inverse norms. SVD only proposes separating brackets."""

from collections import deque
from itertools import product
from math import gcd

import numpy as np

CORNERS = [0, 2, 6, 8, 18, 20, 24, 26]


def derivatives(points):
    bits = np.array(list(product(range(2), repeat=3)))
    weights = []
    for t in points:
        factors = np.where(bits, t, 1 - np.array(t))
        weights.append(
            np.stack(
                [(bits[:, j] * 2 - 1) * np.prod(np.delete(factors, j, axis=1), axis=1) for j in range(3)],
                axis=1,
            )
        )
    return np.stack(weights)


def integer_controls(cell):
    # Use common units 2^-149 for stored values and 1/4 for Q1 sample weights.
    s = 1 << 151
    p = np.array([[int(float(v) * (1 << 149)) for v in row] for row in cell], dtype=object)
    w = (4 * derivatives(product((0, 0.5, 1), repeat=3))).astype(int)
    j = p @ w + s * np.eye(3, dtype=object)
    x, y = j[:, [1, 2, 0]], j[:, [2, 0, 1]]
    cof = x[:, :, [1, 2, 0]] * y[:, :, [2, 0, 1]] - x[:, :, [2, 0, 1]] * y[:, :, [1, 2, 0]]
    t = np.array([[2, 0, 0], [-1, 4, -1], [0, 0, 2]])
    m = np.kron(np.kron(t, t), t)
    d = m @ (cof[:, 0] * j[:, 0]).sum(-1)
    c = m @ cof.reshape(27, 9)
    return c, d, s


def margin(row, ratio):
    # Sign of the least leading principal minor. All products use Python integers.
    a, b, c, d, e, f, g, h, i, den = row
    n, m = ratio
    r, scale = (den * n) ** 2, m * m
    u, v, w = (
        r - scale * (a * a + b * b + c * c),
        r - scale * (d * d + e * e + f * f),
        r - scale * (g * g + h * h + i * i),
    )
    p, q, z = (
        -scale * (a * d + b * e + c * f),
        -scale * (a * g + b * h + c * i),
        -scale * (d * g + e * h + f * i),
    )
    uv = u * v - p * p
    return min(u, uv, uv * w + 2 * p * q * z - u * z * z - v * q * q)


_CHOICES = list(product(range(4), repeat=3))
_EDGES = [[(j, j + s) for j in range(8) if not j & s] for s in (4, 2, 1)]
_VERTICES = [16 * (2 * j + k) + 4 * (2 * i + k) + 2 * i + j for i, j, k in product(range(2), repeat=3)]
_GROUPS = [[] for _ in range(27)]
for index, (a, b, c) in enumerate(_CHOICES):
    _GROUPS[9 * (b // 2 + c // 2) + 3 * (a // 2 + c % 2) + a % 2 + b % 2].append(index)


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def classify(block, v):
    """Independent integer audit via §20: tight (0), above vertex (1), invalid denominator (2), tie/unknown (3)."""
    a = block.ravel().tolist()
    scale = max(q.as_integer_ratio()[1] for q in a)
    p = [int(q * scale) for q in a]
    x, y, z = [
        [tuple(p[t + j] - p[t + i] + (dim == k) * scale for k, t in enumerate((0, 8, 16))) for i, j in pairs]
        for dim, pairs in enumerate(_EDGES)
    ]
    xy = [cross(i, j) for i in x for j in y]
    yz = [cross(j, k) for j in y for k in z]
    zx = [cross(k, i) for k in z for i in x]
    rows = []
    for i, j, k in _CHOICES:
        m, n, o = yz[j * 4 + k]
        d = m * x[i][0] + n * x[i][1] + o * x[i][2]
        cof = (m, n, o) + zx[k * 4 + i] + xy[i * 4 + j]
        rows.append(cof[::3] + cof[1::3] + cof[2::3] + (d,))
    # Work in integer edge units: inverse norms are smaller by a factor of scale.
    lo, hi = [(float(v) * r / scale).as_integer_ratio() for r in (1 - 1e-11, 1 + 1e-11)]
    assert min(rows[j][9] for j in _VERTICES) > 0
    if not min(margin(rows[i], lo) for i in _VERTICES) < 0 < min(margin(rows[i], hi) for i in _VERTICES):
        return 3, 3  # No separating bracket: never count as a proof of attainment.

    def compare(mats):
        verdict = 0
        for row in mats:
            if margin(row, lo) <= 0:
                if margin(row, hi) < 0:
                    return 1
                verdict = 3
        return verdict

    # Sums suffice since each numerator and denominator share the group size.
    grouped = [tuple(map(sum, zip(*(rows[j] for j in group), strict=True))) for group in _GROUPS if len(group) > 1]
    assert all(r[9] > 0 for r in grouped)
    g = compare(grouped)
    e = 2 if any(r[9] <= 0 for r in rows) else compare(r for i, r in enumerate(rows) if i not in _VERTICES)
    return g, e


def integer_codes(nodes):
    vertices = []
    for p in range(8):
        j = np.stack([nodes[:, :, p | s] - nodes[:, :, p & ~s] for s in (4, 2, 1)], 2) + np.eye(3)
        vertices.append(1 / np.linalg.svd(j, compute_uv=False)[:, 2])
    return np.array([classify(b, v) for b, v in zip(nodes, np.max(vertices, axis=0), strict=True)], dtype=np.int8)


def joint(block):
    c, d, s = integer_controls(block)
    assert min(d) > 0
    data = np.column_stack((c * s, d))
    data //= gcd(*data.flat)
    w = np.array([1, 2, 1])
    centre = np.kron(np.kron(w, w), w) @ data
    return data, np.vstack((data[CORNERS], centre))


def norms(a):
    x = (a[..., :9] / a[..., 9:]).astype(float).reshape(*a.shape[:-1], 3, 3)
    return np.linalg.svd(x, compute_uv=False)[..., 0]


def integer_children(data):
    # Unnormalised quadratic half subdivision, common scale 4 in each axis.
    left = np.array([[4, 0, 0], [2, 2, 0], [1, 2, 1]])
    split = np.vstack((left, left[::-1, ::-1]))
    r = data.reshape(3, 3, 3, 10)
    for axis in range(3):
        r = np.moveaxis(np.tensordot(split, r, axes=(1, axis)), 0, axis)
    children = r.reshape(2, 3, 2, 3, 2, 3, 10).transpose(0, 2, 4, 1, 3, 5, 6)
    return children.reshape(8, 27, 10)


def exact_inverse(block, k, depth=8):
    """Strictly positive: safe, negative: witness, zero: unresolved at depth."""

    c, d, scale = integer_controls(block)
    assert min(d) > 0
    queue = deque([(np.column_stack((c * scale, d * k)), 0)])
    unresolved = False
    while queue:
        data, level = queue.popleft()
        if level == 0:
            # Include centre, with a common factor of 64, in the nine-point check.
            weights = np.array([1, 2, 1])
            centre = np.kron(np.kron(weights, weights), weights) @ data
            data = np.vstack((data, centre))
        x = data[:, :9].reshape(-1, 3, 3)
        gram = data[:, 9, None, None] ** 2 * np.eye(3, dtype=object) - x @ x.transpose(0, 2, 1)
        (u, p, q), (_, v, z), (_, _, w) = gram.transpose(1, 2, 0)
        uv = u * v - p * p
        det = uv * w + 2 * p * q * z - u * z * z - v * q * q
        least = np.minimum(np.minimum(u, uv), det)
        if level == 0:
            assert min(least[[*CORNERS, 27]]) > 0
            data = data[:27]
        if least.min() > 0:
            continue
        if least[CORNERS].min() < 0:
            return -(level + 1)
        if level == depth:
            unresolved = True
            continue
        queue.extend((child, level + 1) for child in integer_children(data))
    return 0 if unresolved else 1
