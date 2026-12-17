"""Exact cell bounds and witnesses."""

from fractions import Fraction as Q
from itertools import product

import numpy as np
import torch

from utils.cert_cells import adaptive, cell_coeffs_exact, exact_det, hybrid_proof, witness
from utils.cert_exact import _cell_corners_exact, _min_bern_coeff_exact


def test_exact_tensor_basis():
    arr = np.random.default_rng(42).standard_normal((3, 2, 2, 2)).astype("float32")
    c = _cell_corners_exact(arr, (0, 0, 0))
    b = cell_coeffs_exact(c)
    t = (Q(1, 7), Q(2, 3), Q(5, 11))
    bases = [((1 - x) ** 2, 2 * x * (1 - x), x * x) for x in t]
    actual = sum(b[i, j, k] * bases[0][i] * bases[1][j] * bases[2][k] for i, j, k in np.ndindex(3, 3, 3))
    assert actual == exact_det(c, t)
    assert all(isinstance(v, Q) for v in b.flat)
    assert min(b.flat) == _min_bern_coeff_exact(c)


def test_cross_shear_and_resource_limit():
    flow = torch.zeros(1, 3, 5, 5, 5)
    for i, j in product((1, 2), repeat=2):
        flow[0, 1, i, j, 1] = 1.5 * (i - 1.5)
        flow[0, 0, i, j, 2] = 1.5 * (j - 1.5)
    coeff = cell_coeffs_exact(_cell_corners_exact(flow[0].numpy(), (1, 1, 1)))
    assert min(coeff.flat) == Q(-1, 8)
    assert adaptive(coeff, budget=1)[0] == "undecided"
    assert adaptive(coeff, max_depth=0)[0] == "undecided"
    assert adaptive(coeff, eps=Q(7, 16))[0] == "certified"
    assert adaptive(coeff, eps=Q(1, 2))[0] == "below_margin"
    proof = hybrid_proof(flow)
    assert not proof["base"]["certified"] and proof["verdict"]["global_homeomorphism"]
    flow[0, 2, 0, 1, 1] = 0.1
    assert not hybrid_proof(flow)["verdict"]["global_homeomorphism"]


def test_exact_edge_witness_and_truncated_scan():
    flow = torch.zeros(1, 3, 5, 5, 5)
    for idx, values in [
        ((2, 2, 2), (0.25, 0, 0.5)),
        ((2, 3, 2), (0.75, 0, 0)),
        ((2, 3, 3), (-0.5, 0, 0)),
        ((3, 2, 2), (0, 0, -0.75)),
    ]:
        flow[(0, slice(None), *idx)] = torch.tensor(values)
    result = witness(flow)
    assert result["status"] == "negative_exact" and result["cell"] == (2, 2, 2)
    assert Q(result["det"]) < 0
    assert not hybrid_proof(flow)["verdict"]["global_homeomorphism"]
    many = torch.zeros(1, 3, 12, 12, 12)
    many[0, 2, 1:-1, 1:-1, 5] = 2
    report = hybrid_proof(many)
    assert report["base"]["n_failures"] > 50
    assert report["verdict"]["status"] == "INCONCLUSIVE_RESOURCE_LIMIT"
