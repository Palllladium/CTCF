from fractions import Fraction as Q

import numpy as np
import pytest
import torch

from experiments.certificate import comparison
from utils.cert_boundary import boundary_report, global_verdict
from utils.cert_exact import certify_flow_exact
from utils.field import _trilinear_bernstein_coeffs


def test_sliding_faces_and_order():
    x = torch.zeros(1, 3, 5, 6, 7)
    x[0, 0, 2, 0, 2] = 0.25
    assert not boundary_report(x)["passed"]
    face = boundary_report(x, face_normal=True)
    assert global_verdict(certify_flow_exact(x, eps="3/4"), face)["global_homeomorphism"]
    assert face["image_box"] == [["0", "4"], ["0", "5"], ["0", "6"]]
    for axis, n in enumerate(x.shape[2:]):
        plane = x.clone()[0, axis].transpose(0, axis)
        assert plane.shape[0] == n
        for end in (0, -1):
            v = x.clone()
            v[0, axis].transpose(0, axis)[end, 1, 1] = 1e-30
            assert not boundary_report(v, face_normal=True)["passed"]
        v = x.clone()
        v[0, axis].transpose(0, axis)[-1] = 1 - n
        assert not boundary_report(v, face_normal=True)["passed"]
    assert not comparison.face_start(torch.ones_like(x)).masked_select(comparison.face_mask(x)).any()


def test_two_exact_directions():
    u = np.zeros((3, 2, 2, 2), dtype="f")
    u[:, 0, 0, 0], u[:, 0, 1, 0], u[:, 0, 1, 1], u[:, 1, 0, 0] = (
        (0.25, 0, 0.5),
        (0.75, 0, 0),
        (-0.5, 0, 0),
        (0, 0, -0.75),
    )
    v = np.zeros_like(u)
    v[0] = [[0.75, -0.75], [-0.75, 0.75]]
    for patch, mode in [(u, "direct"), (v, "reverse")]:
        found = comparison.search(torch.from_numpy(patch[None]), torch.ones(1, 1, 2, 2, 2))[mode]["witness"]
        assert len(found["tests"]) == 10
        if mode == "direct":
            assert min(map(Q, found["tests"])) > 0 and Q(found["det"]) < 0
            assert all(0 < Q(t) < 1 for t in found["point"])
        else:
            assert min(map(Q, found["tests"])) == -Q(1, 2) and Q(found["lower"]) > 0


def test_reject_only_with_exact_proof():
    x = torch.zeros(1, 3, 2, 2, 2)
    bad = torch.full((1, 1, 1), -10.0)
    assert comparison.check_candidate(x, "0.001", bad)["certified"]
    x[0, 0, 1] = -2
    for screen in (bad, -bad):
        cell = comparison.check_candidate(x, "0.001", screen)
        assert not global_verdict(cell, boundary_report(x, face_normal=True))["global_homeomorphism"]
    assert comparison.check_candidate(x, "0.001", bad)["exact_min"] == "-1"


def test_sparse_values_and_gradients():
    x = torch.randn(1, 3, 4, 5, 6, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0, 1, 2], [2, 3, 4], [1, 1, 2]])
    i, j, k = ids.T
    a = comparison.sparse_coeff(x, ids)
    b = _trilinear_bernstein_coeffs(x)[:, :, :, i, j, k].reshape(27, -1).T
    torch.testing.assert_close(a, b)
    da, db = [torch.autograd.grad(u.square().sum(), x)[0] for u in (a, b)]
    torch.testing.assert_close(da, db)
    g = comparison.geometry(torch.zeros_like(x), torch.ones_like(x[:, :1]))
    assert g["roi"]["smin01"] == pytest.approx(1) and g["all"]["j01_j99"] == [1, 1]


def test_hd95_masks_and_cropped_distances(monkeypatch):
    from utils import hd95_mean_labels

    x = torch.zeros(1, 1, 8, 9, 10, dtype=torch.long)
    y = torch.zeros_like(x)
    x[..., :3, 1:5, :2] = 1
    y[..., 2:5, 1:7, 3:6] = 1
    x[..., -1, -1, -1] = y[..., -1, -1, -1] = 36
    monkeypatch.setattr(comparison, "IXI_VOI_LABELS", (1, 36))
    result = comparison.label_hd95(x, y)
    assert result["hd95"] == hd95_mean_labels(x, y, (1, 36)) > 0
    assert result["hd95_per_label"]["36"] == 0
    monkeypatch.setattr(comparison, "IXI_VOI_LABELS", (1, 2, 3, 4, 36))
    x[..., 5, 6, 7] = 2
    y[..., 6, 5, 7] = 3
    partial = comparison.label_hd95(x, y)
    assert partial["hd95"] is None and partial["empty_labels"] == [2, 3, 4]
    assert partial["empty_moved"] == [3, 4] and partial["empty_target"] == [2, 4]
    assert partial["hd95_per_label"]["1"] == result["hd95_per_label"]["1"]
    assert partial["hd95_per_label"]["2"] is None
