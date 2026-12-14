from fractions import Fraction as Q
from itertools import product

import numpy as np
import pytest
import torch

from experiments.repair_cells import adaptive, cell_coeffs_exact, hybrid_proof, witness
from experiments.repair_diagnostics import exact_det
from experiments.repair_official import from_grid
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


@pytest.mark.parametrize("aligned", [True, False])
def test_normalized_grid_axis_sign_and_scale(aligned):
    shape = (6, 9, 13)
    delta = (0.125, -0.5, 1.25)
    grid = torch.stack(
        torch.meshgrid(
            *[
                2 * (torch.arange(n) + d + (0.0 if aligned else 0.5)) / (n - 1 if aligned else n) - 1
                for n, d in zip(shape, delta, strict=True)
            ],
            indexing="ij",
        )
    )[None]
    expected = torch.tensor(delta)[None, :, None, None, None].expand_as(grid)
    torch.testing.assert_close(from_grid(grid, aligned), expected, rtol=0, atol=2e-6)


def test_admission_rejected_is_not_identity():
    pytest.importorskip("jd_curl")
    from experiments.repair_transfer import transfer

    image = np.zeros((12, 13, 14), dtype=np.float32)
    field = torch.zeros(1, 3, *image.shape)
    field[0, 2, 6, 6, 6] = 4
    report, answer = transfer(field, image, image)
    assert answer is None and report["accepted_alpha"] is None
    assert report["status"] == "rejected" and len(report["attempts"]) == 7
    field[0, 2, 6, 6, 6] = 1.25
    report, answer = transfer(field, image, image)
    assert report["status"] == "ready" and report["accepted_alpha"] == pytest.approx(0.729)
    assert answer[6, 6, 6, 0] == pytest.approx(0.729 * 1.25)


def test_coverage_requires_both_directions(tmp_path):
    import json

    from experiments.repair_transfer import summary

    for n in range(58):
        case = f"subject_{n}__subject_{n ^ 1}"
        row = dict(
            case=case,
            official={"status": "ready" if n < 3 else "rejected"},
            source={"rep_dice": 0.8},
            cells={
                "rows": [
                    dict(reused=j < 32, adaptive="certified", seq="certified_feasible")
                    for j in range(100 if n < 50 else 99)
                ]
            },
        )
        if n < 3:
            row["rounded"] = dict(dice=0.7 if n < 2 else 0.2, proof={"verdict": {"global_homeomorphism": True}})
        if n < 8:
            row["pilot"] = {key: {"proof": {"verdict": {"global_homeomorphism": True}}} for key in ("depth0", "depth1")}
        (tmp_path / (case + ".json")).write_text(json.dumps(row))
    summary(tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["rounded_global"] == 3 and result["common_pairs"] == 1
    assert result["mean_local_minus_handoff_dice"] == pytest.approx(0.1)


def test_legacy_numpy_metric_and_checkpoint_identity(tmp_path, monkeypatch):
    import pickle

    from experiments import repair_official as official

    class CpuModel(torch.nn.Linear):
        def cuda(self):
            return self

    name = "TransMorph"
    path = tmp_path / (name + ".weights")
    model = CpuModel(2, 1)
    # Write NumPy 1.x global names even when the test environment uses NumPy 2.x.
    import zipfile

    original = tmp_path / "original.pt"
    torch.save(dict(state_dict=model.state_dict(), best_dsc=np.float64(0.7)), original)
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(path, "w") as dst:
        for entry in src.namelist():
            data = src.read(entry)
            if entry.endswith("/data.pkl"):
                data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
            dst.writestr(entry, data)
    monkeypatch.setenv("TM_ROOT", str(tmp_path))
    monkeypatch.setenv("IXI_OFFICIAL", str(tmp_path))
    monkeypatch.setattr(official, "build", lambda *_: CpuModel(2, 1))
    monkeypatch.setitem(official.OFFICIAL, name, official.sha256_file(path))
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)
    before = torch.serialization.get_safe_globals()
    restored = official.load(name, tmp_path)
    assert torch.equal(restored.weight, model.weight)
    assert set(torch.serialization.get_safe_globals()) == set(before)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        official.load(name, tmp_path)


@pytest.mark.parametrize("success", [7, 14, 21, None])
def test_continue_transfer(monkeypatch, success):
    from experiments import repair_transfer as m

    calls = []

    def fake(raw, moving, fixed, start_scale):
        assert (raw, moving, fixed) == (1, 2, 3)
        calls.append(start_scale)
        if success and start_scale == 0.9**success:
            return dict(status="ready"), 4
        return dict(status="rejected"), None

    monkeypatch.setattr(m, "transfer", fake)
    report, field = m.continue_transfer(1, 2, 3)
    assert calls == [0.9**k for k in range(7, (success or 21) + 1, 7)]
    assert len(report["preceding_blocks"]) == len(calls) - 1
    assert field == (4 if success else None)


def test_refine_selection_and_pair_filter(tmp_path):
    import csv
    import json
    import shutil

    from experiments import repair_refine as r

    shutil.copy("tools/analysis/manifests/repair_ixi.tsv", tmp_path / "datasets.tsv")
    with (tmp_path / "datasets.tsv").open() as f:
        jobs = list(csv.DictReader(f, delimiter="\t"))
    pilot = r.selected(jobs)
    assert len(pilot) == 8
    for n in (1, 4, 8):
        for group in (jobs, pilot):
            assert sorted(j["case"] for lane in range(n) for j in group[lane::n]) == sorted(j["case"] for j in group)
    for i, job in enumerate(pilot):
        good = dict(
            status="outer_max_iterations", rounded=dict(dice=0.7, proof=dict(verdict=dict(global_homeomorphism=True)))
        )
        local = dict(good, status="failed" if not i else "outer_max_iterations")
        (tmp_path / (job["case"] + ".json")).write_text(json.dumps(dict(refine=dict(local=local, scaled=good))))
    r.summarize(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["common_directions"] == 7 and len(summary["paired_local_minus_scaled"]) == 3
