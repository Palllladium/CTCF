import pytest
import torch

from experiments.contrast_boundary import directional_change, moving_gradient, t1_candidates
from tools.analysis.tests.contrast_runner_fixture import calls, contrast_dispatch as contrast_dispatch
from tools.analysis.tests.test_lumir_runner import dispatch as dispatch


@pytest.mark.parametrize("slope", [0.0, 1.0])
def test_projection_uses_moving_frame(slope):
    z, y, _ = torch.meshgrid(*[torch.arange(11.0)] * 3, indexing="ij")
    image = (z.square() + slope * y.square())[None, None]
    a = torch.zeros(1, 3, 11, 11, 11)
    a[:, 0] = 1
    gradient = moving_gradient(image, a)[0, :, 4, 4, 4]
    assert torch.allclose(gradient, torch.tensor([10.0, 8.0 * slope, 0.0]), atol=1e-5)
    n = gradient.view(1, 3, 1, 1, 1)
    tangent = torch.tensor([-8.0 * slope, 10.0, 0.0]).view_as(n)
    assert torch.allclose(directional_change(n + tangent, n, 1), n, atol=2e-5)


def test_controls_match_removed_voxel_displacement():
    torch.manual_seed(9)
    x = torch.rand(1, 1, 12, 13, 14)
    a = torch.zeros(1, 3, *x.shape[2:])
    b = torch.randn_like(a) * 0.15
    fields = dict(t1_candidates(x, a, b))
    sizes = {name: (field - b).norm(dim=1) for name, field in fields.items()}
    assert sizes["t1"].sum() > 0
    torch.testing.assert_close(sizes["t1"], sizes["location"])
    torch.testing.assert_close(sizes["t1"].sum(), sizes["constant"].sum())


def test_pair_from_certified_inputs_through_selection_and_decision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from experiments import contrast_boundary_eval as study
    from experiments.core.inference_metrics import metric_profile_for
    from tools.analysis.run_artifacts import atomic_write_json

    source, out = tmp_path / "bf", tmp_path / "run"
    pair = ["a", "b"]
    atomic_write_json(out / "splits.json", {"pairs": {"selection": [pair, pair[::-1]]}})
    atomic_write_json(out / "inputs.json", {"bw": str(tmp_path / "bw")})
    x = torch.rand(1, 12, 13, 14)
    labels = torch.ones_like(x).long()
    labels[:, 2:4] = 2
    labels[:, 6:8] = 22
    labels[:, 8:10] = 7
    profile = metric_profile_for("IXI")
    items = [(x, x, labels, labels, c) for c in ("a__b", "b__a")]
    monkeypatch.setattr(study, "data", lambda *args, **kwargs: (iter(items), profile))
    a = torch.zeros(1, 3, *x.shape[1:])
    b = a.clone()
    b[:, 1, 3:-3, 3:-3, 3:-3] = 0.2
    for seed in (0, 1):
        args = SimpleNamespace(
            source=source, out=out, stage="evaluate", split="selection", seed=seed, lane=0, lanes=1, device="cpu"
        )
        for *_, case in items:
            for arm, field in (("b0", a), ("b1", b)):
                study.certified_scores(
                    field,
                    case,
                    0,
                    labels[None],
                    labels[None],
                    source / "spatial/selection" / f"s{seed}" / case / arm,
                    profile,
                    "IXI",
                )
        study.evaluate(args)
    summary = study.summarize(args, "selection")
    assert not summary["0"]["passed"]["t1"]
    assert set(summary["1"]["means"]) == {"b0", "b1", "fixed_only", "two_sided", "oracle", "t1", "constant", "location"}


@pytest.mark.parametrize("gpus,fail", [("0 1 2 3", False), ("0 1 2 3 4 5 6 7", True)])
def test_boundary_dispatch(contrast_dispatch, gpus, fail):
    root, run = contrast_dispatch
    stub = (root / "experiments/contrast_factorial.py").read_text()
    stub += """
if stage == "decision":
    (out/"followup.txt").write_text("")
if stage == "anchor" and os.environ.get("FAIL_STAGE") == "anchor":
    raise SystemExit(3)
"""
    (root / "experiments/contrast_boundary_eval.py").write_text(stub)
    result = run(GPUS=gpus, WORKFLOW="boundary", FAIL_STAGE="anchor" if fail else "")
    assert (result.returncode != 0) == fail, result.stdout + result.stderr
    rows = calls(root)
    stages = [row["stage"] for row in rows]
    if fail:
        assert "evaluate" not in stages
    else:
        assert stages.count("evaluate") == 32
        assert stages[-2:] == ["decision", "summary"]


def test_positive_selection_dispatches_confirmation_after_resume(contrast_dispatch):
    root, run = contrast_dispatch
    stub = (root / "experiments/contrast_factorial.py").read_text()
    (root / "experiments/contrast_boundary_eval.py").write_text(
        stub
        + """
if stage == "decision":
    (out/"followup.txt").write_text("t1 location constant")
if stage == "anchor" and os.environ.get("FAIL_STAGE") == "anchor":
    raise SystemExit(3)
"""
    )
    failed = run(WORKFLOW="boundary", GPUS="0 1 2 3", FAIL_STAGE="anchor")
    assert failed.returncode != 0
    resumed = run(WORKFLOW="boundary", GPUS="0 1 2 3 4 5 6 7")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    evaluated = [row for row in calls(root) if row["stage"] == "evaluate"]
    assert len(evaluated) == 64
    assert {row["gpu"] for row in evaluated} == set("01234567")


@pytest.mark.parametrize(
    "t1,oracle,expected",
    [(True, False, ["t1", "location", "constant"]), (False, True, ["oracle", "two_sided"]), (False, False, [])],
)
def test_confirmation_requires_both_seeds(tmp_path, monkeypatch, t1, oracle, expected):
    import sys

    from experiments import contrast_boundary_eval as study

    monkeypatch.setattr(
        study,
        "summarize",
        lambda *args: {"0": {"passed": {"t1": True, "oracle": True}}, "1": {"passed": {"t1": t1, "oracle": oracle}}},
    )
    monkeypatch.setattr(
        sys, "argv", ["boundary", "decision", "--out", str(tmp_path), "--manifest", "unused", "--source", "bf"]
    )
    study.main()
    assert study.read(tmp_path / "decision.json")["followup"] == expected
    assert (tmp_path / "followup.txt").read_text().split() == expected
