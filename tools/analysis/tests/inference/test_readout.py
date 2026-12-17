import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from experiments.certificate import readout as evaluation
from experiments.core.field_scoring import load_saved_scores
from experiments.core.inference_metrics import MetricProfile, metric_profile_for
from utils.field_io import save_flow_npz_atomic


@pytest.fixture(autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("channels", (1, 2))
def test_base_loader_replays_scalar_and_paired_inputs(tmp_path, monkeypatch, channels):
    class Base(nn.Module):
        def forward(self, moving, fixed, **kwargs):
            assert moving.shape[1] == fixed.shape[1] == channels
            return moving, moving.new_zeros((1, 3, *moving.shape[2:]))

    def build(**kwargs):
        model = Base()
        model.cfg = SimpleNamespace(image_channels=kwargs["image_channels"])
        return model

    path = tmp_path / "input_channels.pth"
    torch.save({} if channels == 1 else {"arguments": {"image_channels": 2}}, path)
    monkeypatch.setattr(evaluation, "get_model_adapter", lambda _: SimpleNamespace(build=build))
    monkeypatch.setattr(evaluation, "load_checkpoint_state", lambda *args, **kwargs: {})
    image = torch.zeros(1, 1, 8, 8, 8)
    model = evaluation.load_base(path, image.shape[2:], "cpu")
    assert evaluation.base_flow(model, image, image, "fp32").shape == (1, 3, 8, 8, 8)


def test_ixi_evaluation_does_not_require_or_open_t2(tmp_path):
    rows = []
    for index in range(4):
        path = tmp_path / f"subject{index}.pkl"
        with path.open("wb") as stream:
            pickle.dump((np.ones((8, 8, 8), dtype=np.float32), np.full((8, 8, 8), 3, dtype=np.int16)), stream)
        rows.append(
            {
                "id": f"s{index}",
                "ixi_id": f"IXI{index:03}",
                "split": "Train" if index < 2 else "Val",
                "t1": path.name,
                "t2": f"absent{index}.npy",
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "reviewed": True,
                "training": rows[:2],
                "validation": rows[2:],
                "expected_counts": {"training": 2, "validation": 2},
                "shape": [8, 8, 8],
                "validation_pairs": [["s2", "s3"], ["s3", "s2"]],
            }
        )
    )
    items, _profile, _signature, count = evaluation.cases(SimpleNamespace(dataset="IXI", manifest=manifest, limit=0))
    values = list(items)
    assert count == len(values) == 2
    assert values[0][0].shape == (1, 8, 8, 8)
    assert torch.unique(values[0][2]).tolist() == [2]


def test_identity_endpoint_certifies_native_saved_fields_without_recovery(tmp_path):
    flow = torch.zeros(1, 3, 8, 8, 8)
    labels = torch.ones(1, 1, 8, 8, 8, dtype=torch.long)
    common = metric_profile_for("IXI")
    profile = MetricProfile((1,), common.jac_metrics, common.jac_log)
    rows, report = evaluation.certified_scores(flow, "a__b", 0.1, labels, labels, tmp_path, profile, "IXI")
    loaded, persisted = load_saved_scores(tmp_path)
    assert loaded == rows and persisted == report
    assert report["global_homeomorphism"] and not report["errors"]
    assert rows["FF"]["dice_mean"] == rows["REP"]["dice_mean"] == pytest.approx(1)
    assert rows["REP"]["identity_used"] == 1 and rows["REP"]["recovery_used"] == 0


@pytest.mark.parametrize("recovery_fails", [False, True])
def test_accepted_recovery_recertifies_chosen_bytes_and_keeps_raw_on_failure(tmp_path, monkeypatch, recovery_fails):
    raw = torch.ones(1, 3, 4, 4, 4)
    labels = torch.zeros(1, 1, 4, 4, 4)
    observed = []

    def scorer(flow, case, seconds, _xs, _ys, directory, **options):
        assert torch.equal(flow, raw)
        repaired = options["repair_fn"](flow)[0] if options.get("repair_fn") is not None else flow * 0.5
        observed.append(repaired.clone())
        save_flow_npz_atomic(directory / "FF.npz", flow)
        save_flow_npz_atomic(directory / "REP.npz", repaired)
        return {"FF": {"dice_mean": 0.7}, "REP": {"dice_mean": 0.71, "time_sec": seconds}}, {
            "errors": [],
            "global_homeomorphism": len(observed) > 1,
            "repair": {"tri_proj_iters": 53},
        }

    def recovery(flow, old, case, actual_labels, directory):
        assert torch.equal(flow, raw) and torch.equal(old, raw * 0.5)
        assert case["old_tri_iters"] == 53 and case["dataset"] == "IXI"
        assert actual_labels == (labels, labels)
        if recovery_fails:
            raise RuntimeError("recovery refused")
        save_flow_npz_atomic(directory / "fallback_0" / "REP.npz", torch.zeros_like(raw))
        return {"selected": "fallback_0", "fallback": True}

    monkeypatch.setattr(evaluation, "score_saved_field", scorer)
    monkeypatch.setattr(evaluation, "repair_one", recovery)
    rows, report = evaluation.certified_scores(raw, "a__b", 0.2, labels, labels, tmp_path, object(), "IXI")
    assert rows["FF"]["dice_mean"] == 0.7
    assert rows["REP"]["recovery_used"] == 1
    assert (tmp_path / "recovery/standard_report.json").exists()
    if recovery_fails:
        assert len(observed) == 1 and report["errors"]
        assert not report["global_homeomorphism"]
    else:
        assert len(observed) == 2 and not torch.count_nonzero(observed[-1])
        assert rows["REP"]["identity_used"] == rows["REP"]["recovery_fallback"] == 1
        assert report["global_homeomorphism"]
