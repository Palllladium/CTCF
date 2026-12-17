"""Field scoring checks."""

from __future__ import annotations

import pytest
import torch

from experiments.core import field_scoring
from experiments.core.inference_metrics import metric_profile_for


@pytest.fixture(autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_saved_byte_certificate_and_raw_scores_survive_repair_failure(tmp_path, monkeypatch):
    labels = torch.ones((1, 1, 12, 13, 14), dtype=torch.long)
    flow = torch.zeros((1, 3, 12, 13, 14))
    rows, report = field_scoring.score_saved_field(
        flow, "a__b", 0, labels, labels, tmp_path / "ok", profile=metric_profile_for("IXI")
    )
    assert report["global_homeomorphism"] and len([key for key in rows["FF"] if key.startswith("dice_lbl_")]) == 30

    def fail(_):
        raise FloatingPointError("synthetic repair failure")

    monkeypatch.setattr(field_scoring, "repair_to_identity_boundary", fail)
    rows, report = field_scoring.score_saved_field(flow, "a__b", 0, labels, labels, tmp_path / "failed")
    assert "FF" in rows and "REP" not in rows and not report["global_homeomorphism"]
    assert (tmp_path / "failed" / "metrics.json").is_file() and report["errors"]
    assert field_scoring.load_saved_scores(tmp_path / "ok")[1]["global_homeomorphism"]
    (tmp_path / "ok" / "REP.npz").write_bytes(b"changed field")
    with pytest.raises(ValueError, match="changed"):
        field_scoring.load_saved_scores(tmp_path / "ok")


def test_paired_statistics_average_directions_before_counting_samples():
    cases = ("a__b", "b__a", "c__d", "d__c")
    control = [{"case_id": case, "dice_mean": 0.7} for case in cases]
    rows = [{"case_id": case, "dice_mean": value} for case, value in zip(cases, (0.8, 0.6, 0.72, 0.72), strict=True)]
    summary = field_scoring.paired_dice_delta(rows, control)
    assert summary["pairs"] == 2 and summary["mean"] == pytest.approx(0.01)
    with pytest.raises(ValueError):
        field_scoring.paired_dice_delta(rows[:-1], control[:-1])


def test_diagnostics_are_not_certified(tmp_path):
    flow, labels = torch.zeros(1, 3, 12, 12, 12), torch.ones(1, 1, 12, 12, 12).long()
    rows, report = field_scoring.score_saved_field(
        flow, "a__b", 0, labels, labels, tmp_path / "diagnostic", certify_modes=()
    )
    assert set(rows) == {"FF", "REP"} and report["certification"] == "NOT_RUN" and not report["global_homeomorphism"]
    assert not any(key.startswith("certificate_") for key in report)
    _, certified = field_scoring.score_saved_field(
        flow, "a__b", 0, labels, labels, tmp_path / "primary", certify_modes=("REP",)
    )
    assert certified["global_homeomorphism"] and "certificate_FF" not in certified
    assert "sdlogj_plus3" not in rows["FF"] and "sdlogj" in rows["FF"]
