from types import SimpleNamespace

import numpy as np
import pytest
import torch

from datasets.IXI import IXIPairSampler, read_ixi_manifest
from experiments import contrast_spatial, contrast_supervision
from experiments.contrast_readout import field_rows, read
from experiments.contrast_spatial import preference, ranking, spatial_summary
from experiments.core.inference_metrics import metric_profile_for
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from tools.analysis.tests.test_contrasts import manifest_file as manifest_file


def test_label_exposure_after_resume_uses_only_remaining_epochs(manifest_file):
    training = read_ixi_manifest(manifest_file)["training"]
    ids = {training[0]["id"], training[1]["id"]}
    digest, full, suffix = contrast_supervision.pair_exposure(training, ids, 1, 5, 19, 2)
    sampler = IXIPairSampler(len(training), 1, "different-fingerprint", samples=19)
    observed = []
    for epoch in range(5):
        sampler.set_epoch(epoch)
        observed.append(sum(training[a]["id"] in ids and training[b]["id"] in ids for a, b in sampler))
    assert (full, suffix) == (sum(observed), sum(observed[2:]))
    assert contrast_supervision.pair_exposure(training, ids, 1, 5, 19, None) == (digest, full, 0)


def test_profile_and_fit_configure_the_actual_arm_and_pair_order(tmp_path):
    for arm in ("b0", "b1"):
        for seed in (0, 1):
            args = SimpleNamespace(
                arm=arm, seed=seed, exp="unit", manifest=tmp_path / "pairs.json", checkpoint="base", out=tmp_path
            )
            options = contrast_supervision.options(args, 0.142)
            assert (options.ixi_arm, options.seed, options.max_epoch, options.max_train_iters) == (arm, seed, 10, 399)
            assert options.w_dice == 0.142 and options.ncc_mode == "stable"


def test_matched_ranking_excludes_neutrals_and_keeps_ties():
    x = np.array([2, 22, 7, 8])
    y = np.array([22, 2, 8, 7])
    fixed = np.array([22, 22, 8, 8])
    support = np.ones(4, dtype=bool)
    score = np.array([9, 2, 1, 1])
    result = ranking(score, np.ones(4), support, x, y, fixed)
    assert result["cortex"]["auc"] == 1 and result["deep_gray"]["auc"] == 0.5
    assert result["all"]["improved"] == result["all"]["damaged"] == 2
    assert ranking(score, np.ones(4), support, x, x, fixed)["all"]["auc"] is None
    # No comparisons across magnitude strata, even when pooled AUC would be perfect.
    assert ranking(score, np.array([0, 1, 0, 1]), support, x, y, fixed)["all"]["auc"] is None


def test_gate_ties_and_constant_control_have_the_same_support_mass():
    shape = (8, 9, 10)
    image = torch.rand(1, 1, *shape)
    field = torch.zeros(1, 3, *shape)
    support = image > 0.1
    delta, gate, fraction = preference(image, image, field, field, support)
    assert not delta.any() and not gate.any() and fraction == 0
    shifted = field.clone()
    shifted[:, 1] = 1
    _, gate, fraction = preference(image, image, shifted, field, support)
    assert gate.any() and not (gate & ~support).any()
    torch.testing.assert_close(gate.sum().float(), (fraction * support).sum())


def test_exact_spatial_rows_certify_the_stored_array(tmp_path):
    shape = (10, 11, 12)
    image = torch.rand(1, 1, *shape)
    labels = (image > 0.5).long()
    flow = torch.zeros(1, 3, *shape)
    doc = field_rows(flow, "a__b", image, image, labels, labels, metric_profile_for("IXI"), tmp_path, True)
    assert doc["complete"] and doc["certificate"]["global_homeomorphism"]
    assert read(tmp_path / "readout.json")["rows"]["REP"]["dice_mean"] == pytest.approx(doc["rows"]["REP"]["dice_mean"])


def test_selection_replays_the_complete_paired_spatial_path(manifest_file, tmp_path, monkeypatch):
    out = tmp_path / "spatial_run"
    pair = ["Train_0", "Train_1"]
    atomic_write_json(out / "splits.json", {"pairs": {"selection": [pair]}})
    weights = {k: str(manifest_file) for k in ("b0_s0", "b1_s0")}
    atomic_write_json(
        out / "inputs.json", {"weights": weights, "sha256": dict.fromkeys(weights, sha256_file(manifest_file))}
    )
    monkeypatch.setattr(contrast_spatial, "load_base", lambda *_: None)
    monkeypatch.setattr(contrast_spatial, "base_flow", lambda model, x, y: x.new_zeros((1, 3, *x.shape[2:])))
    args = SimpleNamespace(out=out, manifest=manifest_file, seed=0, lane=0, lanes=1, split="selection", device="cpu")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        contrast_spatial.spatial(args)
        path = out / "spatial/selection/s0/Train_0__Train_1/report.json"
        doc = read(path)
        assert doc["complete"] and set(doc["scores"]) == {
            "b0",
            "b1",
            "t1_gate",
            "t2_gate",
            "t1_constant",
            "t2_constant",
        }
        assert all(set(row) == {"FF", "REP"} for row in doc["scores"].values())
        monkeypatch.setattr(contrast_spatial, "base_flow", lambda *_: pytest.fail("Completed pair recomputed"))
        contrast_spatial.spatial(args)
    finally:
        torch.set_num_threads(threads)


def test_spatial_decision_uses_repaired_baselines_and_counts_pairs(tmp_path):
    pairs = [["a", "b"], ["b", "a"]]
    groups = {k: pairs for k in ("selection", "discovery")}
    atomic_write_json(tmp_path / "splits.json", {"pairs": groups})
    for split in groups:
        for seed in (0, 1):
            for pair in pairs:
                case = "__".join(pair)
                scores = {}
                for name in ("b0", "b1", "t1_gate", "t1_constant", "t2_gate", "t2_constant"):
                    if split == "discovery" and name not in ("b0", "b1"):
                        continue
                    row = {
                        "case_id": case,
                        "dice_mean": 0.8,
                        **{f"dice_lbl_{k}": 0.8 for k in (2, 22, 7, 8, 9, 10, 27, 28, 29, 30)},
                    }
                    if name == "b0":
                        row["dice_lbl_7"] = 0.7
                    scores[name] = {"FF": row}
                    if split == "selection":
                        scores[name]["REP"] = row
                auc = {m: {k: {"auc": 0.5} for k in ("all", "cortex", "deep_gray")} for m in ("t1", "t2")}
                atomic_write_json(
                    tmp_path / "spatial" / split / f"s{seed}" / case / "report.json",
                    {"complete": True, "case_id": case, "scores": scores, "ranking": auc},
                )
    report = spatial_summary(SimpleNamespace(out=tmp_path))["selection/s0"]
    assert report["auc"]["t1/all"] == {"informative_pairs": 1, "mean": 0.5}
    assert report["criteria"]["t1"]["joint_pass"]


def test_resume_invalidates_only_cases_with_changed_field_bytes(tmp_path):
    from experiments.contrast_factorial import validate_completed_shards

    pairs = [[str(i), str(i + 10)] for i in range(9)]
    atomic_write_json(tmp_path / "splits.json", {"pairs": {"sealed": pairs, "selection": []}})
    manifest = tmp_path / "manifest.json"
    atomic_write_json(manifest, {"validation_pairs": []})
    status = tmp_path / "exit_codes/endpoint_sealed_su_010_0.txt"
    status.parent.mkdir()
    status.write_text("0")
    for i in (0, 8):
        folder = tmp_path / f"readouts/sealed/su_010/pairs/{i}__{i + 10}"
        atomic_write_json(folder / "readout.json", {"complete": True})
        hashes = {}
        for mode in ("FF", "REP"):
            path = folder / f"{mode}.npz"
            path.write_bytes(b"array")
            hashes[mode] = sha256_file(path)
        atomic_write_json(folder / "metrics.json", {})
        atomic_write_json(folder / "report.json", {"field_sha256": hashes, "global_homeomorphism": True, "errors": []})
    (folder / "REP.npz").write_bytes(b"changed")
    validate_completed_shards(SimpleNamespace(out=tmp_path, manifest=manifest))
    assert not status.exists() and not (folder / "readout.json").exists()
    assert (folder.parent / "0__10/readout.json").is_file()
