import numpy as np
import pytest
import torch

from experiments.contrast_t2_source import boundary_profile, gradient_probe, overlap, paired
from tools.analysis.tests.contrasts.contrast_runner_fixture import contrast_dispatch as contrast_dispatch
from tools.analysis.tests.runner_fixture import dispatch as dispatch


def test_overlap_conditions_on_shared_opportunity():
    t = np.array([9, 9, 9, 0, 0, 0]).reshape(1, 2, 3)
    base = np.array([0, 0, 9, 9, 9, 0]).reshape(t.shape)
    control = base.copy()
    control.ravel()[1] = 9
    correct = t.copy()
    correct.ravel()[2] = 0
    correct.ravel()[5] = 9
    out = overlap(base, correct, control, correct, t)
    assert [out["9_" + k]["both"] for k in ("fix_fn", "fix_fp", "new_fn", "new_fp")] == [1, 2, 1, 1]
    assert out["9_fix_fn"]["eligible"] == 1


def test_gradient_direction_identity_and_boundary_localisation():
    torch.manual_seed(0)
    x, y = (torch.rand(1, 1, 16, 16, 16) for _ in range(2))
    labels = (x > 0.5).long() * 9
    doc = gradient_probe(torch.zeros(1, 3, 16, 16, 16), x, y, x, y, labels, labels)
    assert doc["cosine"] == pytest.approx(1)
    assert doc["difference"]["steps"] == {}
    grid = np.indices((25, 25, 25)) - 12
    mask = (grid**2).sum(axis=0) < 36
    vol = mask.astype(np.float32)
    qc = boundary_profile(vol, vol, mask * 9, 9, np.ones_like(mask))
    assert qc["joint_strong"] > 0 and qc["median_abs_peak_shift_vox"] == 0


def test_subject_pair_unit_and_missing_reverse():
    a = {k: {"REP": {"macro": x}} for k, x in zip(("a__b", "b__a", "c__d", "d__c"), (1, 3, 2, 4), strict=True)}
    b = {k: {"REP": {"macro": 0}} for k in a}
    report = paired(a, b, "REP")
    assert report["metrics"]["macro"]["n"] == 2
    assert report["pairs"] == {"a__b": {"macro": 2}, "c__d": {"macro": 3}}
    a.pop("d__c")
    with pytest.raises(ValueError):
        paired(a, b, "REP")


def test_boundary_qc_excludes_competing_strong_transitions():
    x, y, z = np.indices((30, 30, 30))
    label = (x >= 12).astype(np.int16) * 9
    real = (x >= 12).astype(np.float32)
    synthetic = real + (x >= 15).astype(np.float32)
    covered = (x < 22) & (y > 6) & (y < 23) & (z > 6) & (z < 23)
    row = boundary_profile(real, synthetic, label, 9, covered)
    assert row["joint_strong"] == row["profiles"] > 0
    assert row["real"]["ambiguous_fraction"] == 0
    assert row["synthetic"]["ambiguous_fraction"] == 1
    assert row["joint_localizable"] == 0 and row["median_abs_peak_shift_vox"] is None


def test_source_queue_and_resume(contrast_dispatch):
    root, run = contrast_dispatch
    path = root / "experiments/contrast_t2_source.py"
    stub = (root / "experiments/contrast_t2_pilot.py").read_text()
    path.write_text(
        stub
        + """
assert stage in {"prepare","predictors","predict_volumes","manifest_ready","gradients","fit","evaluate","spatial","summary"}
if stage in {"fit","evaluate"}:
    assert option("--arm") in {"half","synthetic"} and option("--seed") in {"0","1"}
""",
        newline="\n",
    )
    result = run(WORKFLOW="source_t2")
    assert result.returncode == 0, result.stdout + result.stderr
    codes = root / "results/contrasts/unit/exit_codes"
    assert len(list(codes.glob("fit_*.txt"))) == 4 and len(list(codes.glob("score_*.txt"))) == 24
    again = run(WORKFLOW="source_t2", GPUS="0 1 2 3 4 5 6 7")
    assert again.returncode == 0 and "SKIP spatial_7" in again.stdout


def test_half_dose_survives_predictor_failure(contrast_dispatch):
    root, run = contrast_dispatch
    stub = (root / "experiments/contrast_t2_pilot.py").read_text()
    (root / "experiments/contrast_t2_source.py").write_text(
        stub + '\nif stage == "predictors": sys.exit(7)\n', newline="\n"
    )
    result = run(WORKFLOW="source_t2")
    codes = root / "results/contrasts/unit/exit_codes"
    assert result.returncode != 0
    assert sorted(p.stem for p in codes.glob("fit_*.txt")) == ["fit_half_s0", "fit_half_s1"]
    assert len(list(codes.glob("score_*.txt"))) == 12
    assert not (codes / "summary.txt").exists()


def test_out_of_fold_prediction_reaches_training_loader(tmp_path, monkeypatch):
    import json
    import pickle
    from types import SimpleNamespace

    from datasets.IXI import IXIPairedDataset, read_ixi_manifest
    from experiments import contrast_t2_source as source

    subjects = ["a", "b", "c", "d", "e", "f", "g"]
    rows = []
    rng = np.random.default_rng(5)
    for i, subject in enumerate(subjects):
        t1 = rng.random((18, 18, 18), dtype=np.float32)
        t2 = t1**2
        image = tmp_path / f"{subject}.pkl"
        image.write_bytes(pickle.dumps((t1, np.zeros_like(t1, dtype=np.int16))))
        path = tmp_path / f"{subject}.npy"
        np.save(path, t2)
        rows.append(dict(id=subject, ixi_id=subject, t1=str(image), t2=str(path), split="Train" if i < 5 else "Val"))
    args = SimpleNamespace(out=tmp_path, manifest=tmp_path / "manifest.json", lane=0, lanes=1, raw_root=tmp_path)
    args.manifest.write_text(
        json.dumps(
            dict(
                reviewed=True,
                expected_counts=dict(training=5, validation=2),
                shape=[18, 18, 18],
                training=rows[:5],
                validation=rows[5:],
                validation_pairs=[["f", "g"], ["g", "f"]],
            )
        )
    )
    (tmp_path / "splits.json").write_text(json.dumps(dict(synthesis_training=subjects[:4], pairs=dict(discovery=[]))))
    # Coverage geometry is separately exercised by the SyN preparation tests.
    for mod in (source, source.syn):
        monkeypatch.setattr(mod, "coverage", lambda row, x, root: (np.ones_like(x, dtype=bool), {}))
    source.predictors(args)
    source.predict_volumes(args)
    source.manifest_ready(args)
    manifest = read_ixi_manifest(tmp_path / "synthetic_manifest.json")
    for i, row in enumerate(manifest["training"]):
        info = source.read(tmp_path / "volumes" / (row["id"] + ".json"))
        assert info["fold"] == i
        assert row["id"] not in source.read(tmp_path / f"predictor_{i}.json")["train"]
    x, _, aux, _ = IXIPairedDataset(manifest, "b1")[0, 4]
    torch.testing.assert_close(x[0], x[1])
    np.testing.assert_array_equal(aux[0].numpy(), np.load(manifest["training"][0]["t2"]))


def test_scoring_failure_preserves_other_datasets_and_shards(contrast_dispatch):
    root, run = contrast_dispatch
    stub = (root / "experiments/contrast_t2_pilot.py").read_text()
    (root / "experiments/contrast_t2_source.py").write_text(
        stub + """
if stage == "evaluate" and [option(k) for k in ("--dataset", "--arm", "--seed", "--lane")] == ["IXI", "half", "0", "0"]:
    sys.exit(7)
""",
        newline="\n",
    )
    result = run(WORKFLOW="source_t2", GPUS="2 3 4 5")
    assert result.returncode != 0
    codes = root / "results/contrasts/unit/exit_codes"
    scores = {p.stem: int(p.read_text()) for p in codes.glob("score_*.txt")}
    assert len(scores) == 24
    assert scores.pop("score_IXI_half_s0_0") == 7
    assert set(scores.values()) == {0}
    assert list((root / "results/exports").glob("*__FAILED.zip"))
