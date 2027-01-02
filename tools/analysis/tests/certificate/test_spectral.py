import csv
import hashlib

import numpy as np
import pytest
import torch

from experiments.certificate import spectral_metrics as metrics, spectral_validation as v1
from tools.analysis.certificate import spectral_summary as stats
from utils.spectral import bounds, correction, peaks, spectral_interval


def test_frozen_targets():
    with v1.INPUTS.open() as stream:
        atlas, *rows = csv.DictReader(stream)
    assert atlas["path"] == "atlas.pkl"
    assert len({r["path"] for r in rows}) == len(rows) == 115
    assert all(r["path"].startswith("Test/subject_") for r in rows)
    payload = "".join(f"{r['sha256']}  {r['path']}\n" for r in sorted(rows, key=lambda x: x["path"]))
    assert (
        hashlib.sha256(payload.encode()).hexdigest()
        == "80eec3e6a6a507528b4bf505f5bcb55805af10fb538bbf4055176d8bb31f8275"
    )


def test_cpu_plan(monkeypatch):
    monkeypatch.setattr(v1.os, "sched_getaffinity", lambda _: range(192), raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert v1.cpu_plan(None, 4) == (192, [8] * 4)
    assert v1.cpu_plan("max", 8) == (192, [24] * 8)
    assert v1.cpu_plan("35", 4) == (192, [9, 9, 9, 8])
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")
    assert v1.cpu_plan("max", 4) == (12, [3] * 4)
    for value in ("0", "3", "13", "-2", "every"):
        with pytest.raises(ValueError):
            v1.cpu_plan(value, 4)


def test_affine_compression_and_translation():
    u = torch.zeros((3, 3, 8), dtype=torch.float64)
    u[1:, 0, 4:] = torch.tensor([[-0.875], [-0.9375]])
    op = bounds.operators(u.device)
    for field in (u, u + 16):
        assert bounds.cells(field, op, 10, "G27/1").tolist() == [False, False, True]
        assert [spectral_interval.reference(b)[3] for b in field.numpy()] == [0, 0, 1]
        # All controls tie on affine fields: strict peak separation must abstain.
        assert peaks.integer_codes(field.numpy()).tolist() == [[3, 3]] * 3
    # For u_x = -xyz/4 all three most adverse edge slopes meet at (1,1,1).
    unique = np.zeros((1, 3, 8))
    unique[0, 0, 7] = -0.25
    assert peaks.integer_codes(unique).tolist() == [[0, 0]]
    x = torch.zeros((3, 5, 6, 7), dtype=torch.float32)
    y, steps, left = correction.smooth_local(x, 10, 3, False, "G27/1")
    assert steps == left == 0 and torch.equal(x, y)


def test_structure_order_and_missing_surfaces():
    y = np.zeros((5, 6, 7), dtype=np.int64)
    y[1:3, 2:4, 2:4] = 2
    for pred in (y, np.zeros_like(y)):
        serial = list(metrics.per_label(pred, y))
        assert len(serial) == 30 and list(metrics.per_label(pred, y, 4)) == serial
        assert any(row["hd95"] is None for row in serial)


def test_incomplete_pairs_and_joint_denominator():
    missing = stats.outcomes({})
    assert not missing[0]["G_admitted"] and not missing[0]["A4"]
    field = dict(status=stats.PASS, H=0, mixed=0, structures=[], dice=1.0, hd95=0.0, vs_normal=dict(moved=0, rms=0.0))
    complete = stats.outcomes({"fields": {stats.G: field, stats.C: field, "normal": field}})
    assert complete[0]["G_normal"] and not complete[0]["G_raw"]
    assert not complete[0]["A4_evaluable"] and "rms_gain_pct" not in complete[1]
    panel = {model: [complete, missing if i == 0 else complete] for i, model in enumerate(v1.MODELS)}
    result = {(r[0], r[1]): r[3:6] for r in stats.summarize(panel)}
    assert result["joint", "G_normal"] == (1, 2, 0.5)
    assert result[v1.MODELS[0], "G_normal_dice"] == (1, 2, 0.0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch.cuda, "_compile_kernel"), reason="CUDA JIT required"
)
def test_interval_cuda():
    spectral_interval.selftest()
    flow = torch.zeros((3, 4, 5, 6), device="cuda")
    for scale, negative, unknown in ((0, 0, 0), (-1, 0, 60), (-2, 60, 0)):
        flow[0] = scale * torch.arange(4, device=flow.device)[:, None, None]
        assert spectral_interval.orientation_counts(flow) == {"cells": 60, "negative": negative, "unknown": unknown}


def test_frozen_panel_checks_every_subject(tmp_path):
    import json

    from tools.analysis.run_artifacts import rows_to_tsv, sha256_file, write_output_index

    with v1.INPUTS.open() as stream:
        inputs = list(csv.DictReader(stream))
    for row in inputs:
        row["path"] = "../IXI_data/" + row["path"]
    (tmp_path / "datasets.tsv").write_text(rows_to_tsv(["path", "sha256"], inputs))
    for model in v1.MODELS:
        (tmp_path / model).mkdir()
        for row in inputs[1:]:
            case = row["path"].split("subject_")[1].split(".")[0]
            path = tmp_path / model / (case + ".json")
            path.write_text(json.dumps({"model": model, "case": case}))
    index = tmp_path / "outputs.tsv"
    write_output_index(tmp_path, index, set())
    manifest = {
        "status": "COMPLETE",
        "exit_code": 0,
        "schema": "ctcf-native-manifest-v1",
        "execution": {"mode": "CERT-A-V1-Test"},
        "files": {"outputs_sha256": sha256_file(index)},
    }
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
    panel = stats.read_panel(tmp_path)
    assert [len(panel[m]) for m in v1.MODELS] == [115] * 3
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed report"):
        stats.read_panel(tmp_path)
    index.write_text("")
    with pytest.raises(ValueError, match="index hash"):
        stats.read_panel(tmp_path)
