import json
import zipfile

import numpy as np
import pytest
import torch

from tools.analysis.check_lumir_training import (
    checkpoint_comparison,
    export_reproduction,
    restored_state_check,
    trajectory_spread,
)


def test_trajectory_spread_is_descriptive_and_restoration_is_checked_exactly():
    zero = np.zeros((2, 3, 4, 3), dtype=np.float32)
    spread = trajectory_spread(zero, zero + 0.1, zero + 2.0)
    assert spread["status"] == "DESCRIPTIVE" and spread["errors_voxels"]["resumed"]["maximum"] == 2
    digest = {"model": "a", "optimizer": "b", "rng": ["c", "d"]}
    log = f"noise\n>>> restored_state {json.dumps(digest)}\nmore\n"
    assert restored_state_check(log, digest) == digest
    with pytest.raises(ValueError, match="differs"):
        restored_state_check(log, digest | {"optimizer": "other"})
    with pytest.raises(ValueError, match="did not report"):
        restored_state_check("noise", digest)


def test_export_reproduction_compares_a_fresh_forward_pass_with_the_written_field(tmp_path, monkeypatch):
    import types

    import tools.analysis.check_lumir_training as check

    class Model(torch.nn.Module):
        def forward(self, x, _y, **_kwargs):
            return x, torch.full((1, 3, 2, 3, 4), 0.25)

    monkeypatch.setattr(check, "volume_window_size", lambda shape: shape)
    monkeypatch.setattr(check, "get_model_adapter", lambda _: types.SimpleNamespace(build=lambda **_: Model()))
    monkeypatch.setattr(check, "load_checkpoint_state", lambda *a, **k: {"strict": True})
    monkeypatch.setattr(check, "_load_pair", lambda *_: (torch.zeros(1, 1, 2, 3, 4), torch.zeros(1, 1, 2, 3, 4)))
    manifest = {"pairs_json": "pairs.json", "files": [{"fixed": "f", "moving": "m"}]}
    field = check.evaluator_displacement(torch.full((1, 3, 2, 3, 4), 0.25))
    device = torch.device("cpu")
    assert export_reproduction(tmp_path / "last.pth", manifest, field, device) == 0
    assert export_reproduction(tmp_path / "last.pth", manifest, field + 0.5, device) == pytest.approx(0.5)


def test_readiness_rejects_missing_optimizer_progress_and_nonfinite_state(tmp_path):
    state = {
        "epoch": 3,
        "precision": "bf16",
        "training": {"global_batch_size": 4, "world_size": 4, "rng": [None] * 4, "sampler_fingerprint": "same"},
        "state_dict": {"weight": torch.ones(2)},
        "optimizer": {"state": {0: {"step": torch.tensor(40.0), "exp_avg": torch.ones(2)}}},
    }
    a, b = tmp_path / "a.pth", tmp_path / "b.pth"
    torch.save(state, a)
    torch.save(state, b)
    assert checkpoint_comparison(a, b)["model_relative_l2_difference"] == 0
    state["optimizer"]["state"][0]["step"] = torch.tensor(39.0)
    torch.save(state, b)
    with pytest.raises(ValueError, match="step counters"):
        checkpoint_comparison(a, b)
    state["state_dict"]["weight"][0] = float("nan")
    torch.save(state, b)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        checkpoint_comparison(a, b)


def test_official_export_inventory_includes_its_required_top_level_folder(tmp_path, monkeypatch):
    import nibabel as nib

    import tools.analysis.check_lumir_training as check
    from tools.analysis.run_artifacts import sha256_file

    monkeypatch.setattr(check, "LUMIR_SHAPE", (2, 3, 4))
    monkeypatch.setattr(check, "read_lumir_json", lambda _: ([], [("fixed", "moving")]))
    monkeypatch.setattr(check, "lumir_disp_name", lambda *_: "disp")
    folder = tmp_path / "predictions"
    folder.mkdir()
    field = folder / "disp.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4, 3), np.float32), np.eye(4)), field)
    archive = tmp_path / "predictions.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(field, "predictions/disp.nii.gz")
    manifest = {
        "pairs_json": "pairs.json",
        "archive": archive.name,
        "archive_sha256": sha256_file(archive),
        "files": [{"file": field.name, "sha256": sha256_file(field)}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert check.validate_export(tmp_path) == manifest
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(field, "disp.nii.gz")
    with pytest.raises(ValueError, match="ZIP"):
        check.validate_export(tmp_path)
