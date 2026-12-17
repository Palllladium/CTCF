"""Pinned IXI models and absolute grid conversion."""

import numpy as np
import pytest
import torch

from experiments.certificate.external import from_grid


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


def test_legacy_numpy_metric_and_checkpoint_identity(tmp_path, monkeypatch):
    import pickle

    from experiments.certificate import external as official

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
