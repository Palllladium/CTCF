"""OASIS coordinate conversions and IXI voxel-grid admission."""

import numpy as np
import pytest
import torch
from scipy.ndimage import map_coordinates

from experiments.certificate.seqvp import ctcf_flow, native_flow, to_native


@pytest.mark.parametrize("shift", [(0, 0, 0), (1, -2, 3)])
def test_pullback_across_ras(shift):
    volume = np.arange(7 * 9 * 11).reshape(7, 9, 11)
    flow = np.broadcast_to(np.array(shift)[:, None, None, None], (3, *volume.shape))
    field = native_flow(flow)
    ras = to_native(volume)
    moved = map_coordinates(
        ras, np.indices(ras.shape) + field[..., ::-1].transpose(3, 0, 1, 2), order=0, mode="nearest"
    )
    np.testing.assert_array_equal(
        moved, to_native(map_coordinates(volume, np.indices(volume.shape) + flow, order=0, mode="nearest"))
    )
    np.testing.assert_array_equal(ctcf_flow(field), flow)
    np.testing.assert_array_equal(field[2, 3, 1], [-shift[0], shift[2], -shift[1]])


def test_admission_rejected_is_not_identity():
    pytest.importorskip("jd_curl")
    from experiments.certificate.seqvp import transfer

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


@pytest.mark.parametrize("success", [7, 14, 21, None])
def test_continue_transfer(monkeypatch, success):
    from experiments.certificate import seqvp as m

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
