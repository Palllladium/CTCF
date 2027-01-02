"""Check the single-channel control, identical replay order and teacher isolation."""

import copy
from types import SimpleNamespace

import pytest
import torch

from datasets.IXI import IXIPairSampler
from experiments.adapt_ctcf import AdaptationRunner, IXIOasisSampler, recipe
from experiments.adapt_evaluation import comparison
from experiments.core.helpers import select_lr_policy
from experiments.train_CTCF import retention_mse
from models.CTCF import model as cascade
from models.CTCF.configs import CONFIGS
from tools.analysis.tests.training.tiny_l2 import TinyL2


def test_odd_epoch_replay_and_original_ixi_draws():
    samplers = [IXIOasisSampler(397, 294, arm != "U", 0, 399) for arm in "UMC"]
    native = IXIPairSampler(397, 0, "", samples=399)
    for epoch, old in enumerate((199, 200, 199)):
        for sampler in [*samplers, native]:
            sampler.set_epoch(epoch)
        u, m, c = map(list, samplers)
        assert u == [(False, i, j) for i, j in native]
        assert m == c and sum(pair[0] for pair in m) == old
        for k, (replay, i, j) in enumerate(c):
            assert replay == bool((epoch * 399 + k) % 2)
            assert i != j and 0 <= min(i, j) <= max(i, j) < (294 if replay else 397)
            if not replay:
                assert c[k] == u[k]


def test_retention_averages_directions_and_stops_both_targets():
    x, y, a, b = [torch.full((1, 3, 2, 2, 2), k, dtype=torch.bfloat16, requires_grad=True) for k in (3, 0, 1, 4)]
    penalty = retention_mse(x, y, a, b)
    assert penalty.dtype == torch.float32 and penalty == 10
    penalty.backward()
    assert a.grad is b.grad is None
    for z, delta in [(x, 2), (y, -4)]:
        torch.testing.assert_close(z.grad, torch.full_like(z, delta / z.numel()))


def test_replay_step_matches_m_at_zero_and_only_updates_student(monkeypatch, tmp_path):
    monkeypatch.setattr(cascade, "_build_level2", lambda cfg, _: TinyL2(cfg))
    config = copy.deepcopy(CONFIGS["CTCF-CascadeA-Mamba"])
    config.img_size, config.level1_base_ch, config.level3_base_ch = (32, 32, 32), 2, 2
    monkeypatch.setitem(CONFIGS, "CTCF-CascadeA-Mamba", config)
    config.l3_svf = False
    state = cascade.CTCFCascadeA(config).state_dict()
    path = tmp_path / "parent.pth"
    torch.save({"epoch": 99, "state_dict": state}, path)
    device = torch.device("cpu")
    args = recipe(SimpleNamespace(arm="C", exp="test", parent=str(path), ixi_manifest="", oasis_root="", workers=0))
    c = AdaptationRunner(args, device)
    assert c.args.retention_weight == 0.01 and c.model.image_channels == 1 and not c.model.l3_svf
    assert not c.parent.training and not c.optimizer.state and not any(p.requires_grad for p in c.parent.parameters())
    assert all(select_lr_policy(c, c.optimizer, e, 3, c.args.lr) == 2e-5 for e in range(3))
    x, y = torch.rand(2, 1, 1, 32, 32, 32)
    for replay in (False, True):
        batch = (x, y, torch.tensor([replay]))
        loss, log = c.train_step(batch, 0)
        assert ("retention_mse" in log) == replay and log.get("retention_mse", 0.0) == 0.0
        assert log["alpha_l1"] == log["alpha_l3"] == log["warm"] == 1
    with torch.no_grad():
        c.model.level3.out.bias.add_(0.25)
    loss, log = c.train_step(batch, 0)
    assert log["retention_mse"] > 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in c.parent.parameters())
    c.optimizer.zero_grad(set_to_none=True)
    # Exercise the actual C branch at zero weight, including both teacher forwards.
    args.retention_weight = 0.0
    m = AdaptationRunner(SimpleNamespace(**(vars(args) | {"adaptation": "M"})), device)
    m.model.load_state_dict(c.model.state_dict())
    assert m.parent is None
    for runner in (m, c):
        obj, _ = runner.train_step(batch, 0)
        obj.backward()
        runner.optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(m.model.parameters(), c.model.parameters(), strict=True))
    assert all(torch.equal(c.parent.state_dict()[k], v) for k, v in state.items())


def test_reciprocal_controls_include_weakest_leave_one_pair_out():
    def panel(scores):
        rows = []
        for k, score in enumerate(scores):
            row = dict.fromkeys(
                ("dice", "cortex", "deep", "putamen", "dice_lbl_2", "dice_lbl_22", "dice_lbl_21"), score
            )
            row.update(hd95=1, negative=0, unknown=0, empty_warped="", empty_fixed="")
            for pair in (f"a{k}__b{k}", f"b{k}__a{k}"):
                rows.append(dict(row, case_id=pair))
        return rows

    runs = {arm: panel([0.75, 0.75, 0.75]) for arm in "PUMC"}
    assert comparison("OASIS", runs, 3)["dice_pass"]
    assert not comparison("IXI", runs, 3)["dice_pass"]
    runs["C"] = panel([1, 0.625, 0.75])[::-1]
    result = comparison("IXI", runs, 3)
    assert result["C_minus"]["M"]["delta"] > 0 and result["C_minus"]["M"]["loo_min"] == -0.0625
    assert not result["dice_pass"]
    runs["C"] = panel([0.875] * 3)
    runs["C"][0]["dice_lbl_2"] = 0
    assert comparison("IXI", runs, 3)["dice_pass"] and comparison("IXI", runs, 3)["either_cortex_worse"]
    runs["U"][0]["case_id"] = runs["U"][1]["case_id"]
    with pytest.raises(ValueError, match="both directions"):
        comparison("IXI", runs, 3)
