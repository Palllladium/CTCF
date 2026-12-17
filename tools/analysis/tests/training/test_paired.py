"""Paired checks."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.core.inference_runtime import load_checkpoint_state
from experiments.train_CTCF import Runner, parse_args
from models.CTCF import model as cascade
from models.CTCF.configs import CONFIGS
from models.CTCF.stages import FlowRefiner3D
from models.TransMorph_DCA.model import SpatialTransformer as ModelWarp
from tools.analysis.tests.training.tiny_l2 import TinyL2
from utils import NCCVxm, RegisterModel


@pytest.fixture(autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_expansion_preserves_nontrivial_parent_and_new_inputs_receive_gradients(monkeypatch, tmp_path):
    monkeypatch.setattr(cascade, "_build_level2", lambda config, _: TinyL2(config))
    config = copy.deepcopy(CONFIGS["CTCF-CascadeA-Mamba"])
    config.img_size, config.level1_base_ch, config.level3_base_ch = (32, 32, 32), 2, 2
    config.l3_svf = False
    scalar = cascade.CTCFCascadeA(config).eval()
    nn.init.normal_(scalar.level1.out.weight, std=0.002)
    nn.init.normal_(scalar.level3.out.weight, std=0.002)
    path = tmp_path / "parent.pth"
    torch.save({"state_dict": scalar.state_dict(), "precision": "bf16"}, path)
    config.image_channels = 2
    expanded = cascade.CTCFCascadeA(config).eval()
    report = load_checkpoint_state(expanded, str(path), True, expand_image_channels=True)
    assert len(report["expanded_input_keys"]) == 5
    moving, fixed = torch.rand(1, 1, 32, 32, 32), torch.rand(1, 1, 32, 32, 32)
    reference = scalar(moving, fixed)[1].detach()
    assert float(reference.abs().max()) > 0.01
    for t2 in (moving, torch.rand_like(moving)):
        output = expanded(torch.cat((moving, t2), 1), torch.cat((fixed, 1 - t2), 1))[1]
        torch.testing.assert_close(output, reference, rtol=2e-4, atol=2e-5)
    output.square().mean().backward()
    for key in report["expanded_input_keys"]:
        gradient = dict(expanded.named_parameters())[key].grad[:, 1]
        assert torch.isfinite(gradient).all() and float(gradient.abs().sum()) > 0
    state, keys = expanded.expand_scalar_inputs(expanded.state_dict())
    assert not keys
    malformed = dict(scalar.state_dict())
    malformed[report["expanded_input_keys"][0]] = state[report["expanded_input_keys"][0]]
    with pytest.raises(ValueError, match="mixes"):
        expanded.expand_scalar_inputs(malformed)


def test_two_channel_ncc_error_maps_do_not_mix_contrasts():
    a, b = torch.rand(1, 2, 12, 13, 14), torch.rand(1, 2, 12, 13, 14)
    together = FlowRefiner3D._local_ncc_map(a, b, win=3)
    separate = torch.cat([FlowRefiner3D._local_ncc_map(a[:, i : i + 1], b[:, i : i + 1], win=3) for i in range(2)], 1)
    torch.testing.assert_close(together, separate)


def test_duplicate_t2_has_identical_loss_and_field_gradients():
    runner = Runner.__new__(Runner)
    runner.args = SimpleNamespace(ixi_arm="b1")
    runner.ctx = SimpleNamespace(ncc=NCCVxm(win=(3, 3, 3)), reg_model=RegisterModel((12, 13, 14)))
    x, y = torch.rand(1, 2, 12, 13, 14), torch.rand(1, 2, 12, 13, 14)
    fields = [torch.full((1, 3, 12, 13, 14), 0.13, requires_grad=True) for _ in range(2)]
    native_warp = ModelWarp((12, 13, 14))
    warped = [native_warp(a, f) for a, f in zip((x, y), fields, strict=True)]
    d1, d2 = runner.contrast_terms(x, y, *warped, *fields, (x[:, :1], y[:, :1]))
    torch.testing.assert_close(d1, d2)
    g1 = torch.autograd.grad(d1, fields, retain_graph=True)
    g2 = torch.autograd.grad((d1 + d2) / 2, fields)
    for a, b in zip(g1, g2, strict=True):
        torch.testing.assert_close(a, b)
    runner.args.ixi_arm = "b0"
    assert runner.contrast_terms(x, y, *warped, *fields, None)[1] == 0


def test_training_cli_keeps_scalar_default_and_accepts_explicit_paired_recipe():
    assert parse_args([]).image_channels is None
    args = parse_args(["--ds", "IXI", "--ixi_pairs", "manifest.json", "--image_channels", "2", "--ixi_arm", "b1"])
    assert args.ixi_arm == "b1" and args.image_channels == 2


@pytest.mark.parametrize("ncc_mode", ("legacy", "stable"))
@pytest.mark.parametrize("arm", ("b0", "b1", "b2"))
def test_native_trainer_executes_the_paired_step_with_a_fresh_optimizer(arm, ncc_mode, monkeypatch):
    monkeypatch.setattr(cascade, "_build_level2", lambda config, _: TinyL2(config))
    config = copy.deepcopy(CONFIGS["CTCF-CascadeA-Mamba"])
    config.img_size, config.level1_base_ch, config.level3_base_ch = (32, 32, 32), 2, 2
    monkeypatch.setitem(CONFIGS, "CTCF-CascadeA-Mamba", config)
    args = parse_args(
        [
            "--ds",
            "IXI",
            "--ixi_pairs",
            "unused.json",
            "--ixi_arm",
            arm,
            "--config",
            "CTCF-CascadeA-Mamba",
            "--image_channels",
            "2",
            "--finetune",
            "1",
            "--l3_svf",
            "0",
            "--w_reg",
            "4",
            "--precision",
            "fp32",
            "--ncc_mode",
            ncc_mode,
        ]
    )
    runner = Runner(args, torch.device("cpu"))
    inputs = [torch.rand(1, 2, 32, 32, 32) for _ in range(2)]
    batch = inputs + [x[:, :1].clone() for x in inputs]
    loss, log = runner.train_step(batch, 0)
    assert torch.isfinite(loss) and "ncc_t1" in log and "ncc_t2" in log
    loss.backward()
    runner.optimizer.step()
    assert runner.optimizer.state and all(torch.isfinite(p).all() for p in runner.model.parameters())


def test_region_averaged_training_honors_the_stable_ncc_mode(monkeypatch):
    from utils import losses

    monkeypatch.setattr(cascade, "_build_level2", lambda config, _: TinyL2(config))
    config = copy.deepcopy(CONFIGS["CTCF-CascadeA-Mamba"])
    config.img_size, config.level1_base_ch, config.level3_base_ch = (32, 32, 32), 2, 2
    monkeypatch.setitem(CONFIGS, "CTCF-CascadeA-Mamba", config)
    args = parse_args(
        [
            "--config",
            "CTCF-CascadeA-Mamba",
            "--l3_svf",
            "0",
            "--finetune",
            "1",
            "--precision",
            "fp32",
            "--ncc_mode",
            "stable",
            "--ncc_regions",
            "labels",
            "--w_reg",
            "1",
        ]
    )
    runner = Runner(args, torch.device("cpu"))
    actual, calls = losses.stable_ncc_map, []

    def observe(*values, **options):
        calls.append(True)
        return actual(*values, **options)

    monkeypatch.setattr(losses, "stable_ncc_map", observe)
    x, y = [torch.rand(1, 1, 32, 32, 32) for _ in range(2)]
    labels = torch.ones_like(x, dtype=torch.long)
    loss, logs = runner.train_step([x, y, labels, labels], 0)
    assert len(calls) == 2 and -1 <= logs["ncc"] <= 0
    loss.backward()
    assert torch.isfinite(loss)
