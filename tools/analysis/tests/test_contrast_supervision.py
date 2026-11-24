import copy
from types import SimpleNamespace

import pytest
import torch

from datasets.IXI import IXIPairedDataset, read_ixi_manifest
from experiments import (
    contrast_readout as intervention,
    contrast_supervision as supervision,
    train_CTCF as trainer,
)
from experiments.contrast_readout import cases, group_mean
from experiments.core.data_loaders import ixi_paired_loaders
from experiments.core.inference_metrics import metric_profile_for
from experiments.train_CTCF import Runner, paired_ixi_dice, parse_args
from models.CTCF import model as cascade
from models.CTCF.configs import CONFIGS
from tools.analysis.run_artifacts import sha256_file
from tools.analysis.tests.test_contrasts import TinyL2, manifest_file as manifest_file
from utils import RegisterModel


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_label_permissions_do_not_change_native_pairs_or_the_four_original_tensors(manifest_file, tmp_path):
    manifest = read_ixi_manifest(manifest_file)
    original = IXIPairedDataset(manifest, "b1")
    allowed = {row["id"] for row in manifest["training"][:2]}
    dataset = IXIPairedDataset(manifest, "b1", label_ids=allowed)
    for pair, eligible in (((0, 1), True), ((0, 2), False)):
        current = dataset[pair]
        assert len(current) == 7 and current[-1] is eligible
        for a, b in zip(current[:4], original[pair], strict=True):
            assert torch.equal(a, b)
    assert dataset[0, 1][4].unique().tolist() == [21]
    assert not dataset[0, 2][5].any()
    path = tmp_path / "labels.txt"
    path.write_text("\n".join(sorted(allowed)) + "\n")
    args = parse_args(["--ds", "IXI", "--ixi_pairs", str(manifest_file), "--num_workers", "0"])
    first, _ = ixi_paired_loaders(args)
    args.w_dice, args.ixi_label_ids = 1, str(path)
    second, _ = ixi_paired_loaders(args)
    assert list(first.sampler) == list(second.sampler)
    assert first.sampler.fingerprint != second.sampler.fingerprint
    path.write_text("\n".join(row["id"] for row in manifest["training"][1:3]) + "\n")
    third, _ = ixi_paired_loaders(args)
    assert third.sampler.fingerprint != second.sampler.fingerprint
    args.ixi_label_ids = ""
    with pytest.raises(ValueError, match="requires both"):
        ixi_paired_loaders(args)


def test_paired_dice_has_real_flow_gradients_and_no_gradient_from_forbidden_labels():
    shape = (10, 11, 12)
    labels = torch.zeros(2, 1, *shape, dtype=torch.long)
    labels[:, :, 3:7, 3:7, 3:8] = 2
    fixed = labels.roll(1, dims=2)
    xy = torch.zeros(2, 3, *shape, requires_grad=True)
    yx = torch.zeros_like(xy, requires_grad=True)
    sampler = RegisterModel(shape)
    loss = paired_ixi_dice(xy, yx, labels, fixed, torch.tensor([True, False]), sampler)
    gradient = torch.autograd.grad(loss, (xy, yx))
    assert all(torch.isfinite(g).all() and g[0].abs().sum() > 0 and not g[1].any() for g in gradient)
    other = fixed.clone()
    other[1] = 36
    assert paired_ixi_dice(xy, yx, labels, other, torch.tensor([True, False]), sampler) == loss
    zero = paired_ixi_dice(xy, yx, labels, fixed, torch.tensor([False, False]), sampler)
    assert zero == 0 and not torch.autograd.grad(zero, xy)[0].any()


@pytest.mark.parametrize("arm", ["b0", "b1"])
def test_real_trainer_accepts_separate_ixi_labels_and_preserves_zero_weight_path(monkeypatch, arm):
    monkeypatch.setattr(cascade, "_build_level2", lambda config, _: TinyL2(config))
    config = copy.deepcopy(CONFIGS["CTCF-CascadeA-Mamba"])
    config.img_size = (32, 32, 32)
    monkeypatch.setitem(CONFIGS, "CTCF-CascadeA-Mamba", config)
    args = parse_args(
        [
            "--ds",
            "IXI",
            "--config",
            "CTCF-CascadeA-Mamba",
            "--img_size",
            "32",
            "32",
            "32",
            "--image_channels",
            "2",
            "--l1_base_ch",
            "2",
            "--l3_base_ch",
            "2",
            "--l3_svf",
            "0",
            "--finetune",
            "1",
            "--ncc_mode",
            "stable",
            "--precision",
            "fp32",
        ]
    )
    args.ixi_pairs = "paired.json"
    args.w_dice, args.w_reg, args.ixi_arm = 1, 1, arm
    runner = Runner(args, torch.device("cpu"))
    x, y = [torch.rand(1, 2, 32, 32, 32) for _ in range(2)]
    labels = torch.zeros(1, 1, 32, 32, 32, dtype=torch.long)
    labels[:, :, 8:24, 8:24, 8:24] = 2
    batch = [x, y, x[:, :1], y[:, :1], labels, labels.roll(2, dims=2), torch.tensor([True])]
    loss, logs = runner.train_step(batch, 0)
    loss.backward()
    assert logs["dice"] > 0 and logs["dice_labelled_pairs"] == 1
    assert runner.model.level3.out.weight.grad.abs().sum() > 0
    runner.optimizer.zero_grad(set_to_none=True)
    runner.args.w_dice = 0
    reference, _ = runner.train_step(batch[:4], 0)
    current, _ = runner.train_step(batch, 0)
    torch.testing.assert_close(current, reference, rtol=0, atol=0)
    runner.args.w_dice = 1
    with pytest.raises(RuntimeError, match="separate labels"):
        runner.train_step(batch[:4], 0)


def test_profile_really_exercises_only_allowed_subjects_without_changing_fit_cohort(manifest_file, tmp_path):
    args = parse_args(["--ds", "IXI", "--ixi_pairs", str(manifest_file), "--num_workers", "0"])
    path = tmp_path / "labels.txt"
    path.write_text("Train_0\nTrain_1\n")
    args.ixi_label_ids, args.w_dice = str(path), 1
    train, _ = supervision.profile_loaders(args)
    batches = list(train)
    assert len(batches) == 20 and all(batch[6].all() for batch in batches)
    assert len(ixi_paired_loaders(args)[0].dataset) == 4


def test_external_labels_are_not_reported_as_ixi_cortex():
    rows = [{"case_id": "a__b", "dice_mean": 0.8, "dice_lbl_2": 0.9, "dice_lbl_22": 0.7}]
    assert "cortex" in group_mean(rows)["means"]
    assert "cortex" not in group_mean(rows, regions={})["means"]


def test_unlabelled_fp16_pair_does_not_overflow_while_forming_a_zero_loss():
    flow = torch.full((1, 3, 32, 32, 32), 1e4, dtype=torch.float16, requires_grad=True)
    loss = paired_ixi_dice(flow, flow, None, None, torch.tensor([False]), None)
    assert torch.isfinite(loss) and loss == 0
    assert not torch.autograd.grad(loss, flow)[0].any()


def test_training_entrypoint_accepts_only_explicit_paired_label_permissions(manifest_file, tmp_path, monkeypatch):
    path = tmp_path / "labels.txt"
    path.write_text("Train_0\nTrain_1\n")
    args = parse_args(
        [
            "--ds",
            "IXI",
            "--ixi_pairs",
            str(manifest_file),
            "--image_channels",
            "2",
            "--precision",
            "fp32",
            "--w_dice",
            "1",
            "--ixi_label_ids",
            str(path),
            "--num_workers",
            "0",
        ]
    )
    monkeypatch.setattr(trainer, "setup_device", lambda **_: torch.device("cpu"))
    monkeypatch.setattr(trainer, "Runner", lambda args, device: object())
    seen = []

    def execute(args, runner, build_loaders):
        loader, _ = build_loaders(args)
        batch = next(iter(loader))
        seen.append(len(batch))

    monkeypatch.setattr(trainer, "run_train", execute)
    trainer.main(args)
    assert seen == [7]
    args.ixi_label_ids = ""
    with pytest.raises(ValueError, match="requires both"):
        trainer.main(args)
    args.ixi_label_ids, args.ixi_pairs = str(path), ""
    with pytest.raises(ValueError, match="requires --ixi_pairs"):
        trainer.main(args)


def test_supervised_early_snapshots_keep_their_own_epoch_and_weights(tmp_path, monkeypatch):
    runner = supervision.SupervisionRunner.__new__(supervision.SupervisionRunner)
    runner.model = torch.nn.Conv3d(1, 3, 1)
    runner.model.input_representation = "raw"
    runner.args = SimpleNamespace(max_epoch=10, precision="bf16", ncc_mode="stable")
    runner.observation_manifest = runner.discovery_manifest = {}
    runner.observation_out = tmp_path

    def observe(_runner, _manifest, directory):
        directory.mkdir(parents=True)

    monkeypatch.setattr(supervision, "observe", observe)
    runner.on_val_end(0, 0, 0)
    record = intervention.read(tmp_path / "epoch1/checkpoint.json")
    assert record["epoch"] == 1 and record["sha256"] == sha256_file(tmp_path / "weights/epoch1.pth")
    saved = torch.load(record["checkpoint"], weights_only=False)
    torch.testing.assert_close(saved["state_dict"]["weight"], runner.model.weight)
    runner.on_val_end(9, 0, 0)
    assert not (tmp_path / "weights/epoch10.pth").exists()


def test_case_shards_partition_before_loading_without_changing_old_namespace_semantics(manifest_file):
    args = SimpleNamespace(dataset="IXI", manifest=manifest_file, limit=0, lane=1, lanes=2)
    original, _, _, count = cases(args)
    assert count == 2
    names = [row[-1] for row in original]
    shards = []
    for lane in (0, 1):
        values, _, _, local_count = cases(args, lane=lane, lanes=2)
        assert local_count == 1
        shards.extend(row[-1] for row in values)
    assert sorted(shards) == sorted(names) and len(set(shards)) == 2


def test_cortex_error_counts_keep_left_and_right_separate():
    a = torch.tensor([2, 22]).reshape(1, 1, 1, 1, 2)
    counts = intervention.error_counts(a, a.flip(-1))
    assert counts["cortex_tp"] == 2 and counts["cortex_fp"] == 0
    assert counts["cortex_2_tp"] == 0 and counts["cortex_2_fp"] == counts["cortex_2_fn"] == 1
    assert counts["cortex_22_tp"] == 0


def test_production_recovery_stops_extra_diagnostics_without_changing_selected_bytes(tmp_path):
    from experiments.repair_diagnostics import repair_one

    shape = (12, 13, 14)
    field = torch.zeros(1, 3, *shape)
    labels = [torch.ones(1, 1, *shape, dtype=torch.long)] * 2
    case = {"dataset": "IXI", "case_id": "a__b", "old_tri_iters": 80}
    complete = repair_one(field, field, case, labels, tmp_path / "complete")
    compact = repair_one(field, field, case | {"diagnostics": False}, labels, tmp_path / "compact")
    assert complete["selected"] == compact["selected"] and compact["global_REP"]["global_homeomorphism"]
    assert len(complete["candidates"]) > len(compact["candidates"]) == 1
    from utils.field_io import load_flow_npz

    first = load_flow_npz(tmp_path / "complete" / complete["selected"] / "REP.npz")
    second = load_flow_npz(tmp_path / "compact" / compact["selected"] / "REP.npz")
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_review_measure_reuses_existing_geometry_row(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Existing score must not be calculated again")

    monkeypatch.setattr(intervention, "score", forbidden)
    flow = torch.zeros(1, 3, 12, 13, 14)
    image = torch.rand(1, 1, 12, 13, 14)
    labels = torch.ones_like(image).long()
    original = {"case_id": "a__b", "dice_mean": 0.75, "time_sec": 12}
    result = intervention.measure(flow, "a__b", image, image, labels, labels, metric_profile_for("IXI"), row=original)
    assert result["dice_mean"] == 0.75 and result["time_sec"] == 12 and "ncc" in result
    assert "ncc" not in original
