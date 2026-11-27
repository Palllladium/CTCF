import os
import time
from types import SimpleNamespace

import pytest
import torch

from experiments.contrast_t2_pilot import count_events, decision, premise, summary
from experiments.contrast_t2_signal import full_window_mask, select_windows, shuffled_windows, t2_windows, weighted_ncc
from tools.analysis.run_artifacts import atomic_write_json
from tools.analysis.tests.contrasts.contrast_runner_fixture import calls, contrast_dispatch as contrast_dispatch
from tools.analysis.tests.runner_fixture import dispatch as dispatch
from utils.losses import NCCVxm


def test_t2_resolves_only_a_plausible_t1_ambiguity():
    t1 = torch.tensor([[0.84, 0.83, 0.60], [0.84, 0.79, 0.60], [0.84, 0.83, 0.60], [0.84, 0.83, 0.60]])
    t2 = torch.tensor([[0.65, 0.81, 0.61], [0.65, 0.81, 0.61], [0.65, 0.81, 0.83], [0.79, 0.81, 0.61]])
    mask, winner = select_windows(t1, t2)
    assert mask.flatten().tolist() == [True, False, False, False]
    assert winner.flatten().tolist() == [1, 1, 2, 1]


def test_shifted_patch_and_matching_shuffle():
    size = (23, 24, 25)
    generator = torch.Generator().manual_seed(15)
    fine = 0.1 + torch.rand(1, 1, *size, generator=generator)
    # Strong grayscale structure varies mainly across z, leaving two T1 axial alternatives plausible.
    t1 = torch.linspace(0.1, 1, size[0])[None, None, :, None, None].expand_as(fine)
    moved = torch.roll(fine, 2, 4)
    mask, support, edge = t2_windows(t1, t1, moved, fine)
    assert mask.any() and torch.all(mask <= support)
    assert not support[..., :4].any()
    motion = torch.arange(mask.numel()).float().reshape_as(mask)
    shuffled = shuffled_windows(mask, support, edge, motion, 0)
    assert torch.all(shuffled <= support)
    bounds = [value[support].median() for value in (edge, motion)]
    for a in (False, True):
        for b in (False, True):
            stratum = support & ((edge > bounds[0]) == a) & ((motion > bounds[1]) == b)
            assert int((stratum & shuffled).sum()) == int((stratum & mask).sum())
    assert full_window_mask(mask, size).shape[2:] == size


def test_weighted_ncc_has_the_same_mean_and_gradient_with_unit_weights():
    ncc = NCCVxm(win=(3, 3, 3), mode="stable")
    x = torch.rand(1, 1, 9, 10, 11, requires_grad=True)
    y = torch.rand_like(x)
    ones = torch.ones(1, 1, 5, 5, 6, dtype=torch.bool)
    reference = ncc(x, y)
    weighted = weighted_ncc(ncc, x, y, ones)
    assert torch.equal(reference, weighted)
    assert torch.equal(torch.autograd.grad(reference, x)[0], torch.autograd.grad(weighted, x)[0])
    assert not torch.autograd.grad(weighted_ncc(ncc, x, y, ~ones), x)[0].any()


def test_single_missing_t2_voxel_excludes_an_overlapping_search_window():
    t1 = torch.ones(1, 1, 22, 22, 22)
    t2 = t1.clone()
    t2[..., 10, 10, 10] = 0
    _, support, _ = t2_windows(t1, t1, t2, t1)
    assert not support[..., 5, 5, 5].item()


def test_missing_required_decision_is_not_a_scientific_negative(tmp_path):
    args = SimpleNamespace(out=tmp_path)
    atomic_write_json(tmp_path / "premise.json", {"run_training": True})
    atomic_write_json(tmp_path / "decision_s0.json", {"passed": True})
    with pytest.raises(FileNotFoundError):
        summary(args)
    assert not (tmp_path / "report.json").exists()


def test_deep_counts_include_errors_between_two_deep_structures():
    first, second, truth = (torch.tensor(value) for value in ([7, 9], [9, 7], [9, 9]))
    measures = count_events(first, second, truth, (torch.tensor([True, False]), torch.tensor([False, True])))
    assert measures["deep"] == [[2, 2, 0], [2, 0, 2]]
    assert measures["putamen"] == [[1, 1, 0], [1, 0, 1]]


def test_premise_and_replication_gates(tmp_path):
    atomic_write_json(
        tmp_path / "splits.json", {"pairs": {split: [["a", "b"], ["b", "a"]] for split in ("discovery", "selection")}}
    )
    args = SimpleNamespace(out=tmp_path, seed=0)
    assert not (tmp_path / "run_training.txt").exists()
    calibration = {
        "coefficients": {"selective": 0.5, "global": 0.2, "shuffled": 0.4},
        "probes": {"a__b": {"gradient_tv": 0.3, "coverage": 0.13}},
    }
    atomic_write_json(tmp_path / "calibration.json", calibration)
    counts = {
        region: [[30, 8, 3], [30, 3, 3], [100, 20, 15]] for region in ("deep", "putamen", "cortex_2", "cortex_22")
    }
    for seed in (0, 1):
        for name in ("a__b", "b__a"):
            atomic_write_json(
                tmp_path / f"diagnosis/s{seed}/{name}.json",
                {
                    "counts": counts,
                    "selected_windows": 30,
                    "eligible_windows": 100,
                    "all_windows": 200,
                },
            )
    premise(args)
    assert (tmp_path / "run_training.txt").read_text().strip() == "yes"
    calibration["probes"]["a__b"]["gradient_tv"] = 0.001
    atomic_write_json(tmp_path / "calibration.json", calibration)
    premise(args)
    assert (tmp_path / "run_training.txt").read_text().strip() == "no"

    labels = (7, 8, 9, 10, 27, 28, 29, 30)
    rows = {
        arm: {"dice_mean": macro, "deep_gray": deep} | {f"dice_lbl_{label}": cortex for label in (2, 22)}
        for arm, macro, deep, cortex in (("b0_s0", 0.8, 0.7, 0.85), ("b1_s0", 0.803, 0.72, 0.8))
    }
    atomic_write_json(tmp_path / "references.json", rows)
    for arm, macro in (("selective", 0.804), ("global", 0.802), ("shuffled", 0.802)):
        for name in ("a__b", "b__a"):
            scores = {"dice_mean": macro, "case_id": name} | {f"dice_lbl_{label}": 0.718 for label in labels}
            scores |= {f"dice_lbl_{label}": 0.85 for label in (2, 22)}
            atomic_write_json(tmp_path / f"scores/{arm}_s0/{name}.json", {"scores": {"REP": scores}, "complete": True})
    decision(args)
    assert (tmp_path / "run_seed1.txt").read_text().strip() == "yes"


@pytest.mark.parametrize("hold", ["premise", "seed0", None])
def test_selective_t2_dispatch_uses_two_gates_and_can_resume_on_eight_gpus(contrast_dispatch, hold):
    root, run = contrast_dispatch
    (root / "experiments/contrast_t2_pilot.py").write_text(
        (root / "experiments/contrast_t2_pilot.py").read_text()
        + """
if stage == "premise":
    (out/"run_training.txt").write_text(os.environ.get("TEST_PREMISE", "yes") + "\\n")
if stage == "decision" and option("--seed") == "0":
    (out/"run_seed1.txt").write_text(os.environ.get("TEST_SEED1", "yes") + "\\n")
if stage == "fit" and option("--arm") == "global" and os.environ.get("FAIL_STAGE") == "fit":
    raise SystemExit(3)
""",
        newline="\n",
    )
    if hold is not None:
        held = run(WORKFLOW="selective_t2", TEST_PREMISE="no" if hold == "premise" else "yes", TEST_SEED1="no")
        assert held.returncode == 0 and "SKIP" in held.stdout, held.stdout + held.stderr
        stages = [row["stage"] for row in calls(root)]
        assert stages.count("fit") == (0 if hold == "premise" else 3)
        assert stages.count("evaluate") == (0 if hold == "premise" else 24)
        return
    first = run(WORKFLOW="selective_t2", GPUS="0 1 2 3", FAIL_STAGE="fit")
    assert first.returncode != 0
    assert [row["stage"] for row in calls(root)].count("fit") == 3
    assert not any(row["stage"] == "evaluate" for row in calls(root))
    resumed = run(WORKFLOW="selective_t2", GPUS="0 1 2 3 4 5 6 7")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    rows = calls(root)
    assert [row["stage"] for row in rows].count("fit") == 7
    assert [row["stage"] for row in rows].count("diagnose") == 16
    assert {row["gpu"] for row in rows if row["stage"] == "evaluate"} == set("01234567")
    assert [row["stage"] for row in rows].count("evaluate") == 48


@pytest.mark.skipif(os.name == "nt", reason="real Linux flock, setsid and /proc process-group ownership")
def test_linux_launcher_lock_and_stop_own_their_process_group(contrast_dispatch):
    root, run = contrast_dispatch
    run_root = root / "results/contrasts/unit"
    (run_root / "head.txt").write_text("reviewed\n")
    try:
        started = run(TEST_MODE="resume", SLOW_PREPARE="1")
        assert started.returncode == 0, started.stdout + started.stderr
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (run_root / "status.txt").exists() and "START prepare" in (run_root / "status.txt").read_text():
                break
            time.sleep(0.1)
        pid = (run_root / "runner.pid").read_text()
        assert run(TEST_MODE="resume", SLOW_PREPARE="1").returncode == 0
        time.sleep(0.2)
        assert (run_root / "runner.pid").read_text() == pid
        assert run(TEST_MODE="stop").returncode == 0
        deadline = time.monotonic() + 10
        while (run_root / "runner.pid").exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not (run_root / "runner.pid").exists()
        assert list((root / "results/exports").glob("*PARTIAL.zip"))
    finally:
        if (run_root / "runner.pid").exists():
            run(TEST_MODE="stop")
