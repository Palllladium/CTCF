import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from tools.analysis.tests.runner_fixture import dispatch as dispatch


@pytest.mark.parametrize("config", ("CTCF-CascadeA-Mamba", "CTCF-CascadeA", "CTCF-VM-solo"))
def test_profile_activates_selected_configured_stages_and_preserves_precision(dispatch, config):
    root, run = dispatch
    result = run(PROFILE="1", CONFIG=config, MODEL="", GPU="3")
    assert result.returncode == 0, result.stderr + result.stdout
    args = json.loads(next((root / "logs").glob("*/args.json")).read_text())
    assert args[args.index("--config") + 1] == config
    assert args[args.index("--precision") + 1] == "bf16"
    assert args[args.index("--finetune") + 1] == "1"
    assert args[args.index("--max_train_iters") + 1] == "205"
    assert args[args.index("--perf_warmup_updates") + 1] == "5"
    assert args[args.index("--save_ckpt") + 1] == "0"
    assert not list((root / "results").rglob("*.pth"))
    assert "[throughput] pairs_per_second=2.5" in result.stdout
    assert "--l3_svf" not in args


def test_training_and_export_use_the_same_explicit_numerical_and_model_recipe(dispatch):
    root, run = dispatch
    result = run(PRECISION="tf32", MODEL="--l3_svf 0\n--disable_l1 1", STAGES="ramp", TIME_STEPS="4")
    assert result.returncode == 0, result.stderr + result.stdout
    train = json.loads((root / "logs/test/args.json").read_text())
    export = json.loads(next((root / "results/lumir").rglob("export_lumir25/args.json")).read_text())
    for args in (train, export):
        assert args[args.index("--precision") + 1] == "tf32"
        assert args[args.index("--time_steps") + 1] == "4"
        assert args[args.index("--l3_svf") + 1] == "0"
        assert args[args.index("--disable_l1") + 1] == "1"
    assert train[train.index("--finetune") + 1] == "0"


def test_resume_allows_new_gpu_but_rejects_a_changed_numerical_recipe(dispatch):
    _root, run = dispatch
    assert run().returncode == 0
    assert run(RESUME="1", GPU="2").returncode == 0
    changed = run(RESUME="1", PRECISION="fp32")
    assert changed.returncode != 0 and "resume recipe differs" in changed.stdout


def test_training_only_architecture_override_is_rejected_before_work_starts(dispatch):
    root, run = dispatch
    result = run(TRAIN="--l3_iters 2")
    assert result.returncode != 0 and "architecture overrides in MODEL" in result.stdout
    assert not (root / "logs").exists()


@pytest.mark.parametrize(
    "stage,code", (("pretests", 5), ("preflight", 6), ("train", 7), ("export", 9), ("interrupt", 143), ("", 0))
)
def test_delivery_on_success_failure_and_stop(dispatch, stage, code):
    root, run = dispatch
    result = run(FAIL_STAGE=stage)
    assert result.returncode == code, result.stderr + result.stdout
    status = "COMPLETE" if code == 0 else "PARTIAL" if code == 143 else "FAILED"
    archive = next((root / "results/exports").glob(f"*__{status}.zip"))
    checksum = Path(str(archive) + ".sha256").read_text().split()[0]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == checksum
    with zipfile.ZipFile(archive) as handle:
        prefix = archive.stem + "/"
        assert all(name.startswith(prefix) for name in handle.namelist())
        manifest = json.loads(handle.read(prefix + "package_manifest.json"))
        assert manifest["status"] == status and manifest["runner_exit_code"] == code
        assert not any(name.endswith((".pth", ".nii.gz", ".zip")) for name in handle.namelist())
        for line in handle.read(prefix + "SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(handle.read(prefix + name)).hexdigest() == digest


def test_ddp_uses_selected_devices_and_exports_on_only_one(dispatch):
    root, run = dispatch
    result = run(GPUS="2,3", GLOBAL_BATCH="4")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--nproc-per-node=2" in (root / "torchrun_args.txt").read_text()
    args = json.loads((root / "logs/test/args.json").read_text())
    assert args[args.index("--global_batch_size") + 1] == "4"
    preflight = json.loads(next((root / "results/lumir").rglob("preflight.json")).read_text())
    assert preflight["gpus"] == "2,3"
    exported = json.loads(next((root / "results/lumir").rglob("export_lumir25/env.json")).read_text())
    assert exported["gpus"] == "2"


def test_invalid_global_batch_is_rejected_before_work(dispatch):
    root, run = dispatch
    result = run(GPUS="0 1 2", GLOBAL_BATCH="4")
    assert result.returncode != 0 and "divisible" in result.stdout
    assert not (root / "logs").exists()


def test_full_training_requires_an_explicit_update_budget(dispatch):
    root, run = dispatch
    result = run(ITERS="")
    assert result.returncode != 0 and "Set ITERS" in result.stderr
    assert not (root / "logs").exists()


def test_skipped_pretests_are_not_reported_as_passed(dispatch):
    root, run = dispatch
    result = run(PRETESTS="0", FAIL_STAGE="pretests")
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads(next((root / "results/lumir").rglob("package_manifest.json")).read_text())
    assert manifest["status"] == "COMPLETE" and "pretests" not in manifest["exit_codes"]
    assert "SKIPPED pretests" in result.stdout
    assert "SKIPPED" in next((root / "results/lumir").rglob("pretests.log")).read_text()
