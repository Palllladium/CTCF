from collections import Counter

import pytest

from tools.analysis.tests.contrast_runner_fixture import calls, contrast_dispatch as contrast_dispatch
from tools.analysis.tests.test_lumir_runner import dispatch as dispatch


@pytest.mark.parametrize("gpus", ["2 3 4 5", "0 1 2 3 4 5 6 7"])
def test_factorial_dispatch_assigns_each_case_shard_once(contrast_dispatch, gpus):
    root, launch = contrast_dispatch
    result = launch(WORKFLOW="factorial", GPUS=gpus)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = calls(root)

    def arg(row, key):
        return row["args"][row["args"].index("--" + key) + 1]

    trained = [(arg(r, "arm"), arg(r, "seed")) for r in rows if r["stage"] == "train"]
    assert sorted(trained) == [("b0", "0"), ("b0", "1"), ("b1", "1")]
    endpoints = [(arg(r, "model"), arg(r, "split"), int(arg(r, "lane"))) for r in rows if r["stage"] == "endpoint"]
    assert sorted(endpoints) == sorted(
        (m, s, i)
        for m in ("su_010", "su_101", "dice_b0_s0", "dice_b1_s1", "dice_b0_s1")
        for s in ("IXI", "sealed", "LPBA", "OASIS")
        for i in range(8 if s in ("IXI", "sealed") else 1)
    )
    spatial = [(arg(r, "seed"), arg(r, "split"), int(arg(r, "lane"))) for r in rows if r["stage"] == "spatial"]
    assert sorted(spatial) == sorted(
        (seed, s, i)
        for seed in ("0", "1")
        for s in ("discovery", "selection")
        for i in range(8 if s == "selection" else 1)
    )
    assert {r["gpu"] for r in rows if r["gpu"]} == set(gpus.split())
    selection = Counter(r["gpu"] for r in rows if r["stage"] == "spatial" and arg(r, "split") == "selection")
    assert selection == dict.fromkeys(gpus.split(), 16 // len(gpus.split()))
    assert list((root / "results/exports").glob("*__COMPLETE.zip"))
    resumed = launch(WORKFLOW="factorial", GPUS="4 5 6 7")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert [r["stage"] for r in calls(root)[len(rows) :]] == ["prepare", "summary"]


def test_invalid_gpu_cleanup(contrast_dispatch):
    root, launch = contrast_dispatch
    result = launch(WORKFLOW="factorial", GPUS="4 4 5 6")
    assert result.returncode != 0 and "Invalid/duplicate GPU" in result.stdout
    assert not (root / "results/contrasts/unit/runner.pid").exists()
    assert list((root / "results/exports").glob("*__FAILED.zip"))


def test_recovered_early_endpoint_completes_dispatch(contrast_dispatch):
    root, launch = contrast_dispatch
    path = root / "experiments/contrast_factorial.py"
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("""
if stage == "endpoint" and option("--split") == "LPBA" and option("--model") == "su_010":
    marker = Path("early_failed_once")
    if not marker.exists():
        marker.touch()
        raise SystemExit(9)
""")
    result = launch(WORKFLOW="factorial", GPUS="0 1 2 3 4 5 6 7")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ERROR endpoint_LPBA_su_010_0" in result.stdout and "PASS endpoint_LPBA_su_010_0" in result.stdout
    assert "PASS summary" in result.stdout
    out = root / "results/contrasts/unit/exit_codes"
    assert (out / "endpoint_LPBA_su_010_0.txt").read_text().strip() == "0"
    assert (out / "evaluation.txt").read_text().strip() == "0"
    assert list((root / "results/exports").glob("*__COMPLETE.zip"))
