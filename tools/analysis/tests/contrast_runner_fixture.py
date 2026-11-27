import json
import os
import shutil
from pathlib import Path
from textwrap import dedent

import pytest

from tools.analysis.tests.test_lumir_runner import dispatch as dispatch

SCRIPT = Path(__file__).resolve().parents[3] / "tools/runners/train/contrasts.sh"


@pytest.fixture
def contrast_dispatch(dispatch):
    root, run = dispatch
    (root / "results/contrasts/unit").mkdir(parents=True)
    destination = root / "tools/runners/train"
    destination.mkdir(parents=True)
    shutil.copyfile(SCRIPT, destination / SCRIPT.name)
    launcher = root / "launch.sh"
    launcher.write_text('exec bash "$TEST_ROOT/tools/runners/train/contrasts.sh" "${TEST_MODE:-_work}" unit\n', newline="\n")
    for name in ("parent.pth", "manifest.json"):
        (root / name).write_text("{}")
    stub = dedent("""\
        import json, os, sys, time
        from pathlib import Path

        args = sys.argv[1:]
        stage = args[0]
        def option(name, default=""):
            return args[args.index(name) + 1] if name in args else default
        out = Path(option("--out"))
        out.mkdir(parents=True, exist_ok=True)
        calls = Path(os.environ["TEST_ROOT"]) / "learning_calls"
        calls.mkdir(exist_ok=True)
        if stage == "prepare" and os.environ.get("SLOW_PREPARE"):
            time.sleep(20)
        row = dict(stage=stage, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
        (calls / f"{time.monotonic_ns()}_{os.getpid()}.json").write_text(json.dumps(row))
    """)
    (root / "experiments/contrast_t2_pilot.py").write_text(stub, newline="\n")
    if os.name == "nt":
        for name in ("flock", "ps"):
            path = root / "bin" / name
            path.write_text("#!/usr/bin/env bash\nexit 0\n", newline="\n")
            path.chmod(0o755)

    def launch(**options):
        defaults = dict(
            TEST_SCRIPT=launcher.as_posix(),
            EXPECTED_GIT_HEAD="reviewed",
            WORKFLOW="selective_t2",
            PARENT_CHECKPOINT=(root / "parent.pth").as_posix(),
            IXI_MANIFEST=(root / "manifest.json").as_posix(),
            SOURCE_RUN="source",
            GPUS="2 3 4 5",
            CONTRASTS_ROOT="results/contrasts",
            MIN_FREE_GIB="0",
            PRETESTS="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            FAIL_STAGE="",
        )
        return run(timeout=160, **(defaults | options))

    return root, launch


def calls(root):
    return [json.loads(path.read_text()) for path in sorted((root / "learning_calls").glob("*.json"))]
