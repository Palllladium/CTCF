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
    launcher.write_text('exec bash "$TEST_ROOT/tools/runners/train/contrasts.sh" _work unit\n', newline="\n")
    for name in ("parent.pth", "base.pth", "b0.pth", "manifest.json", "external.json"):
        (root / name).write_text("{}")
    (root / "oas").mkdir()
    oasis = root / "datasets/splits/oasis_subject_disjoint_v2"
    oasis.mkdir(parents=True)
    (oasis / "pair_manifest.json").write_text("{}")
    stub = dedent("""\
        import json, os, sys, time
        from pathlib import Path

        args = sys.argv[1:]
        stage = args[0]
        module = Path(__file__).stem
        def option(name, default=""):
            return args[args.index(name) + 1] if name in args else default
        out = Path(option("--out"))
        out.mkdir(parents=True, exist_ok=True)
        calls = Path(os.environ["TEST_ROOT"]) / "learning_calls"
        calls.mkdir(exist_ok=True)
        row = dict(module=module, stage=stage, args=args, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   source=option("--source"), kind=option("--kind"), mode=option("--mode"),
                   stride=option("--stride"), width=option("--width", "16"), out=str(out))
        (calls / f"{time.monotonic_ns()}_{os.getpid()}.json").write_text(json.dumps(row))
    """)
    for name in ("contrast_factorial", "contrast_supervision"):
        (root / f"experiments/{name}.py").write_text(stub, newline="\n")
    if os.name == "nt":
        for name in ("flock", "ps"):
            path = root / "bin" / name
            path.write_text("#!/usr/bin/env bash\nexit 0\n", newline="\n")
            path.chmod(0o755)

    def launch(**options):
        defaults = dict(
            TEST_SCRIPT=launcher.as_posix(),
            EXPECTED_GIT_HEAD="reviewed",
            WORKFLOW="factorial",
            PARENT_CHECKPOINT=(root / "parent.pth").as_posix(),
            BASE_B1_CHECKPOINT=(root / "base.pth").as_posix(),
            BASE_B0_CHECKPOINT=(root / "b0.pth").as_posix(),
            IXI_MANIFEST=(root / "manifest.json").as_posix(),
            LPBA_MANIFEST=(root / "external.json").as_posix(),
            OASIS_ALL_ROOT=(root / "oas").as_posix(),
            SOURCE_RUN="source",
            BM_SOURCE_RUN="bm",
            IXI_RAW_ROOT="raw",
            GPUS="2 3 4 5",
            CONTRASTS_ROOT="results/contrasts",
            MIN_FREE_GIB="0",
            PRETESTS="1",
            PREP_THREADS="32",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            LEARNING_FAIL_PREPARE="0",
            FAIL_STAGE="",
        )
        return run(timeout=160, **(defaults | options))

    return root, launch


def calls(root):
    return [json.loads(path.read_text()) for path in sorted((root / "learning_calls").glob("*.json"))]
