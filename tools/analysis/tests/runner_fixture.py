import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "tools/runners/train/lumir.sh"
BASH = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else shutil.which("bash")


@pytest.fixture
def dispatch(tmp_path):
    if not BASH or not Path(BASH).is_file():
        pytest.skip("bash unavailable")
    package = tmp_path / "experiments"
    package.mkdir()
    (package / "__init__.py").touch()
    artifacts = tmp_path / "tools/analysis"
    artifacts.mkdir(parents=True)
    (artifacts.parent / "__init__.py").touch()
    (artifacts / "__init__.py").touch()
    shutil.copyfile(SCRIPT.parents[2] / "analysis/run_artifacts.py", artifacts / "run_artifacts.py")
    (artifacts / "check_lumir.py").write_text(
        "import json,sys,os\nfrom pathlib import Path\na=sys.argv[1:]\n"
        "Path(a[a.index('--out')+1]).write_text(json.dumps({'args':a,'gpus':os.environ.get('CUDA_VISIBLE_DEVICES')}))\n"
        "raise SystemExit(6 if os.environ.get('FAIL_STAGE') == 'preflight' else 0)\n"
    )
    (package / "train_CTCF.py").write_text(
        "import sys,json,os,subprocess,time\nfrom pathlib import Path\na=sys.argv[1:]; exp=a[a.index('--exp')+1]\n"
        "logs=Path('logs')/exp; logs.mkdir(parents=True,exist_ok=True); (logs/'args.json').write_text(json.dumps(a))\n"
        "if a[a.index('--save_ckpt')+1]=='1':\n"
        "    ckpt=Path('results')/exp/'ckpt'; ckpt.mkdir(parents=True,exist_ok=True); (ckpt/'last.pth').write_text('weights')\n"
        "print('[perf 000] example')\n"
        "print('[throughput] pairs_per_second=2.5')\n"
        "if os.environ.get('FAIL_STAGE') == 'interrupt':\n"
        "    subprocess.run([os.environ['TEST_BASH'], '-c', 'kill -TERM $(cat \"$TEST_ROOT/runner.pid\")'], check=True)\n"
        "    time.sleep(15)\n"
        "raise SystemExit(7 if os.environ.get('FAIL_STAGE') == 'train' else 0)\n"
    )
    (package / "export_lumir.py").write_text(
        "import sys,json,os\nfrom pathlib import Path\na=sys.argv[1:]; out=Path(a[a.index('--out')+1]); out.mkdir(parents=True)\n"
        "(out/'args.json').write_text(json.dumps(a))\n"
        "(out/'env.json').write_text(json.dumps({'gpus':os.environ.get('CUDA_VISIBLE_DEVICES')}))\n"
        "(out/'heavy.nii.gz').write_bytes(b'field'); (out/'submission.zip').write_bytes(b'payload')\n"
        "raise SystemExit(9 if os.environ.get('FAIL_STAGE') == 'export' else 0)\n"
    )
    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "git").write_text(
        '#!/usr/bin/env bash\ncase "$*" in\n'
        '"rev-parse --show-toplevel") echo "$TEST_ROOT";;\n'
        '"rev-parse HEAD") echo reviewed;;\n"diff --quiet HEAD --") exit 0;;\n*) exit 9;;\nesac\n',
        newline="\n",
    )
    (binary / "python_stub").write_text(
        '#!/usr/bin/env bash\nif [[ "$*" == "-m pytest "* ]]; then\n'
        '[ "${FAIL_STAGE:-}" != pretests ] || exit 5\nexit 0\nfi\n'
        'if [[ "$*" == "-m torch.distributed.run "* ]]; then\n'
        'printf "%s\\n" "$@" > "$TEST_ROOT/torchrun_args.txt"\nshift 6\nexec "$REALPY" -m "$@"\nfi\n'
        'exec "$REALPY" "$@"\n',
        newline="\n",
    )
    for path in binary.iterdir():
        path.chmod(0o755)
    env = os.environ | dict(
        TEST_ROOT=tmp_path.as_posix(),
        TEST_BIN=binary.as_posix(),
        TEST_SCRIPT=SCRIPT.as_posix(),
        TEST_BASH=Path(BASH).as_posix(),
        REALPY=Path(sys.executable).as_posix(),
        PYBIN=(binary / "python_stub").as_posix(),
        PYTHONPATH=tmp_path.as_posix(),
        EXPECTED_GIT_HEAD="reviewed",
        PRECISION="bf16",
        GLOBAL_BATCH="1",
        ITERS="3",
        EPOCHS="2",
        PAIRS="lumir25",
        EXP="test",
    )

    def run(timeout=35, **updates):
        prefix = '$(cygpath -u "$TEST_BIN")' if os.name == "nt" else "$TEST_BIN"
        return subprocess.run(
            [BASH, "-c", f'export PATH="{prefix}:$PATH"; echo $$ > "$TEST_ROOT/runner.pid"; exec bash "$TEST_SCRIPT"'],
            cwd=tmp_path,
            env=env | updates,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    return tmp_path, run
