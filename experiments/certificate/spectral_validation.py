"""Frozen IXI spectral validation: one job per target/model, with two paired corrections."""

import argparse
import csv
import os
import shlex
import shutil
import subprocess as sp
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TM = "6357a1d7fc44c36db9b1d1ccaa372409253142cf"
MODELS = ("TransMorph", "CycleMorph", "TransMorph-bspl")
INPUTS = Path(__file__).with_name("ixi_inputs.csv")


def clean_revision(root):
    revision = sp.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    sp.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    return revision


def cpu_plan(request, lanes):
    """Share a single CPU budget across GPU processes. Only exceed the 32-thread default on request."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        available = min(available, int(os.environ["SLURM_CPUS_PER_TASK"]))
    if request is None:
        budget = min(32, available)
    elif request == "max":
        budget = available
    elif request.isascii() and request.isdecimal():
        budget = int(request)
    else:
        raise ValueError("--cpu expects a positive integer or 'max'")
    if not lanes <= budget <= available:
        raise ValueError(f"Need at least one thread per GPU: --cpu must be in [{lanes}, {available}]")
    per_gpu, extra = divmod(budget, lanes)
    return available, [per_gpu + (i < extra) for i in range(lanes)]


def run(args):
    from experiments.certificate.external import OFFICIAL
    from tools.analysis.run_artifacts import finalize_run, rows_to_tsv, sha256_file

    devices = args.gpus.split(",")
    if not all(d.isdecimal() and str(int(d)) == d for d in devices) or len(devices) != len(set(map(int, devices))):
        raise ValueError("Specify distinct GPU indices")
    if args.val and len(devices) != 1:
        raise ValueError("Use one GPU on Val")
    available, threads = cpu_plan(args.cpu, len(devices))
    per_device = dict(zip(devices, threads, strict=True))
    cpu = f"CPU available={available} budget={sum(threads)} threads_per_gpu={per_device}"
    print(cpu, flush=True)
    rev = clean_revision(ROOT)
    branch = sp.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    base = Path.cwd()
    data, tm, weights, deps = (p.resolve() for p in (args.ixi, args.tm, args.weights, args.deps))
    if clean_revision(tm) != TM:
        raise ValueError(f"Expected TransMorph revision {TM}")
    models = [args.val] if args.val else MODELS
    with INPUTS.open() as f:
        atlas, *targets = csv.DictReader(f)
    ids = {Path(t["path"]).stem.split("_")[1] for t in targets}
    assert atlas["path"] == "atlas.pkl" and len(ids) == len(targets) == 115
    if args.val:
        case, digest = (
            ("144", "66905e2e66f0164e062b3c94f78eaefc49e2d51bd00345f359dbaf00c75f106c")
            if args.val == MODELS[2]
            else ("136", "ee91b21fb2e62237a5ba1c7372d0302025ac4931a8146ab7e996407f0d3c3642")
        )
        targets = [{"path": f"Val/subject_{case}.pkl", "sha256": digest}]
    started = datetime.now(timezone.utc)
    mode = "Val" if args.val else "Test"
    name = f"CERT_A_V1_{mode}_{started:%Y%m%dT%H%M%SZ}_{os.getpid()}"
    out, store = args.out.resolve() / name, args.store.resolve() / name
    if store == out:
        raise ValueError("Choose a separate directory for the large fields")
    if not store.parent.is_dir() or shutil.disk_usage(store.parent).free < len(models) * len(targets) * 6 * 82575488:
        raise OSError("Check field location and free space")
    out.mkdir(parents=True)
    store.mkdir()
    print(f"Report: {out}\nFields: {store}", flush=True)
    (out / "git_status.txt").write_text(f"CTCF {rev} {branch}\nTransMorph {TM}\nIXI inputs {sha256_file(INPUTS)}\n")
    (out / "commands.sh").write_text(f"cd {shlex.quote(str(base))}\n{shlex.join(sys.orig_argv)}\n")
    # Fail on a missing late input before spending hours on the other models.
    checks = [(weights / (m + ".weights"), OFFICIAL[m]) for m in models]
    checks.extend((data / r["path"], r["sha256"]) for r in [atlas, *targets])
    for r in [atlas, *targets]:
        r["path"] = "../IXI_data/" + r["path"]
    (out / "datasets.tsv").write_text(rows_to_tsv(["path", "sha256"], [atlas, *targets]), newline="")
    with (out / "environment.txt").open("w") as f:
        print(cpu, file=f)
        print(sys.version, "Data:", data, "Weights:", weights, "TM:", tm, "GPUs:", devices, flush=True, file=f)
        sp.run(["nvidia-smi", "-L"], stdout=f, check=True)
        sp.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    (out / "preflight").mkdir()

    def lane(i):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=devices[i],
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=str(deps),
            V1_IXI=str(data),
            V1_TM=str(tm),
            V1_WEIGHTS=str(weights),
            V1_THREADS=str(threads[i]),
        )
        with (out / f"lane{i}.log").open("w") as log:
            for model in models:
                cmd = [
                    sys.executable,
                    "-Bu",
                    "-m",
                    "experiments.certificate.spectral_worker",
                    str(out),
                    str(store),
                    model,
                    str(i),
                    str(len(devices)),
                ]
                sp.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=sp.STDOUT, check=True)
                report = out / str(i) / "preflight" / (model + ".json")
                shutil.copyfile(report, out / "preflight" / f"{model}_{i}.json")

    code = 1
    try:
        with ThreadPoolExecutor(min(sum(threads), 8)) as pool:
            hashes = pool.map(sha256_file, (p for p, _ in checks))
            for (p, expected_hash), digest in zip(checks, hashes, strict=True):
                if digest != expected_hash:
                    raise ValueError(f"Unexpected input: {p}")
        print("Checked input files:", len(checks), flush=True)
        with ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(lane, range(len(devices))))
        expected = {case} if args.val else ids
        for m in models:
            assert {p.stem for p in (out / m).glob("*.json")} == expected
        if clean_revision(ROOT) != rev or clean_revision(tm) != TM:
            raise RuntimeError("Source checkout changed during execution")
        code = 0
    finally:
        status = "FAILED" if code else "COMPLETE"
        finalize_run(
            argparse.Namespace(
                run_root=out,
                run_id=name,
                status=status,
                exit_code=code,
                started_at=started.isoformat(),
                completed_at=datetime.now(timezone.utc).isoformat(),
                git_head=rev,
                branch=branch,
                gpu_index=int(devices[0]) if len(devices) == 1 else -1,
                mode="CERT-A-V1-" + mode,
                paths_profile=-1,
                seed=20261220,
                time_steps=None,
                expected_preflights=len(devices) * len(models),
                allow_nondeterministic=True,
                remote_locator=str(store),
            )
        )
        archive = Path(shutil.make_archive(str(out) + "__" + status, "zip", out.parent, out.name))
        Path(str(archive) + ".sha256").write_text(sha256_file(archive) + "  " + archive.name + "\n")
        print(status, archive, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--val", choices=MODELS)
    mode.add_argument("--test", action="store_true")
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--cpu",
        metavar="N|max",
        help="Total CPU threads shared across GPUs (default: up to 32; max: all visible to this task)",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "spectral")
    parser.add_argument("--store", type=Path, required=True, help="Existing directory for the large FP32 fields")
    parser.add_argument("--ixi", type=Path, default=ROOT.parent / "IXI_data")
    parser.add_argument("--weights", type=Path, default=ROOT / "IXI_official")
    parser.add_argument("--tm", type=Path, default=ROOT.parent / "ElCon_TransMorph")
    parser.add_argument("--deps", type=Path, default=ROOT.parent / "ElCon_deps")
    run(parser.parse_args())
