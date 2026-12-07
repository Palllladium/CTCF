"""Compare the two SeqVP initializers on the frozen BMORPH OASIS cohort."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from experiments.seqvp_native import ctcf_flow, native_flow, to_native
from tools.analysis.run_artifacts import atomic_write_json, sha256_file

REVISION = "ffef26513c88182caf3add70c4b5185bbc6dbb75"
PAIRS = Path("datasets/splits/oasis_subject_disjoint_v2/pair_manifest.json")


def read(path):
    return json.loads(path.read_text())


def prepare(args):
    from experiments.contrast_readout import checked, freeze

    ref = read(args.source / "inputs.json")
    if (ref["sha256"], ref["pairs"]) != (
        "8b832369ad99cfda942d90ede380a243c6e33104b7860b12f1001483618e90c7",
        "6e69b37fedc9f6341a32b655523e2a656f58ded7cbd0023f436fa31bf8cf647a",
    ):
        raise ValueError("Expected the frozen BMORPH B0 s0 and OASIS Dev pairs")
    checked(ref["weights"], ref["sha256"])
    checked(PAIRS, ref["pairs"])
    git = ["git", "-C", os.environ["SEQVP_ROOT"]]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Different SeqVP revision")
    subprocess.run([*git, "diff", "--quiet", "HEAD"], check=True)
    freeze(args.out / "inputs.json", dict(ref, seqvp=REVISION))


def solve(work, arm, x, y, xs, ys, base, start_cost=0.0, *, budget=90):
    started = perf_counter() - start_cost
    data = work / "inputs/pair"
    data.mkdir(parents=True)
    fixed, moving = (to_native(a.squeeze().cpu().numpy()).astype("float64") for a in (y, x))
    if fixed.shape != (192, 224, 160) or moving.shape != fixed.shape:
        raise ValueError("Unexpected OASIS grid")
    np.savez(
        data / "pair.npz",
        fixed=fixed,
        moving=moving,
        initial_u=np.zeros((*fixed.shape, 3)),
        fixed_seg35=to_native(ys.squeeze().cpu().numpy()).astype("float64"),
        moving_seg35=to_native(xs.squeeze().cpu().numpy()).astype("float64"),
    )
    length = np.prod(np.array(fixed.shape) - 1) ** (1 / 3)
    atomic_write_json(
        data / "manifest.json",
        dict(
            shape_zyx=fixed.shape,
            spacing_xyz=[1.0] * 3,
            origin_xyz=[0.0] * 3,
            weights=dict(lam=0.1 / length**2, kappa=0.002),
            pair_sha256=sha256_file(data / "pair.npz"),
            label_sets={"seg35": list(range(1, 36))},
            brain_mask_set="seg35",
            baseline_label_metrics={},
        ),
    )
    if arm in ("b0", "rep"):
        np.save(work / "b0.npy", native_flow(base).astype("float64"))
    threads = os.environ.get("SEQVP_THREADS", "8")
    env = dict(os.environ)
    for variable in (
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[variable] = threads
    command = [os.environ["SEQVP_PY"], str(Path(__file__).with_name("seqvp_native.py")), str(work), arm, str(budget)]
    available = None
    observed = {}
    with subprocess.Popen(command, env=env) as proc:
        while budget == 90 and arm != "reference" and perf_counter() - started < 30:
            directory = work / "native"
            for filename in ("levels.json", "commits.json", "final_native.json"):
                index = directory / filename
                if not index.is_file():
                    continue
                try:
                    payload = read(index)
                except json.JSONDecodeError:
                    continue  # The upstream worker is publishing this index.
                if filename == "levels.json":
                    records = [r for r in payload if r["event"] == "level_prepared" and r["level"] == 3]
                elif filename == "commits.json":
                    records = [r for r in payload if r["native"]]
                else:
                    records = [payload]
                if records:
                    rec = records[-1]
                    now = perf_counter() - started
                    if now <= 30 and (directory / rec["path"]).is_file():
                        elapsed = observed.setdefault(rec["path"], now)
                        available = dict(rec, observed_seconds=elapsed)
            if proc.poll() is not None:
                break
            sleep(0.1)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    return available


def measure(field, folder, seconds, case, xs, ys, profile, *, surface=True):
    from experiments import contrast_readout as ro
    from utils.dice import hd95_mean_labels
    from utils.field_io import load_flow_npz

    start = perf_counter()
    rows, proof = ro.certified_scores(field, case, seconds, xs, ys, folder, profile, "OASIS")
    if proof["errors"]:
        raise RuntimeError(proof["errors"])
    elapsed = perf_counter() - start
    saved = load_flow_npz(folder / "REP.npz").to(field.device)
    hd = hd95_mean_labels(ro.warp_labels(xs, saved, "canonical"), ys, profile.labels) if surface else None
    return dict(
        dice=rows["REP"]["dice_mean"],
        raw_dice=rows["FF"]["dice_mean"],
        hd95=hd,
        certified=proof["global_homeomorphism"],
        seconds=seconds + elapsed,
        export_repair_score_seconds=elapsed,
    )


def smoke_has_final(arm, result, levels):
    if "final" in result["stages"]:
        return True
    if (
        arm == "b0"
        and result["status"] == "transfer_rejected"
        and result["native_commits"] == 0
        and any(e["event"] == "transfer_rejected" and e["level"] == 3 for e in levels)
    ):
        return False
    raise RuntimeError(f"Missing final field: {arm}, status={result['status']}")


def evaluate(args):
    import torch

    from experiments import contrast_readout as ro

    inputs = read(args.out / "inputs.json")
    args.oasis_root = Path(inputs["oasis_root"])
    args.manifest = args.external_manifest = None
    args.oasis_pairs = PAIRS
    items, profile = ro.data(args, "OASIS", lane=args.lane, lanes=8)
    load_started = perf_counter()
    model = ro.load_base(inputs["weights"], (160, 192, 224), "cuda")
    torch.cuda.synchronize()
    model_load = perf_counter() - load_started
    pairs = iter(items)
    while True:
        load_started = perf_counter()
        try:
            x, y, xs, ys, case = next(pairs)
        except StopIteration:
            break
        x, y, xs, ys = ro.tensors((x, y, xs, ys), "cuda")
        torch.cuda.synchronize()
        input_seconds = perf_counter() - load_started
        tick = perf_counter()
        with torch.no_grad():
            flow = ro.base_flow(model, x, y)
        base = flow[0].cpu().numpy()
        b0_seconds = perf_counter() - tick
        case_dir = args.out / "cases" / case

        baseline = case_dir / "base/result.json"
        if not baseline.exists():
            atomic_write_json(
                baseline, measure(flow, baseline.parent, input_seconds + b0_seconds, case, xs, ys, profile)
            )
        if args.smoke:
            expected = read(args.source / "OASIS" / case / "base/result.json")
            observed = read(baseline)
            if (
                abs(observed["dice"] - expected["REP"]["dice"]) > 0.0001
                or observed["certified"] != expected["certified"]
            ):
                raise ValueError(f"B0 differs from BMORPH on {case}")
        for arm in ("native", "b0"):
            folder = case_dir / arm
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "result.json").exists():
                continue
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                work = Path(tmp)
                tick = perf_counter()
                start_cost = b0_seconds if arm == "b0" else 0.0
                entry_cost = input_seconds + start_cost
                live = solve(work, arm, x, y, xs, ys, base, entry_cost)
                wall = perf_counter() - tick
                native = work / "native"
                shutil.copyfile(work / "inputs/pair/manifest.json", folder / "pair_manifest.json")
                for name in (
                    "recipe.json",
                    "config.json",
                    "summary.json",
                    "labels.json",
                    "levels.json",
                    "commits.json",
                    "final_native.json",
                ):
                    if (native / name).exists():
                        shutil.copyfile(native / name, folder / name)
                    else:
                        (folder / name).unlink(missing_ok=True)
                levels = read(native / "levels.json") if (native / "levels.json").exists() else []
                commits = read(native / "commits.json") if (native / "commits.json").exists() else []
                outputs = {}
                records = [e for e in levels if e["event"] == "level_prepared" and e["level"] == 3]
                native_commits = [c for c in commits if c["native"]]
                stages = {}
                if records:
                    stages["handoff"] = records[0]
                    if len(native_commits) >= 2:
                        stages["step2"] = native_commits[1]
                    eligible = [r for r in records + native_commits if r["visible_seconds"] + start_cost <= 30]
                    if eligible:
                        stages["solver30"] = eligible[-1]
                result = read(folder / "summary.json")
                if (native / "final_native.json").exists():
                    stages = {
                        "final": dict(read(native / "final_native.json"), visible_seconds=result["e2e_seconds"]),
                        **stages,
                    }
                if live is not None:
                    stages["native30"] = dict(live, visible_seconds=live["observed_seconds"] - start_cost)
                cold_final = None
                for name, record in stages.items():
                    path = native / record["path"]
                    if sha256_file(path) != record["sha256"]:
                        raise ValueError(f"Field checksum mismatch: {path}")
                    with np.load(path) as z:
                        field = torch.from_numpy(ctcf_flow(z["u"]))[None].cuda()
                    keep = name in ("handoff", "final")
                    dest = folder / name if keep else work / name
                    check_start = perf_counter()
                    outputs[name] = measure(
                        field,
                        dest,
                        start_cost + record["visible_seconds"],
                        case,
                        xs,
                        ys,
                        profile,
                        surface=name == "final",
                    )
                    if name == "final":
                        cold_final = entry_cost + check_start - tick + outputs[name]["export_repair_score_seconds"]
                    if not keep:
                        (folder / name).mkdir(exist_ok=True)
                        for artifact in ("metrics.json", "report.json"):
                            shutil.copyfile(dest / artifact, folder / name / artifact)
                raw_score = None
                if arm == "b0" or (work / "raw.npy").exists():
                    raw = base if arm == "b0" else ctcf_flow(np.load(work / "raw.npy"))
                    raw_score = ro.score(
                        torch.from_numpy(raw)[None].cuda(), case, 0, xs, ys, 0, "canonical", profile=profile
                    )["dice_mean"]
                    if arm == "native":
                        (work / "raw.npy").replace(folder / "before_taper.npy")
                atomic_write_json(
                    folder / "result.json",
                    dict(
                        stages=outputs,
                        before_taper=raw_score,
                        native_commits=len(native_commits),
                        process_seconds=wall,
                        model_load_seconds=model_load,
                        pair_load_seconds=input_seconds,
                        base_inference_seconds=b0_seconds,
                        status=result["status"],
                        cold_final_seconds=cold_final,
                        delivered_rep30=bool(
                            cold_final is not None and cold_final <= 30 and outputs["final"]["certified"]
                        ),
                    ),
                )
        if args.smoke:
            warp_checks = {}
            for arm in ("native", "b0"):
                folder = case_dir / arm
                result = read(folder / "result.json")
                if not smoke_has_final(arm, result, read(folder / "levels.json")):
                    warp_checks[arm] = None
                    continue
                labels = read(folder / "labels.json")["final"]["seg35"]["per_label"]
                if [v["label"] for v in labels] != list(profile.labels):
                    raise ValueError("Incompatible native label set")
                native_dice = np.mean([v["dice"] or 0.0 for v in labels])
                exported = result["stages"]["final"]["raw_dice"]
                warp_checks[arm] = float(exported - native_dice)
                if abs(warp_checks[arm]) > 0.0001:
                    raise ValueError(f"Native label pullback differs from CTCF FF ({arm}): {warp_checks[arm]}")
            with tempfile.TemporaryDirectory(dir=case_dir) as tmp:
                work = Path(tmp)
                solve(work, "reference", x, y, xs, ys, base)

                def signatures(directory):
                    handoff = next(e for e in read(directory / "levels.json") if e["event"] == "level_prepared")
                    commits = read(directory / "commits.json")
                    return [
                        handoff["transfer_certificate"]["state_hash"],
                        *(c["certificate"]["state_hash"] for c in commits[:2]),
                    ]

                actual, reference = signatures(case_dir / "native"), signatures(work / "native")
                count = min(len(actual), len(reference))
                if count < 2 or not all(actual[:count]) or actual[:count] != reference[:count]:
                    raise ValueError(f"Native SeqVP parity: {actual}, {reference}")
                atomic_write_json(
                    args.out / "smoke.json", dict(case=case, matched_states=count, warp_delta=warp_checks)
                )
            break


def paired_effect(pairs):
    deltas, worst = [], []
    coverage = [0, 0]
    observed_base, observed_candidate = [], []
    gained = lost = 0
    for directions in pairs:
        effects = []
        for b, c in directions:
            ok_b, ok_c = b["certified"], bool(c and c["certified"])
            coverage[0] += int(ok_b)
            coverage[1] += int(ok_c)
            gained += int(ok_c and not ok_b)
            lost += int(ok_b and not ok_c)
            observed_base.append(b["dice"])
            if c:
                observed_candidate.append(c["dice"])
            worst.append((c["dice"] if ok_c else 0.0) - (b["dice"] if ok_b else 1.0))
            if ok_b and ok_c:
                effects.append(c["dice"] - b["dice"])
        if len(effects) == 2:
            deltas.append(np.mean(effects))
    stats = dict(
        complete_pairs=len(deltas),
        coverage=coverage,
        gained=gained,
        lost=lost,
        available_mean_dice=[
            float(np.mean(observed_base)),
            float(np.mean(observed_candidate)) if observed_candidate else None,
        ],
        worst_case=float(np.mean(worst)),
    )
    if not deltas:
        return dict(stats, decision="uncertain")
    average = float(np.mean(deltas))
    samples = np.random.default_rng(20261206).choice(deltas, (10000, len(deltas))).mean(axis=1)
    lo, hi = np.quantile(samples, [0.0125, 0.9875])
    decision = "uncertain"
    if average >= 0.010 and lo > 0 and coverage[1] >= coverage[0] and stats["worst_case"] >= 0.010:
        decision = "advance"
    best = np.mean(
        [
            (c["dice"] if c and c["certified"] else 1.0) - (b["dice"] if b["certified"] else 0.0)
            for ds in pairs
            for b, c in ds
        ]
    )
    if hi < 0.010 and best < 0.010:
        decision = "below_target"
    return dict(stats, mean=average, ci975=[lo, hi], best_case=best, decision=decision)


def summary(args):
    report = {}
    table = []
    for arm in ("native", "b0"):
        pairs = {}
        for case in read(PAIRS)["cases"]:
            ids = [case[k].split("_P")[-1] for k in ("moving_subject_id", "fixed_subject_id")]
            directory = args.out / "cases" / "__".join("p_" + i for i in ids)
            row = read(directory / arm / "result.json")
            key = tuple(sorted(ids))
            baseline = read(directory / "base/result.json")
            pairs.setdefault(key, []).append((baseline, row["stages"].get("final")))
            for stage in ("handoff", "step2", "solver30", "native30", "final"):
                state = row["stages"].get(stage, {})
                table.append(
                    dict(
                        case=case["case_id"],
                        moving=ids[0],
                        fixed=ids[1],
                        arm=arm,
                        stage=stage,
                        dice=state.get("dice"),
                        b0_dice=baseline["dice"],
                        certified=state.get("certified"),
                        b0_certified=baseline["certified"],
                        hd95=state.get("hd95"),
                        before_taper=row["before_taper"],
                        seconds=state.get("seconds"),
                        cold_final_seconds=row["cold_final_seconds"],
                        delivered_rep30=row["delivered_rep30"],
                        status=row["status"],
                    )
                )
        if len(pairs) != 50 or any(len(v) != 2 for v in pairs.values()):
            raise ValueError("Incomplete OASIS cohort")
        report[arm] = paired_effect(list(pairs.values()))
    temp = args.out / "directions.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temp.replace(args.out / "directions.csv")
    atomic_write_json(args.out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "evaluate", "summary"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "evaluate": evaluate, "summary": summary}[args.stage](args)
