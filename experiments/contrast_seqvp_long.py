"""Long SeqVP trajectories on the frozen BSEQ cohort with the saved repaired start."""

import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments import contrast_readout as ro
from experiments.contrast_seqvp import PAIRS, REVISION, measure, paired_effect, read, solve
from experiments.seqvp_native import ctcf_flow
from tools.analysis.run_artifacts import atomic_write_json
from utils.dice import dice_per_label
from utils.field_io import load_flow_npz

SOURCE_HEAD = "5f36eb1c6ab3499f8598f0bbb22db20a1a4ca6a7"


def prepare(args):
    inputs = read(args.source / "inputs.json")
    package = read(args.source / "package_manifest.json")
    if package["head"] != SOURCE_HEAD or package["runner_exit_code"] != 0 or inputs["seqvp"] != REVISION:
        raise ValueError("Expected the completed BSEQ source")
    if inputs["pairs"] != "6e69b37fedc9f6341a32b655523e2a656f58ded7cbd0023f436fa31bf8cf647a":
        raise ValueError("Unexpected source pairs")
    ro.checked(PAIRS, "6e69b37fedc9f6341a32b655523e2a656f58ded7cbd0023f436fa31bf8cf647a")
    git = ["git", "-C", os.environ["SEQVP_ROOT"]]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Unexpected SeqVP revision")
    subprocess.run([*git, "diff", "--quiet", "HEAD"], check=True)
    ro.freeze(args.out / "inputs.json", dict(inputs, source=str(args.source.resolve()), budget=180))


def checkpoints(levels, commits):
    starts = [v for v in levels if v["event"] == "level_prepared" and v["level"] == 3]
    accepted = [v for v in commits if v["native"]]
    if not starts:
        return {}
    result = {"handoff": (starts[0], 0)}
    for t in (60, 90, 120):
        visible = [(v, k) for k, v in enumerate([starts[0], *accepted]) if v["visible_seconds"] <= t]
        if visible:
            result[str(t)] = visible[-1]
    return result


def dice(field, xs, ys, profile):
    return float(dice_per_label(ro.warp_labels(xs, field, "canonical").long(), ys, profile.labels).mean())


def evaluate(args):
    inputs = read(args.out / "inputs.json")
    args.manifest = args.external_manifest = None
    args.oasis_pairs, args.oasis_root = PAIRS, Path(inputs["oasis_root"])
    items, profile = ro.data(args, "OASIS", lane=args.lane, lanes=8)
    for x, y, xs, ys, case in items:
        x, y, xs, ys = ro.tensors((x, y, xs, ys), "cuda")
        src = args.source / "cases" / case
        base = read(src / "base/result.json")
        for arm in ("native", "rep"):
            folder = args.out / "cases" / case / arm
            output = folder / "result.json"
            if output.exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            result = dict(
                case=case,
                arm=arm,
                baseline=base,
                stages={},
                old_native90=read(src / "native/result.json")["stages"]["final"],
            )
            rep = None
            if arm == "rep":
                if not args.smoke and not read(args.out / "smoke.json")["hybrid_enabled"]:
                    atomic_write_json(output, dict(result, status="held_after_smoke"))
                    continue
                path = src / "base/REP.npz"
                digest = read(src / "base/report.json")["field_sha256"]["REP"]
                ro.checked(path, digest)
                field = load_flow_npz(path)
                rep = field[0].numpy()
                observed = dice(field.cuda(), xs, ys, profile)
                if abs(observed - base["dice"]) > 0.0001:
                    raise ValueError(f"{case}: saved REP Dice differs")
                result.update(input_sha256=digest, input_dice=observed)
                if any(np.any(np.take(rep, [0, -1], axis=k)) for k in (1, 2, 3)):
                    atomic_write_json(output, dict(result, status="nonidentity_faces"))
                    continue
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                work = Path(temp)
                solve(work, arm, x, y, xs, ys, rep, budget=180)
                native = work / "native"
                for name in ("summary", "levels", "commits", "recipe", "final_native", "labels"):
                    p = native / (name + ".json")
                    if p.exists():
                        shutil.copyfile(p, folder / p.name)
                status = read(native / "summary.json")["status"]
                levels = read(native / "levels.json") if (native / "levels.json").exists() else []
                commits = read(native / "commits.json") if (native / "commits.json").exists() else []
                attempts = [v for v in levels if v["event"] == "transfer_attempt"]
                result["admission_alpha"] = next(
                    (v["alpha"] for v in attempts if v["certificate"]["status"] == "certified_feasible"), None
                )
                stages = checkpoints(levels, commits)
                if (native / "final_native.json").exists():
                    stages["final"] = read(native / "final_native.json"), sum(c["native"] for c in commits)
                for name, (record, k) in stages.items():
                    path = native / record["path"]
                    ro.checked(path, record["sha256"])
                    with np.load(path) as arrays:
                        field = torch.from_numpy(ctcf_flow(arrays["u"]))[None].cuda()
                    if name == "final":
                        state = measure(
                            field, folder / "final", read(native / "summary.json")["e2e_seconds"], case, xs, ys, profile
                        )
                        labels = read(native / "labels.json")["final"]["seg35"]["per_label"]
                        if abs(state["raw_dice"] - np.mean([v["dice"] or 0 for v in labels])) > 0.0001:
                            raise ValueError(f"{case}: native label warp disagrees with exported field")
                    else:
                        state = dict(raw_dice=dice(field, xs, ys, profile))
                    result["stages"][name] = dict(state, accepted=k)
                if "final" not in stages and not (arm == "rep" and status == "transfer_rejected" and not stages):
                    raise RuntimeError(f"{case}/{arm}: missing final field ({status})")
                atomic_write_json(output, dict(result, status=status))
        if args.smoke:
            hybrid = read(args.out / "cases" / case / "rep/result.json")
            atomic_write_json(
                args.out / "smoke.json",
                dict(case=case, hybrid_enabled="final" in hybrid["stages"], status=hybrid["status"]),
            )
            break


def summary(args):
    pairs = {key: defaultdict(list) for key in ("native_minus_base", "rep_minus_base", "rep_minus_native")}
    rows = []
    for case in read(PAIRS)["cases"]:
        ids = [case[key].split("_P")[-1] for key in ("moving_subject_id", "fixed_subject_id")]
        key = tuple(sorted(ids))
        folder = args.out / "cases" / "__".join("p_" + i for i in ids)
        outcomes = {}
        for arm in ("native", "rep"):
            r = read(folder / arm / "result.json")
            s = r["stages"]
            end = s.get("final")
            outcomes[arm] = end
            pairs[arm + "_minus_base"][key].append((r["baseline"], end))
            row = dict(
                case=case["case_id"],
                arm=arm,
                status=r["status"],
                b0_rep=r["baseline"]["dice"],
                baseline_certified=r["baseline"]["certified"],
                admission_alpha=r.get("admission_alpha"),
                old_native90_raw=r["old_native90"]["raw_dice"],
                final_rep=end["dice"] if end else None,
                certified=end["certified"] if end else None,
            )
            for k in ("handoff", "60", "90", "120", "final"):
                row[k + "_raw"] = s.get(k, {}).get("raw_dice")
                row[k + "_steps"] = s.get(k, {}).get("accepted")
            if end and "handoff" in s:
                row["raw_refinement_gain"] = end["raw_dice"] - s["handoff"]["raw_dice"]
            else:
                row["raw_refinement_gain"] = None
            rows.append(row)
        pairs["rep_minus_native"][key].append((outcomes["native"], outcomes["rep"]))
    temp = args.out / "directions.csv.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(args.out / "directions.csv")
    atomic_write_json(args.out / "summary.json", {key: paired_effect(list(v.values())) for key, v in pairs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "evaluate", "summary"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--lane", type=int, default=0)
    args = parser.parse_args()
    {"prepare": prepare, "evaluate": evaluate, "summary": summary}[args.stage](args)
