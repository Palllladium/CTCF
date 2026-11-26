"""Evaluate directional boundary protection on the frozen BF cohorts."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contrast_boundary import candidates, transition_bins, transition_geometry
from experiments.contrast_readout import (
    base_flow,
    case_names,
    certified_scores,
    checked,
    data,
    freeze,
    group_mean,
    load_base,
    measure,
    read,
    tensors,
)
from experiments.core.field_scoring import load_saved_scores
from experiments.core.precision import configure_precision
from experiments.repair_diagnostics import project
from tools.analysis.run_artifacts import atomic_write_json, atomic_write_text
from utils.field_io import load_flow_npz


def repair(field):
    value, _, detail = project(field, tri_iters=80)
    return value, detail


def prepare(args):
    config = read(args.source / "inputs.json")
    bw = Path(config["source"])
    checked(bw / "inputs.json", config["original_inputs_sha256"])
    old = read(bw / "inputs.json")
    checked(args.manifest, old["files"][old["manifest"]])
    checked(args.source / "splits.json", config["splits_sha256"])
    freeze(args.out / "splits.json", read(args.source / "splits.json"))
    weights = {
        key: checked(config["weights"][key], config["sha256"][key]) for key in ("b0_s0", "b1_s0", "b0_s1", "b1_s1")
    }
    freeze(args.out / "inputs.json", {"source": str(args.source.resolve()), "weights": weights, "bw": str(bw)})


def baseline(args, cfg, case, arm, folder, values, profile, models):
    key = f"{arm}_s{args.seed}"
    ref = args.source / "spatial" / args.split / f"s{args.seed}" / case / arm
    if args.split in ("IXI", "sealed"):
        ref = Path(cfg["bw"]) / "readouts" / args.split / key / "pairs" / case
        if (ref / "readout.json").exists():
            ref = Path(read(ref / "readout.json").get("adopted_from", ref))
    origin = ref
    if not all((ref / name).is_file() for name in ("FF.npz", "REP.npz", "report.json", "metrics.json")):
        ref = folder / arm
        if not (ref / "report.json").exists() or not read(ref / "report.json").get("global_homeomorphism"):
            if arm not in models:
                models[arm] = load_base(cfg["weights"][key], values[0].shape[2:], args.device)
            x, y, xs, ys = values
            certified_scores(base_flow(models[arm], x, y), case, 0, xs, ys, ref, profile, "IXI")
    rows, proof = load_saved_scores(ref)
    if not proof["global_homeomorphism"] or proof["errors"] or rows["REP"]["case_id"] != case:
        raise ValueError(f"Invalid baseline: {ref}")
    if args.stage == "anchor":
        record = Path(cfg["bw"]) / "readouts" / "IXI" / key / "pairs" / case / "readout.json"
        expected = read(record)["certificate"]["global_REP"]["sha256"]
        if proof["global_REP"]["sha256"] != expected:
            raise ValueError(f"BW baseline differs: {case}/{arm}")
    return load_flow_npz(ref / "REP.npz").to(args.device), str(ref), str(origin)


def variants(args):
    if args.stage == "anchor":
        return {"fixed_only", "two_sided"}
    if args.split in ("sealed", "IXI"):
        return set(read(args.out / "decision.json")["followup"])
    return {"fixed_only", "two_sided", "oracle", "t1", "location", "constant"}


@torch.no_grad()
def evaluate(args):
    cfg = read(args.out / "inputs.json")
    names = variants(args)
    if not names:
        return
    items, profile = data(args, args.split, lane=args.lane, lanes=args.lanes)
    models = {}
    remaining = sum(
        not (args.out / args.stage / args.split / f"s{args.seed}" / c / "case.json").exists()
        for c in case_names(args, args.split)[args.lane :: args.lanes]
    )
    processed = 0
    elapsed = 0.0
    for x, y, xs, ys, case in items:
        started = time.monotonic()
        folder = args.out / args.stage / args.split / f"s{args.seed}" / case
        result = folder / "case.json"
        if result.exists():
            for name in names:
                load_saved_scores(folder / name)
            if args.stage == "anchor":
                break
            continue
        values = tensors((x, y, xs, ys), args.device)
        x, y, xs, ys = values
        fields, sources, scores = [], {}, {}
        for arm in ("b0", "b1"):
            field, path, expected = baseline(args, cfg, case, arm, folder, values, profile, models)
            fields.append(field)
            sources[arm] = {"used": path, "reference": expected}
            scores[arm] = {"REP": measure(field, case, *values, profile)}
        a, b = fields
        geometry = transition_geometry(xs, ys, a, b) if args.split == "discovery" else None
        edits = {}
        for name, field in candidates(x, xs, ys, a, b, names):
            change = (field - b).norm(dim=1)
            edits[name] = {
                "sum_norm_vox": float(change.sum()),
                "fraction_changed": float((change > 1e-6).float().mean()),
            }
            dest = folder / name
            rows, proof = certified_scores(field, case, 0, xs, ys, dest, profile, "IXI", repair_fn=repair)
            if not proof["global_homeomorphism"] or proof["errors"]:
                raise ValueError(f"Uncertified field at {dest}")
            rep = load_flow_npz(dest / "REP.npz").to(args.device)
            scores[name] = {
                mode: measure(v, case, *values, profile, row=rows[mode]) for mode, v in (("FF", field), ("REP", rep))
            }
            if args.stage == "anchor":
                old = read(Path(cfg["bw"]) / "fields" / f"stable{args.seed}" / case / name / "report.json")
                if (
                    old["global_REP"]["sha256"] != proof["global_REP"]["sha256"]
                    or old["field_sha256"]["FF"] != proof["field_sha256"]["FF"]
                ):
                    raise ValueError(f"BW replay differs: {case}/{name}")
            if args.split == "discovery":
                atomic_write_json(
                    dest / "transitions.json",
                    {mode: transition_bins(geometry, xs, v) for mode, v in (("FF", field), ("REP", rep))},
                )
        atomic_write_json(
            result,
            {"scores": scores, "sources": sources, "edits": edits, "elapsed_seconds": time.monotonic() - started},
        )
        print(f"[BOUNDARY] {args.split} s{args.seed} {case} {time.monotonic() - started:.1f}s", flush=True)
        if args.stage == "anchor":
            break
        processed += 1
        elapsed += time.monotonic() - started
        if processed == 1:
            print(
                f"[PROFILE] {remaining} pending directions on this shard; "
                f"estimated remaining {(remaining - 1) * elapsed / 3600:.2f} h from first case",
                flush=True,
            )


def summarize(args, split):
    summary = {}
    for seed in (0, 1):
        cases = case_names(args, split)
        docs = [read(args.out / "evaluate" / split / f"s{seed}" / case / "case.json")["scores"] for case in cases]
        means = {
            name: {mode: group_mean([d[name][mode] for d in docs])["means"] for mode in modes}
            for name, modes in docs[0].items()
        }
        a, b = [means[name]["REP"] for name in ("b0", "b1")]
        gains = b["deep_gray"] - a["deep_gray"]
        passed = {}
        for name, modes in means.items():
            c = modes["REP"]
            passed[name] = (
                gains > 0
                and c["deep_gray"] - a["deep_gray"] >= 0.8 * gains
                and c["dice_mean"] >= b["dice_mean"] - 0.001
                and all(c[k] >= a[k] - 0.001 for k in ("dice_lbl_2", "dice_lbl_22"))
            )
        summary[str(seed)] = {
            "means": means,
            "passed": passed,
            "macro_gain_at_least_005": {
                name: modes["REP"]["dice_mean"] - a["dice_mean"] >= 0.005 for name, modes in means.items()
            },
        }
    return summary


def discovery_transitions(args):
    # Each discovery pair has both directions. Mean counts give each pair equal weight.
    cases = case_names(args, "discovery")
    totals = {}
    for seed in (0, 1):
        for case in cases:
            directory = args.out / "evaluate" / "discovery" / f"s{seed}" / case
            for name in ("fixed_only", "two_sided", "oracle", "t1", "location", "constant"):
                doc = read(directory / name / "transitions.json")
                for mode, rois in doc.items():
                    for roi, events in rois.items():
                        for event, counts in events.items():
                            key = f"s{seed}/{name}/{mode}/{roi}/{event}"
                            if key not in totals:
                                totals[key] = np.zeros(36, dtype=np.int64)
                            totals[key] += counts
    return {key: (value / len(cases)).tolist() for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "anchor", "evaluate", "decision", "summary"))
    for name in ("out", "source", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", default="IXI", choices=("discovery", "selection", "sealed", "IXI"))
    for name, default in (("seed", 0), ("lane", 0), ("lanes", 1)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    args.external_manifest = args.oasis_pairs = args.oasis_root = None
    if args.stage == "prepare":
        prepare(args)
    elif args.stage in ("anchor", "evaluate"):
        args.device = torch.device("cuda")
        configure_precision("bf16", args.device)
        evaluate(args)
    elif args.stage == "decision":
        summary = summarize(args, "selection")
        follow = []
        if all(d["passed"]["t1"] for d in summary.values()):
            follow.extend(("t1", "location", "constant"))
        if all(d["passed"]["oracle"] for d in summary.values()):
            follow.extend(("oracle", "two_sided"))
        atomic_write_text(args.out / "followup.txt", " ".join(follow))
        atomic_write_json(args.out / "decision.json", {"selection": summary, "followup": follow})
    else:
        report = read(args.out / "decision.json")
        report["discovery"] = summarize(args, "discovery")
        if report["followup"]:
            for split in ("sealed", "IXI"):
                report[split] = summarize(args, split)
        atomic_write_json(args.out / "discovery_transitions.json", discovery_transitions(args))
        report["transition_bins"] = {
            "mean_counts_per_direction": "discovery_transitions.json",
            "order": ["moving cortex distance at B0", "absolute normal cosine", "B1-B0 magnitude"],
            "voxel_distance_upper": [1, 4],
            "cosine_lower": [0.33, 0.67],
            "angle_index_3": "ambiguous normal or zero displacement",
            "voxel_magnitude_upper": [0.5, 1],
            "path": "evaluate/discovery/s<seed>/<moving>__<fixed>/<variant>/transitions.json",
        }
        atomic_write_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
