"""Factorial readout of Train-only T2 and anatomical supervision."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from datasets.IXI import read_ixi_manifest
from datasets.LPBA40 import read_lpba_manifest
from experiments.contrast_readout import (
    base_flow,
    case_names,
    checked,
    comparison,
    data,
    field_rows,
    freeze,
    group_mean,
    load_base,
    read,
    tensors,
)
from experiments.core.field_scoring import load_saved_scores
from experiments.core.precision import configure_precision
from tools.analysis.run_artifacts import atomic_write_json, atomic_write_text, sha256_file

NEW = ("dice_b0_s0", "dice_b0_s1", "dice_b1_s1")
HYBRIDS = ("su_010", "su_101")
SPLITS = ("sealed", "IXI", "LPBA", "OASIS")


def prepare(args):
    source = args.source
    inputs = read(source / "inputs.json")
    calibration = read(source / "supervision/calibration.json")
    supervised = read(source / "supervision/report.json")
    splits = read(source / "splits.json")
    split_sha = sha256_file(source / "splits.json")
    root_sha = sha256_file(source / "inputs.json")
    checked(args.manifest, inputs["files"][inputs["manifest"]])
    checked(args.external_manifest, inputs["files"][inputs["external_manifest"]])
    checked(args.checkpoint, inputs["files"][inputs["parent"]])
    checked(args.oasis_pairs, inputs["files"][args.oasis_pairs.as_posix()])
    split_path = "datasets/splits/oasis_subject_disjoint_v2/split_manifest.json"
    checked(split_path, inputs["files"][split_path])
    manifest = read_ixi_manifest(args.manifest, verify_bytes=True)
    read_lpba_manifest(args.external_manifest, verify_bytes=True)
    ids = splits["subjects"]["discovery"]
    cohort = [name for group in splits["subjects"].values() for name in group]
    if (
        list(map(len, (ids, splits["subjects"]["selection"], splits["subjects"]["sealed"]))) != [237, 80, 80]
        or sorted(cohort) != sorted(row["id"] for row in manifest["training"])
        or (source / "discovery_ids.txt").read_text().splitlines() != ids
    ):
        raise ValueError("The frozen BW subjects or label permissions differ")
    if (
        calibration["splits_sha256"] != split_sha
        or calibration["parent_sha256"] != inputs["files"][inputs["parent"]]
        or calibration["coefficient"] != supervised["coefficient"]
        or supervised["updates"] != 3990
        or supervised["initial_model_sha256"] != inputs["initial"]["b1_s0"]
        or calibration["initial_model_sha256"] != supervised["initial_model_sha256"]
    ):
        raise ValueError("Anatomical control is not bound to the frozen cohort and parent")
    weights = {name: checked(path, inputs["files"][path]) for name, path in inputs["weights"].items()}
    weights["supervised_s0"] = checked(supervised["checkpoint"], supervised["checkpoint_sha256"])
    for name in HYBRIDS:
        binding = read(source / "readouts/discovery" / name / "inputs.json")
        if binding["root_inputs_sha256"] != root_sha or binding["splits_sha256"] != split_sha:
            raise ValueError(f"Hybrid belongs to a different BW cohort: {name}")
        weights[name] = checked(source / "weights" / f"{name}.pth", binding["checkpoint_sha256"])
    freeze(args.out / "splits.json", splits)
    checked(args.out / "splits.json", split_sha)
    atomic_write_text(args.out / "discovery_ids.txt", "\n".join(ids) + "\n")
    freeze(args.out / "calibration.json", calibration)
    digests = {name: sha256_file(Path(path)) for name, path in weights.items()}
    baseline_rows = reference_rows(args, inputs, digests, split_sha, root_sha)
    freeze(args.out / "references.json", baseline_rows)
    freeze(
        args.out / "inputs.json",
        {
            "initial": inputs["initial"],
            "weights": weights,
            "sha256": digests,
            "source": str(source),
            "original_inputs_sha256": root_sha,
            "splits_sha256": split_sha,
            "calibration_sha256": sha256_file(args.out / "calibration.json"),
            "parent_sha256": calibration["parent_sha256"],
        },
    )
    validate_completed_shards(args)


def validate_completed_shards(args):
    for split in ("sealed", "IXI", "selection"):
        pairs = case_names(args, split)
        spatial = split == "selection"
        for model in ("0", "1") if spatial else (*NEW, *HYBRIDS):
            for lane in range(8):
                stage = "spatial" if spatial else "endpoint"
                status = args.out / "exit_codes" / f"{stage}_{split}_{model}_{lane}.txt"
                if not status.is_file() or status.read_text().strip() != "0":
                    continue
                for case in pairs[lane::8]:
                    if spatial:
                        root = args.out / "spatial" / split / f"s{model}" / case
                        marker = root / "report.json"
                        folders = [root / k for k in ("b0", "b1", "t1_gate", "t1_constant", "t2_gate", "t2_constant")]
                    else:
                        root = args.out / "readouts" / split / model / "pairs" / case
                        marker, folders = root / "readout.json", [root]
                    try:
                        if not read(marker)["complete"]:
                            raise ValueError("Incomplete case")
                        for folder in folders:
                            _, proof = load_saved_scores(folder)
                            if (
                                set(proof["field_sha256"]) != {"FF", "REP"}
                                or not proof["global_homeomorphism"]
                                or proof["errors"]
                            ):
                                raise ValueError("Incomplete certificate")
                    except (FileNotFoundError, KeyError, ValueError) as error:
                        print(f"Recompute {stage}/{split}/{model}/{case}: {error}", flush=True)
                        marker.unlink(missing_ok=True)
                        status.unlink(missing_ok=True)


def reference_rows(args, inputs, digests, split_sha, root_sha):
    baseline_rows = {}
    for split in SPLITS:
        names = case_names(args, split)
        exact = split in ("sealed", "IXI")
        for name in (*inputs["weights"], "supervised_s0"):
            folder = args.source / "readouts" / split / name
            binding = read(folder / "inputs.json")
            if (
                binding["checkpoint_sha256"] != digests[name]
                or binding["splits_sha256"] != split_sha
                or binding["root_inputs_sha256"] != root_sha
                or binding["exact"] != exact
            ):
                raise ValueError(f"Reference readouts differ: {folder}")
            rows = {}
            for case in names:
                doc = read(folder / "pairs" / case / "readout.json")
                if (
                    not doc["complete"]
                    or doc["rows"]["FF"]["case_id"] != case
                    or (
                        exact
                        and (
                            not doc["certificate"]["global_homeomorphism"]
                            or doc["certificate"]["errors"]
                            or doc["rows"]["REP"]["case_id"] != case
                        )
                    )
                ):
                    raise ValueError(f"Incomplete BW reference: {folder}/{case}")
                rows[case] = doc["rows"]
            baseline_rows[f"{split}/{name}"] = rows
    return baseline_rows


@torch.no_grad()
def endpoint(args):
    inputs = read(args.out / "inputs.json")
    if args.model in HYBRIDS:
        checkpoint = checked(inputs["weights"][args.model], inputs["sha256"][args.model])
    else:
        record = read(args.out / "fits" / args.model.removeprefix("dice_") / "report.json")
        checkpoint = checked(record["checkpoint"], record["checkpoint_sha256"])
    folder = args.out / "readouts" / args.split / args.model
    freeze(
        folder / "inputs.json",
        {
            "checkpoint_sha256": sha256_file(Path(checkpoint)),
            "root_inputs_sha256": sha256_file(args.out / "inputs.json"),
        },
    )
    items, profile = data(args, args.split, lane=args.lane, lanes=args.lanes)
    exact = args.split in ("sealed", "IXI")
    model, failures = None, []
    for x, y, xs, ys, case in items:
        directory = folder / "pairs" / case
        path = directory / "readout.json"
        if path.is_file() and read(path)["complete"]:
            if exact:
                load_saved_scores(directory)
            continue
        x, y, xs, ys = tensors((x, y, xs, ys), args.device)
        if model is None:
            model = load_base(checkpoint, x.shape[2:], args.device)
        doc = field_rows(base_flow(model, x, y), case, x, y, xs, ys, profile, directory, exact)
        if not exact:
            atomic_write_json(path, doc)
        if not doc["complete"]:
            failures.append(case)
    if failures:
        raise RuntimeError(f"Certification failed, raw rows retained: {failures}")


def summary(args):
    reference = read(args.out / "references.json")
    output = {}
    reports = {name: read(args.out / "fits" / name.removeprefix("dice_") / "report.json") for name in NEW}
    for key in ("pair_order_sha256", "labelled_updates_full_recipe", "coefficient", "initial_model_sha256"):
        if reports["dice_b0_s1"][key] != reports["dice_b1_s1"][key]:
            raise ValueError(f"Seed 1 supervision differs between the two arms: {key}")
    if (
        reports["dice_b0_s0"]["labelled_updates_full_recipe"]
        != read(args.source / "supervision/report.json")["labelled_updates_full_recipe"]
    ):
        raise ValueError("Seed 0 label exposure differs from the original S")
    for split in SPLITS:
        cases = case_names(args, split)
        models = {name.split("/")[1]: rows for name, rows in reference.items() if name.startswith(split + "/")}
        for name in (*NEW, *HYBRIDS):
            models[name] = {}
            for case in cases:
                doc = read(args.out / "readouts" / split / name / "pairs" / case / "readout.json")
                if not doc["complete"] or any(row["case_id"] != case for row in doc["rows"].values()):
                    raise ValueError(f"Incomplete {split}/{name}/{case}")
                models[name][case] = doc["rows"]
        for mode in ("FF", "REP") if split in ("IXI", "sealed") else ("FF",):
            rows = {name: [values[case][mode] for case in cases] for name, values in models.items()}
            metrics = ("dice_mean", "cortex", "deep_gray") if split in ("sealed", "IXI") else ("dice_mean",)
            means = {
                name: group_mean(table, regions=None if split in ("IXI", "sealed") else {})
                for name, table in rows.items()
            }
            contrasts = {}
            for seed in (0, 1):
                a, b, c, d = (
                    f"b0_s{seed}",
                    f"b1_s{seed}",
                    f"dice_b0_s{seed}",
                    ("supervised_s0" if seed == 0 else "dice_b1_s1"),
                )
                for key, left, right in (("T2", b, a), ("Dice_T1", c, a), ("Dice_T1T2", d, b), ("T2_with_Dice", d, c)):
                    contrasts[f"{key}_s{seed}"] = comparison(
                        rows[left], rows[right], "IXI" if split == "sealed" else split, certified=mode == "REP"
                    )
                contrasts[f"interaction_s{seed}"] = {
                    k: (means[d]["means"][k] - means[c]["means"][k]) - (means[b]["means"][k] - means[a]["means"][k])
                    for k in metrics
                }
            for name in HYBRIDS:
                for control in ("b1_s0", "supervised_s0"):
                    contrasts[f"{name}_vs_{control}"] = comparison(
                        rows[name], rows[control], "IXI" if split == "sealed" else split, certified=mode == "REP"
                    )
            contrasts["hybrid_nonadditivity_s0"] = {
                key: means["supervised_s0"]["means"][key]
                - means["su_010"]["means"][key]
                - means["su_101"]["means"][key]
                + means["b1_s0"]["means"][key]
                for key in metrics
            }
            block = {"models": means, "contrasts": contrasts}
            if mode == "REP":
                block["repair_minus_raw"] = {
                    name: comparison(rows[name], [table[case]["FF"] for case in cases], "IXI")
                    for name, table in models.items()
                }
            output[f"{split}/{mode}"] = block
    from experiments.contrast_spatial import spatial_summary

    atomic_write_json(
        args.out / "report.json",
        {
            "factorial": output,
            "training": reports,
            "spatial": spatial_summary(args),
            "scope": "Matched training-order seeds from one parent. Development cohorts; reciprocal directions averaged. LPBA graph pairs share subjects; no independent-pair interval.",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "endpoint", "spatial", "summary"))
    for name in ("out", "source", "manifest", "external_manifest", "checkpoint", "oasis_root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--oasis_pairs", type=Path, default=Path("datasets/splits/oasis_subject_disjoint_v2/pair_manifest.json")
    )
    parser.add_argument("--model", choices=(*NEW, *HYBRIDS))
    parser.add_argument("--split", choices=(*SPLITS, "discovery", "selection"))
    parser.add_argument("--seed", type=int, choices=(0, 1))
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.lane < args.lanes:
        parser.error("Require 0 <= lane < lanes")
    if args.stage == "endpoint" and (args.model is None or args.split not in SPLITS):
        parser.error("endpoint needs a model and evaluation split")
    if args.stage == "spatial" and (args.seed is None or args.split not in ("discovery", "selection")):
        parser.error("spatial needs a seed and discovery or selection")
    if args.stage in ("endpoint", "spatial"):
        args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        configure_precision("bf16" if args.device.type == "cuda" else "fp32", args.device)
    from experiments.contrast_spatial import spatial

    {"prepare": prepare, "endpoint": endpoint, "spatial": spatial, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    main()
