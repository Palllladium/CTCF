"""Test whether a second training contrast resolves local T1 ambiguity on paired IXI."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from types import SimpleNamespace

import numpy as np
import torch

from datasets.IXI import IXIPairedDataset, read_ixi_manifest
from experiments.contrast_readout import (
    CORTEX,
    DEEP_GRAY,
    base_flow,
    case_names,
    certified_scores,
    checked,
    data,
    freeze,
    group_mean,
    load_base,
    read,
    tensors,
)
from experiments.contrast_t2_signal import full_window_mask, shuffled_windows, t2_windows, weighted_ncc
from experiments.contrasts import training_args
from experiments.core.data_loaders import ixi_paired_loaders
from experiments.core.distributed import restored_state_digest
from experiments.core.train_logging import _read_metrics
from experiments.core.field_scoring import warp_labels
from experiments.core.precision import configure_precision
from experiments.core.train_runtime import run_train
from experiments.train_CTCF import Runner
from tools.analysis.run_artifacts import atomic_write_json, atomic_write_text, sha256_file
from utils import setup_device
from utils.field import _warp, legacy_sampling_displacement

ARMS = ("selective", "global", "shuffled")
REGIONS = {"deep": DEEP_GRAY, "putamen": (9, 29), "cortex_2": (2,), "cortex_22": (22,)}
EPOCHS = 10
MIN_ADVANTAGE = 0.0005


def prepare(args):
    source = read(args.source / "inputs.json")
    checked(args.source / "splits.json", source["splits_sha256"])
    checked(args.checkpoint, source["parent_sha256"])
    original = Path(source["source"]) / "inputs.json"
    original_inputs = read(checked(original, source["original_inputs_sha256"]))
    checked(args.manifest, original_inputs["files"][original_inputs["manifest"]])
    keys = [f"{arm}_s{seed}" for seed in (0, 1) for arm in ("b0", "b1")]
    weights = {key: checked(source["weights"][key], source["sha256"][key]) for key in keys}
    splits = read(args.source / "splits.json")
    manifest = read_ixi_manifest(args.manifest, verify_bytes=not (args.out / "inputs.json").exists())
    known = {row["id"] for row in manifest["training"]}
    discovery, selection = (set(splits["subjects"][name]) for name in ("discovery", "selection"))
    if discovery & selection or not (discovery | selection) <= known:
        raise ValueError("T2 pilot requires the disjoint BF discovery/selection Train cohorts")
    for split, allowed in (("discovery", discovery), ("selection", selection)):
        pairs = list(map(tuple, splits["pairs"][split]))
        if (
            not pairs
            or len(pairs) != len(set(pairs))
            or any(a == b or not {a, b} <= allowed or (b, a) not in pairs for a, b in pairs)
        ):
            raise ValueError(f"Unexpected directed pairs in {split}")
    freeze(args.out / "splits.json", splits)
    if set(args.preview_pairs) - set(case_names(args, "discovery")):
        raise ValueError("Previews must use the frozen discovery directions")
    references = {}
    for seed in (0, 1):
        for arm in ("b0", "b1"):
            rows = []
            for name in case_names(args, "selection"):
                path = args.source / f"spatial/selection/s{seed}/{name}"
                doc, proof = read(path / "report.json"), read(path / arm / "report.json")
                row = doc["scores"][arm]["REP"]
                if (
                    not doc["complete"]
                    or doc["case_id"] != name
                    or row["case_id"] != name
                    or row["identity_used"]
                    or not proof["global_homeomorphism"]
                    or proof["errors"]
                    or proof["recovery"]["fallback"]
                ):
                    raise ValueError(f"Invalid BF reference: {arm}/{name}")
                rows.append(row)
            references[f"{arm}_s{seed}"] = group_mean(rows)["means"]
    freeze(args.out / "references.json", references)
    freeze(
        args.out / "inputs.json",
        {
            "source": str(args.source.resolve()),
            "source_inputs_sha256": sha256_file(args.source / "inputs.json"),
            "manifest_sha256": sha256_file(args.manifest),
            "weights": weights,
            "initial": source["initial"],
            "parent_sha256": source["parent_sha256"],
            "preview_pairs": args.preview_pairs,
        },
    )


def options(args, coefficient):
    config = training_args(SimpleNamespace(manifest=args.manifest, checkpoint=args.checkpoint, precision="bf16"), "b1")
    config.exp, config.seed, config.max_epoch = args.exp, args.seed, EPOCHS
    config.w_reg, config.ncc_mode, config.num_workers = 1, "stable", 8
    config.ixi_t1_weight, config.ixi_t2_weight = 0.5, coefficient
    config.t2_pilot_arm = args.arm
    return config


class SelectiveRunner(Runner):
    def contrast_terms(self, x, y, def_xy, def_yx, flow_xy, flow_yx, t2):
        if self.args.t2_pilot_arm == "global":
            return super().contrast_terms(x, y, def_xy, def_yx, flow_xy, flow_yx, t2)
        a, b = t2
        directions = (
            (def_xy[:, :1].float(), y[:, :1], a, b, flow_xy),
            (def_yx[:, :1].float(), x[:, :1], b, a, flow_yx),
        )
        terms = []
        for warped_t1, fixed_t1, moving_t2, fixed_t2, flow in directions:
            warped_t2 = self.ctx.reg_model((moving_t2, flow.float()))
            mask, support, edge = t2_windows(warped_t1, fixed_t1, warped_t2, fixed_t2)
            if self.args.t2_pilot_arm == "shuffled":
                magnitude = legacy_sampling_displacement(flow.detach().float()).norm(dim=1, keepdim=True)
                mask = shuffled_windows(mask, support, edge, magnitude, 0)
            terms.append((self.ctx.ncc(warped_t1, fixed_t1), weighted_ncc(self.ctx.ncc, warped_t2, fixed_t2, mask)))
        return tuple(0.5 * (a + b) for a, b in zip(*terms, strict=True))


def train_matched(args, inputs, config, runner_class, recipe_digest):
    directory = args.out / f"fits/{args.arm}_s{args.seed}"
    checkpoint = Path("results") / args.exp / "ckpt/last.pth"
    recipe = directory / "recipe.json"
    journal = Path("logs") / args.exp / "metrics.csv"
    if (checkpoint.exists() or journal.exists()) and not recipe.exists():
        raise ValueError("Training artifacts exist without their T2 pilot recipe")
    freeze(recipe, {"arguments": json.loads(json.dumps(vars(config))), "calibration_sha256": recipe_digest})
    if checkpoint.exists():
        config.init_ckpt, config.resume = "", str(checkpoint)
    elif journal.exists():
        # The epoch journal is committed before best.pth and last.pth.
        rows = _read_metrics(journal, args.exp, config.ds.upper())
        if rows:
            if len(rows) != 1 or rows[0]["epoch"] != "0":
                raise ValueError(f"Missing last.pth for a multi-epoch training history: {journal}")
            suffix = f"before_first_checkpoint_{time_ns()}"
            best = checkpoint.with_name("best.pth")
            if best.exists():
                best.rename(best.with_name(f"best_{suffix}.pth"))
            journal.rename(journal.with_name(f"metrics_{suffix}.csv"))
    runner = runner_class(config, args.device)
    if (
        not config.resume
        and restored_state_digest(runner.model, runner.optimizer, args.device)["model"]
        != inputs["initial"][f"b1_s{args.seed}"]
    ):
        raise ValueError("Initial weights differ from the matched B1 training")
    run_train(config, runner, build_loaders=ixi_paired_loaders)
    with journal.open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    if (
        [int(row["epoch"]) for row in history] != list(range(EPOCHS))
        or any(int(row["train_iterations"]) != config.max_train_iters for row in history)
        or torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"] + 1 != EPOCHS
    ):
        raise ValueError("T2 pilot did not complete the full matched update budget")
    return checkpoint, runner


def fit(args):
    inputs = read(args.out / "inputs.json")
    calibration = args.out / "calibration.json"
    config = options(args, read(calibration)["coefficients"][args.arm])
    checkpoint, runner = train_matched(args, inputs, config, SelectiveRunner, sha256_file(calibration))
    directory = args.out / f"fits/{args.arm}_s{args.seed}"
    probes = probe_pairs(args, runner)
    totals = np.sum([row["norms2"] for row in probes.values()], axis=0)
    if not np.isfinite(totals).all():
        raise FloatingPointError("Nonfinite field gradients after T2 training")
    norms = {arm: math.sqrt(value / len(probes)) for arm, value in zip(ARMS, totals, strict=True)}
    weighted_norm = config.ixi_t2_weight * norms[args.arm]
    atomic_write_json(
        directory / "report.json",
        {
            "checkpoint": str(checkpoint),
            "sha256": sha256_file(checkpoint),
            "updates": EPOCHS * config.max_train_iters,
            "coefficient": config.ixi_t2_weight,
            "last10_t2_field_gradient_rms": weighted_norm,
            "last10_unweighted_field_gradient_rms": norms,
            "probes": probes,
        },
    )


def count_events(first, second, truth, masks):
    counts = {}
    for name, labels in REGIONS.items():
        totals = first.new_zeros(len(masks), 3)
        for label in labels:
            a, b, t = (item == label for item in (first, second, truth))
            region, improved, harmed = a | b | t, (a != t) & (b == t), (a == t) & (b != t)
            totals += torch.stack(
                [torch.stack([(criterion & mask).sum() for criterion in (region, improved, harmed)]) for mask in masks]
            )
        counts[name] = totals.tolist()
    return counts


def preview(path, fixed_t1, fixed_t2, warped_t1, warped_t2, labels, mask):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    putamen = (labels == 9) | (labels == 29)
    section = int(putamen[0, 0].sum((1, 2)).argmax())
    fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
    for ax, image, title in zip(
        axes,
        (fixed_t1, fixed_t2, warped_t1, warped_t2),
        ("Fixed T1", "Fixed T2", "B0-warped T1", "B0-warped T2"),
        strict=True,
    ):
        ax.imshow(image[0, 0, section].cpu(), cmap="gray", vmin=0, vmax=1)
        for volume, color in ((putamen, "cyan"), (mask, "orange")):
            plane = volume[0, 0, section].cpu().numpy()
            if plane.any() and not plane.all():
                ax.contour(plane, levels=[0.5], colors=[color], linewidths=0.5)
        ax.set_title(title)
        ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


@torch.no_grad()
def diagnose(args):
    inputs = read(args.out / "inputs.json")
    manifest = read_ixi_manifest(args.manifest)
    models = [
        load_base(inputs["weights"][f"{arm}_s{args.seed}"], manifest["shape"], args.device) for arm in ("b0", "b1")
    ]
    indices = {row["id"]: i for i, row in enumerate(manifest["training"])}
    dataset = IXIPairedDataset(manifest, "b1", label_ids=indices)
    for case in case_names(args, "discovery")[args.lane :: args.lanes]:
        path = args.out / f"diagnosis/s{args.seed}/{case}.json"
        if path.exists():
            continue
        x, y, a, b, xs, ys = tensors(dataset[tuple(indices[name] for name in case.split("__"))][:6], args.device)
        first, second = [base_flow(model, x, y) for model in models]
        if not (torch.isfinite(first).all() & torch.isfinite(second).all()):
            raise FloatingPointError(f"Nonfinite baseline field: {case}")
        warped_t1, warped_t2 = _warp(x[:, :1], first), _warp(a, first)
        mask, support, edge = t2_windows(warped_t1, y[:, :1], warped_t2, b)
        shuffled = shuffled_windows(mask, support, edge, (second - first).norm(dim=1, keepdim=True), args.seed)
        masks = [full_window_mask(m, first.shape[2:]) for m in (mask, shuffled, support)]
        labels = [warp_labels(xs, v, "canonical").long() for v in (first, second)]
        if args.seed == 0 and case in inputs["preview_pairs"]:
            preview(args.out / f"previews/{case}.png", y[:, :1], b, warped_t1, warped_t2, ys, masks[0])
        atomic_write_json(
            path,
            {
                "counts": count_events(*labels, ys, masks),
                "selected_windows": int(mask.sum()),
                "eligible_windows": int(support.sum()),
                "all_windows": mask.numel(),
            },
        )


def gradient_probe(runner, x, y, a, b):
    with torch.no_grad():
        native = runner._forward_flow(x, y)
    native = native.detach().requires_grad_()
    warp, ncc = runner.ctx.reg_model, runner.ctx.ncc
    warped_t1, warped_t2 = warp((x[:, :1], native.detach())), warp((a, native))
    mask, support, edge = t2_windows(warped_t1, y[:, :1], warped_t2, b)
    magnitude = legacy_sampling_displacement(native.detach()).norm(dim=1, keepdim=True)
    shuffled = shuffled_windows(mask, support, edge, magnitude, 0)
    objective = ncc.local_map(warped_t2, b)
    masks = (mask, None, shuffled)
    gradients = []
    for i, weight in enumerate(masks):
        weighted = objective if weight is None else objective * full_window_mask(weight, objective.shape[2:])
        grad = torch.autograd.grad(-weighted.mean(), native, retain_graph=i < len(masks) - 1)[0]
        gradients.append(grad.norm(dim=1))
    norms2 = [float(g.square().sum()) for g in gradients]
    tv = 0.0
    if all(value > 0 for value in norms2[:2]):
        g, ref = gradients[:2]
        tv = float((g / g.sum() - ref / ref.sum()).abs().sum() * 0.5)
    return {"norms2": norms2, "gradient_tv": tv, "coverage": int(mask.sum()) / max(1, int(support.sum()))}


def probe_pairs(args, runner):
    manifest = read_ixi_manifest(args.manifest)
    dataset = IXIPairedDataset(manifest, "b1")
    indices = {row["id"]: i for i, row in enumerate(dataset.rows)}
    runner.model.eval()
    runner._val_alpha_l1 = runner._val_alpha_l3 = 1.0
    pairs = read(args.out / "splits.json")["pairs"]["discovery"]
    pairs = sorted({tuple(sorted(pair)) for pair in pairs})[:12]
    probes = {}
    for first, second in pairs:
        for a, b in ((first, second), (second, first)):
            probes[f"{a}__{b}"] = gradient_probe(runner, *tensors(dataset[indices[a], indices[b]], args.device))
    return probes


def calibrate(args):
    path = args.out / "calibration.json"
    if path.exists():
        return
    runner = Runner(options(args, 0.5), args.device)
    initial = restored_state_digest(runner.model, runner.optimizer, args.device)["model"]
    if initial != read(args.out / "inputs.json")["initial"]["b1_s0"]:
        raise ValueError("Dose probe does not start at the common B1 initialization")
    probes = probe_pairs(args, runner)
    totals = np.sum([row["norms2"] for row in probes.values()], axis=0)
    coefficients = {
        name: float(0.5 * math.sqrt(totals[0] / v))
        for name, v in zip(ARMS, totals, strict=True)
        if v > 0 and totals[0] > 0
    }
    if not np.isfinite(totals).all():
        raise FloatingPointError("Nonfinite field gradients during T2 calibration")
    atomic_write_json(path, {"coefficients": coefficients, "probes": probes})


def premise(args):
    calibration = read(args.out / "calibration.json")
    probes = list(calibration["probes"].values())
    gradient_pass = (
        set(calibration["coefficients"]) == set(ARMS)
        and 0 < calibration["coefficients"]["global"] < 0.5
        and np.median([row["coverage"] for row in probes]) >= 0.03
        and np.median([row["gradient_tv"] for row in probes]) >= 0.10
    )
    evidence = {}
    names = case_names(args, "discovery")
    for seed in (0, 1):
        records = {name: read(args.out / f"diagnosis/s{seed}/{name}.json") for name in names}
        scores = {}
        for region in REGIONS:
            paired = []
            for name, row in records.items():
                a, b = name.split("__")
                if a > b:
                    continue
                counts = np.array(row["counts"][region]) + np.array(records[f"{b}__{a}"]["counts"][region])
                paired.append(counts)
            rows = np.array(paired)
            # Compare event capture at fixed map size, using the full eligible ROI as a common denominator.
            valid = rows[:, 2, 0] > 0
            rates = rows[valid, :2, 1:] / rows[valid, 2:3, 0:1]
            gaps = rates[:, 0] - rates[:, 1]
            scores[region] = {
                "eligible_pairs": len(gaps),
                "improved_gap": float(gaps[:, 0].mean()) if len(gaps) else None,
                "harm_gap": float(gaps[:, 1].mean()) if len(gaps) else None,
                "positive_repair_pairs": int((gaps[:, 0] > 0).sum()),
                "negative_repair_pairs": int((gaps[:, 0] < 0).sum()),
            }
            # Capture per eligible ROI includes anatomical targeting. Also report event
            # frequency conditional on the ROI actually reached by each map, on paired support.
            both_hit = (rows[:, :2, 0] > 0).all(axis=1)
            rates_in_map = rows[both_hit, :2, 1:] / rows[both_hit, :2, 0:1]
            scores[region]["pairs_with_both_maps"] = int(both_hit.sum())
            for index, arm in enumerate(("selective", "shuffled")):
                scores[region][arm] = {
                    "roi_coverage": float(np.mean(rows[valid, index, 0] / rows[valid, 2, 0])) if valid.any() else None,
                    "improved_in_map": float(rates_in_map[:, index, 0].mean()) if both_hit.any() else None,
                    "harmed_in_map": float(rates_in_map[:, index, 1].mean()) if both_hit.any() else None,
                }
        evidence[str(seed)] = {
            "regions": scores,
            "median_eligible_coverage": float(
                np.median([r["selected_windows"] / max(1, r["eligible_windows"]) for r in records.values()])
            ),
            "median_volume_coverage": float(
                np.median([r["selected_windows"] / r["all_windows"] for r in records.values()])
            ),
        }
    passed = bool(
        gradient_pass
        and all(
            r["deep"]["eligible_pairs"]
            and r["deep"]["improved_gap"] > 0
            and r["deep"]["positive_repair_pairs"] > r["deep"]["negative_repair_pairs"]
            and all(r[name]["eligible_pairs"] and r[name]["harm_gap"] <= 0.002 for name in ("cortex_2", "cortex_22"))
            for r in (row["regions"] for row in evidence.values())
        )
    )
    atomic_write_json(
        args.out / "premise.json", {"run_training": passed, "gradient_pass": bool(gradient_pass), "by_seed": evidence}
    )
    atomic_write_text(args.out / "run_training.txt", "yes\n" if passed else "no\n")


@torch.no_grad()
def evaluate(args):
    items, profile = data(args, "selection", lane=args.lane, lanes=args.lanes)
    fit = read(args.out / f"fits/{args.arm}_s{args.seed}/report.json")
    checkpoint = checked(fit["checkpoint"], fit["sha256"])
    model = None
    for x, y, xs, ys, name in items:
        path = args.out / f"scores/{args.arm}_s{args.seed}/{name}.json"
        if path.exists() and read(path)["complete"]:
            continue
        x, y, xs, ys = tensors((x, y, xs, ys), args.device)
        if model is None:
            model = load_base(checkpoint, x.shape[2:], args.device)
        with TemporaryDirectory(dir=args.out, prefix="t2_field_") as temporary:
            scores, proof = certified_scores(base_flow(model, x, y), name, 0, xs, ys, Path(temporary), profile, "IXI")
        complete = bool(
            proof["global_homeomorphism"]
            and not proof["errors"]
            and not proof["recovery"]["fallback"]
            and not scores["REP"]["identity_used"]
        )
        atomic_write_json(path, {"scores": scores, "certificate": proof, "complete": complete})
        if not complete:
            raise RuntimeError(f"No accepted REP output for {name}")
        print(f"[T2 pilot] {args.arm} seed {args.seed}: {name}", flush=True)


def decision(args):
    references = read(args.out / "references.json")
    means = {arm: references[f"{arm}_s{args.seed}"] for arm in ("b0", "b1")}
    criteria = {}
    cases = case_names(args, "selection")
    for arm in ARMS:
        scores = []
        for name in cases:
            doc = read(args.out / f"scores/{arm}_s{args.seed}/{name}.json")
            row = doc["scores"]["REP"]
            if not doc["complete"] or row["case_id"] != name:
                raise ValueError(f"Invalid selection readout: {arm}/{name}")
            scores.append(row)
        means[arm] = group_mean(scores)["means"]
    base, full, selected = (means[name] for name in ("b0", "b1", "selective"))
    deep = full["deep_gray"] - base["deep_gray"]
    criteria.update(
        cortex=all(selected[f"dice_lbl_{label}"] >= base[f"dice_lbl_{label}"] - 0.001 for label in CORTEX),
        deep=deep > 0 and selected["deep_gray"] - base["deep_gray"] >= 0.8 * deep,
        macro=selected["dice_mean"] >= full["dice_mean"] - 0.001,
        matched_advantage=all(
            selected["dice_mean"] >= means[arm]["dice_mean"] + MIN_ADVANTAGE for arm in ("global", "shuffled")
        ),
    )
    passed = all(criteria.values())
    atomic_write_json(
        args.out / f"decision_s{args.seed}.json", {"passed": passed, "criteria": criteria, "means": means}
    )
    if args.seed == 0:
        atomic_write_text(args.out / "run_seed1.txt", "yes\n" if passed else "no\n")


def summary(args):
    result = {"premise": read(args.out / "premise.json"), "selection": {}}
    if result["premise"]["run_training"]:
        first = read(args.out / "decision_s0.json")
        result["selection"]["0"] = first
        if first["passed"]:
            result["selection"]["1"] = read(args.out / "decision_s1.json")
    result["replicated"] = len(result["selection"]) == 2 and all(row["passed"] for row in result["selection"].values())
    atomic_write_json(args.out / "report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {f.__name__: f for f in (prepare, diagnose, calibrate, premise, fit, evaluate, decision, summary)}
    parser.add_argument("stage", choices=stages)
    for name in ("out", "manifest", "checkpoint", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--arm", choices=ARMS, default="selective")
    parser.add_argument("--exp", default="")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--preview-pairs", nargs="*", default=[])
    args = parser.parse_args()
    if args.stage in ("diagnose", "calibrate", "fit", "evaluate"):
        args.device = setup_device(seed=args.seed)
        configure_precision("bf16", args.device)
    if args.stage == "fit" and not args.exp:
        parser.error("fit requires --exp")
    stages[args.stage](args)


if __name__ == "__main__":
    main()
