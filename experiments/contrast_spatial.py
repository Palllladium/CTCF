"""Does local image similarity locate anatomical improvements within a matched field change?"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata

from datasets.IXI import read_ixi_manifest
from experiments.contrast_readout import (
    CORTEX,
    DEEP_GRAY,
    base_flow,
    checked,
    data,
    field_rows,
    group_mean,
    load_base,
    read,
    tensors,
)
from experiments.core.field_scoring import load_saved_scores, warp_labels
from tools.analysis.run_artifacts import atomic_write_json
from utils.field import _warp
from utils.losses import stable_ncc_map


def preference(moving, fixed, first, second, support):
    before = stable_ncc_map(_warp(moving, first), fixed)
    after = stable_ncc_map(_warp(moving, second), fixed)
    delta = after - before
    if not torch.isfinite(delta).all() or not support.any():
        raise ValueError("Empty common T1 support or nonfinite similarity")
    gate = (delta > 0) & support
    fraction = gate.sum() / support.sum()
    return delta, gate, fraction


def ranking(delta, magnitude, support, first, second, fixed):
    bounds = np.quantile(magnitude[support], [0.25, 0.5, 0.75])
    strata = np.searchsorted(bounds, magnitude, side="right")
    improved = (second == fixed) & (first != fixed)
    damaged = (first == fixed) & (second != fixed)
    out = {}
    for name, labels in (("all", None), ("cortex", CORTEX), ("deep_gray", DEEP_GRAY)):
        region = support.copy()
        if labels:
            region &= np.isin(first, labels) | np.isin(second, labels) | np.isin(fixed, labels)
        concordant, comparisons = 0.0, 0
        for index in range(4):
            mask = region & (strata == index)
            a, b = delta[mask & improved], delta[mask & damaged]
            if len(a) and len(b):
                ranks = rankdata(np.concatenate((a, b)))
                concordant += float(ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2)
                comparisons += len(a) * len(b)
        out[name] = {
            "auc": concordant / comparisons if comparisons else None,
            "improved": int((region & improved).sum()),
            "damaged": int((region & damaged).sum()),
            "neutral": int((region & ~(improved | damaged)).sum()),
            "within_bin_pairs": comparisons,
        }
    return out


@torch.no_grad()
def spatial(args):
    inputs = read(args.out / "inputs.json")
    sources = read_ixi_manifest(args.manifest)["training"]
    images = {row["id"]: row for row in sources}
    items, profile = data(args, args.split, lane=args.lane, lanes=args.lanes)
    models = []
    for arm in ("b0", "b1"):
        key = f"{arm}_s{args.seed}"
        path = checked(inputs["weights"][key], inputs["sha256"][key])
        models.append(load_base(path, read(args.manifest)["shape"], args.device))
    failures = []
    for x, y, xs, ys, case in items:
        folder = args.out / "spatial" / args.split / f"s{args.seed}" / case
        path = folder / "report.json"
        if path.exists() and read(path)["complete"]:
            if args.split == "selection":
                for variant in ("b0", "b1", "t1_gate", "t1_constant", "t2_gate", "t2_constant"):
                    load_saved_scores(folder / variant)
            continue
        x, y, xs, ys = tensors((x, y, xs, ys), args.device)
        first, second = [base_flow(model, x, y) for model in models]
        support = (y > 0) & (_warp(x, first) > 0) & (_warp(x, second) > 0)
        a, b = [
            torch.from_numpy(np.load(images[name]["t2"], allow_pickle=False)).to(x)[None, None]
            for name in case.split("__")
        ]
        magnitude = (second - first).norm(dim=1, keepdim=True)

        def array(v):
            return v[0, 0].cpu().numpy()

        truth = [array(warp_labels(xs, flow, "canonical").long()) for flow in (first, second)] + [array(ys)]
        output = {"case_id": case, "scores": {}, "ranking": {}, "complete": True}
        for name, flow in (("b0", first), ("b1", second)):
            doc = field_rows(flow, case, x, y, xs, ys, profile, folder / name, args.split == "selection")
            output["scores"][name] = doc["rows"]
            output["complete"] &= doc["complete"]
        for modality, moving, fixed in (("t1", x, y), ("t2", a, b)):
            delta, gate, fraction = preference(moving, fixed, first, second, support)
            output["ranking"][modality] = ranking(array(delta), array(magnitude), array(support), *truth)
            output["ranking"][modality]["fraction"] = float(fraction)
            if args.split != "selection":
                continue
            for key, weight in (("gate", gate), ("constant", fraction * support)):
                variant = f"{modality}_{key}"
                field = first + weight * (second - first)
                doc = field_rows(field, case, x, y, xs, ys, profile, folder / variant, True)
                output["scores"][variant] = doc["rows"]
                output["complete"] &= doc["complete"]
        atomic_write_json(path, output)
        if not output["complete"]:
            failures.append(case)
    if failures:
        raise RuntimeError(f"Uncertified spatial readouts: {failures}")


def spatial_summary(args):
    groups = read(args.out / "splits.json")["pairs"]
    output = {}
    for split in ("discovery", "selection"):
        for seed in (0, 1):
            docs = [
                read(args.out / "spatial" / split / f"s{seed}" / "__".join(pair) / "report.json")
                for pair in groups[split]
            ]
            if not all(
                doc["complete"] and doc["case_id"] == "__".join(pair)
                for pair, doc in zip(groups[split], docs, strict=True)
            ):
                raise ValueError(f"Incomplete spatial readout: {split}/{seed}")
            scores = {
                f"{name}/{mode}": group_mean([doc["scores"][name][mode] for doc in docs])
                for name, modes in docs[0]["scores"].items()
                for mode in modes
            }
            auc = {}
            for modality in ("t1", "t2"):
                for group in ("all", "deep_gray", "cortex"):
                    pairs = {}
                    for doc in docs:
                        value = doc["ranking"][modality][group]["auc"]
                        if value is not None:
                            pairs.setdefault(tuple(sorted(doc["case_id"].split("__"))), []).append(value)
                    auc[f"{modality}/{group}"] = {
                        "mean": float(np.mean([np.mean(v) for v in pairs.values()])) if pairs else None,
                        "informative_pairs": len(pairs),
                    }
            criteria = {}
            if split == "selection":
                a, b = [scores[f"{name}/REP"]["means"] for name in ("b0", "b1")]
                gain = b["deep_gray"] - a["deep_gray"]
                for modality in ("t1", "t2"):
                    chosen, constant = [scores[f"{modality}_{kind}/REP"]["means"] for kind in ("gate", "constant")]
                    retained = (chosen["deep_gray"] - a["deep_gray"]) / gain if gain > 0 else None
                    criteria[modality] = {
                        "cortex_vs_b0": chosen["cortex"] - a["cortex"],
                        "macro_vs_b1": chosen["dice_mean"] - b["dice_mean"],
                        "deep_gain_retained": retained,
                        "gate_minus_constant": {
                            k: chosen[k] - constant[k] for k in ("dice_mean", "cortex", "deep_gray")
                        },
                        "joint_pass": retained is not None
                        and retained >= 0.8
                        and chosen["cortex"] >= a["cortex"] - 0.001
                        and chosen["dice_mean"] >= b["dice_mean"] - 0.001,
                    }
            output[f"{split}/s{seed}"] = {"auc": auc, "scores": scores, "criteria": criteria}
    return output
