"""Attribute paired IXI training gains to measured contrast, estimated contrast, or dose."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from scipy import ndimage, stats

from datasets.IXI import IXIPairedDataset, read_ixi_manifest
from experiments import contrast_syn_pilot as syn, contrast_t2_pilot as pilot
from experiments.contrast_readout import (
    base_flow,
    case_names,
    certified_scores,
    checked,
    data,
    freeze,
    load_base,
    read,
    tensors,
)
from experiments.contrast_syn import coverage, syn_residual
from experiments.core.field_scoring import score, warp_labels
from experiments.core.inference_metrics import metric_profile_for
from experiments.core.precision import configure_precision
from experiments.train_CTCF import Runner
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import SegNorm, pkload, setup_device
from utils.field import _warp, compose_flows
from utils.field_io import load_flow_npz
from utils.losses import NCCVxm


def prepare(args):
    old = read(args.bsyn / "inputs.json")
    bf = read(checked(args.source / "inputs.json", old["bf_inputs_sha256"]))
    checked(args.manifest, old["manifest_sha256"])
    checked(args.checkpoint, bf["parent_sha256"])
    history = read(checked(args.bw / "inputs.json", bf["original_inputs_sha256"]))
    checked(args.external_manifest, history["files"][history["external_manifest"]])
    checked(args.oasis_pairs, history["files"]["datasets/splits/oasis_subject_disjoint_v2/pair_manifest.json"])
    for arm, path in old["weights"].items():
        checked(path, bf["sha256"][f"{arm}_s0"])
    if syn.version("antspyx") != old["versions"]["antspyx"]:
        raise ValueError("Replay requires the BSYN antspyx version")
    plan = read(args.bsyn / "splits.json")
    manifest = read_ixi_manifest(args.manifest)
    if plan != syn.design(
        read(checked(args.source / "splits.json", bf["splits_sha256"])), {r["id"] for r in manifest["training"]}
    ):
        raise ValueError("BSYN Train split differs")
    freeze(args.out / "splits.json", plan)
    weights = {k + "_s0": v for k, v in old["weights"].items()}
    refs = {}
    for dataset in ("IXI", "LPBA", "OASIS"):
        names = case_names(args, dataset)
        for seed in (0, 1):
            for arm in ("b0", "b1"):
                key = f"{arm}_s{seed}"
                refs[f"{dataset}/{key}"] = {}
                for name in names:
                    doc = read(args.bw / "readouts" / dataset / key / "pairs" / name / "readout.json")
                    if not doc["complete"] or doc["rows"]["FF"]["case_id"] != name:
                        raise ValueError(f"Incomplete historical readout {dataset}/{key}/{name}")
                    refs[f"{dataset}/{key}"][name] = {mode: metrics(row, dataset) for mode, row in doc["rows"].items()}
    freeze(args.out / "references.json", refs)
    freeze(
        args.out / "inputs.json",
        {
            "weights": weights,
            "initial": bf["initial"],
            "historical": old,
            "lpba_sha256": sha256_file(args.external_manifest),
            "oasis_pairs_sha256": sha256_file(args.oasis_pairs),
            "raw_root": str(args.raw_root.resolve()),
            "oasis_root": str(args.oasis_root.resolve()),
        },
    )


def metrics(row, dataset):
    groups = dict(macro=(), putamen=(9, 29), left=(2,), right=(22,), deep=syn.DEEP_GRAY)
    if dataset == "LPBA":
        groups.update(putamen=(51, 52), left=range(1, 49, 2), right=range(2, 49, 2), deep=(49, 50, 51, 52))
    elif dataset == "OASIS":
        groups.update(putamen=(9, 28), right=(21,), deep=(7, 8, 9, 10, 26, 27, 28, 29))
    return {
        key: float(np.mean([row[f"dice_lbl_{i}"] for i in labels])) if labels else row["dice_mean"]
        for key, labels in groups.items()
    }


def predictors(args):
    subjects = read(args.out / "splits.json")["synthesis_training"]
    for fold in range(5):
        train = [s for i, s in enumerate(subjects) if fold == 4 or i % 4 != fold]
        path = args.out / f"predictor_{fold}.joblib"
        tree = syn.fit_predictor(args, train)
        joblib.dump(tree, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        atomic_write_json(path.with_suffix(".json"), {"train": train, "sha256": sha256_file(path)})


def boundary_profile(real, synth, labels, label, covered):
    mask = labels == label
    points = np.array(np.where(mask & ~ndimage.binary_erosion(mask))).T
    if not len(points):
        raise ValueError(f"Missing structure {label}")
    normal = np.stack(
        [ndimage.gaussian_filter(mask.astype(np.float32), 1, order=o)[tuple(points.T)] for o in np.eye(3, dtype=int)],
        axis=1,
    )
    lengths = np.linalg.norm(normal, axis=1)
    points, normal = points[lengths > 1e-4], normal[lengths > 1e-4] / lengths[lengths > 1e-4, None]
    coords = (points[:, None, :] + normal[:, None, :] * np.arange(-4, 5)[None, :, None]).transpose(2, 0, 1)
    valid = ndimage.map_coordinates(covered.astype(np.uint8), coords, order=0).all(axis=1)
    if not valid.any():
        return {"profiles": 0}
    peaks, report = [], {"profiles": int(valid.sum())}
    joint_strong = np.ones(valid.sum(), dtype=bool)
    usable = np.ones(valid.sum(), dtype=bool)
    for key, vol in (("real", real), ("synthetic", synth)):
        profiles = ndimage.map_coordinates(vol, coords[:, valid], order=1)
        slopes = np.abs(np.diff(profiles, axis=1))
        peak = slopes.max(axis=1)
        noise = np.median(slopes, axis=1)
        strong = peak > 2 * np.maximum(noise, 1e-6)
        # A sharp edge can straddle neighbouring sampling intervals. More than
        # one interval of separation at >=90% peak height prevents localisation.
        near_peak = slopes >= 0.9 * peak[:, None]
        first = np.argmax(near_peak, axis=1)
        last = slopes.shape[1] - 1 - np.argmax(near_peak[:, ::-1], axis=1)
        ambiguous = strong & (last - first > 1)
        joint_strong &= strong
        usable &= strong & ~ambiguous
        peaks.append((first + last) / 2)
        report[key] = {
            "median_peak": float(np.median(peak)),
            "weak_fraction": float(1 - strong.mean()),
            "ambiguous_fraction": float(ambiguous.mean()),
            "median_peak_to_background_slope": float(np.median(peak / np.maximum(noise, 1e-6))),
        }
    report["joint_strong"] = int(joint_strong.sum())
    report["joint_localizable"] = int(usable.sum())
    report["median_abs_peak_shift_vox"] = (
        float(np.median(np.abs(peaks[1] - peaks[0])[usable])) if usable.any() else None
    )
    return report


def predict_volumes(args):
    manifest = read_ixi_manifest(args.manifest)
    plan = read(args.out / "splits.json")
    training = plan["synthesis_training"]
    qc_ids = {s for pair in plan["pairs"]["discovery"] for s in pair}
    trees = {}
    for row in manifest["training"][args.lane :: args.lanes]:
        subject = row["id"]
        fold = training.index(subject) % 4 if subject in training else 4
        path = args.out / "volumes" / f"{subject}.npy"
        record = path.with_suffix(".json")
        if record.exists():
            checked(path, read(record)["sha256"])
            continue
        model = args.out / f"predictor_{fold}.joblib"
        meta = read(model.with_suffix(".json"))
        if subject in meta["train"]:
            raise ValueError(f"In-sample synthesis: {subject}")
        if fold not in trees:
            trees[fold] = joblib.load(checked(model, meta["sha256"]))
        t1, labels = pkload(row["t1"])
        t1 = t1.astype(np.float32)
        covered, _ = coverage(row, t1, args.raw_root)
        vol = syn.predict(trees[fold], t1, ndimage.binary_fill_holes(t1 > 0) & covered)
        if not np.isfinite(vol).all() or vol.max() <= vol.min():
            raise ValueError(f"Invalid synthetic T2: {subject}")
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vol)
        tmp.replace(path)
        qc = {}
        if subject in qc_ids:
            _, labels = SegNorm()([t1, labels])
            real = np.load(row["t2"])
            qc = {str(i): boundary_profile(real, vol, labels, i, covered) for i in (9, 29)}
        atomic_write_json(record, {"id": subject, "fold": fold, "sha256": sha256_file(path), "boundary": qc})


def manifest_ready(args):
    manifest = read_ixi_manifest(args.manifest)
    for row in manifest["training"]:
        path = args.out.resolve() / "volumes" / f"{row['id']}.npy"
        row["t2_sha256"] = read(path.with_suffix(".json"))["sha256"]
        row["t2"] = checked(path, row["t2_sha256"])
    freeze(args.out / "synthetic_manifest.json", manifest)


def fit(args):
    inputs = read(args.out / "inputs.json")
    if args.arm == "synthetic":
        args.manifest = args.out / "synthetic_manifest.json"
    config = pilot.options(args, 0.5 if args.arm == "synthetic" else 0.25)
    path, _ = pilot.train_matched(args, inputs, config, Runner, sha256_file(args.manifest))
    atomic_write_json(
        args.out / f"fits/{args.arm}_s{args.seed}/report.json",
        {"checkpoint": str(path), "sha256": sha256_file(path), "updates": config.max_epoch * config.max_train_iters},
    )


def valid_proof(rows, proof):
    if (
        not proof["global_homeomorphism"]
        or proof["errors"]
        or rows["REP"]["identity_used"]
        or proof["recovery"]["fallback"]
    ):
        raise ValueError("Invalid repaired field")


@torch.no_grad()
def evaluate(args):
    fit_doc = read(args.out / f"fits/{args.arm}_s{args.seed}/report.json")
    checkpoint = checked(fit_doc["checkpoint"], fit_doc["sha256"])
    model = None
    items, profile = data(args, args.dataset, lane=args.lane, lanes=args.lanes)
    for x, y, xs, ys, name in items:
        path = args.out / "scores" / args.dataset / f"{args.arm}_s{args.seed}" / f"{name}.json"
        if path.exists():
            continue
        x, y, xs, ys = tensors((x, y, xs, ys), args.device)
        if model is None:
            model = load_base(checkpoint, x.shape[2:], args.device)
        field = base_flow(model, x, y)
        proof = None
        if args.dataset == "IXI":
            with TemporaryDirectory(dir=args.out) as tmp:
                rows, proof = certified_scores(field, name, 0, xs, ys, Path(tmp), profile, "IXI")
                valid_proof(rows, proof)
        else:
            rows = {"FF": score(field, name, 0, xs, ys, 0, "canonical", profile=profile)}
        atomic_write_json(
            path, {"scores": {k: metrics(v, args.dataset) for k, v in rows.items()}, "certificate": proof}
        )


def dice_by_region(pred, truth):
    result = {}
    for key, labels in {"left": (2,), "right": (22,), "putamen": (9, 29), "deep": syn.DEEP_GRAY}.items():
        values = []
        for label in labels:
            a, b = pred == label, truth == label
            values.append(float(2 * (a & b).sum() / max(int(a.sum() + b.sum()), 1)))
        result[key] = float(np.mean(values))
    return result


def gradient_probe(base, a, b, sa, sb, xs, ys):
    signals = []
    for m, f in ((a, b), (sa, sb)):
        q = base.detach().requires_grad_()
        loss = NCCVxm(mode="stable")(_warp(m, q), f)
        signals.append(-torch.autograd.grad(loss, q)[0].detach())
    signals.append(signals[0] - signals[1])
    norms = [g.square().sum(1).mean().sqrt() for g in signals]
    if not all(torch.isfinite(n) for n in norms) or min(norms[:2]) <= 0:
        raise ValueError("Invalid auxiliary field gradient")
    cosine = (signals[0] * signals[1]).sum(1).mean() / (norms[0] * norms[1])
    before = dice_by_region(warp_labels(xs, base, "canonical"), ys)
    doc = {"cosine": float(cosine), "base": before}
    for key, g, norm in zip(("real", "synthetic", "difference"), signals, norms, strict=True):
        entry = {"rms": float(norm), "steps": {}}
        if norm > max(norms[:2]) * 1e-6:
            for step in (0.05, 0.025):
                changed = dice_by_region(warp_labels(xs, base + step * g / norm, "canonical"), ys)
                entry["steps"][str(step)] = {k: v - before[k] for k, v in changed.items()}
        doc[key] = entry
    return doc


def overlap(first, second, third, fourth, truth):
    result = {}
    for label in (2, 22, 9, 29):
        t = truth == label
        distance = ndimage.distance_transform_edt(t) + ndimage.distance_transform_edt(~t)
        bins = np.digitize(distance, (2, 4, 8))
        for typ in ("fix_fn", "fix_fp", "new_fn", "new_fp"):
            target = t if typ.endswith("fn") else ~t
            # For FN, a correction starts outside the label; for FP, inside.
            initial_value = typ in ("fix_fp", "new_fn")
            opportunity = target & ((first == label) == initial_value) & ((third == label) == initial_value)
            a = opportunity & ((second == label) != initial_value)
            b = opportunity & ((fourth == label) != initial_value)
            expected = 0.0
            for i in range(4):
                zone = bins == i
                n = int((zone & opportunity).sum())
                if n:
                    expected += int((zone & a).sum()) * int((zone & b).sum()) / n
            result[f"{label}_{typ}"] = {
                "eligible": int(opportunity.sum()),
                "b1": int(a.sum()),
                "syn": int(b.sum()),
                "both": int((a & b).sum()),
                "matched_expectation": expected,
            }
    return result


def diagnose(args):
    manifest = read_ixi_manifest(args.manifest)
    ds = IXIPairedDataset(manifest, "b1", label_ids={r["id"] for r in manifest["training"]})
    idx = {r["id"]: i for i, r in enumerate(ds.rows)}
    models = {
        k: load_base(v, manifest["shape"], args.device) for k, v in read(args.out / "inputs.json")["weights"].items()
    }
    initial = None
    if args.stage == "gradients":
        config = pilot.options(args, 0.5)
        initial = Runner(config, args.device)
        initial.model.eval()
        initial._val_alpha_l1 = initial._val_alpha_l3 = 1.0
    pairs = read(args.out / "splits.json")["pairs"]["discovery"]
    for moving, fixed in pairs[args.lane :: args.lanes]:
        name = moving + "__" + fixed
        stage = "gradients" if args.stage == "gradients" else "spatial"
        path = args.out / stage / f"{name}.json"
        if path.exists():
            continue
        values = ds[idx[moving], idx[fixed]]
        x, y, a, b, xs, ys = tensors(values[:6], args.device)
        sa, sb = [
            torch.from_numpy(np.load(args.out / "volumes" / f"{s}.npy"))[None, None].to(args.device)
            for s in (moving, fixed)
        ]
        base = base_flow(models["b0_s0"], x, y)
        if stage == "gradients":
            probe = gradient_probe(base, a, b, sa, sb, xs, ys)
            with torch.no_grad():
                native = initial._forward_flow(x, y)
            directions = []
            for src, tgt in ((a, b), (sa, sb)):
                q = native.detach().requires_grad_()
                loss = initial.ctx.ncc(initial.ctx.reg_model((src, q)), tgt)
                directions.append(torch.autograd.grad(loss, q)[0].detach())
            gr, gs = directions
            norms = {
                key: float(torch.linalg.vector_norm(g))
                for key, g in (("real", gr), ("synthetic", gs), ("difference", gr - gs))
            }
            if not all(np.isfinite(list(norms.values()))) or min(norms["real"], norms["synthetic"]) <= 0:
                raise ValueError(f"Unusable training-start gradient: {name}")
            probe["parent_norms"] = norms
            probe["parent_cosine"] = float((gr * gs).sum()) / (norms["real"] * norms["synthetic"])
            probe["parent_weighted_norms"] = {
                "b1": 0.5 * norms["real"],
                "half": 0.25 * norms["real"],
                "synthetic": 0.5 * norms["synthetic"],
            }
            atomic_write_json(path, probe)
            continue
        f1, m1 = syn.array(y), syn.array(_warp(x[:, :1], base))
        fm, fg = coverage(ds.rows[idx[fixed]], f1, args.raw_root)
        mm, mg = coverage(ds.rows[idx[moving]], syn.array(x), args.raw_root)
        if fg != mg:
            raise ValueError(f"Different geometry: {name}")
        pre_mask = syn.array(_warp(torch.from_numpy(mm.astype(np.float32))[None, None].to(args.device), base)) > 0.999
        masks = (
            ndimage.minimum_filter(fm, size=19, mode="constant") * (f1 > 0),
            ndimage.minimum_filter(pre_mask, size=19, mode="constant") * (m1 > 0),
        )
        pred = {"FF": [], "REP": []}
        scores = {}
        for arm in ("b0", "b1", "duplicate", "real", "synthetic"):
            if arm == "b0":
                flow = base
            elif arm == "b1":
                flow = base_flow(models["b1_s0"], x, y)
            else:
                m, f = {"duplicate": (x[:, :1], y[:, :1]), "real": (a, b), "synthetic": (sa, sb)}[arm]
                residual = syn_residual(
                    f1, m1, syn.array(f), syn.array(_warp(m, base)), masks, fg, args.out, (35, 25, 15)
                )
                flow = compose_flows(residual.to(args.device), base)
            with TemporaryDirectory(dir=args.out) as tmp:
                rows, proof = certified_scores(flow, name, 0, xs, ys, Path(tmp), metric_profile_for("IXI"), "IXI")
                valid_proof(rows, proof)
                scores[arm] = {k: metrics(v, "IXI") for k, v in rows.items()}
                if arm != "synthetic":
                    prior = read(args.bsyn / "discovery" / name / "main" / arm / "result.json")["scores"]
                    for mode, field in (("FF", flow), ("REP", load_flow_npz(Path(tmp) / "REP.npz").to(args.device))):
                        if any(
                            abs(value - metrics(prior[mode], "IXI")[key]) > 0.0005
                            for key, value in scores[arm][mode].items()
                        ):
                            raise ValueError(f"BSYN replay mismatch: {name}/{arm}/{mode}")
                        pred[mode].append(syn.array(warp_labels(xs, field, "canonical")).astype(np.int16))
        truth = syn.array(ys)
        atomic_write_json(path, {"scores": scores, "overlap": {m: overlap(*p, truth) for m, p in pred.items()}})


def difference_stats(v, intervals=True):
    if not np.isfinite(v).all() or len(v) < 2:
        raise ValueError("Insufficient finite reciprocal pair differences")
    avg = float(np.mean(v))
    half = float(stats.t.ppf(0.975, len(v) - 1) * stats.sem(v)) if intervals else None
    return {
        "mean": avg,
        "n": len(v),
        "wins": int(np.sum(v > 0)),
        "ci95": None if half is None else [avg - half, avg + half],
    }


def paired(first, second, mode, intervals=True):
    if first.keys() != second.keys():
        raise ValueError("Mismatched evaluation subjects")
    pairs = {}
    for case, row in first.items():
        a, b = case.split("__")
        reverse = b + "__" + a
        if reverse not in first or a == b:
            raise ValueError(f"Missing reciprocal direction: {case}")
        if a < b:
            pairs[case] = {
                key: float(np.mean([first[c][mode][key] - second[c][mode][key] for c in (case, reverse)]))
                for key in row[mode]
            }
    result = {}
    for key in next(iter(pairs.values())):
        v = np.array([r[key] for r in pairs.values()])
        result[key] = difference_stats(v, intervals)
    return {"metrics": result, "pairs": pairs}


def summary(args):
    refs = read(args.out / "references.json")
    report = {"comparisons": {}, "ixi_point_criteria": {}}
    for dataset in ("IXI", "LPBA", "OASIS"):
        names = case_names(args, dataset)
        for seed in (0, 1):
            rows = {arm: refs[f"{dataset}/{arm}_s{seed}"] for arm in ("b0", "b1")}
            for arm in ("half", "synthetic"):
                directory = args.out / "scores" / dataset / f"{arm}_s{seed}"
                rows[arm] = {name: read(directory / f"{name}.json")["scores"] for name in names}
            key = f"{dataset}_s{seed}"
            comparisons = {}
            for mode in ("FF", "REP") if dataset == "IXI" else ("FF",):
                for a, b in (
                    ("synthetic", "b0"),
                    ("synthetic", "b1"),
                    ("half", "b0"),
                    ("half", "b1"),
                    ("synthetic", "half"),
                    ("b1", "b0"),
                ):
                    comparisons[f"{mode}_{a}-{b}"] = paired(rows[a], rows[b], mode, dataset != "LPBA")
            if dataset == "IXI":
                for arm in rows:
                    comparisons[f"repair_{arm}"] = paired(
                        rows[arm], {k: {"REP": v["FF"]} for k, v in rows[arm].items()}, "REP"
                    )
                for arm in ("half", "synthetic"):
                    delta = comparisons[f"REP_{arm}-b0"]["pairs"]
                    baseline = comparisons["REP_b1-b0"]["pairs"]
                    macro = comparisons[f"REP_{arm}-b1"]["pairs"]
                    margins = {k: [] for k in ("putamen", "left", "right", "macro")}
                    for case, v in delta.items():
                        margins["putamen"].append(v["putamen"] - 0.8 * baseline[case]["putamen"])
                        for side in ("left", "right"):
                            margins[side].append(v[side] + 0.001)
                        margins["macro"].append(macro[case]["macro"] + 0.001)
                    stats_by_key = {k: difference_stats(np.array(v)) for k, v in margins.items()}
                    gain = comparisons["REP_b1-b0"]["metrics"]["putamen"]["mean"]
                    report["ixi_point_criteria"][f"{arm}_s{seed}"] = {
                        "positive_b1_reference": gain > 0,
                        "margins": stats_by_key,
                        "passes_point_estimates": gain > 0 and all(v["mean"] >= 0 for v in stats_by_key.values()),
                        "all_lower_bounds_nonnegative": gain > 0
                        and all(v["ci95"][0] >= 0 for v in stats_by_key.values()),
                    }
            report["comparisons"][key] = comparisons
    paths = read(args.out / "splits.json")["pairs"]["discovery"]
    spatial = {"__".join(p): read(args.out / "spatial" / ("__".join(p) + ".json")) for p in paths}
    report["syn_comparisons"] = {}
    for ref in ("duplicate", "real", "b0", "b1"):
        for mode in ("FF", "REP"):
            report["syn_comparisons"][f"{mode}_synthetic-{ref}"] = paired(
                {k: v["scores"]["synthetic"] for k, v in spatial.items()},
                {k: v["scores"][ref] for k, v in spatial.items()},
                mode,
            )
    report["overlap"] = {}
    for mode in ("FF", "REP"):
        for label in next(iter(spatial.values()))["overlap"][mode]:
            records = [v["overlap"][mode][label] for v in spatial.values()]
            report["overlap"][f"{mode}_{label}"] = {k: sum(r[k] for r in records) for k in records[0]}
    grads = [read(args.out / "gradients" / ("__".join(p) + ".json")) for p in paths]
    report["gradient_direction_means"] = {"cosine": float(np.mean([r["cosine"] for r in grads]))}
    report["training_start_weighted_norms"] = {
        k: float(np.mean([r["parent_weighted_norms"][k] for r in grads])) for k in ("b1", "half", "synthetic")
    }
    for arm in ("synthetic", "real", "difference"):
        steps = [r[arm]["steps"] for r in grads if r[arm]["steps"]]
        report["gradient_direction_means"][arm] = {
            "directions": len(steps),
            "mean_rms": float(np.mean([r[arm]["rms"] for r in grads])),
            "steps": {s: {k: float(np.mean([v[s][k] for v in steps])) for k in steps[0][s]} for s in steps[0]}
            if steps
            else {},
        }
    report["boundary_subjects"] = {
        s: read(args.out / "volumes" / f"{s}.json")["boundary"] for s in sorted({s for p in paths for s in p})
    }
    atomic_write_json(args.out / "report.json", report)


def main():
    stages = dict(
        prepare=prepare,
        predictors=predictors,
        predict_volumes=predict_volumes,
        manifest_ready=manifest_ready,
        fit=fit,
        evaluate=evaluate,
        gradients=diagnose,
        spatial=diagnose,
        summary=summary,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    for name in (
        "out",
        "manifest",
        "bsyn",
        "source",
        "bw",
        "raw-root",
        "checkpoint",
        "external-manifest",
        "oasis-root",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--oasis-pairs", type=Path, default=Path("datasets/splits/oasis_subject_disjoint_v2/pair_manifest.json")
    )
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--dataset", choices=("IXI", "LPBA", "OASIS"))
    parser.add_argument("--arm", choices=("half", "synthetic"))
    parser.add_argument("--exp")
    args = parser.parse_args()
    if args.stage in ("fit", "evaluate", "gradients", "spatial"):
        args.device = setup_device(seed=args.seed)
        configure_precision("bf16", args.device)
    stages[args.stage](args)


if __name__ == "__main__":
    main()
