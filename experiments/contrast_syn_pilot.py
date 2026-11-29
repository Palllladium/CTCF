"""Measure the attainable benefit of actual paired T2 for residual registration on IXI Train."""

import argparse
import os
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from scipy import ndimage, stats
from sklearn.ensemble import ExtraTreesRegressor

from datasets.IXI import IXIPairedDataset, read_ixi_manifest
from experiments.contrast_readout import (
    DEEP_GRAY,
    base_flow,
    certified_scores,
    checked,
    freeze,
    load_base,
    read,
    tensors,
)
from experiments.contrast_syn import coverage, features, syn_residual
from experiments.core.inference_metrics import metric_profile_for
from experiments.core.precision import configure_precision
from tools.analysis.run_artifacts import atomic_write_json, atomic_write_text, sha256_file
from utils import pkload, setup_device
from utils.field import _warp, compose_flows
from utils.field_io import save_flow_npz_atomic


def design(splits, ids):
    cohorts = {}
    used = set(splits["subjects"]["sealed"])
    for name, count in (("discovery", 20), ("selection", 40)):
        rows = list(map(tuple, splits["pairs"][name]))
        unique = sorted({tuple(sorted(pair)) for pair in rows})
        subjects = {s for p in unique for s in p}
        if (
            len(unique) != count
            or len(subjects) != 2 * count
            or subjects & used
            or not subjects <= set(splits["subjects"][name]) & ids
            or sorted(rows) != sorted(unique + [(b, a) for a, b in unique])
        ):
            raise ValueError(f"Unexpected paired Train cohort: {name}")
        cohorts[name] = [list(p) for p in unique + [(b, a) for a, b in unique]]
        used.update(subjects)
    spare = np.random.default_rng(20261128).permutation(sorted(ids - used)).tolist()
    if len(spare) < 96:
        raise ValueError("Too few disjoint subjects for synthesis and bank")
    bank = list(zip(spare[32:96:2], spare[33:96:2], strict=True))
    cohorts["bank"] = [list(p) for p in bank + [(b, a) for a, b in bank]]
    return {"pairs": cohorts, "synthesis_training": spare[:32]}


def prepare(args):
    bf = read(args.source / "inputs.json")
    splits = read(checked(args.source / "splits.json", bf["splits_sha256"]))
    original = read(checked(Path(bf["source"]) / "inputs.json", bf["original_inputs_sha256"]))
    checked(args.manifest, original["files"][original["manifest"]])
    manifest = read_ixi_manifest(args.manifest, verify_bytes=not (args.out / "inputs.json").exists())
    plan = design(splits, {r["id"] for r in manifest["training"]})
    weights = {arm: checked(bf["weights"][k], bf["sha256"][k]) for arm, k in (("b0", "b0_s0"), ("b1", "b1_s0"))}
    inputs = {
        "source": str(args.source.resolve()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "weights": weights,
        "weight_sha256": {arm: bf["sha256"][f"{arm}_s0"] for arm in weights},
        "raw_root": str(args.raw_root.resolve()),
        "bf_inputs_sha256": sha256_file(args.source / "inputs.json"),
        "versions": {k: version(k) for k in ("antspyx", "SimpleITK", "scikit-learn", "torch", "scipy", "numpy")},
        "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"),
    }
    if inputs["versions"]["antspyx"] != "0.6.3":
        raise ValueError("This protocol uses antspyx==0.6.3")
    # Freeze the actual transforms as well as the manifest, which hashes only the image arrays.
    active = set(plan["synthesis_training"]) | {s for pairs in plan["pairs"].values() for p in pairs for s in p}
    inputs["coverage_inputs"] = {}
    for row in manifest["training"]:
        if row["id"] in active:
            folder = Path(row["t2"]).parent
            qc = read(folder / "qc.json")
            [(raw, _)] = [(p, h) for p, h in qc["binding"]["sources"].items() if p.lower().endswith("-t2.nii.gz")]
            if not (args.raw_root / Path(raw).name).is_file():
                raise FileNotFoundError(args.raw_root / Path(raw).name)
            inputs["coverage_inputs"][row["id"]] = {
                k: sha256_file(folder / k) for k in ("qc.json", "processed_to_t1.tfm", "t1_to_t2.tfm")
            }
    freeze(args.out / "splits.json", plan)
    freeze(args.out / "inputs.json", inputs)


def fit_predictor(args, subjects):
    rows = {r["id"]: r for r in read_ixi_manifest(args.manifest)["training"]}
    rng = np.random.default_rng(20261128)
    samples, targets = [], []
    for subject in subjects:
        row = rows[subject]
        t1 = pkload(row["t1"])[0].astype(np.float32)
        t2 = np.load(row["t2"])
        covered, _ = coverage(row, t1, args.raw_root)
        idx = rng.choice(np.flatnonzero(covered & (t1 > 0)), 4096, replace=False)
        samples.append(features(t1).reshape(-1, 5)[idx])
        targets.append(t2.ravel()[idx])
    tree = ExtraTreesRegressor(n_estimators=24, max_depth=12, min_samples_leaf=16, random_state=2811, n_jobs=1)
    tree.fit(np.concatenate(samples), np.concatenate(targets))
    return tree


def synth_fit(args):
    subjects = read(args.out / "splits.json")["synthesis_training"]
    tree = fit_predictor(args, subjects)
    path = args.out / "synthetic.joblib"
    joblib.dump(tree, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    atomic_write_json(
        args.out / "synthesis.json",
        {"sha256": sha256_file(path), "subjects": list(read(args.out / "splits.json")["synthesis_training"])},
    )


def predict(tree, t1, support=None):
    f = features(t1)
    out = np.zeros_like(t1)
    for start in range(0, len(t1), 8):
        block = slice(start, start + 8)
        mask = t1[block] > 0 if support is None else support[block]
        if mask.any():
            out[block][mask] = tree.predict(f[block][mask])
    return out


def array(tensor):
    return tensor.detach().cpu().numpy()[0, 0]


def evaluate(args):
    device = setup_device()
    if not device.type == "cuda":
        raise RuntimeError("The CTCF baseline and certificate stages require a visible GPU")
    configure_precision("bf16", device)
    plan, inputs = (read(args.out / name) for name in ("splits.json", "inputs.json"))
    manifest = read_ixi_manifest(args.manifest)
    ids = {row["id"]: i for i, row in enumerate(manifest["training"])}
    group = args.split
    ds = IXIPairedDataset(manifest, "b1", label_ids=set(ids) if group != "bank" else None)
    models = {
        k: load_base(v, manifest["shape"], device)
        for k, v in inputs["weights"].items()
        if k == "b0" or (args.variant == "main" and group == "discovery")
    }
    tree = None
    if args.variant == "synthetic":
        tree = joblib.load(checked(args.out / "synthetic.joblib", read(args.out / "synthesis.json")["sha256"]))
    pairs = plan["pairs"][group]
    if args.variant in ("long", "shift"):
        pairs = pairs[:2] + pairs[len(pairs) // 2 : len(pairs) // 2 + 2]
    if args.smoke:
        pairs = pairs[:1]
    for moving, fixed in pairs[args.lane :: args.lanes]:
        name = f"{moving}__{fixed}"
        folder = args.out / group / name / args.variant
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        arms = ["b0", "b1", "duplicate", "real"] if group != "bank" else ["duplicate", "real"]
        if args.variant != "main":
            arms = {"synthetic": ["synthetic"], "long": ["duplicate", "real"], "shift": ["real"]}[args.variant]
        pending = []
        for arm in arms:
            path = folder / arm / "result.json"
            if path.is_file():
                records[arm] = read(path)
                if group == "bank":
                    checked(path.parent / "residual.npz", records[arm]["residual_sha256"])
            else:
                pending.append(arm)
        if not pending:
            continue
        indexes = ids[moving], ids[fixed]
        values = ds[indexes]
        x, y, a, b = tensors(values[:4], device)
        xs, ys = tensors(values[4:6], device) if group != "bank" else (None, None)
        base = base_flow(models["b0"], x, y)
        x, y = x[:, :1], y[:, :1]
        fixed1, pre1 = array(y), array(_warp(x, base))
        m, geom = coverage(ds.rows[indexes[0]], array(x), args.raw_root)
        f, geom2 = coverage(ds.rows[indexes[1]], fixed1, args.raw_root)
        if geom != geom2:
            raise ValueError(f"Processed grids differ: {name}")

        # Radius two at the coarsest (4x) grid plus one voxel for the stress test.
        def interior(mask):
            return ndimage.minimum_filter(mask.astype(np.uint8), size=19, mode="constant", cval=0)

        moving_support = torch.from_numpy(m.astype(np.float32))[None, None].to(device)
        masks = (interior(f) * (fixed1 > 0), interior(array(_warp(moving_support, base)) > 0.999) * (pre1 > 0))
        if tree is not None:
            a, b = [torch.from_numpy(predict(tree, array(t)))[None, None].to(device) for t in (x, y)]
        if args.variant == "shift":
            a = torch.nn.functional.pad(a[:, :, :-1], (0, 0, 0, 0, 1, 0))
        fixed2, pre2 = array(b), array(_warp(a, base))
        for arm in pending:
            dest = folder / arm
            dest.mkdir(exist_ok=True)
            if group == "selection" and arm in ("b0", "b1"):
                prior = args.source / "spatial/selection/s0" / name
                doc = read(prior / "report.json")
                proof = read(prior / arm / "report.json")
                scores = doc["scores"][arm]
                if (
                    not doc["complete"]
                    or doc["case_id"] != name
                    or scores["REP"]["case_id"] != name
                    or scores["REP"]["identity_used"]
                    or proof["errors"]
                    or not proof["global_homeomorphism"]
                    or proof["recovery"]["fallback"]
                ):
                    raise ValueError(f"Invalid BF reference: {name}/{arm}")
                atomic_write_json(dest / "proof.json", proof)
                atomic_write_json(
                    dest / "result.json",
                    {
                        "case_id": name,
                        "arm": arm,
                        "scores": scores,
                        "source": str(prior),
                        "source_sha256": sha256_file(prior / "report.json"),
                    },
                )
                continue
            start = time.monotonic()
            if arm in models:
                flow = base if arm == "b0" else base_flow(models[arm], x, y)
            else:
                extra = (fixed1, pre1) if arm == "duplicate" else (fixed2, pre2)
                residual = syn_residual(
                    fixed1, pre1, *extra, masks, geom, dest, (70, 50, 30) if args.variant == "long" else (35, 25, 15)
                ).to(device)
                flow = compose_flows(residual, base)
            elapsed = time.monotonic() - start
            row = {
                "case_id": name,
                "arm": arm,
                "seconds": elapsed,
                "support_fraction": [float(v.mean()) for v in masks],
            }
            if arm not in ("b0", "b1"):
                row["residual_rms_vox"] = float(residual.square().sum(1).mean().sqrt())
            if group == "bank":
                save_flow_npz_atomic(dest / "residual.npz", residual)
                row["residual_sha256"] = sha256_file(dest / "residual.npz")
                row["convention"] = "DHW voxel pull, compose_flows(residual,b0)"
            else:
                with TemporaryDirectory(dir=dest) as tmp:
                    scores, proof = certified_scores(
                        flow, name, elapsed, xs, ys, Path(tmp), metric_profile_for("IXI"), "IXI"
                    )
                    atomic_write_json(dest / "proof.json", proof)
                    if (
                        proof["errors"]
                        or not proof["global_homeomorphism"]
                        or scores["REP"]["identity_used"]
                        or proof["recovery"]["fallback"]
                    ):
                        raise ValueError(f"Unusable certificate: {name}/{arm}, see {dest}/proof.json")
                    row["scores"] = scores
                    if args.smoke and arm in ("b0", "b1"):
                        prior = read(args.source / "spatial/discovery/s0" / name / "report.json")
                        old = prior["scores"][arm]["FF"]["dice_mean"]
                        if abs(scores["FF"]["dice_mean"] - old) > 0.0005:
                            raise ValueError(f"Smoke {name}/{arm}: FF Dice differs from BF ({old})")
            row["total_seconds"] = time.monotonic() - start
            atomic_write_json(dest / "result.json", row)
            print(f"{group} {name} {args.variant} {arm} {row['total_seconds']:.1f}s", flush=True)


METRICS = {
    "macro": ("dice_mean",),
    "deep": tuple(f"dice_lbl_{i}" for i in DEEP_GRAY),
    "putamen": ("dice_lbl_9", "dice_lbl_29"),
    "left": ("dice_lbl_2",),
    "right": ("dice_lbl_22",),
}


def comparison(args, pairs, candidate, reference, mode="REP"):
    def measure(pair, spec):
        variant, arm = spec
        row = read(args.out / args.split / "__".join(pair) / variant / arm / "result.json")["scores"][mode]
        return np.array([np.mean([row[key] for key in cols]) for cols in METRICS.values()])

    differences = []
    for a, b in sorted({tuple(sorted(p)) for p in pairs}):
        differences.append(np.mean([measure(p, candidate) - measure(p, reference) for p in [(a, b), (b, a)]], axis=0))
    result = {}
    for key, values in zip(METRICS, np.asarray(differences).T, strict=True):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite paired difference: {key}")
        avg = float(values.mean())
        half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
        result[key] = {"mean": avg, "ci95": [avg - half, avg + half], "wins": int(sum(values > 0)), "n": len(values)}
    return result


def routes(d):
    def avg(ref, key):
        return d[ref][key]["mean"]

    safe = all(avg("real-b0", key) >= -0.001 for key in ("left", "right"))
    gain = avg("b1-b0", "deep")
    return {
        "global": safe and min(avg("real-b0", "macro"), avg("real-duplicate", "macro")) >= 0.005,
        "regional": safe
        and gain > 0
        and avg("real-b0", "deep") >= 0.8 * gain
        and avg("real-b1", "macro") >= -0.001
        and avg("real-duplicate", "deep") >= 0.005,
    }


def decision(args):
    pairs = read(args.out / "splits.json")["pairs"][args.split]
    contrasts = [("real", "duplicate"), ("real", "b0"), ("duplicate", "b0"), ("b1", "b0"), ("real", "b1")]
    doc = {
        mode: {a + "-" + b: comparison(args, pairs, ("main", a), ("main", b), mode) for a, b in contrasts}
        for mode in ("FF", "REP")
    }
    doc["routes"] = routes(doc["REP"])
    doc["duplicate_macro_degradation"] = doc["REP"]["duplicate-b0"]["macro"]["mean"] < -0.001
    if args.split == "discovery":
        subset = pairs[:2] + pairs[len(pairs) // 2 : len(pairs) // 2 + 2]
        doc["sensitivity"] = {
            v + "-" + arm: comparison(args, subset, (v, arm), ("main", arm))
            for v, arm in (("long", "real"), ("long", "duplicate"), ("shift", "real"))
        }
        go = any(doc["routes"].values())
    else:
        first = read(args.out / "discovery.json")["routes"]
        go = any(first[k] and passed for k, passed in doc["routes"].items())
        syn = comparison(args, pairs, ("synthetic", "synthetic"), ("main", "real"))
        doc["synthetic_minus_real"] = syn
        doc["synthetic_macro_equivalent"] = all(abs(x) <= 0.001 for x in syn["macro"]["ci95"])
    atomic_write_json(args.out / f"{args.split}.json", doc)
    atomic_write_text(args.out / f"{args.split}.continue", "yes" if go else "no")


def summary(args):
    doc = {"discovery": read(args.out / "discovery.json"), "outcome": "discovery_threshold_not_met"}
    if (args.out / "discovery.continue").read_text() == "yes":
        doc["selection"] = read(args.out / "selection.json")
        doc["outcome"] = "no_replicated_route"
        args.split = "discovery"
        pairs = read(args.out / "splits.json")["pairs"]
        doc["discovery_synthetic_minus_real"] = comparison(
            args, pairs["discovery"], ("synthetic", "synthetic"), ("main", "real")
        )
        if (args.out / "selection.continue").read_text() == "yes":
            doc["outcome"] = "replicated_teacher_candidate"
            bank = {}
            for pair in pairs["bank"]:
                for arm in ("duplicate", "real"):
                    folder = args.out / "bank" / "__".join(pair) / "main" / arm
                    path = folder / "residual.npz"
                    digest = read(folder / "result.json")["residual_sha256"]
                    checked(path, digest)
                    bank[str(path.relative_to(args.out))] = digest
            doc["bank"] = bank
    atomic_write_json(args.out / "report.json", doc)


def main():
    stages = {f.__name__: f for f in (prepare, synth_fit, evaluate, decision, summary)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    for name in ("out", "source", "manifest", "raw-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("discovery", "selection", "bank"), default="discovery")
    parser.add_argument("--variant", choices=("main", "synthetic", "long", "shift"), default="main")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stages[args.stage](args)


if __name__ == "__main__":
    main()
