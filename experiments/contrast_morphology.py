"""Evaluation of named anatomical interfaces on the fixed image grid."""

import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from utils.field import _warp, compose_flows, integrate_svf


def fit_local_affine(moving, fixed, base, weight, spacing_mm, max_mm, iterations):
    """Fit a tapered affine residual to paired tissue probabilities on the fixed grid.

    moving/fixed: (1,C,D,H,W); base: canonical pull displacement in voxels;
    weight: (1,1,D,H,W), shared smooth ROI. Return the composed canonical field.
    """
    if moving.shape != fixed.shape or moving.ndim != 5 or moving.shape[0] != 1:
        raise ValueError("Expected one pair of multichannel images on a common grid")
    shape = fixed.shape[2:]
    if weight.shape != (1, 1, *shape) or base.shape != (1, 3, *shape):
        raise ValueError("Incompatible ROI or base field")
    if not torch.isfinite(weight).all() or weight.min() < 0 or weight.max() > 1 or weight.sum() <= 0:
        raise ValueError("Expected nonempty finite ROI weights in [0,1]")
    spacing = fixed.new_tensor(spacing_mm).reshape(1, 3, 1, 1, 1)
    if not torch.isfinite(spacing).all() or spacing.min() <= 0 or max_mm <= 0 or iterations < 1:
        raise ValueError("Positive spacing, movement bound and iteration count required")
    coords = (
        torch.stack(torch.meshgrid(*(torch.arange(n, device=fixed.device) for n in shape), indexing="ij"))[None]
        * spacing
    )
    dims = (2, 3, 4)
    center = (coords * weight).sum(dims, keepdim=True) / weight.sum()
    offsets = (coords - center) / max_mm
    theta = fixed.new_zeros((3, 4), requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=iterations, line_search_fn="strong_wolfe")

    def field():
        velocity = (torch.einsum("ij,bjdhw->bidhw", theta[:, :3], offsets) + theta[:, 3].view(1, 3, 1, 1, 1)) * weight
        peak = torch.linalg.vector_norm(velocity, dim=1).amax()
        velocity = velocity / (peak / max_mm).clamp_min(1) / spacing
        return compose_flows(integrate_svf(velocity, _warp), base)

    target = fixed - (fixed * weight).sum(dims, keepdim=True) / weight.sum()

    def closure():
        optimizer.zero_grad()
        image = _warp(moving, field())
        image = image - (image * weight).sum(dims, keepdim=True) / weight.sum()
        covariance = (weight * image * target).sum(dims)
        variance = (weight * image.square()).sum(dims) * (weight * target.square()).sum(dims)
        loss = -(covariance / variance.clamp_min(1e-12).sqrt()).mean()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    with torch.no_grad():
        return field()


def interface_faces(labels, first, second, spacing_mm):
    """Return face centers in intrinsic physical coordinates and face areas."""
    labels = np.asarray(labels)
    spacing = np.asarray(spacing_mm, dtype=np.float64)
    if labels.ndim != 3 or spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Expected a 3-D label array and three positive finite voxel spacings")
    if first == second:
        raise ValueError("An interface needs two distinct labels")
    centers, areas = [], []
    for axis in range(3):
        left = [slice(None)] * 3
        right = left.copy()
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        a, b = labels[tuple(left)], labels[tuple(right)]
        hits = ((a == first) & (b == second)) | ((a == second) & (b == first))
        points = np.argwhere(hits).astype(np.float64)
        points[:, axis] += 0.5
        centers.append(points * spacing)
        areas.append(np.full(len(points), spacing.prod() / spacing[axis]))
    return np.concatenate(centers), np.concatenate(areas)


def interface_distance(predicted, fixed, first, second, spacing_mm):
    """Mean of the two area-weighted directed distances between voxel faces."""
    if np.shape(predicted) != np.shape(fixed):
        raise ValueError("Labels must share the fixed grid")
    a, wa = interface_faces(predicted, first, second, spacing_mm)
    b, wb = interface_faces(fixed, first, second, spacing_mm)
    row = {"predicted_area_mm2": float(wa.sum()), "fixed_area_mm2": float(wb.sum()), "distance_mm": None}
    if len(a) and len(b):
        ab = np.average(cKDTree(b).query(a)[0], weights=wa)
        ba = np.average(cKDTree(a).query(b)[0], weights=wb)
        row["distance_mm"] = float((ab + ba) / 2)
    return row


def tissue_maps(image):
    """Intensity-only soft CSF/GM/WM proxies on a skull-stripped T1."""
    values = image.squeeze().detach().cpu().numpy()
    sample = values[values > 0][::16]
    centers = np.quantile(sample, [0.15, 0.5, 0.85])
    for _ in range(12):
        groups = np.digitize(sample, (centers[1:] + centers[:-1]) / 2)
        centers = np.array([sample[groups == i].mean() if np.any(groups == i) else centers[i] for i in range(3)])
    scale = np.min(np.diff(centers)) / 2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unresolved T1 tissue classes")
    means = image.new_tensor(centers).view(1, 3, 1, 1, 1)
    return torch.softmax(-0.5 * ((image - means) / scale).square(), dim=1) * (image > 0)


def central_roi(image):
    """Fixed relative central ellipsoid in the skull-stripped image bounding box."""
    mask = image[0, 0] > 0
    axes = []
    for i, n in enumerate(mask.shape):
        occupied = mask.any(dim=tuple(j for j in range(3) if j != i)).nonzero().flatten()
        lo, hi = occupied[0], occupied[-1]
        axes.append((torch.arange(n, device=image.device) - (lo + hi) / 2) / ((hi - lo) * 0.34))
    radius = sum(a.square() for a in torch.meshgrid(*axes, indexing="ij")).sqrt()
    t = ((1 - radius) / 0.3).clamp(0, 1)
    return (t.square() * (3 - 2 * t))[None, None]


def normal_update(moving, fixed, base, weight, spacing, max_mm):
    """Estimate one signed shift along fixed CSF normals, extend by normalized convolution."""
    m = _warp(moving[:, :1], base)[0, 0].detach().cpu().numpy()
    f = fixed[0, 0].detach().cpu().numpy()
    spacing = np.asarray(spacing)
    m, f = (gaussian_filter(a, 1.5 / spacing) for a in (m, f))
    g = np.stack(np.gradient(f, *spacing))
    strength = np.linalg.norm(g, axis=0)
    normal = g / np.maximum(strength, 1e-8)
    slope = np.sum(normal * np.stack(np.gradient(m, *spacing)), axis=0)
    trust = strength * weight[0, 0].cpu().numpy() * (slope > 0)
    shift = np.clip((f - m) * slope / (slope**2 + 0.03**2), -max_mm, max_mm)
    mass = gaussian_filter(trust, 4 / spacing)
    v = np.stack([gaussian_filter(trust * shift * axis, 4 / spacing) for axis in normal])
    v /= np.maximum(mass, 0.005)
    velocity = weight * base.new_tensor(v / spacing[:, None, None, None])[None]
    return compose_flows(integrate_svf(velocity, _warp), base)


def evaluate(args):
    from experiments import contrast_readout as ro
    from tools.analysis.run_artifacts import atomic_write_json
    from utils.field_io import load_flow_npz

    inputs = ro.read(args.out / "inputs.json")
    items, profile = ro.data(args, args.dataset, lane=args.lane, lanes=8)
    model = ro.load_base(inputs["weights"], (160, 192, 224), args.device)
    oasis = args.dataset == "OASIS"
    spacing = [1.0 if oasis else 1.15] * 3
    interfaces = [(1, 8), (20, 27), (3, 8), (22, 27)] if oasis else [(7, 15), (8, 16)]
    for x, y, xs, ys, case in items:
        x, y, xs, ys = ro.tensors((x, y, xs, ys), args.device)
        base = ro.base_flow(model, x, y)
        weight = central_roi(y)
        m, f = tissue_maps(x), tissue_maps(y)
        arms = ["base", "affine", "normal"]
        if oasis:
            arms += ["oracle_affine", "oracle_normal"]
        for arm in arms:
            directory = args.out / args.dataset / case / arm
            output = directory / "result.json"
            if output.exists():
                continue
            if arm.startswith("oracle"):
                m, f = [((seg == 3) | (seg == 22)).float() for seg in (xs, ys)]
            started = time.perf_counter()
            flow = base
            if arm.endswith("affine"):
                flow = fit_local_affine(m, f, base, weight, spacing, 4.0, 20)
            elif arm.endswith("normal"):
                flow = normal_update(m, f, base, weight, spacing, 4.0)
            rows, proof = ro.certified_scores(
                flow.detach(), case, time.perf_counter() - started, xs, ys, directory, profile, args.dataset
            )
            if proof["errors"]:
                raise RuntimeError(f"{case}/{arm}: {proof['errors']}")
            result = {"case": case, "arm": arm, "certified": proof["global_homeomorphism"]}
            target = ys.squeeze().cpu().numpy()
            for mode in ("FF", "REP"):
                saved = load_flow_npz(directory / f"{mode}.npz").to(base.device)
                pred = ro.warp_labels(xs, saved, "canonical").squeeze().cpu().numpy()
                metrics = {"dice": rows[mode]["dice_mean"]}
                for a, b in interfaces:
                    metrics[f"{a}_{b}"] = interface_distance(pred, target, a, b, spacing)
                    points, _ = interface_faces(target, a, b, spacing)
                    indices = points / np.array(spacing)
                    lo = np.floor(indices + 1e-7).astype(int)
                    hi = np.ceil(indices - 1e-7).astype(int)
                    alien = ~np.isin(pred[tuple(lo.T)], [a, b]) | ~np.isin(pred[tuple(hi.T)], [a, b])
                    metrics[f"{a}_{b}"]["third_label_fraction"] = float(alien.mean()) if len(alien) else None
                for label in (8, 27, 9, 28, 14, 30) if oasis else (49, 50, 51, 52, 53, 54):
                    metrics[f"dice_lbl_{label}"] = rows[mode][f"dice_lbl_{label}"]
                if oasis:
                    metrics["vent_signed_mm3"] = int(np.isin(pred, [3, 22]).sum() - np.isin(target, [3, 22]).sum())
                    metrics["vent_absolute_mm3"] = abs(metrics["vent_signed_mm3"])
                else:
                    delta = torch.linalg.vector_norm((saved - base) * spacing[0], dim=1).squeeze().cpu().numpy()
                    for a, b in interfaces:
                        points, _ = interface_faces(target, a, b, spacing)
                        metrics[f"{a}_{b}_motion_from_raw_base_mm"] = float(
                            map_coordinates(delta, (points / spacing).T, order=1).mean()
                        )
                result[mode] = metrics
            atomic_write_json(output, result)
            for mode in ("FF", "REP"):
                (directory / f"{mode}.npz").unlink()

        if args.smoke:
            break


def summary(args):
    from experiments.contrast_readout import read
    from tools.analysis.run_artifacts import atomic_write_json

    report = {}
    for ds, keys in (("OASIS", ["1_8", "20_27", "3_8", "22_27"]), ("LPBA", ["7_15", "8_16"])):
        records = [read(p) for p in (args.out / ds).glob("*/*/result.json")]
        if ds == "OASIS":
            cases = read(args.oasis_pairs)["cases"]
            expected = {
                tuple("p_" + row[k].split("_P")[-1] for k in ("moving_subject_id", "fixed_subject_id")) for row in cases
            }
        else:
            expected = set(map(tuple, read(args.external_manifest)["pairs"]))
        arms = ["base", "affine", "normal"] + (["oracle_normal", "oracle_affine"] if ds == "OASIS" else [])
        by = {(r["arm"], tuple(r["case"].split("__"))): r for r in records}
        if set(by) != {(arm, pair) for arm in arms for pair in expected}:
            raise ValueError(f"Incomplete case matrix for {ds}")
        edges = sorted((a, b) for a, b in expected if a < b)
        results = {"certificate_failures": {arm: sum(not by[arm, p]["certified"] for p in expected) for arm in arms}}
        for arm in arms[1:]:
            control = "oracle_affine" if arm == "oracle_normal" else "affine"
            for ref in dict.fromkeys(["base", control]):
                if arm == ref:
                    continue
                scalar_keys = [k for k in records[0]["REP"] if k not in keys]
                for k in [*scalar_keys, *keys]:
                    values = []
                    for a, b in edges:
                        delta = []
                        for p in [(a, b), (b, a)]:
                            v, w = [by[method, p]["REP"][k] for method in (arm, ref)]
                            if k in keys:
                                v, w = v["distance_mm"], w["distance_mm"]
                            if v is not None and w is not None:
                                delta.append(v - w)
                        if len(delta) == 2:
                            values.append(((a, b), np.mean(delta)))
                    row = {"pairs": len(values), "missing_pairs": len(edges) - len(values)}
                    if values:
                        x = np.asarray([v for _, v in values])
                        row["mean_delta"] = float(x.mean())
                        if ds == "OASIS":
                            rng = np.random.default_rng(0)
                            means = rng.choice(x, (4000, len(x))).mean(axis=1)
                            row["ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
                        else:
                            residual = x - x.mean()
                            scores = {}
                            for ((a, b), _), e in zip(values, residual, strict=True):
                                for subject in (a, b):
                                    scores[subject] = scores.get(subject, 0) + e
                            variance = (sum(s * s for s in scores.values()) - residual @ residual) / len(x) ** 2
                            row["dyadic_ci95"] = (
                                [float(x.mean() + z * np.sqrt(variance)) for z in (-1.96, 1.96)]
                                if variance >= 0
                                else None
                            )
                            independent = {tuple(sorted(p)) for p in read(args.external_manifest)["pairs"][2::3]}
                            subset = [v for p, v in values if p in independent]
                            row["disjoint_pairs"] = len(subset)
                            row["disjoint_mean"] = float(np.mean(subset)) if subset else None
                    results[f"{arm}-{ref}/{k}"] = row
        report[ds] = results
    atomic_write_json(args.out / "summary.json", report)


def main():
    import argparse
    from pathlib import Path

    from experiments.contrast_readout import checked, freeze, read
    from tools.analysis.run_artifacts import sha256_file

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "evaluate", "summary"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--external-manifest", required=True, type=Path)
    parser.add_argument("--oasis-root", required=True, type=Path)
    parser.add_argument("--dataset", choices=["OASIS", "LPBA"], default="OASIS")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.oasis_pairs = Path("datasets/splits/oasis_subject_disjoint_v2/pair_manifest.json")
    args.manifest = None
    if args.stage == "prepare":
        from datasets.LPBA40 import read_lpba_manifest
        from experiments.core.data_loaders import oasis_subject_paths, oasis_validation_pairs

        bf = read(args.source / "inputs.json")
        path = checked(bf["weights"]["b0_s0"], bf["sha256"]["b0_s0"])
        lpba = read_lpba_manifest(args.external_manifest, verify_bytes=True)
        _, dev = oasis_subject_paths(args.oasis_root, args.oasis_pairs.with_name("split_manifest.json"))
        pairs = oasis_validation_pairs(dev, args.oasis_pairs)
        if len(pairs) != 100 or len(lpba["pairs"]) != 120 or lpba["spacing_mm"] != [1.15] * 3:
            raise ValueError("Unexpected cohort or geometry")
        freeze(
            args.out / "inputs.json",
            {
                "weights": path,
                "sha256": bf["sha256"]["b0_s0"],
                "oasis_root": str(args.oasis_root.resolve()),
                "pairs": sha256_file(args.oasis_pairs),
                "lpba": lpba["fingerprint"],
            },
        )
    elif args.stage == "evaluate":
        evaluate(args)
    else:
        summary(args)


if __name__ == "__main__":
    main()
