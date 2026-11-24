"""Frozen-cohort CTCF readouts for paired anatomical controls."""

from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from datasets.IXI import IXIPairedDataset, read_ixi_manifest
from experiments.core.data_loaders import oasis_subject_paths, oasis_validation_pairs
from experiments.core.field_scoring import paired_dice_delta, score, score_saved_field, warp_labels
from experiments.core.inference_metrics import MetricProfile, metric_profile_for
from experiments.core.inference_runtime import load_checkpoint_state
from experiments.core.model_adapters import get_model_adapter
from experiments.repair_diagnostics import repair_one
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import Grad3d, pkload
from utils.field import _warp, legacy_sampling_displacement
from utils.field_io import load_flow_npz
from utils.losses import stable_ncc_map

CORTEX = (2, 22)
DEEP_GRAY = (7, 8, 9, 10, 27, 28, 29, 30)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen inputs or procedure changed: {path}")
    else:
        atomic_write_json(path, value)


def data(args, split, *, lane=0, lanes=1):
    if split in ("discovery", "selection", "sealed"):
        manifest = read_ixi_manifest(args.manifest, require_t2=False)
        pairs = read(args.out / "splits.json")["pairs"][split][lane::lanes]
        local = copy.deepcopy(manifest)
        local["validation"], local["validation_pairs"] = local["training"], pairs
        dataset = IXIPairedDataset(local, "b0", validation=True)
        return (
            (x[:1], y[:1], xs, ys, "__".join(pair)) for pair, (x, y, xs, ys) in zip(pairs, dataset, strict=True)
        ), metric_profile_for("IXI")
    options = SimpleNamespace(
        dataset=split,
        manifest={"IXI": args.manifest, "LPBA": args.external_manifest, "OASIS": args.oasis_pairs}[split],
        oasis_root=args.oasis_root,
        limit=0,
    )
    items, profile, _, _ = cases(options, lane=lane, lanes=lanes)
    return items, profile


def tensors(values, device):
    return [value[None].to(device) for value in values]


def measure(field, case, x, y, xs, ys, profile, *, row=None):
    if not torch.isfinite(field).all():
        raise FloatingPointError(f"Non-finite field: {case}")
    row = dict(row) if row is not None else score(field, case, 0, xs, ys, 0, "canonical", profile=profile)
    row["regularity"] = float(Grad3d(penalty="l2")(field))
    row["ncc"] = float(stable_ncc_map(_warp(x[:, :1], field), y[:, :1]).mean())
    if profile.labels == metric_profile_for("IXI").labels:
        row.update(error_counts(warp_labels(xs, field, "canonical").long(), ys))
    return row


def save_weights(path, source, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        key: source[key]
        for key in ("arguments", "precision", "ncc_mode", "input_representation", "intervention")
        if key in source
    }
    saved["state_dict"] = state
    temporary = path.with_suffix(".tmp")
    torch.save(saved, temporary)
    temporary.replace(path)


def case_names(args, split):
    if split in ("discovery", "selection", "sealed"):
        return ["__".join(pair) for pair in read(args.out / "splits.json")["pairs"][split]]
    if split == "IXI":
        return ["__".join(pair) for pair in read(args.manifest)["validation_pairs"]]
    if split == "LPBA":
        return ["__".join(pair) for pair in read(args.external_manifest)["pairs"]]
    return [
        f"p_{r['moving_subject_id'].rsplit('_P', 1)[1]}__p_{r['fixed_subject_id'].rsplit('_P', 1)[1]}"
        for r in read(args.oasis_pairs)["cases"]
    ]


def error_counts(predicted, fixed):
    result = {}
    for name, labels in (("cortex", CORTEX), ("cortex_2", (2,)), ("cortex_22", (22,)), ("deep_gray", DEEP_GRAY)):
        p, t = [torch.isin(value, value.new_tensor(labels)) for value in (predicted, fixed)]
        result.update(
            {
                f"{name}_{key}": int(value.sum())
                for key, value in (("tp", p & t), ("fp", p & ~t), ("fn", ~p & t), ("predicted", p), ("fixed", t))
            }
        )
    return result


def group_mean(rows, *, regions=None):
    if not rows:
        raise ValueError("Cannot aggregate an empty readout")
    pairs = defaultdict(list)
    for row in rows:
        pairs[tuple(sorted(row["case_id"].split("__")))].append(row)
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    mean = {k: float(np.mean([np.mean([r[k] for r in group]) for group in pairs.values()])) for k in keys}
    regions = {"cortex": CORTEX, "deep_gray": DEEP_GRAY} if regions is None else regions
    for name, labels in regions.items():
        if all(f"dice_lbl_{label}" in mean for label in labels):
            mean[name] = float(np.mean([mean[f"dice_lbl_{label}"] for label in labels]))
    return {"directions": len(rows), "unordered_pairs": len(pairs), "means": mean}


def checked(path, digest):
    if sha256_file(Path(path)) != digest:
        raise ValueError(f"Different bytes from the reference run: {path}")
    return str(path)


def field_rows(field, case, x, y, xs, ys, profile, folder, exact):
    rows = {"FF": measure(field, case, x, y, xs, ys, profile)}
    if not exact:
        return {"rows": rows, "complete": True}
    atomic_write_json(folder / "readout.json", {"rows": rows, "complete": False})
    scored, proof = certified_scores(field, case, 0, xs, ys, folder, profile, "IXI")
    if "REP" in scored:
        repaired = load_flow_npz(folder / "REP.npz").to(field.device)
        rows["REP"] = measure(repaired, case, x, y, xs, ys, profile, row=scored["REP"])
    result = {
        "rows": rows,
        "certificate": proof,
        "complete": bool(proof["global_homeomorphism"] and not proof["errors"]),
    }
    atomic_write_json(folder / "readout.json", result)
    return result


def load_base(path, shape, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    options = saved.get("arguments", {})
    model = (
        get_model_adapter("ctcf")
        .build(
            config_key=options.get("config", "CTCF-CascadeA-Mamba"),
            time_steps=options.get("time_steps", 6),
            img_size=tuple(shape),
            image_channels=options.get("image_channels") or 1,
            l3_svf=bool(options.get("l3_svf", 0)),
        )
        .to(device)
    )
    load_checkpoint_state(model, str(path), strict=True)
    model.requires_grad_(False).eval()
    return model


def cases(args, *, lane=0, lanes=1):
    if not 0 <= lane < lanes:
        raise ValueError("Require 0 <= lane < lanes")
    if args.dataset == "IXI":
        manifest = read_ixi_manifest(args.manifest, require_t2=False)
        manifest["validation_pairs"] = manifest["validation_pairs"][lane::lanes]
        dataset = IXIPairedDataset(manifest, "b0", validation=True)
        profile = metric_profile_for("IXI")
        names = ["__".join(pair) for pair in manifest["validation_pairs"]]
        items = ((x[:1], y[:1], xs, ys, name) for name, (x, y, xs, ys) in zip(names, dataset, strict=True))
        signature = manifest["fingerprint"]
        count = len(names)
    elif args.dataset == "LPBA":
        from datasets.LPBA40 import LPBAPairDataset, read_lpba_manifest

        manifest = read_lpba_manifest(args.manifest)
        manifest["pairs"] = manifest["pairs"][lane::lanes]
        dataset = LPBAPairDataset(manifest)
        common = metric_profile_for("IXI")
        profile = MetricProfile(tuple(manifest["label_ids"]), common.jac_metrics, common.jac_log)
        items, signature = iter(dataset), sha256_file(args.manifest)
        count = len(dataset)
    else:
        split = Path("datasets/splits/oasis_subject_disjoint_v2/split_manifest.json")
        _, development = oasis_subject_paths(args.oasis_root, split)
        pairs = oasis_validation_pairs(development, args.manifest)[lane::lanes]

        def read_pairs():
            for moving, fixed in pairs:
                values = []
                for path in (moving, fixed):
                    subject = pkload(path)
                    image, labels = subject if len(subject) == 2 else (subject[0], subject[2])
                    values.extend(torch.from_numpy(np.ascontiguousarray(a))[None] for a in (image, labels))
                x, xs, y, ys = values
                yield x.float(), y.float(), xs.long(), ys.long(), f"{Path(moving).stem}__{Path(fixed).stem}"

        items, profile, signature = read_pairs(), metric_profile_for("OASIS"), sha256_file(args.manifest)
        count = len(pairs)
    return items, profile, signature, min(count, args.limit) if args.limit else count


def certified_scores(flow, case, seconds, xs, ys, directory, profile, dataset, *, repair_fn=None):
    started = time.perf_counter()
    options = dict(profile=profile, certify_modes=("REP",), cache=False, repair_columns=False)
    rows, report = score_saved_field(flow, case, seconds, xs, ys, directory, repair_fn=repair_fn, **options)
    recovery = {"used": False, "fallback": False, "selected": "standard80"}
    if dataset == "IXI" and not report["global_homeomorphism"]:
        recovery["used"] = True
        atomic_write_json(directory / "recovery" / "standard_report.json", report)
        try:
            old = load_flow_npz(directory / "REP.npz").to(flow.device) if "REP" in rows else None
            record = repair_one(
                flow,
                old,
                {
                    "dataset": dataset,
                    "case_id": case,
                    "old_tri_iters": report.get("repair", {}).get("tri_proj_iters", 80),
                    "diagnostics": False,
                },
                (xs, ys),
                directory / "recovery",
            )
            chosen = load_flow_npz(directory / "recovery" / record["selected"] / "REP.npz").to(flow.device)
            rows, report = score_saved_field(
                flow,
                case,
                seconds,
                xs,
                ys,
                directory,
                repair_fn=lambda _raw: (chosen, {}),
                **options,
            )
            recovery.update(fallback=bool(record["fallback"]), selected=record["selected"])
            # Recovery includes certificate-based candidate selection, persistence and scoring.
            rows["REP"]["time_sec"] = seconds + time.perf_counter() - started
        except (RuntimeError, ValueError, OSError, FloatingPointError) as error:
            report["errors"].append(f"accepted_repair_recovery: {error!r}")
            recovery["error"] = repr(error)
    if "REP" in rows:
        identity = not bool(torch.count_nonzero(load_flow_npz(directory / "REP.npz")))
        rows["REP"].update(
            recovery_used=int(recovery["used"]),
            recovery_fallback=int(recovery["fallback"]),
            identity_used=int(identity),
        )
    policy = (
        "standard80_then_accepted_extended_IXI_recovery"
        if repair_fn is None
        else "provided_boundary_repair_then_accepted_extended_IXI_recovery"
    )
    report.update(repair_policy=policy, recovery=recovery)
    atomic_write_json(directory / "metrics.json", rows)
    atomic_write_json(directory / "report.json", report)
    return rows, report


def comparison(first, second, dataset, *, certified=False):
    result = paired_dice_delta(first, second)
    result["threshold_crossed"] = result["resource_signal"]
    result["resource_signal"] = bool(certified and result["threshold_crossed"])
    result["certified_comparison"] = certified
    if dataset == "LPBA":
        result.pop("ci95", None)
        result["scope"] = "Descriptive graph-pair average; graph pairs share subjects, no independent-pair interval"
    tables = [{row["case_id"]: row for row in rows} for rows in (first, second)]
    columns = sorted(
        key for key in first[0] if key.startswith("dice_lbl_") or key in ("sdlogj", "sdlogj_plus3", "ndv_percent")
    )
    result["metric_deltas"] = {
        key: float(np.mean([float(tables[0][case][key]) - float(tables[1][case][key]) for case in tables[0]]))
        for key in columns
        if all(key in row for rows in tables for row in rows.values())
    }
    if dataset == "IXI":
        groups = {"cortex": (2, 22), "deep_gray": (7, 8, 9, 10, 27, 28, 29, 30), "cerebellum": (5, 6, 25, 26)}
        result["region_deltas"] = {
            name: {
                "labels": labels,
                "mean": float(np.mean([result["metric_deltas"][f"dice_lbl_{label}"] for label in labels])),
            }
            for name, labels in groups.items()
            if all(f"dice_lbl_{label}" in result["metric_deltas"] for label in labels)
        }
    return result


@torch.no_grad()
def base_flow(model, moving, fixed, precision="bf16"):
    channels = model.cfg.image_channels
    x, y = [value[:, :1].expand(-1, channels, -1, -1, -1) for value in (moving, fixed)]
    with torch.autocast(
        device_type=moving.device.type,
        dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
        enabled=moving.is_cuda and precision in ("fp16", "bf16"),
    ):
        flow = model(x, y, alpha_l1=1.0, alpha_l3=1.0)[1]
    return legacy_sampling_displacement(flow.float())
