"""Replay paired validation fields and score stored endpoints, including IXI recovery."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from datasets.IXI import IXIPairedDataset, read_ixi_manifest
from experiments.certificate.diagnostics import repair_one
from experiments.core.data_loaders import oasis_subject_paths, oasis_validation_pairs
from experiments.core.field_scoring import score_saved_field
from experiments.core.inference_metrics import MetricProfile, metric_profile_for
from experiments.core.inference_runtime import load_checkpoint_state
from experiments.core.model_adapters import get_model_adapter
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import pkload
from utils.field import legacy_sampling_displacement
from utils.field_io import load_flow_npz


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
