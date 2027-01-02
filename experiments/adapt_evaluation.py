"""Score final FF fields, with the original BC conventions, before any repair."""

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from datasets.IXI import read_ixi_manifest
from experiments.adapt_ctcf import SPLITS, build_loaders, parse_options, recipe
from experiments.certificate.readout import base_flow, cases, load_base
from experiments.core.field_scoring import warp_labels
from experiments.core.precision import configure_precision
from experiments.core.train_logging import _read_metrics
from tools.analysis.run_artifacts import sha256_file
from utils import setup_device
from utils.common import validate_subject_pairs
from utils.dice import dice_per_label, hd95_mean_labels
from utils.spectral.spectral_interval import orientation_counts

# Dense labels (IXI after SegNorm); not the original FreeSurfer IDs.
# Each tuple lists cortex, white matter, putamen and deep nuclei respectively.
GROUPS = {
    "IXI": ((2, 22), (1, 21), (9, 29), (7, 8, 9, 10, 27, 28, 29, 30)),
    "OASIS": ((2, 21), (1, 20), (9, 28), (7, 8, 9, 10, 26, 27, 28, 29)),
}
PANELS = {"IXI": 29, "OASIS": 50}


def anatomy(dataset, profile, pred, fixed):
    """Keep the native HD95 convention but expose every empty VOI separately."""
    labels = profile.labels
    dice = dice_per_label(pred, fixed, labels)
    values = dict(zip(labels, dice, strict=True))
    ctx, wm, put, deep = GROUPS[dataset]
    row = {"dice": dice.mean(), "hd95": hd95_mean_labels(pred, fixed, labels)}
    for key, group in (("cortex", ctx), ("putamen", put), ("deep", deep)):
        row[key] = np.mean([values[k] for k in group])
    row.update({f"dice_lbl_{k}": v for k, v in values.items()})
    # Rows: true fixed label; columns: warped moving label, including ignored labels.
    a, b = (s.view(-1).cpu().numpy() for s in (fixed, pred))
    size = int(max(a.max(), b.max(), max(labels))) + 1
    table = np.bincount(a * size + b, minlength=size * size).reshape(size, size)
    for side, counts in (("fixed", table.sum(1)), ("warped", table.sum(0))):
        row[f"empty_{side}"] = ";".join(str(k) for k in labels if not counts[k])
    for tissue, ids in (("cortex", ctx), ("putamen", put)):
        for other, partners in (("wm", wm), ("zero", (0,))):
            row[f"{tissue}_to_{other}"] = table[np.ix_(ids, partners)].sum()
            row[f"{other}_to_{tissue}"] = table[np.ix_(partners, ids)].sum()
    return row


def paired(rows, count):
    """Return the mean of both directions of each disjoint pair, keyed independently of file order."""
    keys = [tuple(row["case_id"].split("__")) for row in rows]
    if len(keys) != count * 2:
        raise ValueError(f"Expected {count} reciprocal pairs; got {len(keys)} directions")
    validate_subject_pairs(keys, [a for a, _ in keys])
    by_key = dict(zip(keys, rows, strict=True))
    pairs = sorted((a, b) for a, b in keys if a < b)
    metrics = ("dice", "hd95", "cortex", "deep", "putamen", "negative", "unknown")
    values = np.array([[[float(by_key[p][k]) for k in metrics] for p in (ab, ab[::-1])] for ab in pairs])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite endpoint")
    return pairs, dict(zip(metrics, values.mean(axis=1).T, strict=True))


def comparison(dataset, runs, count):
    reference, results = None, {}
    for arm in "PUMC":
        keys, results[arm] = paired(runs[arm], count)
        if reference is not None and keys != reference:
            raise ValueError("Panel subjects or pairs changed between arms")
        reference = keys
    means = {arm: {k: float(v.mean()) for k, v in metrics.items()} for arm, metrics in results.items()}
    contrasts = {}
    for control in "PUM":
        delta = results["C"]["dice"] - results[control]["dice"]
        loo = (delta.sum() - delta) / (count - 1)
        contrasts[control] = {
            "delta": float(delta.mean()),
            "wins": int((delta > 0).sum()),
            "loo_min": float(loo.min()),
            "loo_max": float(loo.max()),
        }
    controls = "PUM" if dataset == "IXI" else "PM"
    floor = min(contrasts[k][stat] for k in controls for stat in ("delta", "loo_min"))
    cortex_ids = GROUPS[dataset][0]
    side_drop = any(
        np.mean([float(r[f"dice_lbl_{label}"]) for r in runs["C"]])
        < np.mean([float(r[f"dice_lbl_{label}"]) for r in runs["P"]])
        for label in cortex_ids
    )
    return {
        "means": means,
        "C_minus": contrasts,
        "dice_pass": floor > 0 if dataset == "IXI" else floor >= 0,
        "hd95_or_cortex_worse": means["C"]["hd95"] > means["P"]["hd95"] or means["C"]["cortex"] < means["P"]["cortex"],
        "either_cortex_worse": bool(side_drop),
        "empty_cases": {
            arm: sum(bool(r["empty_warped"] or r["empty_fixed"]) for r in rows) for arm, rows in runs.items()
        },
    }


def verify_training(args, arm, saved, rows, order):
    """Check the final optimizer update, the complete epoch journal and the planned replay sequence."""
    if saved["epoch"] != args.max_epoch - 1 or len(rows) != args.max_epoch:
        raise ValueError(f"{arm}: need the last checkpoint and every epoch")
    actual = saved["arguments"]
    for key in (
        "exp",
        "adaptation",
        "parent_sha256",
        "ixi_manifest_sha256",
        "oasis_split_sha256",
        "lr",
        "batch_size",
        "precision",
        "seed",
        "max_train_iters",
        "max_epoch",
        "w_reg",
        "w_jac",
        "w_icon",
        "ncc_mode",
        "retention_weight",
        "image_channels",
        "l3_svf",
        "finetune",
        "w_dice",
        "config",
    ):
        if actual[key] != getattr(args, key):
            raise ValueError(f"{arm}: different checkpoint argument: {key}")
    # The original single-order checkpoints used the model seed directly for pair sampling.
    if actual.get("pair_order", 0) != args.pair_order or actual.get("pair_seed", actual["seed"]) != args.pair_seed:
        raise ValueError(f"{arm}: unexpected pair stream")
    if saved["training"]["sampler_fingerprint"] != order:
        raise ValueError(f"{arm}: unexpected training pair order")
    steps = args.max_train_iters
    if {int(v["step"]) for v in saved["optimizer"]["state"].values()} != {steps * args.max_epoch}:
        raise ValueError(f"{arm}: incomplete Adam updates")
    for epoch, row in enumerate(rows):
        meters = json.loads(row["loss_meters_json"])
        n_old = ((epoch + 1) * steps // 2 - epoch * steps // 2) if args.adaptation != "U" else 0
        if (
            int(row["epoch"]) != epoch
            or int(row["train_iterations"]) != steps
            or float(row["learning_rate"]) != args.lr
            or meters["amp_skipped"]["sum"] != 0
            or meters["oasis_pair"]["count"] != steps
            or meters["oasis_pair"]["sum"] != n_old
            or meters.get("retention_mse", {}).get("count", 0) != (n_old if args.adaptation == "C" else 0)
        ):
            raise ValueError(f"{arm}: incomplete updates or incorrect replay dose in epoch {epoch}")


@torch.no_grad()
def evaluate_arm(options, device, destination):
    checking = options.arm == "check"
    arm = "P" if checking else options.arm
    checkpoint = Path(options.parent) if arm == "P" else Path("results") / options.exp / arm / "ckpt/last.pth"
    if arm != "P":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected = recipe(options)
        loader, _ = build_loaders(expected)
        history = _read_metrics(Path("logs") / expected.exp / "metrics.csv", expected.exp, "IXI")
        verify_training(expected, arm, state, history, loader.sampler.fingerprint)
        print(f"{arm} confirmed {expected.max_epoch * expected.max_train_iters} updates")
        del state
    model = load_base(checkpoint, (160, 192, 224), device)
    if model.image_channels != 1 or model.l3_svf:
        raise ValueError("Expected a scalar-input Mamba with additive L3")
    print(f"{arm}: {checkpoint} sha256={sha256_file(checkpoint)}")
    for dataset, count in PANELS.items():
        manifest = options.ixi_manifest if dataset == "IXI" else SPLITS / "pair_manifest.json"
        panel = SimpleNamespace(dataset=dataset, manifest=manifest, oasis_root=options.oasis_root, limit=0)
        items, profile, signature, length = cases(panel)
        print(f"{dataset} directions={length} manifest={signature}")
        if length != 2 * count:
            raise ValueError(f"Unexpected number of {dataset} directions")
        rows = []
        started = time.monotonic()
        for x, y, xs, ys, name in items:
            flow = base_flow(model, x[None].to(device), y[None].to(device))
            pred = warp_labels(xs[None].to(device), flow, "canonical").long().cpu()
            row = {"case_id": name, "field_sha256": hashlib.sha256(flow.cpu().contiguous().numpy()).hexdigest()}
            row.update(orientation_counts(flow[0]))
            row.update(anatomy(dataset, profile, pred, ys[None].long()))
            if checking:
                if not np.isfinite([row["dice"], row["hd95"]]).all() or row["dice"] <= 0:
                    raise ValueError(f"Invalid preflight metrics on {name}")
                print(f"[check] {name} dice={row['dice']} hd95={row['hd95']} cells={row['cells']}")
                break
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == length:
                print(f"[{arm}] {dataset} {len(rows)}/{length}", flush=True)
        if checking:
            continue
        paired(rows, count)
        print(f"[{arm}] {dataset} evaluation seconds={time.monotonic() - started:.2f}")
        with (destination / f"{dataset}_{arm}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(destination, orders=1):
    # P is evaluated once. Preserve the original single-order report; never pool orders as extra subjects.
    reports = {}
    seen = set()
    for i in range(orders):
        suffix = str(i) if orders == 2 else ""
        if orders == 2:
            hashes = {}
            for arm in "UMC":
                run = json.loads((destination / f"{arm}{suffix}" / "recipe.json").read_text())
                if run["pair_order"] != i or run["adaptation"] != arm:
                    raise ValueError(f"Unexpected recipe for {arm}{suffix}")
                hashes[arm] = run["order"]
            if hashes["M"] != hashes["C"] or len(set(hashes.values())) != 2 or seen.intersection(hashes.values()):
                raise ValueError(f"Mismatched or repeated training pair order: {hashes}")
            seen.update(hashes.values())
        panels = {}
        for dataset, count in PANELS.items():
            runs = {}
            for arm in "PUMC":
                tag = "P" if arm == "P" else arm + suffix
                with (destination / f"{dataset}_{tag}.csv").open(newline="") as stream:
                    runs[arm] = list(csv.DictReader(stream))
            panels[dataset] = comparison(dataset, runs, count)
        reports[str(i)] = panels
    result = reports["0"]
    if orders == 2:
        checks = [panel for panels in reports.values() for panel in panels.values()]
        result = {
            "orders": reports,
            "dice_pass": all(p["dice_pass"] for p in checks),
            "hd95_or_cortex_worse": any(p["hd95_or_cortex_worse"] for p in checks),
            "either_cortex_worse": any(p["either_cortex_worse"] for p in checks),
        }
    payload = json.dumps(result, indent=2, allow_nan=False)
    print(payload)
    (destination / "summary.json").write_text(payload + "\n")


def preflight(options):
    # Verify all T1 hashes once; the auxiliary modality is not required on disk.
    print(f"[check] torch={torch.__version__} CUDA={torch.version.cuda} CUDA_HOME={os.getenv('CUDA_HOME')}")
    if torch.cuda.device_count() != len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
        raise RuntimeError("Not all requested devices are visible")
    for i in range(torch.cuda.device_count()):
        configure_precision("bf16", torch.device("cuda", i))
    print("[check] verifying IXI T1 files")
    read_ixi_manifest(options.ixi_manifest, require_t2=False, verify_bytes=True)
    args = recipe(SimpleNamespace(**(vars(options) | {"arm": "C0" if options.orders == 2 else "C"})))
    train, _ = build_loaders(args)
    print(f"[check] IXI {args.ixi_manifest_sha256} OASIS {args.oasis_split_sha256}")
    order = iter(train.sampler)
    for replay in (False, True):
        x, y, old = train.dataset[next(order)]
        if old != replay or any(t.shape != (1, 160, 192, 224) or not t.isfinite().all() for t in (x, y)):
            raise ValueError("Invalid T1 training example")


def main():
    options = parse_options(__doc__, evaluation=True)
    destination = Path("results") / options.exp
    if options.arm == "summary":
        summarize(destination, options.orders)
        return
    device = setup_device()
    if device.type != "cuda":
        raise RuntimeError("CUDA required")
    configure_precision("bf16", device)
    if options.arm == "check":
        preflight(options)
    evaluate_arm(options, device, destination)
    print(f"Peak evaluation memory (GiB): {torch.cuda.max_memory_allocated() / 2**30:.3f}")


if __name__ == "__main__":
    main()
