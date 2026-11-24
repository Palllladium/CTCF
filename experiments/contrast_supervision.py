"""A fixed anatomical-loss control using the existing paired IXI trainer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from datasets.IXI import IXIPairSampler, read_ixi_manifest
from experiments.contrast_diagnostics import observe
from experiments.contrast_readout import freeze, read, save_weights
from experiments.contrasts import sync, training_args
from experiments.core.data_loaders import ixi_paired_loaders
from experiments.core.distributed import restored_state_digest
from experiments.core.precision import configure_precision
from experiments.core.train_runtime import run_train
from experiments.train_CTCF import Runner
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import setup_device


def options(args, coefficient):
    settings = SimpleNamespace(manifest=args.manifest, checkpoint=args.checkpoint, precision="bf16")
    options = training_args(settings, args.arm)
    options.exp, options.seed = args.exp, args.seed
    options.w_reg, options.num_workers = 1, 8
    options.max_epoch, options.ncc_mode = 10, "stable"
    options.w_dice = coefficient
    options.ixi_label_ids = str(args.out / "discovery_ids.txt")
    return options


def profile_loaders(options):
    train, validation = ixi_paired_loaders(options)
    dataset = train.dataset
    dataset.rows = [row for row in dataset.rows if row["id"] in dataset.label_ids]
    sampler = IXIPairSampler(len(dataset), options.seed, "supervised-memory-profile", samples=20)
    return DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0), validation


class SupervisionRunner(Runner):
    def __init__(self, args, device, manifest, out):
        super().__init__(args, device)
        self.observation_manifest, self.observation_out = manifest, out
        self.discovery_manifest = dict(manifest)
        self.discovery_manifest["validation"] = manifest["training"]
        self.discovery_manifest["validation_pairs"] = read(Path(args.ixi_label_ids).with_name("splits.json"))["pairs"][
            "discovery"
        ]
        self.labelled_updates = 0
        self.first_trained_epoch = None

    def train_step(self, batch, epoch):
        if self.first_trained_epoch is None:
            self.first_trained_epoch = epoch
        self.labelled_updates += int(batch[6].sum())
        return super().train_step(batch, epoch)

    def on_val_end(self, epoch, _dice, _jac):
        if self.args.max_epoch == 10 and epoch + 1 in (1, 3, 10):
            observe(self, self.observation_manifest, self.observation_out / f"epoch{epoch + 1}")
            observe(self, self.discovery_manifest, self.observation_out / f"discovery_epoch{epoch + 1}")
            if epoch + 1 in (1, 3):
                path = self.observation_out / "weights" / f"epoch{epoch + 1}.pth"
                header = {
                    "arguments": vars(self.args),
                    "precision": self.args.precision,
                    "ncc_mode": self.args.ncc_mode,
                    "input_representation": self.model.input_representation,
                }
                save_weights(path, header, self.model.state_dict())
                atomic_write_json(
                    self.observation_out / f"epoch{epoch + 1}/checkpoint.json",
                    {
                        "epoch": epoch + 1,
                        "checkpoint": str(path),
                        "sha256": sha256_file(path),
                        "scope": "Diagnostic snapshot; fitting resumes only from native last.pth",
                    },
                )


def pair_exposure(training, ids, seed, epochs, updates, first_epoch):
    sampler = IXIPairSampler(len(training), seed, "pair-order-only", samples=updates)
    full = current = 0
    order = hashlib.sha256()
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for moving, fixed in sampler:
            a, b = training[moving]["id"], training[fixed]["id"]
            order.update(f"{epoch},{a},{b}\n".encode())
            labelled = a in ids and b in ids
            full += labelled
            if first_epoch is not None and epoch >= first_epoch:
                current += labelled
    return order.hexdigest(), full, current


def fit(args):
    inputs = read(args.out / "inputs.json")
    reference = inputs["initial"][f"{args.arm}_s{args.seed}"]
    calibration = read(args.out / "calibration.json")
    if calibration["splits_sha256"] != sha256_file(args.out / "splits.json"):
        raise ValueError("Discovery partition changed after Dice calibration")
    config = options(args, calibration["coefficient"])
    directory = args.out / ("profile" if args.stage == "profile" else f"fits/{args.arm}_s{args.seed}")
    binding = {
        "arguments": vars(config).copy(),
        "calibration_sha256": sha256_file(args.out / "calibration.json"),
        "inputs_sha256": sha256_file(args.out / "inputs.json"),
    }
    checkpoint = Path("results") / args.exp / "ckpt/last.pth"
    if checkpoint.exists() and not (directory / "recipe.json").exists():
        raise ValueError("Checkpoint already exists without its fit recipe")
    freeze(directory / "recipe.json", json.loads(json.dumps(binding)))
    if args.stage == "profile":
        config.max_epoch, config.max_train_iters, config.max_val_batches, config.save_ckpt = 1, 20, 1, 0
        config.num_workers = 0
    if checkpoint.exists() and args.stage != "profile":
        config.init_ckpt, config.resume = "", str(checkpoint)
    setup_device(seed=config.seed, deterministic=False)
    manifest = read_ixi_manifest(args.manifest)
    # Readouts include both discovery and the old Val curve; neither chooses training length or checkpoint.
    runner = SupervisionRunner(config, args.device, manifest, directory)
    if not config.resume:
        initial = restored_state_digest(runner.model, runner.optimizer, args.device)["model"]
        if initial != reference:
            raise ValueError("S initialization differs from the matched unsupervised baseline")
    counter, measured = 0, {}
    tick = None
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)

    def timing(_optimizer, _args, _kwargs):
        nonlocal counter, tick
        counter += 1
        if counter == 5:
            tick = sync(args.device)
        if counter == 20:
            measured["update_seconds"] = (sync(args.device) - tick) / 15

    runner.optimizer.register_step_post_hook(timing)
    run_train(config, runner, build_loaders=profile_loaders if args.stage == "profile" else ixi_paired_loaders)
    if args.stage == "profile":
        if counter != 20 or runner.labelled_updates != 20:
            raise RuntimeError("The full-volume profile must exercise twenty labelled updates")
        measured.update(
            updates=counter,
            labelled_updates=runner.labelled_updates,
            peak_allocated_gib=torch.cuda.max_memory_allocated(args.device) / 2**30
            if args.device.type == "cuda"
            else None,
            scope="All pairs labelled for worst-case one-hot/warp memory; five warmup updates excluded; not a time cap",
        )
        atomic_write_json(directory / "report.json", measured)
        print(f"[SUPERVISION PROFILE] {measured}", flush=True)
        return
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["epoch"] != 9:
        raise RuntimeError("S did not reach fixed last10")
    ids = set(read(args.out / "splits.json")["subjects"]["discovery"])
    pair_order, expected, expected_this_attempt = pair_exposure(
        manifest["training"], ids, config.seed, config.max_epoch, config.max_train_iters, runner.first_trained_epoch
    )
    if (not config.resume and runner.first_trained_epoch != 0) or runner.labelled_updates != expected_this_attempt:
        raise RuntimeError("Observed label exposure differs from the matched sampler")
    atomic_write_json(
        directory / "report.json",
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "updates": config.max_train_iters * config.max_epoch,
            "pair_order_sha256": pair_order,
            "first_epoch_this_attempt": runner.first_trained_epoch,
            "arm": args.arm,
            "seed": args.seed,
            "labelled_updates_full_recipe": expected,
            "labelled_updates_this_attempt": runner.labelled_updates,
            "initial_model_sha256": reference,
            "endpoint": "last10; no validation selection or extension",
            "supervision": "Dice uses IXI30 foreground labels only when both subjects are discovery237; all 397 remain in training",
            "coefficient": config.w_dice,
            "trajectory": [read(directory / f"epoch{epoch}/checkpoint.json") for epoch in (1, 3)]
            + [{"epoch": 10, "checkpoint": str(checkpoint), "sha256": sha256_file(checkpoint)}],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1))
    parser.add_argument("--arm", required=True, choices=("b0", "b1"))
    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_precision("bf16" if args.device.type == "cuda" else "fp32", args.device)
    fit(args)


if __name__ == "__main__":
    main()
