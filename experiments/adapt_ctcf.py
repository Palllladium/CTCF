"""One-channel T1 transfer from OASIS to paired IXI. Train U, M or C from the same parent."""

import argparse
import copy
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from datasets.IXI import IXIPairedDataset, IXIPairSampler, read_ixi_manifest
from experiments.core.data_loaders import oasis_subject_paths, oasis_validation_pairs
from experiments.core.precision import configure_precision
from experiments.core.train_runtime import run_train
from experiments.train_CTCF import Runner, parse_args
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from utils import pkload, setup_device

SPLITS = Path("datasets/splits/oasis_subject_disjoint_v2")


class IXIOasisSampler(Sampler):
    """Keep every IXI draw in U; replace even global updates by OASIS in M and C."""

    def __init__(self, ixi_size, oasis_size, mixed, seed, steps):
        self.ixi = IXIPairSampler(ixi_size, seed, "", samples=steps)
        self.oasis_size, self.mixed, self.epoch = oasis_size, mixed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.ixi.set_epoch(epoch)

    def __len__(self):
        return len(self.ixi)

    def __iter__(self):
        offset = self.epoch * len(self)
        n_old = (offset + len(self)) // 2 - offset // 2
        # A separate random stream: replay must not affect the IXI partner draws.
        if self.mixed and n_old:
            old = iter(IXIPairSampler(self.oasis_size, self.ixi.seed + 10000 + self.epoch, "", samples=n_old))
        for step, pair in enumerate(self.ixi, offset + 1):
            replay = self.mixed and step % 2 == 0
            a, b = next(old) if replay else pair
            yield replay, a, b


class IXIOasisT1(Dataset):
    """Native scalar PKL intensities only; no flips, pre-shift, second contrast or label targets."""

    def __init__(self, manifest, oasis):
        self.paths = ([r["t1"] for r in manifest["training"]], oasis)
        self.shape = tuple(manifest["shape"])

    def __getitem__(self, index):
        replay, i, j = index
        images = []
        for k in (i, j):
            path = self.paths[replay][k]
            image = pkload(path)[0]
            if image.shape != self.shape:
                raise ValueError(f"Unexpected T1 shape for {path}: {image.shape}")
            images.append(torch.from_numpy(np.ascontiguousarray(image[None], dtype=np.float32)))
        return images[0], images[1], replay


class IXIValT1(IXIPairedDataset):
    def __getitem__(self, index):
        x, y, xs, ys = super().__getitem__(index)
        return x[:1], y[:1], xs, ys


def build_loaders(args):
    manifest = read_ixi_manifest(args.ixi_manifest, require_t2=False)
    oasis, dev = oasis_subject_paths(args.oasis_root, SPLITS / "split_manifest.json")
    oasis_validation_pairs(dev, SPLITS / "pair_manifest.json")
    if (len(manifest["training"]), len(manifest["validation"]), len(oasis), len(dev)) != (397, 58, 294, 100):
        raise ValueError("Expected the frozen IXI 397/58 and OASIS 294/100 splits")
    if tuple(manifest["shape"]) != (160, 192, 224):
        raise ValueError("Expected the native IXI and OASIS grid")
    train = IXIOasisT1(manifest, oasis)
    sampler = IXIOasisSampler(
        len(train.paths[0]), len(oasis), args.adaptation != "U", args.pair_seed, args.max_train_iters
    )
    args.ixi_manifest_sha256 = manifest["fingerprint"]
    args.oasis_split_sha256 = sha256_file(SPLITS / "split_manifest.json")
    order = hashlib.sha256()
    for epoch in range(args.max_epoch):
        sampler.set_epoch(epoch)
        for replay, i, j in sampler:
            a, b = (Path(train.paths[replay][k]).name for k in (i, j))
            order.update(f"{int(replay)} {a} {b}\n".encode())
    sampler.set_epoch(0)
    sampler.fingerprint = order.hexdigest()
    print(f">>> train pair order SHA256={sampler.fingerprint}")
    validation = IXIValT1(manifest, "b0", validation=True)
    options = dict(batch_size=1, num_workers=args.num_workers, pin_memory=True)
    return DataLoader(train, sampler=sampler, **options), DataLoader(validation, **options)


class AdaptationRunner(Runner):
    def __init__(self, args, device):
        super().__init__(args, device)
        self.parent = None
        if args.retention_weight:
            # Copy after strict initialization, outside the optimizer and student state_dict.
            self.parent = copy.deepcopy(self.model).requires_grad_(False).eval()

    def train_step(self, batch, epoch):
        x, y, *_ = self._unpack(batch)
        replay = bool(batch[2].item())
        targets = None
        if replay and self.parent is not None:
            with torch.no_grad():
                targets = tuple(self.parent(a, b, alpha_l1=1.0, alpha_l3=1.0)[1] for a, b in ((x, y), (y, x)))
        loss, logs = self._pair_loss(x, y, None, None, epoch, parent_flows=targets)
        logs["oasis_pair"] = float(replay)
        return loss, logs


def recipe(options):
    # Use the standard runner's defaults for inactive features, not a second training loop.
    args = parse_args([])
    args.ds, args.config, args.image_channels = "IXI", "CTCF-CascadeA-Mamba", 1
    args.l3_svf, args.finetune = 0, 1
    args.max_epoch, args.max_train_iters, args.seed = 3, 399, 0
    args.lr, args.precision, args.ncc_mode = 2e-5, "bf16", "stable"
    args.w_reg, args.w_icon, args.w_jac = 1.0, 0.05, 0.005
    # The IXI sampler adds the epoch number. Keep model RNG fixed and use disjoint epoch streams.
    args.adaptation = options.arm[0]
    args.pair_order = int(options.arm[1:] or 0)
    args.pair_seed = args.pair_order * args.max_epoch
    args.retention_weight = 0.01 if args.adaptation == "C" else 0.0
    args.ixi_manifest, args.oasis_root = options.ixi_manifest, options.oasis_root
    args.exp, args.num_workers, args.last_only = f"{options.exp}/{options.arm}", options.workers, True
    args.init_ckpt = options.parent
    args.parent_sha256 = sha256_file(Path(args.init_ckpt))
    return args


def parse_options(description, *, evaluation=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--orders", type=int, choices=(1, 2), default=1)
    arms_help = "U/M/C, or U0/M0/C0 and U1/M1/C1 for two orders"
    parser.add_argument("--arm", required=True, help=arms_help + ("; P, check, summary" if evaluation else ""))
    parser.add_argument("--exp", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--ixi-manifest", required=True)
    parser.add_argument("--oasis-root", required=True)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    arms = list("UMC") if options.orders == 1 else [f"{a}{i}" for i in range(2) for a in "UMC"]
    if evaluation:
        arms.extend(("P", "check", "summary"))
    if options.arm not in arms:
        parser.error(f"--orders {options.orders} requires --arm from {arms}")
    if Path(options.exp).name != options.exp or options.exp in {"", ".."}:
        parser.error("--exp must be one directory name")
    return options


def main():
    args = recipe(parse_options(__doc__))
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use one process per independent arm, not torchrun")
    for root in ("results", "logs"):
        (Path(root) / args.exp).mkdir(parents=True, exist_ok=False)
    device = setup_device(gpu_id=0, seed=args.seed)
    configure_precision(args.precision, device)

    def loaders(args):
        train, val = build_loaders(args)
        atomic_write_json(
            Path("results") / args.exp / "recipe.json", {**vars(args), "order": train.sampler.fingerprint}
        )
        return train, val

    run_train(args, AdaptationRunner(args, device), loaders)


if __name__ == "__main__":
    main()
