from __future__ import annotations

import argparse
import math

from experiments.core.cli_common import optional_bool
from experiments.core.precision import add_precision_arg
from models.CTCF.configs import CONFIGS

_INT_OVERRIDES = ("l1_base_ch", "l3_base_ch", "l3_iters", "l3_num_heads", "image_channels")
_BOOL_OVERRIDES = ("l3_unshared", "l1_half_res", "l2_full_res", "l3_full_res", "l3_svf")
_ERROR_MODE_CHOICES = ("absdiff", "gradmag", "ncc")
_CORR_MODE_CHOICES = ("none", "hadamard", "corr", "corr_feat")

_OVERRIDE_HELP = {
    "input_representation": "Network input: raw intensities or Gaussian MIND-6; losses use the original images.",
    "image_channels": "Image channels per subject (default: 1; paired-contrast Mamba: 2).",
    "l1_base_ch": "L1 coarse-net base channels (default: config value).",
    "l3_base_ch": "L3 refiner base channels (default: config value).",
    "l3_iters": "Number of L3 refinement iterations (default: config value, typically 1).",
    "l3_num_heads": "M1 multi-head L3: parallel flow heads with per-voxel routing (default: config value).",
    "l3_error_mode": "L3 error-map mode.",
    "l3_corr_mode": "L3 correspondence cost-volume injected before the flow head (none/hadamard/corr/corr_feat).",
    "l3_unshared": "use separate L3 weights per iteration (requires l3_iters>1).",
    "l1_half_res": "run L1 at half-res instead of quarter-res.",
    "l2_full_res": "run L2 at full-res.",
    "l3_full_res": "run L3 at full-res.",
    "l3_svf": "integrate L3 delta as SVF via scaling-and-squaring.",
    "l3_ls_space": "INFERENCE-ONLY certified line-search: clip each L3 update to the largest "
    "locally admissible trial fraction. off (default) | vel (integrate t*delta per probe) | disp "
    "(integrate once, scale the increment).",
    "l3_ls_eps": "certificate margin for --*l3_ls_space (tri_cert_bound >= eps at each L3 step).",
}

CTCF_OVERRIDE_KEYS = (
    *_INT_OVERRIDES,
    "input_representation",
    "l3_error_mode",
    "l3_corr_mode",
    "l3_ls_space",
    "l3_ls_eps",
    *_BOOL_OVERRIDES,
)


def add_ctcf_train_args(p: argparse.ArgumentParser) -> None:
    add_precision_arg(p)
    p.add_argument(
        "--ncc_mode",
        choices=("legacy", "stable"),
        default="legacy",
        help="Legacy FP32 NCC or stable binary64 local moments.",
    )
    p.add_argument(
        "--oasis_split", default="", help="Train/Dev manifest; validation uses the adjacent pair_manifest.json"
    )
    p.add_argument("--ixi_pairs", default="", help="Prepared, reviewed IXI T1/T2 subject-pair manifest.")
    p.add_argument("--ixi_arm", choices=("b0", "b1", "b2"), default="b0", help="Paired IXI input/loss contrast arm.")
    p.add_argument("--ixi_label_ids", default="", help="Train IDs allowed in the optional paired IXI Dice loss.")
    p.add_argument("--ixi_t1_weight", type=float, default=None, help="Override the paired IXI T1 NCC coefficient.")
    p.add_argument("--ixi_t2_weight", type=float, default=None, help="Override the paired IXI T2 NCC coefficient.")
    p.add_argument(
        "--global_batch_size",
        type=int,
        default=0,
        help="LUMIR global pairs per optimizer update, including accumulation; required with torchrun. "
        "Positive values make max_train_iters the update budget per epoch (0: one padded full pass).",
    )
    p.add_argument(
        "--perf_warmup_updates",
        type=int,
        default=0,
        help="Exclude this many initial updates per epoch from synchronized throughput timing.",
    )
    add_ctcf_model_args(p)
    add_ctcf_loss_args(p)
    add_ctcf_schedule_args(p)
    add_ctcf_override_args(p)
    add_ctcf_mechanism_args(p)
    add_ctcf_reg_mode_args(p)
    add_ctcf_synth_args(p)

    # Old IXI checkpoints fingerprint the full argument namespace, including disabled pilots.
    # Keep their inert defaults so continuing supported recipes reproduces the same digest.
    p.set_defaults(
        anatomy_loss="none",
        feature_ckpt="",
        feature_mode="warped_image",
        w_anat=1.0,
        ncc_regions="none",
        certified_steps=0,
        cert_patch=64,
        w_cert=1.0,
        ema_decay=0.0,
        ema_lambda=0.0,
        aux_calibrate="",
        known_warp_every=0,
        known_warp_target="point",
        known_warp_gamma=0.0,
        known_warp_seed=0,
        known_warp_anchors=2048,
        known_warp_stats="",
        distill_teacher="none",
        distill_pairs="eligible",
        distill_beta=0.0,
        distill_seed=0,
        energy_table="",
        proxy_values="",
    )


def add_ctcf_model_args(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("CTCF model")
    group.add_argument(
        "--config",
        type=str,
        default="CTCF-CascadeA",
        choices=list(CONFIGS.keys()),
        help="Model config key.",
    )
    group.add_argument(
        "--time_steps",
        type=int,
        default=6,
        help="Number of velocity integration steps.",
    )
    group.add_argument(
        "--schedule_max_epoch",
        type=int,
        default=0,
        help="If >0, use this epoch horizon for the CTCF stage schedule, independent of --max_epoch.",
    )
    group.add_argument(
        "--use_checkpoint",
        type=int,
        choices=[0, 1],
        default=1,
        help="Enable gradient checkpointing in Swin blocks.",
    )


def add_ctcf_loss_args(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("CTCF losses")
    group.add_argument(
        "--sim",
        choices=["ncc", "mse"],
        default="ncc",
        help="Image similarity of the base loss.",
    )
    group.add_argument(
        "--w_mse",
        type=float,
        default=1.0,
        help="Weight of the MSE similarity (--sim mse).",
    )
    group.add_argument(
        "--w_ncc",
        type=float,
        default=1.0,
        help="NCC similarity loss weight.",
    )
    group.add_argument(
        "--w_reg",
        type=float,
        default=None,
        help="Flow regularization loss weight (auto: IXI=4.0, others=1.0).",
    )
    group.add_argument(
        "--w_icon",
        type=float,
        default=0.05,
        help="ICON loss base weight.",
    )
    group.add_argument(
        "--w_jac",
        type=float,
        default=0.005,
        help="Jacobian penalty base weight (ramped by the warm-up schedule).",
    )
    group.add_argument(
        "--jac_mode",
        type=str,
        choices=["central", "digital", "trilinear"],
        default="central",
        help="Jacobian penalty: central differences (default), digital (ten Liu et al. determinants), "
        "or trilinear. These training penalties do not certify the saved field.",
    )
    group.add_argument(
        "--tri_pen_mode",
        type=str,
        choices=["bernstein", "sampled"],
        default="bernstein",
        help="For --jac_mode trilinear: bernstein (27-coefficient hinge) or sampled (cheaper interior-lattice proxy).",
    )
    group.add_argument(
        "--tri_pen_reduce",
        type=str,
        choices=["mean", "active"],
        default="mean",
        help="For --jac_mode trilinear: reduce the per-cell hinge by 'mean' (over all cells) or 'active' "
        "(over cells with a positive penalty, not necessarily proven folds).",
    )
    group.add_argument(
        "--log_tri_gradnorm",
        type=int,
        choices=[0, 1],
        default=0,
        help="For --jac_mode trilinear: also log the L2 norm of the penalty's gradient w.r.t. the field "
        "(a separate backward pass). Off by default.",
    )
    group.add_argument(
        "--w_dice",
        type=float,
        default=0.0,
        help="Soft Dice weight on warped segmentations. Zero disables label supervision (default).",
    )
    group.add_argument(
        "--init_ckpt",
        default="",
        help="Initialise model weights only (strict load) and train from epoch 0 with a fresh "
        "optimizer; unlike --resume it restores no epoch, optimizer or scaler state.",
    )
    group.add_argument(
        "--finetune",
        type=int,
        choices=[0, 1],
        default=0,
        help="Keep L1, L3 and the ICON/Jacobian warm-up fully on from epoch 0 (for continuing a trained "
        "cascade, where the warm-up ramp would switch its levels off).",
    )
    group.add_argument(
        "--icon_mode",
        type=str,
        choices=["l1", "l2"],
        default="l1",
        help="ICON loss norm: l1 (default) or l2.",
    )


def add_ctcf_schedule_args(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("CTCF schedule")
    group.add_argument(
        "--l1_from_start",
        type=int,
        choices=[0, 1],
        default=0,
        help="If 1, alpha_l1=1.0 from epoch 0 (skip schedule).",
    )
    group.add_argument(
        "--disable_l1",
        type=int,
        choices=[0, 1],
        default=0,
        help="If 1, force alpha_l1=0 (disable Level 1 coarse flow).",
    )
    group.add_argument(
        "--disable_l3",
        type=int,
        choices=[0, 1],
        default=0,
        help="If 1, force alpha_l3=0 (disable Level 3 refiner).",
    )


def add_ctcf_override_args(p: argparse.ArgumentParser, prefix: str = "") -> None:
    group = p.add_argument_group("CTCF architecture overrides")
    group.add_argument(
        f"--{prefix}input_representation",
        choices=("raw", "mind6"),
        default=None,
        help=_OVERRIDE_HELP["input_representation"],
    )
    for name in _INT_OVERRIDES:
        group.add_argument(
            f"--{prefix}{name}",
            type=int,
            default=None,
            help=_OVERRIDE_HELP[name],
        )
    group.add_argument(
        f"--{prefix}l3_error_mode",
        type=str,
        choices=list(_ERROR_MODE_CHOICES),
        default=None,
        help=_OVERRIDE_HELP["l3_error_mode"],
    )
    group.add_argument(
        f"--{prefix}l3_corr_mode",
        type=str,
        choices=list(_CORR_MODE_CHOICES),
        default=None,
        help=_OVERRIDE_HELP["l3_corr_mode"],
    )
    group.add_argument(
        f"--{prefix}l3_ls_space",
        type=str,
        choices=["off", "vel", "disp"],
        default=None,
        help=_OVERRIDE_HELP["l3_ls_space"],
    )
    group.add_argument(
        f"--{prefix}l3_ls_eps",
        type=float,
        default=None,
        help=_OVERRIDE_HELP["l3_ls_eps"],
    )
    for name in _BOOL_OVERRIDES:
        group.add_argument(
            f"--{prefix}{name}",
            type=int,
            choices=[0, 1],
            default=None,
            help=f"Override config (0/1): {_OVERRIDE_HELP[name]}",
        )


def add_ctcf_mechanism_args(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("CTCF mechanisms")
    group.add_argument(
        "--w_reg_l1",
        type=float,
        default=None,
        help=(
            "Cascade-aware reg: diffusion weight on phi_l1. If any of w_reg_l1/l2/l3 is set, replaces uniform w_reg."
        ),
    )
    group.add_argument(
        "--w_reg_l2",
        type=float,
        default=None,
        help="Cascade-aware reg: diffusion weight on phi_l2_residual.",
    )
    group.add_argument(
        "--w_reg_l3",
        type=float,
        default=None,
        help="Cascade-aware reg: diffusion weight on delta_l3.",
    )


def add_ctcf_reg_mode_args(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("CTCF regularization modes")
    group.add_argument(
        "--reg_mode",
        type=str,
        choices=["diffusion", "dare", "elastic"],
        default="diffusion",
        help="Regularization mode: diffusion (default Grad3d), dare (DARE-minimal), elastic (Navier-Cauchy).",
    )
    group.add_argument(
        "--dare_beta",
        type=float,
        default=1.0,
        help="DARE beta: controls adaptive weighting strength.",
    )
    group.add_argument(
        "--elastic_mu",
        type=float,
        default=1.0,
        help="ElasticMorph mu (shear modulus).",
    )
    group.add_argument(
        "--elastic_lam",
        type=float,
        default=1.0,
        help="ElasticMorph lambda (Lame first parameter).",
    )


def add_ctcf_synth_args(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("CTCF synthetic data")
    group.add_argument(
        "--synth_train_samples",
        type=int,
        default=256,
        help="Number of synthetic training pairs.",
    )
    group.add_argument(
        "--synth_val_samples",
        type=int,
        default=32,
        help="Number of synthetic validation pairs.",
    )
    group.add_argument(
        "--synth_num_labels",
        type=int,
        default=36,
        help="Number of synthetic segmentation labels.",
    )
    group.add_argument(
        "--synth_vol_size",
        type=int,
        nargs=3,
        default=(96, 96, 96),
        help="Synthetic volume size D H W (each must be divisible by 32).",
    )
    group.add_argument(
        "--synth_flow_max_disp",
        type=float,
        default=6.0,
        help="Max synthetic displacement amplitude in voxels.",
    )
    group.add_argument(
        "--synth_seed",
        type=int,
        default=123,
        help="Base seed for synthetic pair generation.",
    )


def ctcf_overrides_from_args(args: argparse.Namespace, prefix: str = "") -> dict:
    overrides = {name: getattr(args, f"{prefix}{name}", None) for name in _INT_OVERRIDES}
    overrides["input_representation"] = getattr(args, f"{prefix}input_representation", None)
    overrides["l3_error_mode"] = getattr(args, f"{prefix}l3_error_mode")
    overrides["l3_corr_mode"] = getattr(args, f"{prefix}l3_corr_mode")
    overrides["l3_ls_space"] = getattr(args, f"{prefix}l3_ls_space")
    overrides["l3_ls_eps"] = getattr(args, f"{prefix}l3_ls_eps")
    for name in _BOOL_OVERRIDES:
        overrides[name] = optional_bool(getattr(args, f"{prefix}{name}"))
    return overrides


def ixi_similarity_weights(args) -> tuple[float, float]:
    default = (1.0, 0.0) if args.ixi_arm == "b0" else (0.5, 0.5)
    values = tuple(
        default[i] if getattr(args, name, None) is None else getattr(args, name)
        for i, name in enumerate(("ixi_t1_weight", "ixi_t2_weight"))
    )
    if not all(math.isfinite(v) and v >= 0 for v in values) or sum(values) == 0:
        raise ValueError("Paired IXI similarity weights must be finite, nonnegative and not both zero")
    if args.ixi_arm == "b0" and values[1] != 0:
        raise ValueError("T2 similarity requires arm b1 or b2, whose training loader provides true T2")
    return values
