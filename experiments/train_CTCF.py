from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import optim

from datasets.LUMIR import LUMIR_SHAPE
from datasets.synthetic import build_synth_loaders
from experiments.core.cli_common import add_common_args
from experiments.core.cli_ctcf import add_ctcf_train_args, ctcf_overrides_from_args, ixi_similarity_weights
from experiments.core.data_loaders import baseline_loader_builder, ixi_paired_loaders
from experiments.core.distributed import accumulation_steps
from experiments.core.inference_runtime import load_checkpoint_state
from experiments.core.model_adapters import get_model_adapter, volume_window_size
from experiments.core.precision import configure_precision, precision_autocast
from experiments.core.train_runtime import TrainContext, run_train
from utils import (
    DareDiffusion,
    RegisterModel,
    ctcf_schedule,
    dice_val,
    digital_fold_penalty,
    elastic_loss,
    icon_loss,
    neg_jacobian_penalty,
    setup_device,
    soft_dice_loss,
    trilinear_fold_penalty,
)
from utils.dice import IXI_VOI_LABELS

# One-hot channel count covering OASIS (labels 0-35) and IXI (0-36); soft_dice_loss drops
# absent/background channels, so an over-wide count is harmless.
_SEG_NUM_CLASSES = 37


def paired_ixi_dice(flow_xy, flow_yx, x_seg, y_seg, labelled, sampler):
    """Bidirectional IXI30 soft Dice, with supervision only on explicitly allowed pairs."""
    if not labelled.any():
        return (flow_xy.float().sum() + flow_yx.float().sum()) * 0
    with torch.autocast(device_type=flow_xy.device.type, enabled=False):
        labels = flow_xy.new_tensor((0, *IXI_VOI_LABELS), dtype=torch.long).view(1, -1, 1, 1, 1)
        x_oh, y_oh = [(seg[labelled] == labels).float() for seg in (x_seg, y_seg)]
        xy = sampler((x_oh, flow_xy[labelled].float()))
        yx = sampler((y_oh, flow_yx[labelled].float()))
        return 0.5 * (soft_dice_loss(xy, y_oh) + soft_dice_loss(yx, x_oh))


def retention_mse(flow_xy, flow_yx, parent_xy, parent_yx):
    """Mean squared displacement change in voxel units, with equal weight per direction."""
    return 0.5 * (
        (flow_xy.float() - parent_xy.detach().float()).square().mean()
        + (flow_yx.float() - parent_yx.detach().float()).square().mean()
    )


class Runner:
    """CTCF trainer with legacy cascade warm-up schedule and bidirectional losses."""

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.is_synth = args.ds == "SYNTH"
        self.adapter = get_model_adapter("ctcf")

        img_size = None
        if self.is_synth:
            img_size = tuple(args.synth_vol_size)
        elif args.ds == "LUMIR":
            img_size = LUMIR_SHAPE
        dwin_size = None if img_size is None else self._adapt_swin_windows(img_size)

        self.model = self.adapter.build(
            time_steps=args.time_steps,
            config_key=args.config,
            use_checkpoint=bool(args.use_checkpoint),
            img_size=img_size,
            dwin_size=dwin_size,
            **ctcf_overrides_from_args(args),
        ).to(device)
        if args.init_ckpt:
            if args.resume:
                raise ValueError("--init_ckpt starts a new run from given weights; do not combine it with --resume.")
            report = load_checkpoint_state(
                self.model, args.init_ckpt, strict=True, expand_image_channels=self.model.image_channels > 1
            )
            print(f">>> Initialised weights from {args.init_ckpt}: {report}")
        self.optimizer = optim.Adam(self.model.parameters(), lr=args.lr, amsgrad=True)
        self.img_size = tuple(self.model.img_size_full)
        self.ctx = TrainContext(
            device, vol_size=self.img_size, ncc_win=(9, 9, 9), ncc_mode=getattr(args, "ncc_mode", "legacy")
        )
        self.reg_nearest = RegisterModel(self.img_size, mode="nearest").to(device) if self.is_synth else None
        # Differentiable (bilinear) warp of one-hot labels for the weakly-supervised Dice loss.
        self.reg_bilin = RegisterModel(self.img_size, mode="bilinear").to(device) if args.w_dice > 0 else None
        self.forward_flow = self._forward_flow
        self.lr_policy = "ctcf"
        self._val_alpha_l1 = 0.0 if args.disable_l1 else 1.0
        self._val_alpha_l3 = 0.0 if args.disable_l3 else 1.0

        self.reg_mode = args.reg_mode
        if self.reg_mode == "dare":
            self.dare_reg = DareDiffusion(beta=args.dare_beta)
        elif self.reg_mode == "elastic":
            self._elastic_mu = args.elastic_mu
            self._elastic_lam = args.elastic_lam

        w_l1 = args.w_reg_l1
        w_l2 = args.w_reg_l2
        w_l3 = args.w_reg_l3
        self.use_cascade_reg = any(v is not None for v in (w_l1, w_l2, w_l3))
        if self.use_cascade_reg:
            self.w_reg_l1 = w_l1 if w_l1 is not None else 1.0
            self.w_reg_l2 = w_l2 if w_l2 is not None else 1.0
            self.w_reg_l3 = w_l3 if w_l3 is not None else 1.0
            if self.reg_mode != "diffusion":
                raise ValueError("Cascade-aware reg (w_reg_l1/l2/l3) requires --reg_mode diffusion.")

    @staticmethod
    def _adapt_swin_windows(img):
        window_size = volume_window_size(img)
        print(f"Volume cfg: img_size={img}, window_size={window_size}, dwin_size={window_size}")
        return window_size

    @torch.no_grad()
    def _forward_flow(self, x, y):
        with precision_autocast(self.args.precision, self.device):
            _, flow = self.model(x, y, alpha_l1=self._val_alpha_l1, alpha_l3=self._val_alpha_l3)
        return flow.float()

    def train_step(self, batch, epoch):
        args = self.args
        if getattr(args, "ixi_pairs", ""):
            x, y, t2_x, t2_y = [value.to(self.device).float() for value in batch[:4]]
            xs = ys = labelled = None
            if len(batch) == 7:
                xs, ys = [value.to(self.device).long() for value in batch[4:6]]
                labelled = batch[6].to(self.device).bool()
            elif args.w_dice > 0:
                raise RuntimeError("Paired IXI Dice requires separate labels and pair availability")
            return self._pair_loss(x, y, xs, ys, epoch, t2=(t2_x, t2_y), labelled=labelled)
        return self._pair_loss(*self._unpack(batch), epoch)

    def _unpack(self, batch):
        args = self.args
        if self.is_synth or args.w_dice > 0.0:
            if len(batch) < 4:
                raise RuntimeError("--w_dice needs a dataset that provides segmentations.")
            x_seg, y_seg = batch[2].to(self.device).long(), batch[3].to(self.device).long()
        else:
            x_seg = y_seg = None
        return batch[0].to(self.device).float(), batch[1].to(self.device).float(), x_seg, y_seg

    def contrast_terms(self, x, y, def_xy, def_yx, flow_xy, flow_yx, t2):
        """Separate scalar NCC terms; auxiliary T2 observations never enter the model's inputs."""
        ctx = self.ctx
        d1 = 0.5 * (ctx.ncc(def_xy[:, :1].float(), y[:, :1].float()) + ctx.ncc(def_yx[:, :1].float(), x[:, :1].float()))
        d2 = d1.new_zeros(())
        if self.args.ixi_arm != "b0":
            t2_x, t2_y = t2
            d2 = 0.5 * (
                ctx.ncc(ctx.reg_model((t2_x, flow_xy.float())), t2_y)
                + ctx.ncc(ctx.reg_model((t2_y, flow_yx.float())), t2_x)
            )
        return d1, d2

    def _pair_loss(self, x, y, x_seg, y_seg, epoch, t2=None, labelled=None, parent_flows=None):
        args, ctx = self.args, self.ctx

        schedule_max_epoch = args.schedule_max_epoch if args.schedule_max_epoch > 0 else args.max_epoch
        alpha_l1, alpha_l3, warm = ctcf_schedule(epoch=epoch, max_epoch=schedule_max_epoch)
        if args.l1_from_start:
            alpha_l1 = 1.0
        if args.finetune:
            alpha_l1 = alpha_l3 = warm = 1.0
        if args.disable_l1:
            alpha_l1 = 0.0
        if args.disable_l3:
            alpha_l3 = 0.0
        self._val_alpha_l1 = alpha_l1
        self._val_alpha_l3 = alpha_l3
        W_icon = args.w_icon * warm
        W_jac = args.w_jac * warm

        if self.use_cascade_reg:
            def_xy, flow_xy, breakdown_xy = self.model(
                x, y, alpha_l1=alpha_l1, alpha_l3=alpha_l3, return_breakdown=True
            )
            def_yx, flow_yx, breakdown_yx = self.model(
                y, x, alpha_l1=alpha_l1, alpha_l3=alpha_l3, return_breakdown=True
            )
        else:
            def_xy, flow_xy = self.model(x, y, alpha_l1=alpha_l1, alpha_l3=alpha_l3)
            def_yx, flow_yx = self.model(y, x, alpha_l1=alpha_l1, alpha_l3=alpha_l3)

        with torch.autocast(device_type="cuda", enabled=False):
            if t2 is not None:
                d1, d2 = self.contrast_terms(x, y, def_xy, def_yx, flow_xy, flow_yx, t2)
                a, b = ixi_similarity_weights(args)
                if b == 0:
                    similarity = a * d1
                elif a == b:
                    similarity = a * (d1 + d2)
                else:
                    similarity = a * d1 + b * d2
                L_ncc = similarity * args.w_ncc
            elif args.sim == "mse":
                L_ncc = (
                    0.5 * (F.mse_loss(def_xy.float(), y.float()) + F.mse_loss(def_yx.float(), x.float())) * args.w_mse
                )
            else:
                L_ncc = 0.5 * (ctx.ncc(def_xy.float(), y.float()) + ctx.ncc(def_yx.float(), x.float())) * args.w_ncc

        L_icon = icon_loss(flow_xy, flow_yx, mode=args.icon_mode) * W_icon
        tri_stats = None
        if args.jac_mode == "trilinear":
            p_xy, s_xy = trilinear_fold_penalty(
                flow_xy, mode=args.tri_pen_mode, reduce=args.tri_pen_reduce, return_stats=True
            )
            p_yx, s_yx = trilinear_fold_penalty(
                flow_yx, mode=args.tri_pen_mode, reduce=args.tri_pen_reduce, return_stats=True
            )
            raw_pen = 0.5 * (p_xy + p_yx)
            L_jac = raw_pen * W_jac
            tri_stats = {
                "jac_active_frac": 0.5 * (s_xy["active_frac"] + s_yx["active_frac"]),
                "jac_raw": float(raw_pen.item()),
            }
        else:
            jac_pen = digital_fold_penalty if args.jac_mode == "digital" else neg_jacobian_penalty
            L_jac = 0.5 * (jac_pen(flow_xy) + jac_pen(flow_yx)) * W_jac

        L_dice = torch.zeros((), device=self.device, dtype=flow_xy.dtype)
        if args.w_dice > 0.0 and labelled is not None:
            L_dice = paired_ixi_dice(flow_xy, flow_yx, x_seg, y_seg, labelled, self.reg_bilin) * args.w_dice
        elif args.w_dice > 0.0 and x_seg is not None:
            x_oh = F.one_hot(x_seg.squeeze(1), _SEG_NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
            y_oh = F.one_hot(y_seg.squeeze(1), _SEG_NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
            warp_xy = self.reg_bilin((x_oh, flow_xy))
            warp_yx = self.reg_bilin((y_oh, flow_yx))
            L_dice = 0.5 * (soft_dice_loss(warp_xy, y_oh) + soft_dice_loss(warp_yx, x_oh)) * args.w_dice

        if self.use_cascade_reg:
            level_weights = (
                ("phi_l1", self.w_reg_l1),
                ("phi_l2_residual", self.w_reg_l2),
                ("delta_l3", self.w_reg_l3),
            )
            L_reg = torch.zeros((), device=self.device, dtype=flow_xy.dtype)
            for key, weight in level_weights:
                f_xy, f_yx = breakdown_xy.get(key), breakdown_yx.get(key)
                if f_xy is None or f_yx is None or weight == 0.0:
                    continue
                L_reg = L_reg + 0.5 * weight * (ctx.reg(f_xy) + ctx.reg(f_yx))
            L_reg = L_reg * args.w_reg
        elif self.reg_mode == "dare":
            L_reg = 0.5 * (self.dare_reg(flow_xy) + self.dare_reg(flow_yx)) * args.w_reg
        elif self.reg_mode == "elastic":
            mu = self._elastic_mu
            lam = self._elastic_lam
            L_reg = 0.5 * (elastic_loss(flow_xy, mu, lam) + elastic_loss(flow_yx, mu, lam)) * args.w_reg
        else:
            L_reg = 0.5 * (ctx.reg(flow_xy) + ctx.reg(flow_yx)) * args.w_reg

        loss = L_ncc + L_icon + L_reg + L_jac + L_dice

        logs = {
            "all": loss.item(),
            "ncc": L_ncc.item(),
            "reg": L_reg.item(),
            "icon": L_icon.item(),
            "jac": L_jac.item(),
            "dice": L_dice.item(),
            "alpha_l1": alpha_l1,
            "alpha_l3": alpha_l3,
            "warm": warm,
        }
        if parent_flows is not None:
            penalty = retention_mse(flow_xy, flow_yx, *parent_flows)
            loss = loss + args.retention_weight * penalty
            logs.update(all=loss.item(), retention_mse=penalty.item())
        if labelled is not None:
            logs["dice_labelled_pairs"] = float(labelled.float().mean())
        if t2 is not None:
            logs.update(ncc_t1=float(d1.detach()), ncc_t2=float(d2.detach()))
        if tri_stats is not None:
            logs.update(tri_stats)
            if args.log_tri_gradnorm:
                # Decoupled from the main graph: recompute the penalty on the detached field and take the
                # gradient w.r.t. the field only. Measures how hard the penalty pushes the deformation
                # (the runaway signal), without perturbing the model's backward or the AMP scaler.
                gn = 0.0
                for f in (flow_xy, flow_yx):
                    fd = f.detach().clone().requires_grad_(True)
                    pen = trilinear_fold_penalty(fd, mode=args.tri_pen_mode, reduce=args.tri_pen_reduce)
                    (g,) = torch.autograd.grad(pen, fd)
                    gn += 0.5 * float(g.norm().item())
                logs["jac_gradnorm"] = gn

        if self.is_synth:
            with torch.no_grad():
                def_seg_xy = self.reg_nearest((x_seg.float(), flow_xy.detach().float()))
                logs["dice_tr"] = float(dice_val(def_seg_xy.long(), y_seg, num_clus=args.synth_num_labels).item())

        return loss, logs


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    add_common_args(p, include_synth=True, include_lumir=True)
    p.set_defaults(exp="CTCF")
    add_ctcf_train_args(p)
    return p.parse_args(argv)


def main(args=None):
    args = parse_args() if args is None else args
    if args.w_reg is None:
        args.w_reg = 4.0 if args.ds.upper() == "IXI" else 1.0
    build_loaders = build_synth_loaders if args.ds == "SYNTH" else baseline_loader_builder(args)
    label_ids = getattr(args, "ixi_label_ids", "")
    if args.ixi_pairs:
        ixi_similarity_weights(args)
        if bool(label_ids) != bool(args.w_dice > 0):
            raise ValueError("Paired IXI Dice requires both --w_dice > 0 and --ixi_label_ids")
        if args.ds != "IXI" or args.image_channels != 2 or args.batch_size != 1 or args.sim != "ncc":
            raise ValueError(
                "Paired IXI uses two image channels, batch1, core NCC losses and optional explicit Train Dice"
            )
        build_loaders = ixi_paired_loaders
    elif label_ids:
        raise ValueError("--ixi_label_ids requires --ixi_pairs")
    elif args.ixi_t1_weight is not None or args.ixi_t2_weight is not None:
        raise ValueError("Contrast coefficients require --ixi_pairs")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if (world > 1 or args.global_batch_size) and args.ds != "LUMIR":
        raise ValueError("global batch/DDP is currently supported for the LUMIR training protocol")
    accumulation_steps(args, world)
    device = setup_device(gpu_id=int(os.environ.get("LOCAL_RANK", args.gpu)), seed=args.seed, deterministic=False)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        configure_precision(args.precision, device)
        runner = Runner(args, device)
        run_train(args=args, runner=runner, build_loaders=build_loaders)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
