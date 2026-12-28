# CTCF: Unsupervised Deformable 3D Medical Image Registration

**Journal article:** Daniil Pasenko and Roman Davydov. [CTCF: A Three-Level Coarse-to-Fine Cascade for Unsupervised Deformable Medical Image Registration](https://doi.org/10.3390/make8050122). *Machine Learning and Knowledge Extraction* **8**(5), 122 (2026).

CTCF (*Cascade Transformer for Coarse-to-Fine registration*) is a three-level PyTorch cascade for brain MRI registration.

[Results](#results) · [Pretrained checkpoints](#pretrained-checkpoints) · [Quick start](#quick-start) · [Citation](#citation)

> **Paper vs. development:** [v1.0](https://github.com/Palllladium/CTCF/tree/v1.0) is the original source release for the OASIS and IXI benchmarks. The results below describe the published configurations, not the additional backbones, LUMIR workflows or field checks on `main`.

## Architecture

The published CTCF model wraps a lightweight coarse-and-refine envelope around an existing single-pass registration backbone (TransMorph-DCA):

- **Level 1** — CoarseFlowNet (3.19M params): convolutional U-Net at 1/4 resolution for global alignment.
- **Level 2** — Swin-DCA + SR decoder (287.11M params): dual-stream Swin Transformer with DCA at 1/2 resolution.
- **Level 3** — FlowRefiner (5.66M params): error-driven convolutional U-Net at 1/2 resolution using NCC error maps.

Total: **295.96M** parameters. Levels 1 and 3 account for **3.0%** of this total (8.85M parameters).

A smoothstep warmup schedule gradually activates the outer cascade levels during training.

![CTCF Architecture](figures/architecture_ctcf_pipeline.png)

<details>
<summary>Building blocks</summary>

![Building blocks](figures/architecture_ctcf_blocks.png)
</details>

## Results

Test means are from Tables 4–5 of the [journal article](https://doi.org/10.3390/make8050122); parameter counts are from Table 8. CTCF, [TransMorph-DCA](https://github.com/junyuchen245/TransMorph_DCA) and [UTSRMorph](https://github.com/Runshi-Zhang/UTSRMorph) were trained without segmentation labels. Higher Dice is better; lower HD95, SDlogJ and Fold% are better.

### OASIS (19 test pairs)

| Method | Dice | HD95 | SDlogJ | Fold% | Params |
|--------|------|------|--------|-------|--------|
| TransMorph-DCA | 0.8145 | 1.848 | 0.0805 | **0.264** | 283.93M |
| UTSRMorph (Large) | 0.8172 | 1.890 | 0.1015 | 0.890 | 421.50M |
| **CTCF (ours)** | **0.8208** | **1.790** | **0.0797** | 0.523 | 295.96M |

### IXI (115 test subjects)

| Method | Dice | HD95 | SDlogJ | Fold% | Params |
|--------|------|------|--------|-------|--------|
| TransMorph-DCA | 0.7456 | 3.504 | 0.0874 | 1.153 | 283.93M |
| UTSRMorph (IXI-Large) | 0.7602 | 3.012 | 0.0627 | 0.677 | 152.23M |
| **CTCF (ours)** | **0.7624** | **2.843** | **0.0594** | **0.561** | 295.96M |

For Dice, the paper reports *p* < 0.001 for CTCF versus each baseline on each dataset (paired Wilcoxon signed-rank tests, Tables 6–7).

### Visual Comparison

| OASIS | IXI |
|:-----:|:---:|
| ![OASIS boxplot](figures/boxplot_oasis.png) | ![IXI boxplot](figures/boxplot_ixi.png) |

### Qualitative Examples

The panels correspond to Figs. 13–14 of [Pasenko & Davydov (2026)](https://doi.org/10.3390/make8050122)
with a different layout. See the [article license](https://creativecommons.org/licenses/by/4.0/)
and [dataset terms](#datasets).

| OASIS | IXI |
|:-----:|:---:|
| ![Qualitative OASIS](figures/qualitative_oasis_v2.png) | ![Qualitative IXI](figures/qualitative_ixi_v2.png) |

## Installation

```bash
conda env create -f environment.yml
conda activate ctcf
```

The base environment covers registration and inference. For IXI preparation
and the full test suite, also install SimpleITK:

```bash
python -m pip install SimpleITK
python -m pytest -q tools/analysis/tests tools/dev/check_certificate_soundness.py
python -m tools.dev.check_quality --full
```

- For Mamba backbones, match [mamba-ssm](https://github.com/state-spaces/mamba#installation)
  and the CUDA extensions to the installed PyTorch build.
- The published CTCF and TransMorph-DCA commands need no extra baseline ports.
  UTSRMorph, LKU-Net, EfficientMorph, VoxelMorph, CorrMLP and SACB require separate,
  compatible local implementations you are authorized to use (paths in `.gitignore`).
  Public source or checkpoint access does not imply redistribution rights.
- The optional transfer test needs `jd_curl` from [SeqVP](https://github.com/Zhaobh0620/seq_vp_3d/tree/ffef26513c88182caf3add70c4b5185bbc6dbb75).
  Use an isolated environment or expose the checkout on `PYTHONPATH` with
  compatible dependencies. The integration test skips if the module is absent.
  Historical SyN workflows require `antspyx`, not needed by the current suite.

## Datasets

Review the [OASIS data use agreement](https://www.oasis-brains.org/) and [IXI license](https://creativecommons.org/licenses/by-sa/3.0/) before using the data.

Both datasets are used in their `.pkl`-format preprocessed versions
redistributed by the [TransMorph project][transmorph-repo]:

- **OASIS** — Learn2Reg 2021 Task 3 preprocessing (skull stripping, bias-field
  correction, affine alignment to MNI 152, FreeSurfer segmentation of 35
  labels). Download via TransMorph's [OASIS page][transmorph-oasis] (~1.3 GB).
- **IXI** — FreeSurfer-segmented T1 volumes (30 anatomical labels) with a
  template atlas from CycleMorph. Redistributed under CC BY-SA 3.0 Unported.
  Download via TransMorph's [IXI page][transmorph-ixi].

Both datasets come preprocessed to 160×192×224.

If you use these data, please cite:

- **OASIS:** [Marcus et al. (2007)](https://doi.org/10.1162/jocn.2007.19.9.1498);
  Hoopes et al., *IPMI 2021* (preprocessing / HyperMorph release).
- **IXI:** the IXI consortium at <https://brain-development.org/ixi-dataset/>.
- **TransMorph** (for both `.pkl` distributions): Chen et al., *Med. Image
  Anal.* 82:102615 (2022).
- **CycleMorph** (IXI atlas): Kim et al., *Med. Image Anal.* 71:102036 (2021).

Data were provided in part by OASIS-1 (Cross-Sectional; principal investigators:
D. Marcus, R. Buckner, J. Csernansky and J. Morris; P50 AG05681, P01 AG03991,
P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382).

[transmorph-repo]: https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration
[transmorph-oasis]: https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/OASIS/TransMorph_on_OASIS.md
[transmorph-ixi]: https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md

## Path Configuration

All training and inference scripts read dataset locations from the `PATHS` dict
in [experiments/core/path_profiles.py](experiments/core/path_profiles.py).
The portable profile `3` derives both dataset trees from `CTCF_DATA_DIR`:

```bash
export CTCF_DATA_DIR=/path/to/data
```

That directory must contain `OASIS_L2R_2021_task03/` and `IXI_data/` with the
subdirectories described above. The commands below use `--3`; alternatively,
add a machine-specific profile in `path_profiles.py` and select it explicitly.

## Pretrained Checkpoints

CTCF, TransMorph-DCA and UTSRMorph weights for OASIS and IXI are available in a separate
Zenodo record: **[10.5281/zenodo.19665292](https://doi.org/10.5281/zenodo.19665292)**
(checkpoints, not a software DOI).

The bundle is split into three archives — one per model family (`CTCF`,
`TM-DCA`, `UTSRMorph`). Extract only the archives you need into a common
parent directory; each archive contributes one model subtree to a shared
`Checkpoints/` root, yielding:

```
Checkpoints/
├── CTCF/
│   ├── OASIS/best.pth
│   └── IXI/best.pth
├── TM-DCA/
│   ├── OASIS/best.pth
│   └── IXI/best.pth
└── UTSRMorph/
    ├── OASIS/best.pth
    └── IXI/best.pth
```

All inference commands below assume this layout; if you place `Checkpoints/`
elsewhere, just pass the appropriate path via `--ckpt`.

## Quick Start

### Training

```bash
# CTCF
python -m experiments.train_CTCF --ds OASIS --3
python -m experiments.train_CTCF --ds IXI --3

# Baselines
python -m experiments.train_TransMorphDCA --ds OASIS --3

# Optional: requires the local UTSRMorph port
python -m experiments.train_UTSRMorph --ds OASIS --3
```

### Inference — OASIS and IXI checkpoints

**CTCF (ours):**

```bash
# OASIS — 19 test pairs
python -m experiments.inference --model ctcf \
  --ckpt Checkpoints/CTCF/OASIS/best.pth \
  --ds OASIS --3 --hd95

# IXI — 115 test subjects
python -m experiments.inference --model ctcf \
  --ckpt Checkpoints/CTCF/IXI/best.pth \
  --ds IXI --3 --use_test --hd95
```

**TransMorph-DCA:**

```bash
python -m experiments.inference --model tm-dca \
  --ckpt Checkpoints/TM-DCA/OASIS/best.pth \
  --ds OASIS --3 --hd95

python -m experiments.inference --model tm-dca \
  --ckpt Checkpoints/TM-DCA/IXI/best.pth \
  --ds IXI --3 --use_test --hd95
```

**UTSRMorph** (optional local port; the config key depends on the dataset):

```bash
python -m experiments.inference --model utsrmorph \
  --ckpt Checkpoints/UTSRMorph/OASIS/best.pth \
  --ds OASIS --3 --hd95 --utsr_config UTSRMorph-Large

python -m experiments.inference --model utsrmorph \
  --ckpt Checkpoints/UTSRMorph/IXI/best.pth \
  --ds IXI --3 --use_test --hd95 --utsr_config UTSRMorph-IXI-Large
```

Per-case metrics are written to
`results/infer/<DS>/<model>/best/per_case.csv`, and aggregate mean±std to
`summary.json` alongside it.

### Cross-Dataset Zero-Shot (journal article, Table 9)

The full comparison below also requires the local UTSRMorph port and both of its checkpoints.

```bash
CKPT_CTCF_OASIS=Checkpoints/CTCF/OASIS/best.pth \
CKPT_CTCF_IXI=Checkpoints/CTCF/IXI/best.pth \
CKPT_TMDCA_OASIS=Checkpoints/TM-DCA/OASIS/best.pth \
CKPT_TMDCA_IXI=Checkpoints/TM-DCA/IXI/best.pth \
CKPT_UTSR_OASIS=Checkpoints/UTSRMorph/OASIS/best.pth \
CKPT_UTSR_IXI=Checkpoints/UTSRMorph/IXI/best.pth \
bash tools/runners/eval/cross_dataset_inference.sh --paths-profile 3 --gpu 0
```

### Common Inference Flags

| Flag | Purpose |
|------|---------|
| `--ds OASIS` / `--ds IXI` | Dataset selector |
| `--use_test` | IXI only — evaluate on the 115-subject test split instead of the 58-subject val split |
| `--hd95` | Add HD95 to the reported metrics (Dice and SDlogJ / Fold% are always computed) |
| `--utsr_config` | `UTSRMorph-Large` for OASIS, `UTSRMorph-IXI-Large` for IXI |
| `--save_pngs` | Save qualitative preview PNGs |
| `--save_flow` | Save the predicted flow fields as compressed `.npz` |

### Ablation Experiments

The exact R1–R6 orchestration belongs to the frozen `v1.0` paper snapshot and
is intentionally not duplicated in the active runner tree. Use a separate
worktree to reproduce it without replacing the current checkout:

```bash
git worktree add ../CTCF-v1.0 v1.0
cd ../CTCF-v1.0

# Run a specific round
bash tools/ablation.sh R1 --gpu 0

# Run all rounds sequentially
bash tools/ablation.sh all
```

Rounds:
- R1 (loss/strategy),
- R2 (L3 tuning),
- R3 (L1 capacity),
- R4 (cascade decomposition),
- R5 (resolution scaling),
- R6 (capacity ablation).

### Key Training Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--max_epoch` | 500 | Training epochs |
| `--w_reg` | auto | Diffusion regularization weight (IXI=4.0, others=1.0) |
| `--w_icon` | 0.05 | ICON loss weight |
| `--w_jac` | 0.005 | Jacobian penalty weight |
| `--l1_base_ch` | 32 | Level 1 base channels |
| `--l3_base_ch` | 64 | Level 3 base channels |
| `--l3_error_mode` | ncc | Error map: `absdiff`, `gradmag`, or `ncc` |
| `--time_steps` | 6 | L2 integration steps |

## LUMIR and single-node DDP

The [LUMIR runner](tools/runners/train/lumir.sh) documents the data layout and GPU settings.
It trains on [LUMIR 2024](https://github.com/JHU-MedImage-Reg/LUMIR_L2R) images without labels.
Public [LUMIR 2025](https://github.com/JHU-MedImage-Reg/LUMIR25_L2R25) coarse labels are for
validation only, not the official fine-label score.

## Final-field verification

Use [field_audit](tools/analysis/certificate/field_audit.py) to screen saved displacements.
A global certificate for the final piecewise-trilinear map requires both
[cell](utils/cert_exact.py) and [boundary](utils/cert_boundary.py) checks.
Failure to certify does not prove folding.
[Q1 spectral bounds](utils/spectral/) and [paired IXI validation](tools/runners/topology/spectral_validation.sh)
use voxel coordinates. The GPU checks compile CUDA kernels via `torch.cuda._compile_kernel`.

## Historical workflows

Use `git tag -l` to find archived workflows. For retired training objectives,
use commit `0e57d7b` in a separate worktree rather than resuming with the current trainer.

## License

Original CTCF code is licensed under the [MIT License](LICENSE). Third-party code
retains its [own terms](NOTICES.txt). The software license does not cover datasets,
pretrained checkpoints or figures.

## Citation

Please cite the journal article for the method. If you use the [pretrained checkpoints](https://doi.org/10.5281/zenodo.19665292), cite that record separately. For reproducibility, report the code tag or commit you ran.

```bibtex
@article{pasenko2026ctcf,
  author  = {Pasenko, Daniil and Davydov, Roman},
  title   = {{CTCF}: A Three-Level Coarse-to-Fine Cascade for Unsupervised Deformable Medical Image Registration},
  journal = {Machine Learning and Knowledge Extraction},
  year    = {2026},
  volume  = {8},
  number  = {5},
  pages   = {122},
  doi     = {10.3390/make8050122}
}
```

- **Earlier version of the article:** [Preprints.org, v1](https://doi.org/10.20944/preprints202604.0580.v1).
- **Separate conference paper:** Daniil V. Pasenko. [CTCF: Cascaded Transformer with Cross-Attention and Super-Resolution for Unsupervised Medical Image Registration](https://doi.org/10.1109/ElCon-CN69892.2026.11414003). ElCon-CN 2026, pp. 120–127.
