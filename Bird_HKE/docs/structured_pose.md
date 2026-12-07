# Structured BirdGaze models (candidate protocol)

Five new architectures in experiments/Structured, each with OS, CS, FD
configurations. Legacy heatmap models and comparison trainers are unchanged.
All new training is from scratch, with the original native AdamW 5-epoch
warmup / cosine schedule, LR .0005, WD .01, 100 epochs, clip 1, effective
batch 64, seed 2026. Defaults: physical 32 (CERENA candidate), validation
64, BF16, deterministic execution, TF32, persistent workers, local JPEG
cache, fused AdamW, EMA .9998. Use fresh run directories for any ablation.

## Model

Raw first HRNet convolution is shared. The HRNet branch keeps original stage4
high-resolution features. Pure Mamba CG/Sum use four directions, patch 4,
depth 1, candidate dim 256. ViT keeps native 768-dimensional features,
depth 2, 12 heads. Vision-T uses native final stage (stride 32 relative to
the stem, 640 channels at 4x4), not its historical projection or upsampling. Each branch has
Conv3x3 to four maps, flatten, ScaleNorm, shared bias-free linear to 256.
GAU follows the pinned RTMCCBlock self-attention path without position
encoding or relative bias; 8 tokens for dual branches, 4 for the local
control. Only first four output tokens enter the two 512-bin SimCC heads.
Separate absolute (local) and signed pairwise (global) regression heads are
training-only (514 and 512 params). The video loader strips them after strict
checkpoint loading; the training profiler reports total and deployment
parameters separately. No external pretrained weights or UQ.

## Objectives

Input 256x256, split 2, Gaussian sigma 5.66, label and prediction softmax
temperatures 10, argmax decoding, native vector flip. The KL formula uses
mean per axis bin, sum across axes/joints, divided by total samples times
four landmarks; this is MMPose KLDiscretLoss divided by sample count
for physical-batch-independent scaling. Both auxiliary terms are masked
means over valid coordinates or valid pair coordinates across the entire
effective batch. GT is normalized by width/height, pair target is p_j-p_i
for all six unordered index pairs. No softargmax. Visible and occluded
annotated coordinates are valid, missing/NaN/outside crop coordinates are
excluded. Per-epoch valid-joint histograms and pair counts are logged.

The local and structural weights (1.0,1.0) and Smooth L1 beta 1.0 are
**initial candidate values**, not calibrated or claimed optimal. Local
control uses structural weight zero. Use fresh run dirs with
MODEL.STRUCTURED.STRUCT_WEIGHT 0.0 or MODEL.STRUCTURED.LOCAL_WEIGHT 0.0 for
the corresponding ablation. Set weights using validation-only pilots;
measure gradient norms as well as objective magnitudes.

## Verify and launch

From repository root in the mamba environment:

```bash
python -m pytest Bird_HKE/tools/test_training_performance.py Bird_HKE/tools/test_structured_pose.py -q
python Bird_HKE/tools/smoke_structured.py --cfg Bird_HKE/experiments/Structured/cg_FD.yaml --batch 16 --val-batch 32 --updates 2
```

For a minimal GPU-only integration check without dataset indexing or IO:
```bash
python -u Bird_HKE/tools/smoke_structured.py --cfg Bird_HKE/experiments/Structured/cg_FD.yaml --synthetic --samples 8 --batch 8 --val-batch 2 --workers 0
```
This deliberately tests one partial accumulation group, not throughput or a
complete 64-image optimizer step. Omit --diagnose-losses until the basic CUDA
check passes. Use --samples 64 --batch 32 --val-batch 64 on CERENA to test
one full effective batch at the desired memory load; omit --synthetic for
the real-data path. Stage messages identify whether time is spent indexing,
initializing, training, or validating.

On CERENA, test all variants with 32 training / 64 validation and EMA:
```bash
for variant in local cg sum vit vision; do
  python Bird_HKE/tools/smoke_structured.py --cfg "Bird_HKE/experiments/Structured/${variant}_FD.yaml" --batch 32 --val-batch 64 --updates 2 || break
done
```

Use --diagnose-losses to measure the unweighted component gradients on
the stem and the separate landmark projection weights (four real samples).
These are diagnostic measurements, not automatic loss-weight selection.
Smoke uses real FD samples, but disables cache and does not run full dataset
validation or write production checkpoints. Inspect peak allocated/reserved
memory and finite losses. Use --batch 16 on smaller GPUs, --precision fp32
if necessary, and --root for an alternate dataset location.

Production candidate example (choose real local SSD/scratch path):
```bash
python Bird_HKE/tools/train.py --cfg Bird_HKE/experiments/Structured/cg_FD.yaml \
  CACHE.ROOT "$LOCAL_CACHE" WORKERS 8 TRAIN.BATCH_SIZE_PER_GPU 32 \
  TEST.BATCH_SIZE_PER_GPU 64
```

The existing native run manager handles full validation PCK@.05, scheduler,
checkpoint/resume and matched regular/EMA weight export. The structured
video adapter supports RGB source-crop preprocessing and native SimCC TTA.
Existing legacy inference code is intentionally not changed by this patch;
its separately audited RGB/flip/decoding fixes need their own validated
protocol. The canonical path registry supports structured models without adding
them to the historical nine-model sweeps. Batch video manifests/launchers
still need explicit new entries before automatic sweeps.
GPU smoke, full validation parity, loss calibration, and quantitative
video evaluation are not certified by the CPU tests.
