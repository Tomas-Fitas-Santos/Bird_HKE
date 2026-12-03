# Bird_HKE
Related code from the work titled: "Bird Head Keypoint Estimation for Archosaur Motion Insights". (Paper currently under review)

## Technical setup used in this work

- CUDA version: 12.8
- GPUs used:
  - NVIDIA GeForce RTX 5060: training of smaller models (HRNet, HR-MambaViT, HR-Mamba) and all evaluations.
  - NVIDIA H100: training of larger models ([VHR-BirdPose](https://github.com/LuoXishuang0712/VHR-BirdPose), HR-MambaVision (integrating [MambaVision](https://github.com/nvlabs/mambavision))).

## License and third-party code

This repository contains a mix of:

- Original code developed for this work
- Third-party code and derivatives from the MambaVision project

Important:

- The MambaVision-derived code is distributed under the NVIDIA Source Code License-NC.
- That license is non-commercial and applies to the corresponding files/folders.
- Keep the original copyright and license notices intact.

For path-level details and attribution, see `THIRD_PARTY_NOTICES.md`.

## Included in this repository

The repository is organised into two clearly separated groups.

1. **Original Bird_HKE research models** - `Bird_HKE/`: HRNet, HR_Mamba,
   HR_MambaVision, HR_MambaViT and VHR-BirdPose, their uncertainty
   implementations, training protocol, `experiments/` YAML configs and
   `trained_models/` layout. Native training remains independent of the comparison trainers.
2. **External comparison models** - [`comparison_models/`](comparison_models/):
   RTMPose-M, standard ViTPose-B and PoseBH-B (single-dataset adaptation). They
   share the BirdGaze preprocessing and evaluation pipeline, keep independent trainers and separate checkpoints, and can use one verified Conda environment.

```bash
python -m comparison_models.cli list          # the three models, envs, outputs
python -m comparison_models.cli preflight --model all --scenario FD
python -m comparison_models.cli test --model all --scenario FD
```

See [`comparison_models/README.md`](comparison_models/README.md) for the
layout, the qualification procedure and the open GPU-validation gaps, and
[`docs/MODEL_FAMILIES.md`](docs/MODEL_FAMILIES.md) for which model belongs to
which group and why.

- Core code under `Bird_HKE/`:
  - `main.py` for a single simulation
  - `run_all.py` for batch simulations
  - `tools/`, `lib/`, `models/`, `dataset/`
  - `experiments/` YAML configs and `run_config.json`
- Comparison baselines under `comparison_models/`:
  - `common/` shared BirdGaze data contract and training protocol
  - `rtmpose/`, `vitpose/`, `posebh/` independent model stacks
  - `cli.py`, `registry.py`, `scripts/`, `tests/`
- Project-level setup files:
  - `requirements.txt`
  - `.gitignore`

## Not included (intentionally)

To keep the repository lightweight and code-focused, these are excluded:

- `BirdGaze_v2/` (dataset used for training and evaluation)
- `Bird_HKE/trained_models/` (all trained models for this work)
- `Bird_HKE/logs/` and `Bird_HKE/videos_experiments/` (generated outputs)
- Large binary weights (`*.pt`, `*.pth`)

Create these folders locally and place your own data/models before running experiments.

### BirdGaze_v2 dataset details

BirdGaze_v2 includes:

- Full Original Dataset (FD): complete original annotations.
- Corrected Subset (CS): manually corrected subset for improved annotation quality.
- Original Subset (OS): same subset as CS but with original (uncorrected) annotations.
- eBird evaluation videos and associated annotations.
- eBird images/videos used in this work.

External-source media policy:

- eBird-origin media is distributed in BirdGaze_v2.
- Animal Kingdom, Birdsnap, and NABirds media are not redistributed; users must obtain them from original sources and follow their licenses.

For complete dataset structure and reconstruction steps, see the dataset README at `BirdGaze_v2/README.md`.

Download links:

- BirdGaze_v2 dataset ([Zenodo](https://doi.org/10.5281/zenodo.20241043))
- Trained models ([Google Drive](https://drive.google.com/file/d/1p1UCx_fpSFJxBxNxaT0qNn0L7vB-9t_t/view?usp=sharing))

## 1) Environment setup

This project was developed with Conda environments and validated on Linux-based systems.

- Linux: supported/recommended.
- Windows: use WSL (Windows Subsystem for Linux) as an alternative.
- macOS: WSL is not available on macOS; Linux compatibility is not guaranteed.

From the repository root, with Conda and a CUDA-capable Linux/WSL GPU:

```bash
bash setup_linux_training_env.sh
conda activate bird_hke-cu128
bash setup_linux_training_env.sh --verify-gpu
```

This setup supports all nine architectures in one environment. It creates the named environment if absent, or repairs it in place if present. To choose another existing name use `BIRD_HKE_ENV_NAME=mamba` (or set `BIRD_HKE_ENV_PREFIX` for an explicit absolute path). It keeps compatible installed packages, refuses to replace an incompatible PyTorch/Python runtime, and uses the tested RTMPose NumPy 1.26.4 / OpenCV 4.11 ABI. For an existing NumPy 2 environment, explicitly set `BIRD_HKE_ALLOW_ABI_MIGRATION=1` to allow that required migration, or choose a fresh environment. Do not repair environments while training processes are active. It installs pinned Mamba CUDA wheels, pinned comparison source revisions, full MMCV 2.2.0 CUDA operators, MMEngine 0.10.7 and the RTMPose-only MMPose overlay. A CUDA 12.8 compiler and C++ toolchain are required if MMCV must be built; on Linux the script can install the CUDA toolkit through Conda, but on WSL use the NVIDIA system CUDA 12.8 toolkit instead (see the notes below). The setup verifies the CUDA runtime before registering the environment for the unified comparison CLI. No training data or checkpoints are changed.

### Unified runtime validation and WSL notes

See [Unified runtime validation](comparison_models/UNIFIED_RUNTIME.md) for the
validated dependency profile, WSL compiler setup, read-only smoke tests, the
optional Blackwell RTMPose preflight, and the isolated Triton 3.3.1 Mamba2
test. Do not reinstall a working environment solely to apply documentation
or validation-script updates.

Historical isolated environments remain supported for reproducing historical runs. See [comparison_models/README.md](comparison_models/README.md).

## 2) Train a new model

Training is config-driven. Choose one YAML in `Bird_HKE/experiments/...` and run:

```bash
python Bird_HKE/tools/train.py --cfg Bird_HKE/experiments/HR_Mamba/hr_mamba_CS_sum.yaml
```

### Controlled and reproducible training protocol

All experiment YAMLs use the same `bird_hke_repro_v2` protocol and read only
from the dataset's existing `annot/` folder. Dataset construction is a separate,
one-time process and is intentionally not part of this repository's recurring
training tools. Each dataset used here must already contain:

```text
dataset_root/
  annot/
    train.json
    val.json
    calibration.json
  images/
```

Image paths in the JSON records are relative to `images/` and must not begin
with `images/`. `train.json` updates weights, `val.json` selects checkpoints,
and `calibration.json` is used only after uncertainty training. The external
videos remain the final test set; the image validation and calibration splits
are not reported as a final test set.

Before starting a training campaign, verify the protocol from the repository root:

```bash
python Bird_HKE/tools/audit_training_protocol.py
python -m unittest discover -s tests
```

Profile all six FD architectures with the exact configured 256 x 256 input and
uncertainty setting:

```bash
python Bird_HKE/tools/profile_model_complexity.py \
  --output model_complexity_fd.json
```

The profiler reports total, trainable, and uncertainty-head parameters. It
also reports both GMACs and GFLOPs: one multiply-accumulate is one MAC but two
floating-point operations, so `GFLOPs = 2 x GMACs`. Convolutions (including
grouped and transposed convolutions), token-wise linear projections, attention
matrix products, Mamba projections/causal convolutions/selective scans, and
the uncertainty spatial reduction are included. Normalization, activations,
probability normalization, interpolation, tensor rearrangements, biases, and
residual additions are excluded under the documented architecture-complexity
convention. Use GMACs—not the new GFLOPs field—when comparing with an older
table that called one multiply-accumulate one "FLOP."

The shared baseline protocol fixes the following values across architectures:

- input/heatmap size: 256 x 256 / 64 x 64; Gaussian sigma: 2
- random initialization from scratch (no pretrained checkpoint)
- RGB input, horizontal flip, 0.25 scale jitter, and 30-degree rotation
- foreground-weighted, coordinate-availability-masked heatmap MSE
- AdamW, learning rate `5e-4`, weight decay `0.01`
- 100 epochs, 5 warm-up epochs, cosine decay to `1e-5`
- gradient clipping at 1.0
- seed 2026, deterministic PyTorch/cuDNN behavior, and TF32 disabled
- physical batch size 8 per GPU and effective optimizer batch size 64

The accumulation count is calculated at runtime. For example, one GPU uses
eight accumulation steps, two GPUs use four, and four GPUs use two. This lets
larger models run on stronger or multi-GPU machines without changing the
per-GPU BatchNorm batch or the effective optimizer batch. The effective batch
must divide exactly; incompatible GPU counts fail before training begins.

The optimizer and schedule above belong to the **native** `bird_hke_repro_v2`
protocol and are unchanged. The external baselines in `comparison_models/`
deliberately use each paper's own optimizer and schedule instead; see
[`docs/PAPER_FAITHFUL_PROTOCOL.md`](docs/PAPER_FAITHFUL_PROTOCOL.md).

Each run writes `resolved_config.yaml`, `environment.json`,
`model_summary.txt`, and `model_complexity.json` to its log directory. The
complexity JSON records the input shape, counting convention, operation
breakdown, total/trainable/uncertainty-head parameters, GMACs, and GFLOPs. The
environment report records the Git revision, protocol hash, package/runtime
versions, GPU names, and resolved batch plan. Checkpoints also contain all RNG
states and the protocol hash, so an interrupted run resumes from the next epoch
with the same sampling and augmentation stream. Strict mode rejects legacy or
incompatible checkpoints instead of silently mixing protocols.

Checkpoint and reporting files are committed atomically, so an interruption
during a write leaves the previous complete file intact. `training_state.json`
reports the current status, completed/target epoch counts, best validation
result, checkpoint path, and protocol hash. `run_history.json` preserves every
start, resume, planned pause, interruption, and completion attempt together
with its command and environment snapshot. `train_logs.txt` stores one row per
completed epoch and replaces a replayed epoch instead of duplicating it.

To pause an active run safely, open a second terminal in the repository root
and submit a stop request using the same experiment YAML:

```bash
python Bird_HKE/tools/request_training_stop.py \
  --cfg Bird_HKE/experiments/HRNet/hrnet_w32_birdgaze_FD.yaml
```

The trainer finishes the active epoch, atomically commits `checkpoint.pth`,
marks the run as paused, consumes the request, and exits without writing a
misleading `final_model.pth`. Resume by running the normal training command
again with the same YAML. Because `TRAIN.RESUME_FROM_CKPT: true`, it continues
at the following epoch. Unexpected termination can lose work from the active
epoch, but the previous completed epoch remains safe.

All new runs use the unified model/scenario/seed hierarchy described in
[Model storage](docs/MODEL_STORAGE.md). CS and OS retain the baseline
`bird_hke_repro_v2` protocol; FD retains `bird_hke_repro_v3`.
The storage change does not change model architectures or training parameters.
Use a distinct seed for an independent native repeat. External training recipes
currently fix seed 2026. Never mix historical and definitive checkpoints in one
slot; strict protocol/recipe verification remains enforced.

Deterministic settings and recorded environments make runs scientifically
reproducible, but bit-for-bit equality between different GPU architectures is
not guaranteed by CUDA. Comparisons should therefore use the same protocol and
seed set and report variation across seeds.

### FD uncertainty-aware training

The Phase-2 experiment policy enables uncertainty for all six Full Original
Dataset (FD) configs and disables it for every Corrected Subset (CS) and
Original Subset (OS) config. `audit_training_protocol.py` enforces this policy,
including the separate output namespaces. Run it before starting a campaign:

```bash
python Bird_HKE/tools/audit_training_protocol.py
```

On each training machine, run a one-batch forward/backward smoke test for the
FD model before starting its full job. It uses the configured physical batch
size and real training data, checks normalized probability maps, all UQ output
shapes, finite loss, gradients in both parameter groups, and exact equality
between baseline and uncertainty-path pose gradients. It does not write
checkpoints or logs:

```bash
python Bird_HKE/tools/smoke_test_uncertainty.py \
  --cfg Bird_HKE/experiments/HRNet/hrnet_w32_birdgaze_FD.yaml
```

If it prints `Uncertainty training smoke test: PASS`, start the full run with
the same YAML:

```bash
python Bird_HKE/tools/train.py \
  --cfg Bird_HKE/experiments/HRNet/hrnet_w32_birdgaze_FD.yaml
```

Repeat those two commands with each of the six FD YAMLs. If the dataset is not
at the path stored in the YAML, append `DATASET.ROOT /absolute/dataset/path` to
both commands. Do not add `UNCERTAINTY.ENABLED true` to CS or OS runs.

When enabled, the original four pose heatmaps still use exactly the original
visibility-masked MSE, and coordinates still use the original heatmap decoder.
A detached auxiliary head learns two additional per-keypoint outputs: the
probability that the unchanged pose estimate is correct at the training-log PCK
threshold, and visibility. Its gradients, optimizer grouping, and clipping are
isolated from the pose network. Visibility is supervised only where the JSON
has a visibility label; eBird samples without that field are masked. No
uncertainty-specific image augmentation is applied.

After selecting the best checkpoint with `val.json`, fit post-hoc temperatures
and per-keypoint split-conformal highest-density regions using only
`annot/calibration.json`:

```bash
python Bird_HKE/tools/calibrate_uncertainty.py \
  --cfg Bird_HKE/experiments/HRNet/hrnet_w32_birdgaze_FD.yaml \
  --checkpoint Bird_HKE/trained_models/HRNet-W32/FD/seed_2026/model_best.pth \
  --output Bird_HKE/trained_models/HRNet-W32/FD/seed_2026/uncertainty_calibration.json
```

For video inference with that model, set `UNCERTAINTY.CALIBRATION_FILE` to the
matching calibration JSON; the FD YAML already selects uncertainty and the
corresponding `TEST.POSE_MODEL_FILE`. Never combine a calibration file with a
different architecture, seed, or checkpoint; the video loader verifies the
stored checkpoint SHA-256. Uncertainty-enabled video runs write
`uncertainty_initial.json` with per-frame, per-keypoint quality, visibility
probability, covariance, major/minor standard deviation, entropy, and region
area. This file is produced even when the video has no ground truth.

See `Bird_HKE/UNCERTAINTY.md` for the design rationale, literature mapping,
annotation rules, limitations, and the calibration evidence to report.

Notes:

- Set dataset location in the selected YAML (`DATASET.ROOT`).
- Set output/checkpoint folders in YAML (`TRAIN.CKPT_DIR`, `TRAIN.LOG_DIR`).
- Set test model path in YAML (`TEST.POSE_MODEL_FILE`) for evaluation/inference.

## 3) Test all models on all videos (`run_all.py`)

`run_all.py` executes the full matrix `(config x video)` from `Bird_HKE/experiments/run_config.json`.

```bash
python Bird_HKE/run_all.py
```

Useful options:

```bash
# Validate paths and print commands only
python Bird_HKE/run_all.py --dry-run

# Use a custom run config file
python Bird_HKE/run_all.py --config Bird_HKE/experiments/run_config.json
```

### Run only selected simulations

Edit `Bird_HKE/experiments/run_config.json` to customize your experiments:

- `configs`: keep only the desired model configurations
- `videos`: keep only the target video files
- `filter_type`: optionally specify a motion filter

Then run `python Bird_HKE/run_all.py` again.

## 4) Run a single simulation (`main.py`)

Use `main.py` when you want one specific experiment:

```bash
python Bird_HKE/main.py \
  --cfg Bird_HKE/experiments/HR_Mamba/hr_mamba_CS_sum.yaml \
  --video BirdGaze_v2/eBird_videos_eval/annotated_videos/ColumbaPalumbus/ColumbaPalumbus.mp4 \
  --gt BirdGaze_v2/eBird_videos_eval/annotated_videos/ColumbaPalumbus/annot/ColumbaPalumbus.json \
  --write_obj --write_pose --filter_type one_euro
```

You can omit `--gt` for videos without ground-truth annotations.

## 5) Run the test suites

Both groups ship CPU-only regression tests that need no GPU and no dataset
download:

```bash
# Original research models: protocol audit, reproducibility, uncertainty,
# dataset visibility, stop-request handling.
python -m unittest discover -s tests -v

# External comparison models: layout/isolation, preflight, RTMPose-M,
# BirdGaze conversion, ViTPose-B, PoseBH-B and the probe contracts.
python -m unittest discover -s comparison_models/tests -t . -v
```

GPU-dependent checks are separate and explicitly gated; see
[`comparison_models/README.md`](comparison_models/README.md).

## Expected local layout for running experiments

```text
Bird_HKE_REPOSITORY/
  READ_ME.md
  requirements.txt
  BirdGaze_v2/                     # create locally (download from Zenodo)
    README.md
    birdgaze_full_dataset/
      annot/
      images/
    birdgaze_corrected_subset/
      annot/
      images/
    birdgaze_original_subset/
      annot/
      images/
    eBird_videos_eval/
      annotated_videos/
      non_annotated_videos/
  Bird_HKE/
    main.py
    run_all.py
    experiments/
    tools/
    lib/
    models/
    dataset/
    trained_models/    # create locally (download from Google Drive)
```

  ## Acknowledgements

  We acknowledge and thank the original authors of MambaVision for their open-source release:

  - [MambaVision](https://github.com/nvlabs/mambavision) (NVIDIA)

 In this repository, HR-MambaVision refers to our own integration and experimentation code built for this work.

  We also acknowledge and thank the authors of Mamba:

  - [Mamba-SSM](https://github.com/state-spaces/mamba)

  We also acknowledge the original VHR-BirdPose authors whose code we adapted for the VHR-BirdPose branch:

  - [VHR-BirdPose](https://github.com/LuoXishuang0712/VHR-BirdPose)

  The VHR-BirdPose-related files in this repository preserve their upstream notices and remain subject to the licenses of their original components.

If you encounter any issues during environment setup or while using the code, please contact the authors at tomas.santos.work2002@gmail.com or tomas.dos.santos@tecnico.ulisboa.pt.
