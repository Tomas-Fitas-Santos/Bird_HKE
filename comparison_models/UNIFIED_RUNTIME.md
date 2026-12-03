# Unified runtime validation

The unified environment is optional; the existing isolated environments and
historical training runs remain supported. Do not alter a working environment
or resume an existing experiment with a changed training protocol just to
apply these validation fixes.

## Validated profile (3 December 2026)

On WSL with an NVIDIA GeForce RTX 5060 (8 GB, compute capability 12.0),
the following profile passed all nine model GPU forward tests and FD
real-data training smoke tests. HR-MambaVision required the diagnostic
warning-only determinism override below.

| Component | Version |
| --- | --- |
| Python | 3.10.19 |
| PyTorch / torchvision / torchaudio | 2.7.0 / 0.22.0 / 2.7.0, cu128 |
| CUDA runtime / toolkit | 12.8 |
| NumPy | 1.26.4 |
| OpenCV | 4.11.0.86 |
| Mamba SSM | 2.2.6.post3 |
| Causal Conv1D | 1.5.3.post1 |
| Triton (base) | 3.3.0 |
| MMCV / MMEngine | 2.2.0 / 0.10.7 |
| MMPose | 1.3.2, pinned RTMPose-only overlay |

The package pins, source revisions, architecture definitions, experiment YAMLs,
optimizer settings and definitive training recipes are unchanged by these
installer/validation fixes. This is a smoke-test record, not a claim of
full-run stability or identical results across hardware.

## CUDA compiler on WSL

If MMCV must be compiled and a matching toolkit is absent, configure NVIDIA's
official CUDA repository for WSL Ubuntu and install the toolkit only:

```bash
sudo apt-get update
sudo apt-get install cuda-toolkit-12-8
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

See https://docs.nvidia.com/cuda/wsl-user-guide/ for repository setup.
Do not install a Linux NVIDIA GPU driver inside WSL. The Windows host driver
provides GPU access. CUDA toolkit installation through Conda failed in the
validated WSL setup at the cuda-version post-link step and rolled back
environment metadata. The unified installer now stops with instructions
instead of attempting that fallback on WSL when a compatible compiler is absent.
A working compiled MMCV is reused.

The installer registers missing MMPose config and model-index metadata in the
selected environment, without replacing existing conflicting metadata or
editing the pinned upstream checkout.

## Verify an existing environment without reinstalling

For an already registered environment named mamba, from the repository root:

```bash
conda activate mamba
BIRD_HKE_ENV_NAME=mamba bash setup_linux_training_env.sh --verify-gpu
python -m pip check
python -m comparison_models.cli doctor
```

Check that doctor reports the active Python for all three models. The
environment_hint fields are historical fallback locations, not the selected
interpreter. For a fresh installation use the standard setup in the root README.

## Real-data training smoke tests

These commands exercise existing FD tests; data must be available at the
configured paths. They do not start definitive training or write checkpoints.

```bash
python -m comparison_models.cli preflight --model all --scenario FD
CUDA_VISIBLE_DEVICES=0 BIRD_HKE_ALLOW_BLACKWELL=1 \
    python -m comparison_models.cli test --model all --scenario FD
```

The opt-in is required for the RTMPose preflight on Blackwell (or other
compute-capability major versions >= 10). Omit it on previously supported
GPUs. The same guard is used before definitive RTMPose training, so do not
set it globally or treat it as a blanket certification of future GPUs.
RTMPose passed the full existing effective-batch preflight (32 x 2 = 64),
validation inference and PCK evaluator on the RTX 5060. ViTPose-B and
PoseBH-B passed their existing real-data smoke tests.

For the six native FD uncertainty models, use the existing
`Bird_HKE/tools/smoke_test_uncertainty.py` with the corresponding YAML and
test-only overrides `GPUS '(0,)' TRAIN.BATCH_SIZE_PER_GPU 2`. Five models
passed under the current strict deterministic settings. HR-MambaVision
passed with the following explicit diagnostic override:

```bash
CUDA_VISIBLE_DEVICES=0 python Bird_HKE/tools/smoke_test_uncertainty.py \
    --cfg Bird_HKE/experiments/HR_MambaVision/hr_mamba_vision_FD.yaml \
    GPUS '(0,)' TRAIN.BATCH_SIZE_PER_GPU 2 REPRODUCIBILITY.WARN_ONLY True
```

YACS requires Python boolean spelling (True). This does not edit the YAML
or model. CUDA bicubic interpolation backward and memory-efficient attention
backward emitted nondeterminism warnings. Strict deterministic HR-MambaVision
training remains unvalidated; keep the override diagnostic-only until the
historical run settings are checked. Do not silently change the interpolation,
global determinism defaults, or existing experiment recipes.

## Optional Mamba2 test on Blackwell

The pinned base Triton 3.3.0 works for the existing Mamba1 models. Mamba2
failed on the RTX 5060 with a compiler compute-capability assertion.
Triton 3.3.1 passed isolated Mamba1 and Mamba2 forward/backward tests and all
nine model forward tests using the same installed PyTorch 2.7.0+cu128.

Use an isolated target directory, not an in-place Triton upgrade:

```bash
TRITON_TEST="$(mktemp -d "$HOME/triton-3.3.1-test.XXXXXX")"
python -m pip install --no-deps --target "$TRITON_TEST" 'triton==3.3.1'
PYTHONPATH="$TRITON_TEST${PYTHONPATH:+:$PYTHONPATH}" \
TRITON_CACHE_DIR="$TRITON_TEST/cache" \
python comparison_models/scripts/verify_unified_runtime.py --gpu --mamba2

python -m pip check
python -c 'import torch, triton; print(torch.__version__, triton.__version__)'
```

The final command should still report the base versions outside the override.
The optional verifier also checks all nine GPU forwards. This override is
experimental; it does not change installed package metadata or establish
official PyTorch/Triton dependency compatibility. No Mamba2-based temporal
architecture is validated by these primitive tests.

## Known limitations

- Full training stability, long-run reproducibility, and historical
  HR-MambaVision training settings have not been established by these tests.
- The validated WSL environment had a Conda integrity warning for three
  GCC Fortran library files. Python dependency checks and tested C/C++
  compilation and GPU smoke tests passed. Do not repair it speculatively
  while training is active.
- Keep environment inventories and local patches as records; they are not
  binary backups. Do not run a fresh installer on active training machines.
