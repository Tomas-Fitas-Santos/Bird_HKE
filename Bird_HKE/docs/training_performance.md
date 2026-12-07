# Native training performance profiles

The existing model architectures, dataset splits, augmentation, optimizer schedule
and checkpoint selection are unchanged. Existing YAMLs keep their legacy execution
settings. Use a NEW run directory for changed performance settings (strict
resume checks the settings). Do not resume a historical checkpoint with a
different physical batch, precision or RNG protocol.

## Initial candidate profile (single GPU)

Run from the repository root, using the existing scenario YAML:

```bash
python Bird_HKE/tools/train.py --cfg "$CFG" \
  TRAIN.LOG_DIR "$NEW_RUN" TRAIN.CKPT_DIR "$NEW_RUN" \
  TRAIN.RESUME_FROM_CKPT false \
  TRAIN.BATCH_SIZE_PER_GPU 16 TRAIN.EFFECTIVE_BATCH_SIZE 64 \
  TRAIN.GRAD_ACCUM_STEPS 0 TEST.BATCH_SIZE_PER_GPU 32 \
  WORKERS 8 PIN_MEMORY true PRINT_FREQ 100 \
  DATALOADER.PERSISTENT_WORKERS true DATALOADER.PREFETCH_FACTOR 2 \
  DATALOADER.OPENCV_THREADS 1 CACHE.MODE jpeg CACHE.ROOT "$LOCAL_CACHE" \
  CACHE.MAX_GB 24.0 PERFORMANCE.AMP_DTYPE bf16 \
  PERFORMANCE.GPU_METRICS true PERFORMANCE.FAST_VALIDATION true \
  PERFORMANCE.FUSED_ADAMW true PERFORMANCE.SAMPLE_WEIGHTED_ACCUMULATION true \
  REPRODUCIBILITY.ALLOW_TF32 true REPRODUCIBILITY.MATMUL_PRECISION high \
  EMA.ENABLED true
```

The measured combined speedup also disabled deterministic algorithms. The
candidate above retains determinism; its throughput is NOT the measured combined
speedup. Explicitly change REPRODUCIBILITY.USE_DETERMINISTIC_ALGORITHMS and
CUDNN.DETERMINISTIC only for a documented non-deterministic run if needed.
BF16 is CUDA-only; opt out using PERFORMANCE.AMP_DTYPE fp32. Check memory
headroom with EMA enabled; use smaller microbatches on a workstation or test
32/64 on a large GPU. Keep the effective batch at 64; the batch planner
derives accumulation. Tune workers per simultaneous job, not per machine alone.
No automatic OOM retries or silent precision changes.

The JPEG cache mirrors original file bytes; decoded mode stores BGR uint8
arrays using the original OpenCV flags. It is built once on a local Linux SSD
or node-local scratch, guarded by a process lock, with source fingerprints
and SHA-256 integrity checks. Cache is bounded (GiB), with source fallback
when full. It never stores annotations or transformed images. Cache preparation
and validation costs must be reported separately. Use separate roots on
different physical hosts. Do not edit dataset images during an experiment.

Persistent workers use deterministic per-sample epoch RNG and an independent
sampler generator, not the historical per-worker random stream. The protocol is
recorded in checkpoints. GPU training metrics reproduce the old heatmap PCK
definition, with CPU diagnostics only at logging intervals. Validation uses
the existing final decoder and full dataset evaluation; fast mode removes the
flip-back CPU round trip and uses inference_mode, not a new metric. FP32 remains
the validation precision.

EMA uses fixed decay (0.9998 by default), FP32 parameter copies and current
buffers, updated once per optimizer update. This is not RTMPose's exponential
momentum schedule. The regular weights select the best epoch; matching EMA
weights are exported as model_best_ema.pth and final_model_ema.pth. Resume
checkpoints include EMA state. Compare paired checkpoints at the same epoch.
EMA is optional and does not change gradients.

The native trainer still uses its existing heatmap criterion; the proposed
GAU/SimCC architecture and its vectorized structural/coordinate losses are
separate implementation work. External baseline trainers are not modified.

## Verification

```bash
python -m pytest Bird_HKE/tools/test_training_performance.py -q
```

Then run a fresh short training smoke test for every native architecture,
compare CPU/GPU metric values, cache samples and full batched validation
against reference behavior, check gradient/parameter finiteness and peak VRAM,
and verify interrupted/resumed runs. Short throughput probes are not convergence
certification. Do not assume the workstation's winning batch size is optimal on
CERENA/Titan. Preserve a matching protocol for controlled comparisons.
