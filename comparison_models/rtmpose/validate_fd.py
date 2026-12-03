#!/usr/bin/env python3
"""Read-only RTMPose-M scenario data audit and disposable GPU training preflight.

The GPU mode does a fresh model initialization, real-data forward/backward,
optimizer step, and validation inference IN MEMORY. It never calls the
training runner, creates a checkpoint, or modifies the definitive work dir.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def build_cfg(root):
    os.environ.setdefault("BIRDGAZE_SCENARIO", "FD")
    os.environ["BIRD_HKE_REPO_ROOT"] = str(root)
    from mmpose.utils import register_all_modules as register_mmpose
    from mmengine.config import Config
    from mmengine.utils import import_modules_from_strings
    register_mmpose(init_default_scope=True)
    cfg = Config.fromfile(str(root / "comparison_models/rtmpose/birdgaze_rtmpose_m.py"))
    import_modules_from_strings(**cfg.custom_imports)
    if cfg.model.type != "BirdGazeRTMPoseEstimator":
        raise RuntimeError("Wrong pose model class")
    if cfg.model.backbone.init_cfg is not None or cfg.get("load_from"):
        raise RuntimeError("Pretrained weights are not allowed in this comparison")
    if cfg.model.head.out_channels != 4:
        raise RuntimeError("Expected four keypoints")
    if cfg.train_dataloader.batch_size != 32 or cfg.val_dataloader.batch_size != 32:
        raise RuntimeError("Expected train and validation microbatch 32")
    if (cfg.optim_wrapper.microbatch_size != 32
            or cfg.optim_wrapper.accumulative_counts != 2):
        raise RuntimeError("Expected effective batch 64 on one GPU")
    if cfg.train_cfg.max_epochs != 100:
        raise RuntimeError("Expected a 100-epoch run")
    if cfg.train_cfg.val_interval != 1:
        raise RuntimeError("New BirdGaze training must validate after every epoch")
    # The actual Runner constructs val_evaluator before epoch 1. Guard that
    # train-only setup here so inherited AP-10K ann_file keys cannot survive.
    from mmpose.registry import METRICS
    for name in ("val_evaluator", "test_evaluator"):
        metric_cfg = cfg[name]
        unexpected = set(metric_cfg) - {"type", "norm_item", "thr", "prefix", "_scope_"}
        if unexpected:
            raise RuntimeError(
                f"{name} has unexpected inherited fields: {sorted(unexpected)}")
        metric = METRICS.build(metric_cfg)
        if metric.__class__.__name__ != "PCKAccuracy":
            raise RuntimeError(f"Unexpected {name}: {metric.__class__.__name__}")
    if cfg.default_hooks.checkpoint.save_best != "birdgaze/PCK":
        raise RuntimeError("Checkpoint selector does not match val metric")
    print("Validation/test PCKAccuracy evaluators: PASS", flush=True)
    return cfg


def find_sample_with_flag(dataset, flag: str):
    """Use MMEngine's public dataset API; data_list is empty when serialized.

    BaseDataset defaults to serialize_data=True, calls _serialize_data()
    during full_init(), and clears data_list. get_data_info() restores the
    selected entry from data_bytes and also supports unserialized datasets.
    """
    for index in range(len(dataset)):
        if bool(dataset.get_data_info(index).get(flag, False)):
            return index
    return None


def check_data(cfg, root):
    import torch
    from mmpose.registry import DATASETS
    collected = {}
    scenario = os.environ.get("BIRDGAZE_SCENARIO", "FD")
    for split in ("train", "val"):
        dcfg = cfg.train_dataloader.dataset if split == "train" else cfg.val_dataloader.dataset
        ds = DATASETS.build(dcfg)
        path = root / "comparison_models/generated" / scenario / f"{split}_coco.json"
        with path.open(encoding="utf-8") as f:
            expected = json.load(f)
        if len(ds) != len(expected["images"]):
            raise RuntimeError(
                f"{split}: MMPose loaded {len(ds)} of {len(expected['images'])} images; "
                "records were lost during COCO filtering"
            )
        if not len(ds):
            raise RuntimeError(f"{scenario} {split} dataset is empty")
        indices = [0]
        # FD train contains negative and zero scales; FD validation contains
        # negative scales too. Exercise each unusual affine case directly.
        # Check both the converted COCO flags and their survival through
        # serialized MMPose dataset loading (without turning serialization off).
        flags = ("birdgaze_negative_scale", "birdgaze_zero_scale")
        expected_counts = {}
        for flag in flags:
            expected_count = sum(bool(a.get(flag, False)) for a in expected["annotations"])
            if expected_count == 0:
                if scenario == "FD" and (split == "train" or flag == "birdgaze_negative_scale"):
                    raise RuntimeError(f"{scenario} {split} export unexpectedly lacks {flag}")
                expected_counts[flag] = 0
                continue
            match = find_sample_with_flag(ds, flag)
            if match is None:
                raise RuntimeError(
                    f"{scenario} {split} COCO export contains {expected_count} {flag} "
                    f"annotations, but MMPose serialized dataset exposes none")
            record = ds.get_data_info(match)
            if not record.get("raw_ann_info", {}).get(flag, False):
                raise RuntimeError(
                    f"{scenario} {split} index {match} lost {flag} in raw annotation")
            expected_counts[flag] = expected_count
            if match not in indices:
                indices.append(match)
        samples = []
        for i in indices:
            packed = ds[i]
            raw = ds.get_data_info(i)
            for flag in flags:
                if bool(packed["data_samples"].metainfo.get(flag, False)) != bool(raw.get(flag, False)):
                    raise RuntimeError(
                        f"{scenario} {split} index {i}: {flag} lost during pipeline packing")
            if tuple(packed["inputs"].shape) != (3, 256, 256):
                raise RuntimeError(f"Incorrect image dimensions at {split} index {i}")
            annotation = packed["data_samples"].gt_instances.keypoints
            if tuple(annotation.shape) != (1, 4, 2):
                raise RuntimeError(f"Expected exactly four keypoints: {annotation.shape}")
            if split == "train":
                labels = packed["data_samples"].gt_instance_labels
                if labels.keypoint_weights.numel() != 4:
                    raise RuntimeError("Incorrect number of SimCC target weights")
                if labels.keypoint_x_labels.shape[-1] != 512:
                    raise RuntimeError("Expected 512-bin SimCC X labels")
            samples.append(packed)
        collected[split] = (ds, samples)
        print(
            f"{split}: loaded={len(ds):,}, expected={len(expected['images']):,}, "
            f"sample indices={indices}, export flags={expected_counts}", flush=True
        )
    return collected


def check_gpu(cfg, collected):
    import torch
    from mmengine.dataset import pseudo_collate
    from mmpose.registry import MODELS

    # Match BirdGazeRNGCheckpointHook.before_run in the real MMEngine runner.
    # This was not previously exercised by the disposable GPU preflight.
    # Check before CUDA allocations to report a clear error.
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace not in (":4096:8", ":16:8"):
        raise RuntimeError(
            "Deterministic cuBLAS workspace missing: set "
            "CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    # Force an actual cuBLAS GEMM under deterministic settings before
    # expensive model initialization and BirdGaze data operations.
    a = torch.ones((4, 4), device="cuda")
    b = a @ a
    if not torch.isfinite(b).all():
        raise RuntimeError("Nonfinite deterministic cuBLAS output")
    torch.cuda.synchronize()
    print(f"Deterministic cuBLAS CUDA matmul: PASS "
          f"CUBLAS_WORKSPACE_CONFIG={workspace}", flush=True)
    if torch.cuda.get_device_capability()[0] >= 10:
        if os.environ.get("BIRD_HKE_ALLOW_BLACKWELL") != "1":
            raise RuntimeError(
                "Blackwell GPU detected. Set BIRD_HKE_ALLOW_BLACKWELL=1 "
                "to explicitly allow the GPU training preflight."
            )
        print("Blackwell GPU preflight explicitly enabled.", flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    model = MODELS.build(cfg.model)
    model.init_weights()
    model = model.cuda()
    model.train()

    from mmengine.optim import build_optim_wrapper
    from copy import deepcopy
    from math import ceil

    train_ds, special = collected["train"]
    microbatch = cfg.train_dataloader.batch_size
    accum = cfg.optim_wrapper.accumulative_counts
    if len(train_ds) < microbatch * accum:
        raise RuntimeError("Too few real samples for full effective-batch preflight")
    wrapper = build_optim_wrapper(model, deepcopy(cfg.optim_wrapper))
    wrapper.initialize_count_status(model, 0, ceil(len(train_ds) / microbatch))
    wrapper.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    for step in range(accum):
        # Exercise unusual scale records and a complete physical batch.
        examples = list(special) if step == 0 else []
        examples.extend(train_ds[i] for i in
                        range(step * microbatch, (step + 1) * microbatch - len(examples)))
        batch = model.data_preprocessor(pseudo_collate(examples), training=True)
        losses = model.forward(batch["inputs"], batch["data_samples"], mode="loss")
        poseloss = losses.get("loss_kpt")
        if poseloss is None or not torch.isfinite(poseloss).all():
            raise RuntimeError(f"RTMPose SimCC loss missing/nonfinite: {losses}")
        wrapper.backward(wrapper.scale_loss(poseloss))
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Missing/nonfinite RTMPose gradients")
        if wrapper.should_update() != (step == accum - 1):
            raise RuntimeError("Incorrect gradient accumulation boundary")
        if wrapper.should_update():
            wrapper.step()
            wrapper.zero_grad()
        print(f"Microbatch {step + 1}/{accum}: {len(examples)} images, loss={poseloss.item()}",
              flush=True)
        del examples, batch, losses, poseloss, grads
    torch.cuda.synchronize()
    print(f"Real effective-batch optimizer step: PASS (microbatch={microbatch}, "
          f"effective_batch={microbatch * accum}, "
          f"peak_allocated_MiB={torch.cuda.max_memory_allocated() / 1024**2:.1f}, "
          f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 1024**2:.1f})", flush=True)

    model.eval()
    val_ds, special = collected["val"]
    val_items = list(special)
    val_items.extend(val_ds[i] for i in range(
        min(len(val_ds), cfg.val_dataloader.batch_size - len(val_items))))
    val_batch = pseudo_collate(val_items)
    val_batch = model.data_preprocessor(val_batch, training=False)
    flags = ("birdgaze_negative_scale", "birdgaze_zero_scale")
    expected_flags = [{flag: bool(item["data_samples"].metainfo.get(flag, False))
                       for flag in flags} for item in val_items]
    with torch.no_grad():
        outputs = model.predict(val_batch["inputs"], val_batch["data_samples"])
    if len(outputs) != len(val_items):
        raise RuntimeError("Validation inference lost samples")
    for i, output in enumerate(outputs):
        pred = output.pred_instances.keypoints
        if tuple(pred.shape) != (1, 4, 2):
            raise RuntimeError(f"Bad RTMPose validation predictions at {i}: {pred.shape}")
        if not torch.as_tensor(pred).isfinite().all():
            raise RuntimeError(f"Nonfinite RTMPose predictions at {i}")
    for output, expected in zip(outputs, expected_flags):
        for flag, value in expected.items():
            if bool(output.metainfo.get(flag, False)) != value:
                raise RuntimeError(f"Validation metadata was lost: {flag}")
    print("Image validation inference and signed-scale decoding: PASS", flush=True)

    # Exercise the SAME metric object and PCK key used by Runner's
    # CheckpointHook, with genuine BirdGaze images and network predictions.
    import math
    from mmpose.registry import METRICS
    evaluator = METRICS.build(cfg.val_evaluator)
    evaluator.process([], [sample.to_dict() for sample in outputs])
    scores = evaluator.evaluate(len(outputs))
    value = scores.get("birdgaze/PCK")
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"Missing or nonfinite checkpoint PCK: {scores}")
    print(f"Real scenario validation PCK evaluator: PASS birdgaze/PCK={value}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("data", "gpu"), default="data")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    cfg = build_cfg(root)
    samples = check_data(cfg, root)
    if args.mode == "gpu":
        check_gpu(cfg, samples)
    print(f"RTMPose-M {os.environ['BIRDGAZE_SCENARIO']} {args.mode} preflight: PASS", flush=True)
    print("No training run, checkpoints or work directories were modified.", flush=True)


if __name__ == "__main__":
    main()
