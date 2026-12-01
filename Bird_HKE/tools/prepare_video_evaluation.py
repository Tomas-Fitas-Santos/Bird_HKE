#!/usr/bin/env python3
"""Prepare a fresh five-video, ground-truth-native evaluation batch.

Read-only against original videos, annotations and trained weights.
Run from the repository root in the native Bird_HKE environment.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Bird_HKE"))

from model_paths import NATIVE_CONFIG_STEMS, run_directory, run_relative, trained_models_root

SPECIES = ("ColumbaPalumbus", "FalcoSubbuteo", "StruthioCamelus",
           "ThaluraniaFurcata", "TytoAlba")
FRAME_COUNTS = dict(zip(SPECIES, (541, 201, 392, 159, 308)))


class ConfigLoader(yaml.SafeLoader):
    pass


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                             lambda loader, node: loader.construct_sequence(node))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def frame_index(record):
    name = Path(record["image"].replace("\\", "/")).name
    match = re.search(r"_f(\d+)\.[^.]+$", name)
    if not match:
        raise ValueError(f"No frame index in annotation filename: {name}")
    return int(match.group(1))


def bbox_size(bbox):
    box = np.asarray(bbox, dtype=float)
    if box.shape == (2, 2):
        box = box.reshape(4)
    if box.shape != (4,) or not np.isfinite(box).all():
        return 0.0
    return float(max(box[2] - box[0], box[3] - box[1])) if box[2] > box[0] and box[3] > box[1] else 0.0


def check_video(video, expected_frames, source=None, source_offset=0):
    """Check actual decoded count; optionally verify clip against original frames."""
    clip = cv2.VideoCapture(str(video))
    full = cv2.VideoCapture(str(source)) if source is not None else None
    fps = clip.get(cv2.CAP_PROP_FPS)
    width = int(clip.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(clip.get(cv2.CAP_PROP_FRAME_HEIGHT))
    errors = []
    count = 0
    try:
        if not clip.isOpened() or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"Cannot decode video: {video}")
        if full is not None:
            if not full.isOpened():
                raise ValueError(f"Cannot decode original: {source}")
            if abs(full.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
                raise ValueError("Clip/original FPS mismatch")
            # Sequential decode, not approximate keyframe seeking.
            for _ in range(source_offset):
                if not full.grab():
                    raise ValueError("Original video shorter than annotation offset")
        while True:
            ok, frame = clip.read()
            if not ok:
                break
            if full is not None:
                ok, original = full.read()
                if not ok or original.shape != frame.shape:
                    raise ValueError(f"Clip/original frame mismatch at {count}")
                # Compression-tolerant check of decoded image content.
                a = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(float)
                b = cv2.resize(original, (160, 90), interpolation=cv2.INTER_AREA).astype(float)
                errors.append(float(np.abs(a-b).mean()))
            count += 1
        if count != expected_frames:
            raise ValueError(f"{video}: decoded {count} frames, expected {expected_frames}")
        if errors and max(errors) > 8.0:
            raise ValueError(f"TytoAlba offset check needs manual review: max downsampled pixel MAE {max(errors):.3f} > 8")
        return {"frames": count, "fps": fps, "width": width, "height": height,
                "original_frame_offset": source_offset,
                "clip_alignment_max_pixel_mae": max(errors) if errors else None}
    finally:
        clip.release()
        if full is not None:
            full.release()


def prepare_videos(root, batch):
    videos, manifest = [], []
    for species in SPECIES:
        folder = root / species
        video = folder / f"{species}.mp4"
        gt = folder / "annot" / f"{species}.json"
        rows = json.loads(gt.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or len(rows) != FRAME_COUNTS[species]:
            raise ValueError(f"Unexpected annotation count: {gt}")
        offset = 193 if species == "TytoAlba" else 0
        counts = {"valid": 0, "visible": 0, "occluded": 0, "missing": 0,
                  "visibility_0_5": 0}
        for i, row in enumerate(rows):
            if frame_index(row) != offset + i:
                raise ValueError(f"Non-consecutive annotation frame at {gt}:{i}")
            points = np.asarray(row["joints"], dtype=float)
            visible = np.asarray(row["joints_vis"], dtype=float).reshape(-1)
            if points.shape != (4, 2) or visible.shape != (4,) or not np.isin(visible, (0, 0.5, 1)).all():
                raise ValueError(f"Invalid keypoint or visibility structure at {gt}:{i}")
            valid = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
            if row.get("joints_valid") is not None:
                valid &= np.asarray(row["joints_valid"]).reshape(4) > 0
            else:
                valid &= np.any(points != 0, axis=1) | (visible > 0)
            if np.any((visible > 0) & ~valid):
                raise ValueError(f"Visible keypoint without coordinates at {gt}:{i}")
            if valid.any() and bbox_size(row.get("bbox")) <= 0:
                raise ValueError(f"Invalid ground-truth bounding box at {gt}:{i}")
            counts["valid"] += int(valid.sum())
            # Retain original fractional labels in the GT snapshot. Match the
            # existing BirdGaze evaluator: positive visibility is visible.
            counts["visibility_0_5"] += int((visible == 0.5).sum())
            counts["visible"] += int((valid & (visible > 0)).sum())
            counts["occluded"] += int((valid & (visible == 0)).sum())
            counts["missing"] += int((~valid).sum())
        if not counts["valid"]:
            raise ValueError(f"No valid ground truth in {gt}")
        metadata = check_video(video, len(rows), folder / "full_video.mp4" if offset else None, offset)
        # Snapshot GT so the exact evaluation annotation bytes are preserved.
        snapshot = batch / "ground_truth" / f"{species}.json"
        snapshot.write_bytes(gt.read_bytes())
        videos.append({"video": str(video), "gt": str(snapshot), "bbox_expand": 1.0})
        manifest.append({"source": str(video), "alias": str(video),
                         "sha256": sha256(video), "ground_truth_source": str(gt),
                         "ground_truth_snapshot": str(snapshot),
                         "ground_truth_sha256": sha256(snapshot),
                         "keypoints": counts, **metadata})
        print(f"PASS video: {species} | {metadata['frames']} frames | {counts}", flush=True)
        if offset:
            print(f"  TytoAlba full-video offset {offset}, max pixel MAE "
                  f"{metadata['clip_alignment_max_pixel_mae']:.4f}", flush=True)
    write_json(batch / "video_manifest.json", manifest)
    return videos


def prepare_models(batch, device):
    import torch
    from lib.config.default import _C, update_config
    from models import get_pose_net

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use the existing native GPU environment.")
    detector = trained_models_root() / "YOLOv8Bird.pt"
    if not detector.is_file() or detector.stat().st_size <= 0:
        raise FileNotFoundError(detector)
    configs, records, failures = [], [], []
    for source in sorted((REPO / "Bird_HKE/experiments").glob("*/*.yaml")):
        model_id = NATIVE_CONFIG_STEMS.get(source.stem)
        if model_id is None:
            continue
        scenario = next(s for s in ("OS", "CS", "FD") if s in source.stem.split("_"))
        run = run_directory(model_id, scenario, 2026)
        weights, final = run / "model_best.pth", run / "final_model.pth"
        if not all(p.is_file() and p.stat().st_size > 0 for p in (weights, final)):
            print(f"SKIP incomplete: {model_id} {scenario}", flush=True)
            continue
        model = state = output = heatmaps = None
        try:
            data = yaml.safe_load(source.read_text(encoding="utf-8"))
            training_config = None
            for saved in (run / "resolved_config.yaml", run / "model_config.txt"):
                if not saved.is_file():
                    continue
                try:
                    trained = yaml.load(saved.read_text(encoding="utf-8"), Loader=ConfigLoader)
                except (ValueError, yaml.YAMLError):
                    continue
                if isinstance(trained, dict) and "MODEL" in trained:
                    data["MODEL"] = trained["MODEL"]
                    data.setdefault("UNCERTAINTY", {}).update(trained.get("UNCERTAINTY", {}))
                    training_config = str(saved)
                    break
            data["GPUS"] = [int(device.split(":")[-1])]
            data["TEST"]["POSE_MODEL_FILE"] = str(weights)
            data["TEST"]["DETECT_MODEL_FILE"] = str(detector)
            data["UNCERTAINTY"]["CALIBRATION_FILE"] = ""
            folder = batch / "results" / run_relative(model_id, scenario)
            data["OUTPUT_DIR"] = data["TEST"]["OUTPUT_DIR"] = str(folder)
            destination = batch / "configs" / source.name
            destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            cfg = _C.clone()
            update_config(cfg, SimpleNamespace(cfg=str(destination), opts=[], modelDir="", logDir=""))
            model = get_pose_net(cfg, is_train=False)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            expected = set(model.state_dict())
            changes = []
            if model_id == "hr-mambavision":
                for key in ("vit.mv.head.weight", "vit.mv.head.bias"):
                    if key in state and key not in expected:
                        del state[key]
                        changes.append(f"Removed unused classification parameter: {key}")
            if model_id == "vhr-birdpose":
                for suffix in ("weight", "bias"):
                    old, new = f"vit.deproj.{suffix}", f"vit.deProj.{suffix}"
                    if old in state and old not in expected and new in expected and new not in state:
                        state[new] = state.pop(old)
                        changes.append(f"{old} -> {new}")
            model.load_state_dict(state, strict=True)
            model = model.to(device).eval()
            width, height = cfg.MODEL.IMAGE_SIZE
            with torch.inference_mode():
                output = model(torch.zeros(1, 3, height, width, device=device))
                heatmaps = output["location_logits"] if isinstance(output, dict) else output
                if heatmaps.ndim != 4 or heatmaps.shape[1] != 4 or not torch.isfinite(heatmaps).all().item():
                    raise ValueError("Unexpected or non-finite heatmaps")
            torch.cuda.synchronize(device)
            if changes:
                compatible = batch / "compatible_weights" / f"{source.stem}.pth"
                torch.save(state, compatible)
                data["TEST"]["POSE_MODEL_FILE"] = str(compatible)
                destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            configs.append(str(destination))
            records.append({"model": model_id, "scenario": scenario, "seed": 2026,
                            "training_config": training_config,
                            "original_checkpoint": str(weights), "original_sha256": sha256(weights),
                            "inference_checkpoint": data["TEST"]["POSE_MODEL_FILE"],
                            "changes": changes, "uncertainty": bool(cfg.UNCERTAINTY.ENABLED)})
            print(f"PASS model: {model_id} {scenario} | GPU {tuple(heatmaps.shape)}"
                  f" | compatibility changes: {len(changes)}", flush=True)
        except Exception as exc:
            failures.append(f"{model_id} {scenario}: {exc}")
            print(f"FAIL: {failures[-1]}", flush=True)
        finally:
            del model, state, output, heatmaps
            gc.collect()
            torch.cuda.empty_cache()
    write_json(batch / "checkpoint_manifest.json", records)
    if failures:
        raise RuntimeError("Checkpoint preflight failed:\n" + "\n".join(failures))
    if not configs:
        raise RuntimeError("No compatible models")
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=REPO / "Bird_HKE/videos/video_annotations")
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", choices=["cuda:0"])
    parser.add_argument("--minimum-models", type=int, default=17)
    args = parser.parse_args()
    batch = args.batch.resolve()
    batch.mkdir(parents=True, exist_ok=False)
    for name in ("ground_truth", "configs", "compatible_weights"):
        (batch / name).mkdir()
    videos = prepare_videos(args.videos.resolve(), batch)
    configs = prepare_models(batch, args.device)
    if len(configs) < args.minimum_models:
        raise RuntimeError(f"Expected at least {args.minimum_models} completed native models; found {len(configs)}")
    write_json(batch / "run_config.json", {"configs": configs, "videos": videos,
                                          "filter_type": "one_euro",
                                          "flags": ["--write_obj", "--write_pose"]})
    print(f"\nREADY: {batch / 'run_config.json'}")
    print(f"{len(configs)} models x {len(videos)} videos = {len(configs)*len(videos)} runs")
    print("All GT snapshots and original checkpoint hashes are recorded.")


if __name__ == "__main__":
    main()
