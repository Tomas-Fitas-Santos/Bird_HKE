#!/usr/bin/env python3
"""Append six verified comparison experiments to a prepared native video batch.

This is inference-only and does not change original weights, training recipes
or training environments. It refuses to modify a batch that has started.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Bird_HKE"))
from model_paths import run_directory, run_relative, trained_models_root
from tools.external_video_inference import EXTERNAL_VIDEO_MODELS, build_external_model, predict_external_pose
from lib.config.default import _C, update_config

MODEL_PACKAGES = {"vitpose-b": "vitpose", "posebh-b": "posebh"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def recorded_validation_source(path, digest):
    """Match the actual historical trainer bytes, not its recipe prose."""
    current = (REPO / path).read_bytes()
    if hashlib.sha256(current).hexdigest() == digest:
        return current
    revisions = subprocess.check_output(
        ["git", "-C", str(REPO), "log", "--all", "--format=%H", "--", path],
        text=True).splitlines()
    for revision in revisions:
        result = subprocess.run(["git", "-C", str(REPO), "show", f"{revision}:{path}"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == digest:
            return result.stdout
    raise ValueError(f"Cannot locate recorded trainer version for {path} (sha256={digest})")


def verify_training_source(run, model, scenario):
    recipe_path = run / "training_recipe.json"
    manifest = json.loads(recipe_path.read_text(encoding="utf-8"))
    if (manifest.get("model"), manifest.get("scenario"), manifest.get("seed")) != (model, scenario, 2026):
        raise ValueError(f"Wrong model/scenario/seed in {recipe_path}")
    hashes = manifest["implementation_sha256"]
    package = MODEL_PACKAGES[model]
    files = [
        f"comparison_models/{package}/model.py",
        "comparison_models/common/transformer.py",
        "comparison_models/common/birdgaze/dataset.py",
        "comparison_models/common/birdgaze/geometry.py",
    ]
    if model == "posebh-b":
        files.append("comparison_models/posebh/adapter_dataset.py")
    for path in files:
        if hashes.get(path) != sha256(REPO / path):
            raise ValueError(f"Training/inference source mismatch: {path} in {recipe_path}")
    trainer_path = f"comparison_models/{package}/train.py"
    source = recorded_validation_source(trainer_path, hashes[trainer_path])
    tree = ast.parse(source)
    expected = ast.dump(ast.parse("return model(images)[0]" if model == "posebh-b" else
                                  "return model(images)").body[0], include_attributes=False)
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                 and node.name == "validation_heatmaps"]
    if len(functions) != 1 or len(functions[0].body) != 1 or ast.dump(
            functions[0].body[0], include_attributes=False) != expected:
        raise ValueError(f"Recorded validation heatmap selection differs for {model}; inspect historical trainer")
    return recipe_path, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve()
    run_path = batch / "run_config.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if (batch / "run_results_summary.csv").exists() or (batch / "results").exists():
        raise RuntimeError("Batch already started: do not modify it while running or overwrite results.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if len(run["videos"]) != 5 or any(not v.get("gt") for v in run["videos"]):
        raise ValueError("Expected the five-video annotated evaluation batch")
    device = torch.device("cuda:0")
    manifest_path = batch / "checkpoint_manifest.json"
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    detector = trained_models_root() / "YOLOv8Bird.pt"
    if not detector.is_file() or detector.stat().st_size <= 0:
        raise FileNotFoundError(detector)
    first = cv2.VideoCapture(run["videos"][0]["video"])
    ok, frame = first.read()
    first.release()
    if not ok:
        raise ValueError("Cannot decode first evaluation video")
    h, w = frame.shape[:2]
    # Smoke-test a real image through the crop/decoder. This is not a scored
    # prediction and does not use any evaluation labels.
    box = [(w * 0.1, h * 0.1), (w * 0.9, h * 0.9)]
    configs = []
    additions = []
    for model in ("vitpose-b", "posebh-b"):
        for scenario in ("OS", "CS", "FD"):
            folder = run_directory(model, scenario)
            best, final = folder / "model_best.pth", folder / "final_model.pth"
            if not all(p.is_file() and p.stat().st_size > 0 for p in (best, final)):
                raise FileNotFoundError(f"Incomplete external experiment: {folder}")
            recipe_path, hashes = verify_training_source(folder, model, scenario)
            destination = batch / "configs" / f"{MODEL_PACKAGES[model]}_b_{scenario}.yaml"
            output = batch / "results" / run_relative(model, scenario)
            # Minimal inference-only config, not an HRNet training config.
            data = {
                "GPUS": [0],
                "REPRODUCIBILITY": {"SEED": 2026},
                "MODEL": {"NAME": model, "IMAGE_SIZE": [256, 256],
                          "HEATMAP_SIZE": [64, 64], "NUM_JOINTS": 4,
                          "INIT_WEIGHTS": False, "PRETRAINED": ""},
                "UNCERTAINTY": {"ENABLED": False, "CALIBRATION_FILE": ""},
                "TEST": {"POSE_MODEL_FILE": str(best), "DETECT_MODEL_FILE": str(detector),
                         "OUTPUT_DIR": str(output), "POST_PROCESS": True,
                         "FLIP_TEST": False},
                "OUTPUT_DIR": str(output),
            }
            destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            cfg = _C.clone()
            update_config(cfg, SimpleNamespace(cfg=str(destination), opts=[], modelDir="", logDir=""))
            instance = state = None
            try:
                instance = build_external_model(model)
                state = torch.load(best, map_location="cpu", weights_only=True)
                instance.load_state_dict(state, strict=True)
                del state
                state = None
                instance = instance.to(device).eval()
                coords, scores = predict_external_pose(model, instance, frame, box, device)
                torch.cuda.synchronize(device)
                if coords.shape != (1, 4, 2) or scores.shape != (1, 4, 1):
                    raise ValueError("Wrong decoded pose shape")
                if not np.isfinite(coords).all() or not np.isfinite(scores).all():
                    raise ValueError("Nonfinite decoded pose")
                configs.append(str(destination))
                additions.append({
                    "model": model, "scenario": scenario, "seed": 2026,
                    "training_config": str(recipe_path), "training_config_sha256": sha256(recipe_path),
                    "original_checkpoint": str(best), "original_sha256": sha256(best),
                    "inference_checkpoint": str(best), "changes": [], "uncertainty": False,
                    "validated_source_sha256": hashes,
                    "validation_output": "main_regression_heatmaps",
                    "preprocessing": "detector_source_crop_bgr_1.25_padding",
                    "decoder": "training_validation_argmax_quarter_pixel_inverse_affine",
                })
                print(f"PASS: {model} {scenario} | strict checkpoint + GPU crop/decode", flush=True)
            finally:
                del instance, state
                gc.collect()
                torch.cuda.empty_cache()
    external_names = {"vitpose-b", "posebh-b"}
    records = [r for r in records if r["model"] not in external_names] + additions
    existing = [path for path in run["configs"] if Path(path).stem not in
                {Path(config).stem for config in configs}]
    run["configs"] = existing + configs
    atomic_json(manifest_path, records)
    atomic_json(run_path, run)
    print(f"\nREADY: {run_path}")
    print(f"{len(run['configs'])} models x {len(run['videos'])} videos = "
          f"{len(run['configs'])*len(run['videos'])} runs")
    print("Original external model weights unchanged; native preflight retained.")


if __name__ == "__main__":
    main()
