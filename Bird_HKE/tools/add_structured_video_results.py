"""Run structured model video evaluation and register it in the historical dashboard.

Does not edit the historical run_config, checkpoint manifest, or summary.
Uses verified frozen detection boxes, original GT and video filter settings.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Bird_HKE"))
from model_paths import STRUCTURED_CONFIG_STEMS, run_directory, run_relative
from tools.prepare_video_evaluation import ConfigLoader, sha256
from tools.complete_video_batch import atomic_json, verified_output_row

VARIANTS = {stem.rsplit("_", 1)[0]: model for stem, model in STRUCTURED_CONFIG_STEMS.items() if stem.endswith("_FD")}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="sum")
    parser.add_argument("--scenario", choices=["OS", "CS", "FD"], default="FD")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--browser-video", action="store_true")
    parser.add_argument("--no-dashboard", action="store_true", help="Defer dashboard rebuild until all selected models finish")
    args = parser.parse_args()
    batch = args.batch.resolve()
    run = read(batch / "run_config.json")
    manifests = {Path(v["alias"]).stem: v for v in read(batch / "video_manifest.json")}
    replay = {v["video"]: v["sha256"] for v in read(batch / "historical_detection_replay.json")["videos"]}
    model = VARIANTS[args.variant]
    weights = (args.weights or run_directory(model, args.scenario) / "model_best.pth").resolve()
    digest = sha256(weights)
    source = ROOT / "Bird_HKE/experiments/Structured" / f"{args.variant}_{args.scenario}.yaml"
    cfg = yaml.load(source.read_text(), Loader=ConfigLoader)
    output = batch / "results" / run_relative(model, args.scenario)
    cfg["GPUS"] = [0]
    cfg["OUTPUT_DIR"] = str(output)
    cfg["TEST"].update(POSE_MODEL_FILE=str(weights), OUTPUT_DIR=str(output))
    config = batch / "configs" / f"supplemental_{args.variant}_structured_{args.scenario}.yaml"
    if config.exists() and yaml.safe_load(config.read_text()) != cfg:
        raise ValueError(f"Supplemental configuration changed: {config}")
    if not config.exists():
        config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    config_hash = sha256(config)
    filter_type = run.get("filter_type", "one_euro")
    filter_mode = run.get("filter_mode", "offline")
    if filter_type == "none":
        raise ValueError("This supplemental runner requires a benchmark with both raw and filtered phases")
    flags = ["--write_pose"]
    registry = batch / "additional_dashboard_runs.json"
    entries = read(registry) if registry.exists() else {}
    key = f"{model}/{args.scenario}/seed_2026"
    entry = {"config": str(config), "config_sha256": config_hash,
             "checkpoint": str(weights), "checkpoint_sha256": digest,
             "filter_type": filter_type, "filter_mode": filter_mode,
             "inference_protocol": "structured_RGB_native_SimCC_flip",
             "completed_videos": []}
    existing = entries.get(key)
    if existing is not None and any(existing.get(k) != v for k,v in entry.items() if k != "completed_videos"):
        raise ValueError("Registered checkpoint or protocol differs; refusing to overwrite")
    if existing is not None:
        entry = existing
    for v in run["videos"]:
        name = Path(v["video"]).stem
        meta = manifests[name]
        cache = batch / "shared_detections" / name / "detections.json"
        gt = batch / "ground_truth" / f"{name}.json"
        if sha256(v["video"]) != meta["sha256"] or sha256(gt) != meta["ground_truth_sha256"] or sha256(v["gt"]) != meta["ground_truth_sha256"]:
            raise ValueError(f"Video/GT hash differs: {name}")
        if sha256(cache) != replay[name]:
            raise ValueError(f"Detection cache hash differs: {name}")
        folder = output / name
        receipt = folder / "supplemental_receipt.json"
        identity = {"checkpoint_sha256": digest, "config_sha256": config_hash,
                    "video_sha256": meta["sha256"], "gt_sha256": meta["ground_truth_sha256"],
                    "detection_sha256": replay[name], "filter_type": filter_type,
                    "filter_mode": filter_mode, "bbox_expand": v.get("bbox_expand", 1.0)}
        if receipt.is_file() and read(receipt) == identity:
            verified_output_row(str(config), v, flags, cache, replay[name], meta)
            print(f"SKIP verified {name}", flush=True)
        else:
            if name in entry["completed_videos"]:
                raise ValueError(f"Registered result lacks matching receipt: {name}")
            if folder.exists():
                folder.rename(folder.with_name(folder.name + f".incomplete_{time.time_ns()}"))
            cmd = [sys.executable, "-u", str(ROOT / "Bird_HKE/main.py"),
                   "--cfg", str(config), "--video", v["video"], "--gt", str(gt),
                   "--bbox-expand", str(v.get("bbox_expand", 1.0)), "--filter_type", filter_type,
                   "--filter_mode", filter_mode, "--write_pose",
                   "--detection-cache", str(cache), "--frozen-detection-sha256", replay[name]]
            print(f"RUN {model} {args.scenario}: {name}", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            verified_output_row(str(config), v, flags, cache, replay[name], meta)
            atomic_json(receipt, identity)
        if name not in entry["completed_videos"]:
            entry["completed_videos"].append(name)
        entries[key] = entry
        atomic_json(registry, entries)
        print(f"VERIFIED {len(entry['completed_videos'])}/{len(run['videos'])}: {name}", flush=True)
    if args.no_dashboard:
        return
    cmd = [sys.executable, str(ROOT / "Bird_HKE/tools/build_video_dashboard.py"), "--batch", str(batch)]
    if args.browser_video:
        cmd.append("--browser-video")
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
