#!/usr/bin/env python3
"""Verify/backfill occluded PCK@0.01 and PCK AUC using saved video coordinates.

All completed historical and supplemental dashboard records are included.
No detector, model, GPU inference, filtering, or video rendering is run.
Existing other metrics, plots, coordinates and historical summary CSVs are
preserved. The dashboard comparison CSVs are regenerated after validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import unquote

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Bird_HKE"))
from tools.metrics import _evaluate_split
from tools.build_video_dashboard import build_index

TARGETS = ("PCK@0.01_occluded_mean", "PCK_AUC_occluded")
ANCHORS = ("PCK@0.05_mean", "PCK_AUC", "PCK@0.05_occluded_mean")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_text(path, text):
    temporary = path.with_name(path.name + ".occluded.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def same(a, b):
    return ((math.isnan(a) and math.isnan(b)) or
            (math.isfinite(a) and math.isfinite(b) and
             math.isclose(a, b, rel_tol=2e-8, abs_tol=1e-10)))


def parse(text):
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            try:
                number = float(value.strip())
            except ValueError:
                continue
            key = key.strip()
            if key in values:
                raise ValueError(f"Duplicate metric {key}")
            values[key] = number
    return values


def replace_targets(text, values, computed, path):
    edits = {}
    for key in TARGETS:
        expected = float(computed[key])
        if key in values:
            if same(values[key], expected):
                continue
            # A historical zero with no occluded GT is not an accuracy score.
            if not (computed["gt_occluded_keypoints"] == 0 and values[key] == 0):
                raise ValueError(f"Existing metric differs: {path}: {key}: {values[key]} vs {expected}")
        edits[key] = expected
    if not edits:
        return text
    lines = []
    remaining = dict(edits)
    for line in text.splitlines():
        key = line.partition(":")[0].strip()
        if key in remaining:
            lines.append(f"{key}: {remaining.pop(key):.10g}")
        else:
            lines.append(line)
    lines.extend(f"{key}: {value:.10g}" for key, value in remaining.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--browser-video", action="store_true")
    args = parser.parse_args()
    batch = args.batch.resolve()
    run = read(batch / "run_config.json")
    manifest = {m["alias"]: m for m in read(batch / "video_manifest.json")}
    gt = {}
    for v in run["videos"]:
        name = Path(v["video"]).stem
        meta = manifest[v["video"]]
        source = Path(v["gt"])
        if sha(source) != meta["ground_truth_sha256"]:
            raise ValueError(f"Ground truth changed: {source}")
        annotations = read(source)
        if len(annotations) != meta["frames"]:
            raise ValueError(f"GT frame count mismatch: {source}")
        gt[name] = (annotations, meta)
    index = build_index(batch, browser_video=False)
    edits = []
    records = []
    completed = 0
    for record in index["records"]:
        if record["status"] != "completed" or not record["has_gt"]:
            continue
        completed += 1
        if not record["coordinates"]:
            raise FileNotFoundError(f"Completed record lacks coordinates: {record['model']}/{record['scenario']}/{record['video']}")
        source = (batch / unquote(record["coordinates"])).resolve()
        source.relative_to(batch / "results")
        annotations, meta = gt[record["video"]]
        digest = sha(source)
        with np.load(source, allow_pickle=False) as data:
            fps = float(data["fps"])
            if not math.isclose(fps, meta["fps"], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f"FPS mismatch: {source}")
            for phase in ("initial", "final"):
                path = source.parent / phase / "evaluation_metrics.txt"
                text = path.read_text(encoding="utf-8")
                values = parse(text)
                poses = np.asarray(data[phase], dtype=float)
                if poses.shape != (meta["frames"], 4, 2):
                    raise ValueError(f"Pose shape mismatch: {source}/{phase}")
                computed = _evaluate_split(poses, annotations, path.parent, fps,
                                           write_outputs=False)
                for key in ANCHORS:
                    expected = float(computed[key])
                    if key not in values:
                        raise ValueError(f"Missing anchor {key}: {path}")
                    if not same(values[key], expected):
                        if not (key == "PCK@0.05_occluded_mean" and
                                computed["gt_occluded_keypoints"] == 0 and values[key] == 0):
                            raise ValueError(f"Spatial metric mismatch {path}: {key}: {values[key]} vs {expected}")
                support = int(computed["gt_occluded_keypoints"])
                if "gt_occluded_keypoints" in values and values["gt_occluded_keypoints"] != support:
                    raise ValueError(f"Occluded support mismatch: {path}")
                if "keypoints" in meta and meta["keypoints"]["occluded"] != support:
                    raise ValueError(f"Occluded support differs from GT manifest: {path}")
                updated = replace_targets(text, values, computed, path)
                if updated != text:
                    edits.append((path, updated))
                records.append({
                    **{k: record[k] for k in ("model", "scenario", "seed", "video")},
                    "phase": phase, "coordinates_sha256": digest,
                    "ground_truth_sha256": meta["ground_truth_sha256"],
                    "gt_occluded_keypoints": support,
                    **{k: float(computed[k]) if math.isfinite(computed[k]) else None for k in TARGETS},
                    "metric_file": str(path.relative_to(batch)),
                    "backfilled": updated != text,
                })
    if not completed:
        raise RuntimeError("No completed results found")
    print(f"VERIFIED {completed} completed model-video runs; {len(records)} raw/filtered metric records", flush=True)
    print(f"Metric files requiring changes: {len(edits)}", flush=True)
    if args.check_only:
        return
    if edits:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        backup = batch / "metric_backups" / ("occluded_" + stamp)
        for path, _ in edits:
            dest = backup / path.relative_to(batch)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        print(f"Backed up changed metric files: {backup}", flush=True)
        for path, updated in edits:
            atomic_text(path, updated)
    atomic_text(batch / "occluded_metrics_manifest.json", json.dumps({
        "metrics": list(TARGETS),
        "thresholds": [0.01, 0.03, 0.05, 0.10, 0.15, 0.20],
        "auc": "Unnormalized trapezoidal area over the existing six PCK thresholds; maximum 0.19",
        "visibility": "Valid annotated GT with visibility zero; positive visibility is visible",
        "missing_predictions": "Count as incorrect",
        "no_occluded_ground_truth": "NaN in metrics; null in manifest; N/A in dashboard",
        "completed_model_video_runs": completed,
        "records": records,
    }, indent=2, allow_nan=False) + "\n")
    cmd = [sys.executable, str(ROOT / "Bird_HKE/tools/build_video_dashboard.py"), "--batch", str(batch)]
    if args.browser_video:
        if shutil.which("ffmpeg"):
            cmd.append("--browser-video")
        else:
            print("FFmpeg unavailable; rebuilding dashboard using original MP4 files", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
