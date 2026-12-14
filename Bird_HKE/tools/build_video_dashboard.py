#!/usr/bin/env python3
"""Build a portable, read-only HTML viewer for a Bird_HKE video batch.

Usage: python Bird_HKE/tools/build_video_dashboard.py --batch /path/to/batch
Run again after more experiments finish to refresh the snapshot.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import os
import shutil
import subprocess
import sys
from urllib.parse import quote

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from model_paths import FINAL_MODEL_IDS, run_relative

DEFAULT_EFFICIENCY_ROOT = REPO / "model_complexity/final_manuscript"
EFFICIENCY_METRICS = (
    ("parameters_m", "Deployment parameters", "M", "lower"),
    ("gmacs", "GMACs", "", "lower"),
    ("gflops", "GFLOPs", "", "lower"),
    ("mean_latency_ms", "Mean latency", "ms", "lower"),
    ("std_latency_ms", "Latency SD", "ms", "lower"),
    ("median_latency_ms", "Median latency", "ms", "lower"),
    ("p95_latency_ms", "P95 latency", "ms", "lower"),
    ("sequential_fps", "Sequential forward FPS", "fps", "higher"),
    ("peak_allocated_mib", "Peak allocated VRAM", "MiB", "lower"),
    ("peak_reserved_mib", "Peak reserved VRAM", "MiB", "lower"),
)


def load_efficiency(root, batch):
    """Import model-level audits and measured timings, not per-video stats."""
    root = Path(root)
    sources = {}
    reports = {}
    for mode in ("audit", "benchmark"):
        path = root / mode / "summary.json"
        if not path.is_file():
            reports[mode] = {}
            continue
        sources[mode] = str(path.resolve())
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            raise ValueError(f"Expected report list: {path}")
        reports[mode] = {}
        for row in rows:
            model = row["model"]
            if model in reports[mode]:
                raise ValueError(f"Duplicate {mode} report: {model}")
            if row.get("mode") != mode:
                raise ValueError(f"Unexpected report mode for {model}: {path}")
            reports[mode][model] = row

    registry = Path(batch) / "additional_dashboard_runs.json"
    receipts = json.loads(registry.read_text(encoding="utf-8-sig")) if registry.is_file() else {}
    rows = []
    benchmark_protocols = set()
    for model in FINAL_MODEL_IDS:
        audit = reports["audit"].get(model, {})
        timing = reports["benchmark"].get(model, {})
        row = dict(model_id=model, model="/".join(run_relative(model, "FD").parts[:-2]),
                   audit_status=audit.get("status", "MISSING"),
                   benchmark_status=timing.get("status", "MISSING"),
                   audit_checkpoint_sha256=audit.get("checkpoint_sha256"),
                   benchmark_checkpoint_sha256=timing.get("checkpoint_sha256"),
                   checkpoint_note="", gpu=timing.get("gpu"), precision=timing.get("precision"),
                   warmup_iterations=timing.get("warmup_iterations"),
                   measured_iterations=timing.get("measured_iterations"),
                   repetitions=timing.get("repetitions"),
                   profiled_uncertainty_enabled=audit.get("profiled_uncertainty_enabled"),
                   evaluated_uncertainty_enabled=audit.get("evaluated_uncertainty_enabled"))
        values = {}
        def take(report, source, target=None, divisor=1):
            value = report.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                values[target or source] = value / divisor

        audit_ok = audit.get("status") in ("PASS_TRAINED", "PASS_ARCHITECTURE_ONLY")
        timing_ok = timing.get("status") in ("PASS_TRAINED", "PASS_ARCHITECTURE_ONLY")
        for report, passed in ((audit, audit_ok), (timing, timing_ok)):
            if passed and (report.get("precision") != "FP32"
                           or report.get("input_shape") != [1,3,256,256]
                           or report.get("tf32") is not False):
                raise ValueError(f"Incompatible profiling protocol for {model}: {report.get('mode')}")
        if audit_ok:
            take(audit, "deployment_parameters", "parameters_m", 1e6)
            take(audit, "gmacs")
            take(audit, "gflops")
        if timing_ok:
            benchmark_protocols.add((timing.get("gpu"), timing.get("precision"),
                timing.get("warmup_iterations"), timing.get("measured_iterations"),
                timing.get("repetitions"), timing.get("timing_scope")))
            for key, _, _, _ in EFFICIENCY_METRICS[3:]:
                take(timing, key)
        notes = []
        if audit.get("status") == "PASS_ARCHITECTURE_ONLY" or timing.get("status") == "PASS_ARCHITECTURE_ONLY":
            notes.append("Architecture-only profiling; trained checkpoint not verified")
        receipt = receipts.get(f"{model}/FD/seed_2026", {})
        current_hash = receipt.get("checkpoint_sha256")
        if current_hash:
            for label, report, passed in (("Audit", audit, audit_ok), ("Latency", timing, timing_ok)):
                if passed and report.get("checkpoint_sha256") != current_hash:
                    notes.append(f"{label} not verified against current video checkpoint")
        if audit_ok and timing_ok and audit.get("checkpoint_sha256") and timing.get("checkpoint_sha256") and audit["checkpoint_sha256"] != timing["checkpoint_sha256"]:
            notes.append("Audit and latency checkpoint hashes differ")
        if audit.get("evaluated_uncertainty_enabled") and not audit.get("profiled_uncertainty_enabled"):
            notes.append("Profile excludes uncertainty branch used in evaluation")
        row["checkpoint_note"] = "; ".join(notes)
        row["values"] = values
        rows.append(row)
    if len(benchmark_protocols) > 1:
        raise ValueError("Mixed latency benchmark protocols; select one comparable report set")
    protocol = next(iter(benchmark_protocols), None)
    return dict(rows=rows, metrics=EFFICIENCY_METRICS, sources=sources,
                protocol=list(protocol) if protocol else None)


def export_efficiency(batch, efficiency):
    target = batch / "comparison_efficiency.csv"
    temporary = target.with_suffix(".csv.tmp")
    keys = [key for key, _, _, _ in EFFICIENCY_METRICS]
    fields = ["model_id", "model", "audit_status", "benchmark_status",
              "audit_checkpoint_sha256", "benchmark_checkpoint_sha256",
              "checkpoint_note", "gpu", "precision", "warmup_iterations",
              "measured_iterations", "repetitions", "profiled_uncertainty_enabled",
              "evaluated_uncertainty_enabled", *keys]
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in efficiency["rows"]:
            writer.writerow({**{k:v for k,v in row.items() if k != "values"}, **row["values"]})
    temporary.replace(target)


def relative_url(path: Path, batch: Path) -> str:
    return quote(Path(os.path.relpath(path, batch)).as_posix(), safe="/")


def available(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def video_preview(path: Path, browser_video: bool) -> Path:
    """Optionally make an H.264 playback copy; never overwrite source video."""
    if not browser_video or not available(path):
        return path
    target = path.with_name(path.stem + "_browser.mp4")
    if available(target) and target.stat().st_mtime >= path.stat().st_mtime:
        return target
    temporary = target.with_name(target.stem + ".tmp.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(path), "-an", "-vf", "scale=-2:min(720\\,ih)",
             "-c:v", "libx264", "-preset", "fast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)],
            check=True,
        )
        temporary.replace(target)
        return target
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Preview conversion failed: {path}: {exc}")
        temporary.unlink(missing_ok=True)
        return path


METRICS = (
    ("PCK@0.01_mean", "PCK@0.01", "%", "higher"),
    ("PCK@0.01_occluded_mean", "PCK@0.01 occluded", "%", "higher"),
    ("prediction_coverage", "Prediction coverage", "%", "higher"),
    ("NME_valid_predictions", "NME (valid predictions)", "ratio", "lower"),
    ("PCK@0.03_mean", "PCK@0.03", "%", "higher"),
    ("PCK@0.05_mean", "PCK@0.05", "%", "higher"),
    ("PCK@0.03_visible_mean", "PCK@0.03 visible", "%", "higher"),
    ("PCK@0.03_occluded_mean", "PCK@0.03 occluded", "%", "higher"),
    ("PCK@0.05_visible_mean", "PCK@0.05 visible", "%", "higher"),
    ("PCK@0.05_occluded_mean", "PCK@0.05 occluded", "%", "higher"),
    ("normalized_jitter", "Normalized jitter (Reg5, γ=0.5)", "ratio", "lower"),
    ("velocity_error", "Velocity error", "px/s", "lower"),
    ("acceleration_error", "Acceleration error", "px/s²", "lower"),
    ("PCK_AUC", "PCK AUC (0.01–0.20)", "area", "higher"),
    ("PCK_AUC_occluded", "PCK AUC occluded (0.01–0.20)", "area", "higher"),
)
GT_METRICS = {key for key, _, _, _ in METRICS if key not in ("normalized_jitter", "prediction_coverage")}


def parse_metrics(text: str, has_gt: bool) -> dict:
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        key = key.strip()
        if not sep or key not in {m[0] for m in METRICS}:
            continue
        if key in GT_METRICS and not has_gt:
            continue
        try:
            number = float(value.strip())
        except ValueError:
            continue
        if math.isfinite(number):
            values[key] = number
    return values


# The final selected candidate is nj_reg5_g050 from
# jitter_validation/partial_metrics.py, not the later jerk-factorial Reg5.
NJ_METHOD = "nj_reg5_g050"
NJ_EPSILON_PX = 1.0
NJ_RADIUS = 6


def normalized_jitter_reg5(positions):
    """Mean NJ over valid 13-frame joint windows, in frame-index units.

    No reference, bounding-box scale, temporal filter, or FPS enters NJ.
    Return (None, 0) when no complete valid window exists.
    """
    p = np.asarray(positions, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (4, 2):
        raise ValueError(f"Expected [frames,4,2] positions, got {p.shape}")
    n = len(p)
    if n < 2 * NJ_RADIUS + 1:
        return None, 0
    valid = np.isfinite(p).all(axis=-1) & (p >= 0).all(axis=-1)
    mask = np.logical_and.reduce(
        [valid[k:n-12+k] for k in range(13)])
    count = int(mask.sum())
    if not count:
        return None, 0
    # Invalid coordinates never enter a reported window. Replace them only
    # in this temporary working array to avoid propagating NaN/Inf warnings.
    p = np.where(valid[..., None], p, 0.0)

    def at(k):
        return p[NJ_RADIUS+k:n-NJ_RADIUS+k]

    def slope(offsets):
        # Five equally spaced samples: centered OLS weights / sum(t**2).
        anchor = at(offsets[0])
        return sum(w * (at(k) - anchor) for k, w in
                   zip(offsets, (-.2, -.1, 0., .1, .2)))

    acceleration = np.linalg.norm((at(1)-at(0))-(at(0)-at(-1)), axis=-1)
    movement = (np.linalg.norm(slope((-6,-5,-4,-3,-2)), axis=-1)
                + np.linalg.norm(slope((2,3,4,5,6)), axis=-1)) / 2
    cost = acceleration / np.sqrt(NJ_EPSILON_PX * (movement + NJ_EPSILON_PX))
    eligible = cost[mask]
    if not np.isfinite(eligible).all():
        raise ValueError("Nonfinite final NJ on valid prediction support")
    return float(eligible.mean()), count


def final_jitter_for_phase(coordinates, phase, text, values, video_meta=None):
    """Override only the displayed/exported NJ; preserve historical files."""
    legacy = values.pop("normalized_jitter", None)
    value, count = None, 0
    if available(coordinates):
        with np.load(coordinates, allow_pickle=False) as data:
            if phase not in data:
                raise ValueError(f"Missing {phase} coordinates: {coordinates}")
            p = data[phase]
            if video_meta is not None:
                if "frames" in video_meta and len(p) != video_meta["frames"]:
                    raise ValueError(f"Frame count mismatch: {coordinates}")
                if "fps" in video_meta and (
                        "fps" not in data or not np.isclose(float(data["fps"]),
                        video_meta["fps"], rtol=1e-6, atol=1e-6)):
                    raise ValueError(f"FPS mismatch: {coordinates}")
            value, count = normalized_jitter_reg5(p)
    if value is not None:
        values["normalized_jitter"] = value
    lines = [line for line in text.splitlines()
             if line.partition(":")[0].strip() not in
             {"normalized_jitter", "normalized_jitter_epsilon_px", "jitter_samples",
              "normalized_jitter_method"}]
    lines.extend([
        f"normalized_jitter: {value:.10g}" if value is not None else "normalized_jitter: N/A",
        f"normalized_jitter_method: {NJ_METHOD} (13 consecutive positions; gamma=0.5)",
        f"normalized_jitter_epsilon_px: {NJ_EPSILON_PX:g}",
        f"jitter_samples: {count}",
    ])
    if not available(coordinates):
        lines.append("NJ unavailable: saved coordinates missing; no legacy fallback.")
    elif value is None:
        lines.append("NJ unavailable: no valid 13-frame joint windows.")
    return "\n".join(lines) + "\n", {
        "normalized_jitter_legacy": legacy,
        "normalized_jitter_samples": count,
        "normalized_jitter_method": NJ_METHOD,
    }


def export_metrics(batch: Path, data: dict) -> None:
    target = batch / "comparison_metrics.csv"
    temporary = target.with_suffix(".csv.tmp")
    keys = [m[0] for m in METRICS]
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "scenario", "seed", "video", "phase", "ground_truth_supplied",
            "status", *keys, "normalized_jitter_legacy",
            "normalized_jitter_samples", "normalized_jitter_method"])
        writer.writeheader()
        for record in data["records"]:
            for phase, info in record["phases"].items():
                writer.writerow({
                    **{k: record[k] for k in ("model", "scenario", "seed", "video", "status")},
                    "phase": phase,
                    "ground_truth_supplied": record["has_gt"],
                    **(info["values"] if record["status"] == "completed" else {}),
                    **(info.get("nj_provenance", {}) if record["status"] == "completed" else {}),
                })
    temporary.replace(target)



def export_averages(batch: Path, data: dict) -> None:
    """Equal-video-weight means on the common set, separately by phase."""
    target = batch / "comparison_averages.csv"
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "scope", "model", "scenario", "seed", "phase", "metric",
            "unit", "direction", "mean", "common_video_count",
            "total_video_count", "common_video_ids", "metric_method"])
        writer.writeheader()
        for scope in ("all", "OS", "CS", "FD"):
            groups = {}
            for record in data["records"]:
                if scope != "all" and record["scenario"] != scope:
                    continue
                group = (record["model"], record["scenario"], record["seed"])
                groups.setdefault(group, {})[record["video"]] = record
            if not groups:
                continue
            for phase in ("initial", "final"):
                for key, _, unit, direction in METRICS:
                    def number(records, video):
                        record = records.get(video)
                        if record is None or record["status"] != "completed":
                            return None
                        return record["phases"][phase]["values"].get(key)
                    common = [video["id"] for video in data["videos"]
                              if all(number(records, video["id"]) is not None
                                     for records in groups.values())]
                    for (model, scenario, seed), records in sorted(groups.items()):
                        mean = (sum(number(records, video) for video in common) / len(common)
                                if common else None)
                        writer.writerow({
                            "scope": scope, "model": model, "scenario": scenario,
                            "seed": seed, "phase": phase, "metric": key,
                            "unit": "fraction" if unit == "%" else unit,
                            "direction": direction, "mean": mean,
                            "common_video_count": len(common),
                            "total_video_count": len(data["videos"]),
                            "common_video_ids": ";".join(common),
                            "metric_method": NJ_METHOD if key == "normalized_jitter" else ""})
    temporary.replace(target)


def build_index(batch: Path, browser_video: bool = False) -> dict:
    run = json.loads((batch / "run_config.json").read_text(encoding="utf-8"))
    manifest_path = batch / "video_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    sources = {str(item["alias"]): str(item["source"]) for item in manifest}
    video_meta = {Path(item["alias"]).stem: item for item in manifest}
    summary = {}
    summary_path = batch / "run_results_summary.csv"
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("config") and row.get("video"):
                    summary[(row["config"], row["video"])] = (
                        "failed" if "[FAILED]" in row.get("flags", "") else "completed"
                    )

    videos = []
    for entry in run["videos"]:
        path = Path(entry["video"])
        source = sources.get(str(path), str(path))
        marker = "/Bird_HKE/videos/"
        label = source.split(marker, 1)[-1] if marker in source else path.name
        detection_dir = batch / "shared_detections" / path.stem
        detection_video = detection_dir / "bird_object_detection.mp4"
        detection_plot = detection_dir / "Detections.png"
        videos.append({"id": path.stem, "label": label, "has_gt": bool(entry.get("gt")),
                       "detection_video": relative_url(detection_video, batch) if available(detection_video) else None,
                       "detection_plot": relative_url(detection_plot, batch) if available(detection_plot) else None})

    # Supplemental evaluations leave the original benchmark manifests untouched.
    extra_path = batch / "additional_dashboard_runs.json"
    extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.is_file() else {}
    configs = list(run["configs"])
    for entry in extra.values():
        config = entry["config"]
        if config in configs:
            raise ValueError(f"Duplicate dashboard config: {config}")
        configs.append(config)
        for video_id in entry["completed_videos"]:
            summary[(Path(config).stem, video_id)] = "completed"

    records = []
    for config in configs:
        cfg_path = Path(config)
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        # Generated batch configs contain absolute, isolated output roots.
        output = Path(cfg.get("OUTPUT_DIR") or cfg["TEST"]["OUTPUT_DIR"]).resolve()
        relative = output.relative_to(batch / "results")
        if len(relative.parts) < 3:
            raise ValueError(f"Not a model/scenario/seed output: {output}")
        model, scenario, seed = "/".join(relative.parts[:-2]), relative.parts[-2], relative.parts[-1]
        for video in videos:
            folder = output / video["id"]
            status = summary.get((cfg_path.stem, video["id"]), "pending")
            record = {"model": model, "scenario": scenario, "seed": seed,
                      "video": video["id"], "status": status, "has_gt": video["has_gt"], "phases": {}}
            coordinates = folder / "pose_coordinates.npz"
            for phase in ("initial", "final"):
                directory = folder / phase
                path = directory / "head_pose_estimation.mp4"
                # Only preview a video from a completed run; a running writer
                # may not have finalized the MP4 container yet.
                playable = status == "completed" and available(path)
                preview = video_preview(path, browser_video) if playable else path
                metrics_path = directory / "evaluation_metrics.txt"
                plots = [{"label": p.stem, "url": relative_url(p, batch)}
                         for p in sorted(directory.glob("*.png")) if available(p)]
                metrics_text = metrics_path.read_text(encoding="utf-8", errors="replace") if available(metrics_path) else ""
                values = parse_metrics(metrics_text, video["has_gt"]) if status == "completed" else {}
                provenance = {}
                # Raw-only supplemental runs may have a copied final array but
                # no scored final phase. Do not invent a filtered evaluation.
                if status == "completed" and available(metrics_path):
                    metrics_text, provenance = final_jitter_for_phase(
                        coordinates, phase, metrics_text, values, video_meta.get(video["id"]))
                record["phases"][phase] = {
                    "video": relative_url(preview, batch) if playable else None,
                    "original": relative_url(path, batch) if playable else None,
                    "metrics": metrics_text,
                    "values": values,
                    "nj_provenance": provenance,
                    "plots": plots,
                }
            record["folder"] = relative_url(folder, batch) if folder.is_dir() else None
            record["coordinates"] = relative_url(coordinates, batch) if status == "completed" and available(coordinates) else None
            records.append(record)
    historical = {"run_results_summary.csv", "run_results_average.csv", "hypothesis_OS_vs_CS.csv",
                  "hypothesis_FD_HRNet.csv", "jitter_recalculation_manifest.json", "jitter_epsilon_sensitivity.csv"}
    reports = [{"label": name + (" (historical NJ)" if name in historical else ""),
                "url": relative_url(batch / name, batch)}
               for name in ("run_results_summary.csv", "run_results_average.csv",
                            "hypothesis_OS_vs_CS.csv", "hypothesis_FD_HRNet.csv",
                            "video_manifest.json", "jitter_recalculation_manifest.json", "jitter_epsilon_sensitivity.csv", "launcher.log",
                            "additional_dashboard_runs.json", "occluded_metrics_manifest.json")
               if available(batch / name)]
    return {"videos": videos, "records": records, "reports": reports, "batch": batch.name, "metrics": METRICS}


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bird_HKE | Video results</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#192637;font:15px system-ui,sans-serif}
header,main{max-width:1600px;margin:auto;padding:24px}header{padding-bottom:8px}h1{font-size:26px;margin:0 0 8px}p{line-height:1.55}
.muted{color:#607081;font-size:13px}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end;background:white;border:1px solid #dce2e9;border-radius:12px;padding:16px}
label{display:flex;flex-direction:column;gap:5px;font-weight:600}select,button{font:inherit;padding:9px;border:1px solid #c5ceda;border-radius:6px;background:white;color:inherit}button{cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:16px;margin-top:18px}
article{background:white;border:1px solid #dce2e9;border-radius:12px;padding:14px;min-width:0}h2{font-size:16px;margin:0 0 6px}
video,.empty{width:100%;aspect-ratio:16/9;background:#152231;border-radius:7px;object-fit:contain}
.empty{display:grid;place-items:center;color:#cdd5e0}a{color:#176391}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:10px;font-size:12px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.plots img{width:100%}details{margin-top:12px}summary{cursor:pointer;font-weight:600}
.report{display:inline-block;margin:4px 14px 4px 0}
.comparison{background:white;border:1px solid #dce2e9;border-radius:12px;padding:16px;margin-top:18px}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #e1e6ec;padding:9px;white-space:nowrap}th:first-child,td:first-child{text-align:left}th button{border:0;font-size:12px;padding:2px;font-weight:600;background:transparent}td.na{color:#8794a3} .barrow{display:flex;align-items:center;gap:12px;margin:6px 0}.barlabel{width:180px;flex-shrink:0;font-size:12px}.bartrack{flex:1;background:#e8edf2;border-radius:4px;height:15px;overflow:hidden}.barfill{height:100%;background:#337a9c}.barval{width:86px;text-align:right;font-size:12px}
</style></head>
<body><header><h1>Bird_HKE · Video results</h1><p id="subtitle" class="muted"></p><div id="reports"></div></header>
<main><div class="controls">
<label>Input video<select id="video"></select></label>
<label>Scenario<select id="scenario"><option>All</option><option>OS</option><option>CS</option><option>FD</option></select></label>
<label>Model<select id="model"><option>All</option></select></label>
<label>Predictions<select id="phase"><option value="initial">Raw / initial</option><option value="final">Filtered / final</option></select></label>
<label>Show<select id="status"><option>All</option><option>completed</option><option>pending</option><option>failed</option></select></label>
<button id="play">Play visible videos</button><button id="pause">Pause all</button>
</div><p class="muted">Results reflect the last dashboard generation. Without verified ground truth, motion and jitter are descriptive, not pose accuracy. Confidence scores may not be calibrated. Structured supplemental runs use training-matched RGB/flip inference; historical legacy runs retain their original inference protocol. Cross-protocol comparisons are preliminary.</p>
<section class="comparison"><h2>Numerical comparison</h2>
<div class="controls"><label>Scope<select id="scope"><option value="video">Selected video</option><option value="all">All videos — common subset</option></select></label>
<label>Chart metric<select id="metric"></select></label></div>
<p class="muted" id="coverage"></p><div id="bars"></div>
<div class="tablewrap"><table id="numbers"></table></div>
<p class="muted">Click a metric column to sort. Percentages are PCK × 100. Across videos, each video has equal weight; only videos with that metric for every displayed experiment enter the mean. N/A means unavailable, not zero. Raw and filtered phases are never mixed. NJ uses the selected Reg5 square-root normalization (epsilon = 1 px, 13 consecutive valid positions), recalculated from saved coordinates. Each video averages valid joint windows; the coverage count is exported. Missing support is N/A, never the historical NJ. Lower jitter indicates smoother predictions, not necessarily more accurate ones. Check coverage alongside NME and temporal errors, which exclude missing predictions.</p>
</section>
<section class="comparison"><h2>Model complexity and inference efficiency</h2>
<p class="muted" id="efficiency-protocol"></p>
<div class="controls"><label>Efficiency chart metric<select id="efficiency-metric"></select></label></div>
<div id="efficiency-bars"></div><div class="tablewrap"><table id="efficiency-table"></table></div>
<p class="muted">One row per final architecture, independent of video and training scenario selection. FLOPs = 2 × MACs + scalar operations. Latency and FPS describe a single synchronized raw pose-network forward, not end-to-end video throughput. VRAM is measured allocated/reserved GPU memory. Architecture-only or checkpoint-mismatched profiles are identified explicitly. N/A denotes missing verified measurements.</p>
</section><div id="shared-detection"></div><div id="grid"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const d=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
function option(parent,value,label){const n=el('option',label);n.value=value;parent.append(n)}
function link(label,url){const a=el('a',label);a.href=url;a.target='_blank';a.rel='noopener';return a}
for(const v of d.videos)option($('video'),v.id,v.label);
for(const m of [...new Set(d.records.map(r=>r.model))].sort())option($('model'),m,m);
const completed=d.records.filter(r=>r.status==='completed').length;
$('subtitle').textContent=d.batch+' · '+completed+' / '+d.records.length+' completed · '+d.videos.length+' input videos';
for(const r of d.reports){const a=link(r.label,r.url);a.className='report';$('reports').append(a)}

let sortKey='PCK@0.05_mean';
function comparison(){
  const phase=$('phase').value;
  const eligible=d.records.filter(r=>($('scenario').value==='All'||r.scenario===$('scenario').value)&&
    ($('model').value==='All'||r.model===$('model').value)&&
    ($('status').value==='All'||r.status===$('status').value));
  const groups=new Map();
  for(const r of eligible){
    const id=r.model+' · '+r.scenario+' · '+r.seed;
    if(!groups.has(id))groups.set(id,{label:id,records:new Map(),values:{},counts:{}});
    groups.get(id).records.set(r.video,r);
  }
  const rows=[...groups.values()];
  const videoIds=$('scope').value==='video'?[$('video').value]:d.videos.map(v=>v.id);
  const number=(row,id,key)=>{
    const r=row.records.get(id);
    return r&&r.status==='completed'?r.phases[phase].values[key]:undefined;
  };
  const shared={};
  for(const [key] of d.metrics){
    shared[key]=videoIds.filter(id=>rows.length&&rows.every(row=>Number.isFinite(number(row,id,key))));
    for(const row of rows){
      // For a single video, keep available values visible even if a different
      // run is pending. Multi-video aggregation uses identical video sets.
      const ids=$('scope').value==='video'?videoIds.filter(id=>Number.isFinite(number(row,id,key))):shared[key];
      row.counts[key]=ids.length;
      if(ids.length)row.values[key]=ids.reduce((sum,id)=>sum+number(row,id,key),0)/ids.length;
    }
  }
  const direction=d.metrics.find(m=>m[0]===sortKey)?.[3]||'higher';
  rows.sort((a,b)=>{
    const av=a.values[sortKey],bv=b.values[sortKey];
    if(av===undefined&&bv===undefined)return a.label.localeCompare(b.label);
    if(av===undefined)return 1;if(bv===undefined)return -1;
    return direction==='higher'?bv-av:av-bv;
  });
  const fmt=(value,unit)=>value===undefined?'N/A':unit==='%'?(value*100).toFixed(2)+'%':value.toFixed(4);
  const table=$('numbers');table.replaceChildren();
  const head=el('tr');head.append(el('th','Experiment'));
  for(const [key,label,unit] of d.metrics){
    const th=el('th'),b=el('button',label+(unit==='%'?'':unit==='area'?'':' ('+unit+')'));
    b.onclick=()=>{sortKey=key;comparison()};th.append(b);head.append(th);
  }
  table.append(head);
  for(const row of rows){
    const tr=el('tr');tr.append(el('td',row.label));
    for(const [key,label,unit] of d.metrics){
      const value=row.values[key],td=el('td',fmt(value,unit),value===undefined?'na':'');
      td.title=row.counts[key]+' contributing video(s)';tr.append(td);
    }
    table.append(tr);
  }
  const metric=$('metric').value,info=d.metrics.find(m=>m[0]===metric);
  const bars=$('bars');bars.replaceChildren();
  const ranked=rows.filter(r=>Number.isFinite(r.values[metric])).sort((a,b)=>info[3]==='higher'?b.values[metric]-a.values[metric]:a.values[metric]-b.values[metric]);
  $('coverage').textContent=info[1]+' · '+shared[metric].length+' of '+videoIds.length+' selected videos have values for every displayed experiment · '+(info[3]==='higher'?'Higher is better':'Lower is better');
  if(!ranked.length){bars.append(el('p','No comparable values yet. Ground-truth metrics require verified annotations.','muted'));return}
  const max=info[2]==='%'?1:Math.max(...ranked.map(r=>r.values[metric]),1e-12);
  for(const row of ranked){
    const bar=el('div',undefined,'barrow'),track=el('div',undefined,'bartrack'),fill=el('div',undefined,'barfill');
    fill.style.width=Math.max(0,Math.min(100,row.values[metric]/max*100))+'%';track.append(fill);
    bar.append(el('div',row.label,'barlabel'),track,el('div',fmt(row.values[metric],info[2]),'barval'));bars.append(bar);
  }
}
for(const [key,label] of d.metrics)option($('metric'),key,label);
$('metric').value='normalized_jitter';
$('scope').onchange=comparison;$('metric').onchange=comparison;

let efficiencySort='mean_latency_ms';
function renderEfficiency(){
  const e=d.efficiency, table=$('efficiency-table'), bars=$('efficiency-bars');
  table.replaceChildren();bars.replaceChildren();
  if(!e)return;
  const rows=e.rows.filter(r=>$('model').value==='All'||r.model===$('model').value);
  const direction=e.metrics.find(m=>m[0]===efficiencySort)?.[3]||'lower';
  rows.sort((a,b)=>{
    const x=a.values[efficiencySort],y=b.values[efficiencySort];
    if(!Number.isFinite(x))return Number.isFinite(y)?1:a.model.localeCompare(b.model);
    if(!Number.isFinite(y))return -1;
    return direction==='higher'?y-x:x-y;
  });
  const fmt=(v)=>Number.isFinite(v)?v.toFixed(3):'N/A';
  const head=el('tr');head.append(el('th','Architecture'));
  for(const [key,label,unit] of e.metrics){
    const th=el('th'), b=el('button',label+(unit?' ('+unit+')':''));
    b.onclick=()=>{efficiencySort=key;renderEfficiency()};th.append(b);head.append(th);
  }
  head.append(el('th','Audit / latency status'),el('th','Provenance notes'));table.append(head);
  for(const row of rows){
    const tr=el('tr');tr.append(el('td',row.model));
    for(const [key] of e.metrics)tr.append(el('td',fmt(row.values[key]),Number.isFinite(row.values[key])?'':'na'));
    tr.append(el('td',row.audit_status+' / '+row.benchmark_status),el('td',row.checkpoint_note||'—'));
    table.append(tr);
  }
  const key=$('efficiency-metric').value, info=e.metrics.find(m=>m[0]===key);
  if(!info)return;
  const ranked=rows.filter(r=>Number.isFinite(r.values[key])).sort((a,b)=>info[3]==='higher'?b.values[key]-a.values[key]:a.values[key]-b.values[key]);
  if(!ranked.length){bars.append(el('p','No verified benchmark values for this selection.','muted'));return}
  const max=Math.max(...ranked.map(r=>r.values[key]),1e-12);
  for(const row of ranked){
    const bar=el('div',undefined,'barrow'),track=el('div',undefined,'bartrack'),fill=el('div',undefined,'barfill');
    fill.style.width=(100*row.values[key]/max)+'%';track.append(fill);
    bar.append(el('div',row.model,'barlabel'),track,el('div',fmt(row.values[key]),'barval'));bars.append(bar);
  }
}
if(d.efficiency){
  for(const [key,label,unit] of d.efficiency.metrics)option($('efficiency-metric'),key,label+(unit?' ('+unit+')':''));
  $('efficiency-metric').value='mean_latency_ms';
  $('efficiency-metric').onchange=renderEfficiency;
  const p=d.efficiency.protocol;
  $('efficiency-protocol').textContent=p?p[0]+' · '+p[1]+' · batch 1 · 256 × 256 · '+p[2]+' warmup · '+p[3]+' forwards × '+p[4]+' repetitions':'No latency benchmark report found.';
}

function render(){
  comparison();
  renderEfficiency();
  const detection=$('shared-detection');detection.replaceChildren();
  const input=d.videos.find(v=>v.id===$('video').value);
  if(input&&(input.detection_video||input.detection_plot)){
    const p=el('p','Shared YOLO detections: ');
    if(input.detection_video)p.append(link('Detection video',input.detection_video),' · ');
    if(input.detection_plot)p.append(link('Detection trajectory',input.detection_plot));
    detection.append(p);
  }
  const grid=$('grid');grid.replaceChildren();
  const records=d.records.filter(r=>r.video===$('video').value&&
    ($('scenario').value==='All'||r.scenario===$('scenario').value)&&
    ($('model').value==='All'||r.model===$('model').value)&&
    ($('status').value==='All'||r.status===$('status').value));
  if(!records.length){grid.append(el('p','No matching results'));return}
  for(const r of records){
    const card=el('article');const phase=r.phases[$('phase').value];
    card.append(el('h2',r.model+' · '+r.scenario),el('p',r.seed+' · '+r.status,'muted'));
    if(phase.video){
      const v=el('video');v.src=phase.video;v.controls=true;v.preload='none';v.muted=true;
      card.append(v,link('Open original MP4',phase.original));
    }else{card.append(el('div',r.status==='completed'?'Video not available':r.status,'empty'))}
    if(r.coordinates){const p=el('p');p.append(link('Download raw / filtered coordinates',r.coordinates));card.append(p)}
    if(phase.metrics){const detail=el('details');detail.append(el('summary','Metrics'),el('pre',phase.metrics));card.append(detail)}
    if(phase.plots.length){
      const detail=el('details');detail.append(el('summary','Plots ('+phase.plots.length+')'));
      const plots=el('div',undefined,'plots');
      for(const p of phase.plots){const a=link('',p.url),img=el('img');img.src=p.url;img.alt=p.label;img.loading='lazy';a.append(img,el('div',p.label,'muted'));plots.append(a)}
      detail.append(plots);card.append(detail);
    }
    grid.append(card);
  }
}
for(const id of ['video','scenario','model','phase','status'])$(id).addEventListener('change',render);
$('scenario').value='FD';
$('play').onclick=()=>document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play().catch(()=>{})});
$('pause').onclick=()=>document.querySelectorAll('video').forEach(v=>v.pause());
render();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--browser-video", action="store_true",
                        help="Create optional H.264 preview copies using ffmpeg (extra disk space/time).")
    parser.add_argument("--efficiency-root", type=Path, default=DEFAULT_EFFICIENCY_ROOT,
                        help="Directory containing audit/summary.json and benchmark/summary.json")
    args = parser.parse_args()
    batch = args.batch.resolve()
    if args.browser_video and not shutil.which("ffmpeg"):
        parser.error("--browser-video requires ffmpeg on PATH")
    data = build_index(batch, args.browser_video)
    data["efficiency"] = load_efficiency(args.efficiency_root, batch)
    export_efficiency(batch, data["efficiency"])
    data["reports"].insert(0, {"label": "comparison_efficiency.csv", "url": "comparison_efficiency.csv"})
    export_metrics(batch, data)
    export_averages(batch, data)
    data["reports"].insert(0, {"label": "comparison_averages.csv", "url": "comparison_averages.csv"})
    data["reports"].insert(0, {"label": "comparison_metrics.csv", "url": "comparison_metrics.csv"})
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    target = batch / "index.html"
    temporary = target.with_suffix(".html.tmp")
    temporary.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    temporary.replace(target)
    print(f"Dashboard: {target}")


if __name__ == "__main__":
    main()
