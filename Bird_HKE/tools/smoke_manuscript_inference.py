#!/usr/bin/env python3
"""Isolated FP32 compatibility, operation audit and inference benchmarks.

Only explicitly pending models may be constructed without evaluated weights.
Timing measures one raw pose-network forward, not preprocessing or decoding.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Bird_HKE/tools"), str(ROOT / "Bird_HKE"), str(ROOT)]

from model_paths import FINAL_MODEL_IDS, trained_models_root, run_directory

ADDITIONAL = {"rtmpose-l", "hrformer-b", "hrvmamba-base"}
PENDING = {"hrformer-b", "hrvmamba-base"}
DEFAULT_BATCH = ROOT / "Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000"
ENVIRONMENTS = {
    "rtmpose-l": ("RTMPOSE_L_ENV_PREFIX", "rtmpose-l-runtime"),
    "hrvmamba-base": ("HRVMAMBA_ENV_PREFIX", "hrvmamba-runtime"),
}


def interpreter(model):
    if model in ENVIRONMENTS:
        variable, default = ENVIRONMENTS[model]
        prefix = Path(os.environ.get(variable) or ROOT / ".external_pose_sources" / default)
        return prefix / "bin/python"
    if model == "hrformer-b" and os.environ.get("HRFORMER_ENV_PREFIX"):
        return Path(os.environ["HRFORMER_ENV_PREFIX"]) / "bin/python"
    return Path(sys.executable)


def check_storage():
    root = trained_models_root()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if root.is_relative_to(Path("/mnt/e")):
        source = subprocess.check_output(
            ["findmnt", "-rn", "-M", "/mnt/e", "-o", "SOURCE"], text=True
        ).strip()
        if not source.upper().startswith("E:"):
            raise RuntimeError(f"Physical E: drive not mounted: {source}")
    return root


def build_additional(model_id, batch, allow_pending):
    from comparison_models.additional_baselines import BASELINES, load_inference_model
    from tools.prepare_video_evaluation import sha256
    spec = BASELINES[model_id]
    spec.verify_source()
    registry = json.loads((batch / "additional_dashboard_runs.json").read_text())
    key = f"{model_id}/FD/seed_2026"
    receipt = registry.get(key)
    if receipt is not None:
        if not receipt.get("completed_videos"):
            raise ValueError(f"No completed evaluation for {key}")
        checkpoint = run_directory(model_id, "FD") / Path(receipt["checkpoint"]).name
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if sha256(checkpoint) != receipt["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
        return load_inference_model(model_id, checkpoint, device="cpu"), str(checkpoint)
    if model_id not in PENDING or not allow_pending:
        raise ValueError(f"No evaluated checkpoint receipt for {key}")
    # Deliberately do not guess which weights to use from a training directory.
    if any(run_directory(model_id, "FD").glob("*.pth")):
        raise ValueError(f"Checkpoint exists for {key}, but no evaluated receipt; select and register it first")
    from importlib import import_module
    from mmpose.registry import MODELS
    from mmpose.utils import register_all_modules
    from comparison_models.rtmpose import model as estimator  # noqa: F401
    register_all_modules(init_default_scope=True)
    adapter = import_module(f"comparison_models.{spec.package}.model")
    adapter.register_backbone()
    model = MODELS.build(adapter.model_config())
    return model, None


def latency_stats(samples):
    ordered = sorted(samples)
    rank = (len(ordered) - 1) * 0.95
    lower = int(rank)
    p95 = ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (rank - lower)
    mean = statistics.mean(samples)
    return dict(mean_latency_ms=mean, median_latency_ms=statistics.median(samples),
                std_latency_ms=statistics.stdev(samples) if len(samples) > 1 else 0.0,
                p95_latency_ms=p95, sequential_fps=1000.0 / mean)


def worker(args):
    import torch

    model_id = args.worker
    check_storage()
    torch.manual_seed(2026)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    print(f"{model_id}: {sys.executable}, torch={torch.__version__}, "
          f"GPU={torch.cuda.get_device_name(device)}", flush=True)

    metadata = {}
    if model_id in ADDITIONAL:
        model, checkpoint = build_additional(model_id, args.batch, args.allow_pending)
        registry = json.loads((args.batch / "additional_dashboard_runs.json").read_text())
        receipt = registry.get(f"{model_id}/FD/seed_2026")
        metadata = dict(input_shape=[1, 3, 256, 256], checkpoint_loaded=bool(checkpoint),
                        checkpoint=checkpoint, evaluation_record=receipt,
                        checkpoint_actual_sha256=receipt.get("checkpoint_sha256") if receipt else None,
                        video_network_forwards=2 if model_id == "rtmpose-l" else None,
                        configured_flip_test=bool(model.test_cfg.get("flip_test", False)),
                        profiled_uncertainty_enabled=False)
        def forward(x):
            return model.head(model.extract_feat(x))
        def validate(output):
            tensors = [output] if torch.is_tensor(output) else list(output)
            if not tensors:
                raise ValueError("Empty pose output")
            for t in tensors:
                if (not torch.is_tensor(t) or tuple(t.shape[:2]) != (1, 4)
                        or t.dtype != torch.float32 or not torch.isfinite(t).all()):
                    raise ValueError("Expected finite FP32 outputs for four landmarks")
            return [list(t.shape) for t in tensors]
    else:
        import manuscript_complexity as mc
        cfg, checkpoint, digest = mc.evidence(args.batch, model_id, "FD", metadata)
        if not checkpoint.resolve().is_relative_to(trained_models_root()):
            raise ValueError(f"Checkpoint is outside the configured model root: {checkpoint}")
        model = mc.build(model_id, cfg, checkpoint, digest, False, metadata)
        if tuple(metadata["input_shape"]) != (1, 3, 256, 256):
            raise ValueError(f"Unexpected input shape: {metadata['input_shape']}")
        checkpoint = str(checkpoint)
        def forward(x):
            return mc.pose_forward(model, model_id, x)
        def validate(output):
            return mc.validate_output(model_id, output)

    model = model.to(device=device, dtype=torch.float32).eval()
    x = torch.randn(1, 3, 256, 256, device=device, dtype=torch.float32)
    report = {
        "model": model_id,
        "mode": args.mode,
        "status": "PASS_TRAINED" if checkpoint else "PASS_ARCHITECTURE_ONLY",
        "checkpoint": checkpoint,
        "checkpoint_sha256": metadata.get("checkpoint_actual_sha256"),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": sys.executable,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        "precision": "FP32",
        "tf32": False,
        "input_shape": list(x.shape),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "video_network_forwards": metadata.get("video_network_forwards"),
        "configured_flip_test": metadata.get("configured_flip_test"),
        "evaluated_uncertainty_enabled": metadata.get("evaluated_uncertainty_enabled"),
        "profiled_uncertainty_enabled": False,
    }
    # Keep provenance for the actual imported code, including local edits.
    from tools.prepare_video_evaluation import sha256
    report["source_sha256"] = {}
    for module_name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if not filename or not str(filename).endswith(".py"):
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(ROOT) and path.is_file() and (
            module_name.startswith(("models", "comparison_models", "tools.", "manuscript_"))
            or path.name == Path(__file__).name
        ):
            report["source_sha256"][str(path.relative_to(ROOT))] = sha256(path)
    report["package_versions"] = {}
    for package in ("torch", "torchvision", "mamba-ssm", "causal-conv1d", "triton",
                    "timm", "mmcv", "mmengine", "mmpose", "DCNv4"):
        try:
            report["package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["package_versions"][package] = None

    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        out = forward(x)
        report["output_shapes"] = validate(out)
        del out
        torch.cuda.synchronize(device)

    if args.mode == "audit":
        import manuscript_complexity as mc
        audit = {"model": model_id, "metadata": metadata, "checkpoint": checkpoint,
                 "provenance": report.copy()}
        try:
            mc.profile(model, model_id, device, metadata, audit)
            if model_id not in ADDITIONAL:
                mc.archived_results(args.batch, model_id, "FD", audit)
            audit["status"] = "verified" if checkpoint else "architecture_only"
            counts = audit["parameters"]
            report.update(
                audit_status=audit["status"],
                total_parameters=counts["total"],
                training_only_parameters=counts["training_only"],
                deployment_parameters=counts["total"] - counts["training_only"],
                gmacs=audit["macs"] / 1e9,
                scalar_gflops=audit["scalar_flops"] / 1e9,
                gflops=audit["flops"] / 1e9,
                video_forward_only_gflops=(audit["video_forward_only_flops"] / 1e9
                    if audit["video_forward_only_flops"] is not None else None),
            )
        except Exception as exc:
            traceback.print_exc()
            audit.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            report.update(status="FAIL_AUDIT", audit_status="failed", error=audit["error"])
        audit_path = args.output_dir / f"{model_id}.audit.json"
        audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        report["audit_file"] = str(audit_path)
    else:
        warmup = args.warmup if args.mode == "benchmark" else 5
        iterations = args.iterations if args.mode == "benchmark" else 10
        repetitions = args.repetitions if args.mode == "benchmark" else 1
        samples = []
        repeat_rows = []
        peak_allocated = peak_reserved = 0.0
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            for rep in range(repetitions):
                for _ in range(warmup):
                    out = forward(x)
                    del out
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                times = []
                for _ in range(iterations):
                    start = time.perf_counter()
                    out = forward(x)
                    torch.cuda.synchronize(device)
                    times.append((time.perf_counter() - start) * 1000)
                    del out
                peak_a = torch.cuda.max_memory_allocated(device) / 2**20
                peak_r = torch.cuda.max_memory_reserved(device) / 2**20
                peak_allocated = max(peak_allocated, peak_a)
                peak_reserved = max(peak_reserved, peak_r)
                out = forward(x)
                validate(out)
                del out
                torch.cuda.synchronize(device)
                samples.extend(times)
                repeat_rows.append(dict(repetition=rep + 1, **latency_stats(times),
                                        peak_allocated_mib=peak_a, peak_reserved_mib=peak_r))
                print(f"Repetition {rep + 1}/{repetitions}: "
                      f"{statistics.median(times):.3f} ms median", flush=True)
        report.update(latency_stats(samples), warmup_iterations=warmup,
                      measured_iterations=iterations, repetitions=repetitions,
                      peak_allocated_mib=peak_allocated, peak_reserved_mib=peak_reserved,
                      repetition_statistics=repeat_rows, latency_samples_ms=samples,
                      timing_scope="single synchronized raw pose-network forward; excludes preprocessing, flip test, decoding, detector and I/O",
                      smoke_median_latency_ms=statistics.median(samples))
    print(json.dumps(report, indent=2), flush=True)
    print("SMOKE_RESULT " + json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--model", action="append", choices=FINAL_MODEL_IDS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=("smoke", "audit", "benchmark"), default="smoke")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--allow-pending", action="store_true",
                        help="Allow architecture-only HRFormer/HRVMamba tests while training")
    parser.add_argument("--worker", choices=FINAL_MODEL_IDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.batch = args.batch.resolve()
    if min(args.warmup, args.iterations, args.repetitions) < 1:
        parser.error("Warmup, iterations and repetitions must be positive")
    args.output_dir = (args.output_dir or (ROOT / "model_complexity" /
        ("smoke" if args.mode == "smoke" else f"final_manuscript/{args.mode}"))).resolve()
    if args.worker:
        worker(args)
        return 0
    check_storage()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Same pinned MMPose overlay used by the evaluated RTMPose adapters.
    sources = ROOT / ".external_pose_sources"
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (
        sources / "rtmpose_birdgaze_overlay", ROOT, ROOT / "Bird_HKE", sources / "rtmpose"
    )) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    reports = []
    for model in dict.fromkeys(args.model or FINAL_MODEL_IDS):
        python = interpreter(model)
        log = output / f"{model}.log"
        print(f"\n========== {model} ==========", flush=True)
        if not python.is_file():
            message = f"Missing runtime: {python}"
            log.write_text(message + "\n")
            reports.append(dict(model=model, status="MISSING_RUNTIME", error=message))
            print(message, flush=True)
            continue
        command = [str(python), "-u", str(Path(__file__).resolve()),
                   "--worker", model, "--batch", str(args.batch),
                   "--mode", args.mode, "--output-dir", str(output),
                   "--warmup", str(args.warmup), "--iterations", str(args.iterations),
                   "--repetitions", str(args.repetitions)]
        if args.allow_pending:
            command.append("--allow-pending")
        with log.open("w") as stream:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        lines = log.read_text(errors="replace").splitlines()
        payload = [line[len("SMOKE_RESULT "):] for line in lines if line.startswith("SMOKE_RESULT ")]
        if proc.returncode == 0 and len(payload) == 1:
            report = json.loads(payload[0])
            reports.append(report)
            if args.mode == "audit":
                print(f"{report['status']}: {report.get('audit_status')}, "
                      f"GMACs={report.get('gmacs')}, GFLOPs={report.get('gflops')}, "
                      f"{report.get('error', '')}", flush=True)
            else:
                print(f"{report['status']}: {report['output_shapes']}, "
                      f"{report['median_latency_ms']:.2f} ms, "
                      f"{report['peak_allocated_mib']:.1f} MiB", flush=True)
        else:
            reports.append(dict(model=model, status="FAIL", returncode=proc.returncode,
                                error="\n".join(lines[-20:]), log=str(log)))
            print("\n".join(lines[-25:]), flush=True)
    (output / "summary.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    fields = ("model", "mode", "status", "audit_status", "checkpoint", "checkpoint_sha256",
              "gpu", "precision", "git_commit", "parameters", "trainable_parameters",
              "training_only_parameters", "deployment_parameters", "gmacs", "scalar_gflops",
              "gflops", "video_network_forwards", "video_forward_only_gflops",
              "mean_latency_ms", "median_latency_ms", "std_latency_ms", "p95_latency_ms",
              "sequential_fps", "peak_allocated_mib", "peak_reserved_mib",
              "warmup_iterations", "measured_iterations", "repetitions", "error")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)
    if args.mode == "benchmark":
        rep_fields = ("model", "repetition", "mean_latency_ms", "median_latency_ms",
                      "std_latency_ms", "p95_latency_ms", "sequential_fps",
                      "peak_allocated_mib", "peak_reserved_mib")
        with (output / "repetitions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rep_fields)
            writer.writeheader()
            for report in reports:
                for rep in report.get("repetition_statistics", []):
                    writer.writerow(dict(model=report["model"], **rep))
    if args.mode == "audit":
        with (output / "operation_breakdown.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("model", "module", "operation",
                "disposition", "calls", "macs", "scalar_flops", "flops"))
            writer.writeheader()
            for report in reports:
                if report.get("audit_file"):
                    record = json.loads(Path(report["audit_file"]).read_text())
                    for op in record.get("operations", []):
                        writer.writerow(dict(model=report["model"], **op))
    print("\n========== SUMMARY ==========")
    for r in reports:
        print(f"{r['model']:32} {r['status']}")
    passed = sum(r["status"].startswith("PASS_") for r in reports)
    print(f"Passed: {passed}/{len(reports)}; logs: {output}")
    return int(passed != len(reports))


if __name__ == "__main__":
    raise SystemExit(main())
