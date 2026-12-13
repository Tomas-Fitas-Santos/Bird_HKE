#!/usr/bin/env python3
"""Read-only FP32 CUDA compatibility smoke test for the final manuscript models.

Run each architecture in its own interpreter/process. This is not a FLOP
audit or a publication latency benchmark. Only explicitly pending models
may be constructed without their evaluated checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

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

    if model_id in ADDITIONAL:
        model, checkpoint = build_additional(model_id, args.batch, args.allow_pending)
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
        metadata = {}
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
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        for _ in range(5):
            out = forward(x)
            del out
        torch.cuda.synchronize(device)
        for _ in range(10):
            start = time.perf_counter()
            out = forward(x)
            torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000)
            shapes = validate(out)
            del out
            torch.cuda.synchronize(device)

    report = {
        "model": model_id,
        "status": "PASS_TRAINED" if checkpoint else "PASS_ARCHITECTURE_ONLY",
        "checkpoint": checkpoint,
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "precision": "FP32",
        "input_shape": list(x.shape),
        "output_shapes": shapes,
        "parameters": sum(p.numel() for p in model.parameters()),
        "smoke_median_latency_ms": statistics.median(samples),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }
    print(json.dumps(report, indent=2), flush=True)
    print("SMOKE_RESULT " + json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--model", action="append", choices=FINAL_MODEL_IDS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "model_complexity/smoke")
    parser.add_argument("--allow-pending", action="store_true",
                        help="Allow architecture-only HRFormer/HRVMamba tests while training")
    parser.add_argument("--worker", choices=FINAL_MODEL_IDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.batch = args.batch.resolve()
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
                   "--worker", model, "--batch", str(args.batch)]
        if args.allow_pending:
            command.append("--allow-pending")
        with log.open("w") as stream:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        lines = log.read_text(errors="replace").splitlines()
        payload = [line[len("SMOKE_RESULT "):] for line in lines if line.startswith("SMOKE_RESULT ")]
        if proc.returncode == 0 and len(payload) == 1:
            report = json.loads(payload[0])
            reports.append(report)
            print(f"{report['status']}: {report['output_shapes']}, "
                  f"{report['smoke_median_latency_ms']:.2f} ms, "
                  f"{report['peak_allocated_mib']:.1f} MiB", flush=True)
        else:
            reports.append(dict(model=model, status="FAIL", returncode=proc.returncode,
                                error="\n".join(lines[-20:]), log=str(log)))
            print("\n".join(lines[-25:]), flush=True)
    (output / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    print("\n========== SUMMARY ==========")
    for r in reports:
        print(f"{r['model']:32} {r['status']}")
    passed = sum(r["status"].startswith("PASS_") for r in reports)
    print(f"Passed: {passed}/{len(reports)}; logs: {output}")
    return int(passed != len(reports))


if __name__ == "__main__":
    raise SystemExit(main())
