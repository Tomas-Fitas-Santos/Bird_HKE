"""Disposable real-data HRVMamba timing; never modifies definitive checkpoints.

Run with the isolated HRVMamba interpreter and the normal FD environment.
Use a fresh Python process per determinism setting.
"""
import argparse
import json
import os
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from mmengine.hooks import Hook
from mmengine.runner import Runner

from comparison_models.common.additional_fd import build_config


class BenchmarkFinished(Exception):
    pass


class TimingHook(Hook):
    def __init__(self, warmup, iterations, expected_determinism):
        self.warmup = warmup
        self.iterations = iterations
        self.expected_determinism = expected_determinism

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if batch_idx != self.warmup:
            return
        actual = torch.are_deterministic_algorithms_enabled()
        if actual != self.expected_determinism:
            raise RuntimeError(f"Expected deterministic={self.expected_determinism}, got {actual}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start = perf_counter()
        print(f"Timing {self.iterations} microbatches; deterministic={actual}", flush=True)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if batch_idx + 1 != self.warmup + self.iterations:
            return
        torch.cuda.synchronize()
        elapsed = perf_counter() - self.start
        batch = runner.train_dataloader.batch_size
        result = dict(
            deterministic=torch.are_deterministic_algorithms_enabled(),
            seed=runner.cfg.randomness.seed,
            gpu=torch.cuda.get_device_name(0),
            physical_batch=batch,
            num_workers=runner.train_dataloader.num_workers,
            iterations=self.iterations,
            elapsed_seconds=elapsed,
            seconds_per_iteration=elapsed / self.iterations,
            images_per_second=batch * self.iterations / elapsed,
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        )
        print("BENCHMARK_RESULT", json.dumps(result, sort_keys=True), flush=True)
        raise BenchmarkFinished()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deterministic", required=True, choices=(0, 1), type=int)
    parser.add_argument("--warmup", default=12, type=int)
    parser.add_argument("--iterations", default=60, type=int)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")

    cfg = build_config("hrvmamba-base")
    cfg.randomness.deterministic = bool(args.deterministic)
    cfg.env_cfg.cudnn_benchmark = False
    cfg.default_hooks.checkpoint = None
    cfg.resume = False
    cfg.load_from = None
    batch = cfg.train_dataloader.batch_size
    accumulation = cfg.optim_wrapper.accumulative_counts
    if batch != 32 or accumulation != 2 or cfg.train_dataloader.num_workers != 8:
        parser.error("Use physical batch 32, effective batch 64 and 8 workers")
    if (args.warmup < accumulation or args.iterations < accumulation
            or args.warmup % accumulation or args.iterations % accumulation
            or args.warmup + args.iterations >= cfg.optim_wrapper.images_per_epoch // batch):
        parser.error("Warmup and measurement must contain whole accumulation groups within epoch 1")

    with TemporaryDirectory(prefix="birdhke-hrvmamba-benchmark-") as work:
        cfg.work_dir = work
        runner = Runner.from_cfg(cfg)
        runner.register_hook(TimingHook(args.warmup, args.iterations, bool(args.deterministic)),
                             priority="LOWEST")
        try:
            runner.train()
        except BenchmarkFinished:
            print("BENCHMARK COMPLETED", flush=True)
            return
        raise RuntimeError("Training exited before the timed window finished")


if __name__ == "__main__":
    main()
