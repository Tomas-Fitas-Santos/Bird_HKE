import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "Bird_HKE/tools/build_video_dashboard.py"
SPEC = importlib.util.spec_from_file_location("build_video_dashboard", SCRIPT)
dashboard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dashboard)


class VideoDashboardTests(unittest.TestCase):
    def test_missing_gt_and_nonfinite_metrics_are_not_zero(self):
        text = ("PCK@0.03_mean: 0.8\nPCK@0.05_mean: 0.9\n"
                "velocity_error: 0.0\nacceleration_error: nan\nnormalized_jitter: 0.12\n")
        self.assertEqual(dashboard.parse_metrics(text, False), {"normalized_jitter": 0.12})
        self.assertEqual(dashboard.parse_metrics(text, True), {
            "PCK@0.03_mean": 0.8, "PCK@0.05_mean": 0.9,
            "velocity_error": 0.0, "normalized_jitter": 0.12,
        })

    def test_reg5_formula_and_valid_support(self):
        t = np.arange(25, dtype=float)
        p = np.zeros((25, 4, 2), dtype=float)
        p[:, :, 0] = (100 + 8*t)[:, None]
        p[:, :, 1] = (100 + .5*(-1)**t)[:, None]
        value, count = dashboard.normalized_jitter_reg5(p)
        self.assertAlmostEqual(value, 2/np.sqrt(9), places=12)
        self.assertEqual(count, 13*4)
        self.assertAlmostEqual(dashboard.normalized_jitter_reg5(p+123)[0], value)
        p[12, 0] = np.nan
        p[12, 1] = -1
        self.assertEqual(dashboard.normalized_jitter_reg5(p)[1], 13*2)
        self.assertEqual(dashboard.normalized_jitter_reg5(p[:12]), (None, 0))
        self.assertEqual(dashboard.normalized_jitter_reg5(np.zeros((13,4,2))), (0.,4))
        self.assertEqual(dashboard.normalized_jitter_reg5(np.full((13,4,2),np.nan)), (None,0))

    def test_missing_coordinates_never_fall_back_to_legacy(self):
        with tempfile.TemporaryDirectory() as work:
            values = {"normalized_jitter": 9., "PCK@0.05_mean": .8}
            text, provenance = dashboard.final_jitter_for_phase(
                Path(work)/"missing.npz", "initial",
                "normalized_jitter: 9.0\nPCK@0.05_mean: 0.8\n", values)
            self.assertEqual(values, {"PCK@0.05_mean": .8})
            self.assertIn("normalized_jitter: N/A", text)
            self.assertEqual(provenance["normalized_jitter_legacy"], 9.)
            self.assertEqual(provenance["normalized_jitter_samples"], 0)

    def test_efficiency_import_and_checkpoint_provenance(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            audit, timing = root/"audit", root/"benchmark"
            audit.mkdir()
            timing.mkdir()
            common = dict(model="hrvmamba-base", status="PASS_ARCHITECTURE_ONLY",
                          precision="FP32", input_shape=[1,3,256,256], tf32=False)
            (audit/"summary.json").write_text(json.dumps([
                dict(common, mode="audit", deployment_parameters=73000000,
                     gmacs=28., gflops=56.)]))
            (timing/"summary.json").write_text(json.dumps([
                dict(common, mode="benchmark", gpu="RTX 5060", warmup_iterations=100,
                     measured_iterations=500, repetitions=3, mean_latency_ms=100.,
                     sequential_fps=10., timing_scope="single raw forward")]))
            (root/"additional_dashboard_runs.json").write_text(json.dumps({
                "hrvmamba-base/FD/seed_2026": {"checkpoint_sha256": "new-hash"}}))
            data = dashboard.load_efficiency(root, root)
            self.assertEqual(len(data["rows"]), 13)
            row = next(r for r in data["rows"] if r["model_id"] == "hrvmamba-base")
            self.assertEqual(row["values"]["parameters_m"], 73.)
            self.assertEqual(row["values"]["mean_latency_ms"], 100.)
            self.assertIn("Architecture-only", row["checkpoint_note"])
            self.assertIn("current video checkpoint", row["checkpoint_note"])
            absent = next(r for r in data["rows"] if r["model_id"] == "hrformer-b")
            self.assertEqual(absent["values"], {})
            dashboard.export_efficiency(root, data)
            with (root/"comparison_efficiency.csv").open(encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 13)

    def test_completed_and_pending_results_and_common_subset(self):
        with tempfile.TemporaryDirectory() as work:
            batch = Path(work).resolve()
            configs = []
            for name in ("HRNet-W32", "HR-MambaViT"):
                output = batch / "results" / name / "FD/seed_2026"
                config = batch / f"{name}.yaml"
                config.write_text(yaml.safe_dump({"OUTPUT_DIR": str(output)}), encoding="utf-8")
                configs.append(str(config))
                for video in ("bird one", "bird two"):
                    phase = output / video / "initial"
                    phase.mkdir(parents=True)
                    (phase / "head_pose_estimation.mp4").write_bytes(b"fixture")
                    (phase / "scores.png").write_bytes(b"fixture")
                    value = 0.1 if name == "HRNet-W32" else 0.2
                    if video == "bird two":
                        value = 0.9
                    p = np.full((13, 4, 2), 100., dtype=float)
                    p[:, :, 1] += (value/4 * (-1.)**np.arange(13))[:, None]
                    np.savez(phase.parent / "pose_coordinates.npz", initial=p, final=p, fps=25.)
                    (phase / "evaluation_metrics.txt").write_text(
                        f"normalized_jitter: {value + .5}\nPCK@0.05_mean: 0.75\n"
                    )
            (batch / "run_config.json").write_text(json.dumps({
                "configs": configs,
                "videos": [{"video": "/inputs/bird one.mp4"},
                           {"video": "/inputs/bird two.mp4"}]
            }), encoding="utf-8")
            (batch / "run_results_summary.csv").write_text(
                "config,video,flags\nHRNet-W32,bird one,--write_pose\n"
                "HRNet-W32,bird two,--write_pose\n"
                "HR-MambaViT,bird one,--write_pose\n"
                "HR-MambaViT,bird two,--write_pose [FAILED]\n"
            )
            data = dashboard.build_index(batch)
            first, _, _, failed = data["records"]
            self.assertEqual(first["status"], "completed")
            self.assertEqual(failed["status"], "failed")
            self.assertIn("bird%20one", first["phases"]["initial"]["video"])
            self.assertIsNone(failed["phases"]["initial"]["video"])
            self.assertAlmostEqual(first["phases"]["initial"]["values"]["normalized_jitter"], .1)
            self.assertEqual(first["phases"]["initial"]["nj_provenance"]["normalized_jitter_legacy"], .6)
            self.assertEqual(first["phases"]["initial"]["nj_provenance"]["normalized_jitter_samples"], 4)
            self.assertEqual(first["phases"]["final"]["values"], {})
            self.assertIn("normalized_jitter: 0.1", first["phases"]["initial"]["metrics"])
            self.assertEqual(failed["phases"]["initial"]["values"], {})
            dashboard.export_metrics(batch, data)
            dashboard.export_averages(batch, data)
            with (batch / "comparison_averages.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            jitter = [r for r in rows if r["scope"] == "FD" and r["phase"] == "initial"
                      and r["metric"] == "normalized_jitter"]
            self.assertEqual(len(jitter), 2)
            self.assertTrue(all(r["common_video_count"] == "1" for r in jitter))
            for row in jitter:
                self.assertAlmostEqual(float(row["mean"]), {"HRNet-W32": .1, "HR-MambaViT": .2}[row["model"]])
                self.assertEqual(row["metric_method"], dashboard.NJ_METHOD)
            with (batch / "comparison_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
                exported = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(exported[0]["normalized_jitter"]), .1)
            self.assertEqual(float(exported[0]["normalized_jitter_legacy"]), .6)
            self.assertEqual(exported[0]["normalized_jitter_samples"], "4")
            pck = [r for r in rows if r["metric"] == "PCK@0.05_mean"]
            self.assertTrue(all(r["mean"] == "" for r in pck))


if __name__ == "__main__":
    unittest.main()
