import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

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
                    (phase / "evaluation_metrics.txt").write_text(
                        f"normalized_jitter: {value}\nPCK@0.05_mean: 0.75\n"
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
            self.assertEqual(first["phases"]["initial"]["values"], {"normalized_jitter": 0.1})
            self.assertEqual(failed["phases"]["initial"]["values"], {})
            dashboard.export_metrics(batch, data)
            dashboard.export_averages(batch, data)
            with (batch / "comparison_averages.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            jitter = [r for r in rows if r["scope"] == "FD" and r["phase"] == "initial"
                      and r["metric"] == "normalized_jitter"]
            self.assertEqual(len(jitter), 2)
            self.assertTrue(all(r["common_video_count"] == "1" for r in jitter))
            self.assertEqual({r["model"]: float(r["mean"]) for r in jitter},
                             {"HRNet-W32": 0.1, "HR-MambaViT": 0.2})
            pck = [r for r in rows if r["metric"] == "PCK@0.05_mean"]
            self.assertTrue(all(r["mean"] == "" for r in pck))


if __name__ == "__main__":
    unittest.main()
