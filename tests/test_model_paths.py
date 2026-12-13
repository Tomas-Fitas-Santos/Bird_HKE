import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model_paths import (
    MODEL_FOLDERS, FINAL_MODEL_IDS, FINAL_EXTERNAL_MODELS, FINAL_INTERNAL_MODELS,
    model_relative, run_relative, run_directory, resolve_config_path, trained_models_root,
)


class ModelStorageTests(unittest.TestCase):
    def test_exact_layout_and_unique_slots(self):
        self.assertEqual(len(MODEL_FOLDERS), 9)
        slots = {run_relative(model, scenario, 2026)
                 for model in MODEL_FOLDERS for scenario in ("OS", "CS", "FD")}
        self.assertEqual(len(slots), 27)
        self.assertEqual(run_relative("vhr-birdpose", "FD").as_posix(),
                         "External_Baselines/VHR-BirdPose/FD/seed_2026")
        self.assertEqual(run_relative("hr-mamba-sum", "CS", 2027).as_posix(),
                         "HR-Mamba_sum/CS/seed_2027")

    def test_external_root_and_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"BIRD_HKE_TRAINED_MODELS_ROOT": directory}):
                root = Path(directory).resolve()
                self.assertEqual(trained_models_root(), root)
                expected = root / "HR-MambaViT/FD/seed_2027/model_best.pth"
                self.assertEqual(Path(resolve_config_path(
                    "Bird_HKE/trained_models/HR-MambaViT/FD/seed_2026/model_best.pth", 2027)), expected)
                self.assertEqual(run_directory("posebh-b", "OS"), root / "External_Baselines/PoseBH-B/OS/seed_2026")
                self.assertEqual(Path(resolve_config_path("Bird_HKE/trained_models/YOLOv8Bird.pt")), root / "YOLOv8Bird.pt")
                self.assertFalse(expected.exists())

    def test_default_and_explicit_legacy_paths(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"BIRD_HKE_TRAINED_MODELS_ROOT": ""}):
            root = Path(directory).resolve()
            self.assertEqual(run_directory("hrnet-w32", "FD", repo_root=root),
                             root / "Bird_HKE/trained_models/External_Baselines/HRNet-W32/FD/seed_2026")
            old = root / "old_run/checkpoint.pth"
            self.assertEqual(resolve_config_path(str(old), 2027, root), str(old))
            legacy = "Bird_HKE/trained_models/BirdGaze_Full_Original_Dataset/HRNet_w32_birdgaze/repro_v3/uncertainty/seed_2026"
            self.assertEqual(Path(resolve_config_path(legacy, 2027, root)), Path(legacy))

    def test_hrnet_migration_preserves_historical_video_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, {"BIRD_HKE_TRAINED_MODELS_ROOT": directory}):
                legacy = root / "HRNet-W32"
                canonical = root / "External_Baselines/HRNet-W32"
                self.assertEqual(model_relative("hrnet-w32"), Path("External_Baselines/HRNet-W32"))
                self.assertEqual(run_relative("hrnet-w32", "FD"), Path("HRNet-W32/FD/seed_2026"))
                self.assertEqual(run_directory("hrnet-w32", "FD"), canonical / "FD/seed_2026")
                legacy.mkdir()
                self.assertEqual(run_directory("hrnet-w32", "FD"), legacy / "FD/seed_2026")
                canonical.parent.mkdir()
                legacy.rename(canonical)
                for name in ("HRNet-W32", "External_Baselines/HRNet-W32"):
                    value = f"Bird_HKE/trained_models/{name}/CS/seed_2026/model_best.pth"
                    self.assertEqual(Path(resolve_config_path(value, 2027)),
                                     canonical / "CS/seed_2027/model_best.pth")
                video = "Bird_HKE/videos_experiments/HRNet-W32/FD/seed_2026"
                self.assertEqual(Path(resolve_config_path(video, 2026, root)), root / video)

    def test_final_manuscript_scope(self):
        self.assertEqual(len(FINAL_MODEL_IDS), 13)
        self.assertEqual(len(set(FINAL_MODEL_IDS)), 13)
        self.assertEqual(len(FINAL_EXTERNAL_MODELS), 8)
        self.assertEqual(len(FINAL_INTERNAL_MODELS), 5)
        self.assertIn("hrnet-w32", FINAL_EXTERNAL_MODELS)
        self.assertNotIn("hr-mamba-sum", FINAL_MODEL_IDS)
        for model in FINAL_EXTERNAL_MODELS:
            self.assertEqual(model_relative(model).parts[0], "External_Baselines")

    def test_bad_identifiers_rejected(self):
        for model, scenario, seed in (("../escape", "FD", 2026), ("hrnet-w32", "../FD", 2026), ("hrnet-w32", "FD", -1)):
            with self.assertRaises(ValueError):
                run_relative(model, scenario, seed)

if __name__ == "__main__":
    unittest.main()
