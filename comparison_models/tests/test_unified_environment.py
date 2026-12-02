"""CPU-only validation policy and verified shared environment guard tests."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comparison_models.common.unified_environment import is_unified_environment
from comparison_models.cli import interpreter_for
from comparison_models.registry import COMPARISON_MODELS

ROOT = Path(__file__).resolve().parents[2]


class SharedEnvironmentTests(unittest.TestCase):
    def test_verified_conda_environment_requires_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            marker = prefix / "bird_hke_unified_env.json"
            marker.write_text(json.dumps({"schema": 1, "profile": "bird_hke_all_models"}))
            self.assertFalse(is_unified_environment(prefix))
            (prefix / "conda-meta").mkdir()
            self.assertTrue(is_unified_environment(prefix))
            marker.write_text("{bad")
            self.assertFalse(is_unified_environment(prefix))

    def test_all_comparison_models_can_use_verified_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            (prefix / "conda-meta").mkdir()
            (prefix / "bird_hke_unified_env.json").write_text(
                json.dumps({"schema": 1, "profile": "bird_hke_all_models"}))
            executable = prefix / "bin/python"
            with patch("comparison_models.cli.sys.prefix", str(prefix)), \
                 patch("comparison_models.cli.sys.executable", str(executable)), \
                 patch.dict("os.environ", {}, clear=True):
                for model in COMPARISON_MODELS.models.values():
                    self.assertEqual(interpreter_for(model), executable)

    def test_rtmpose_validation_every_epoch(self):
        path = ROOT / "comparison_models/rtmpose/birdgaze_rtmpose_m.py"
        tree = ast.parse(path.read_text())
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "train_cfg" for t in node.targets)]
        self.assertEqual(len(assignments), 1)
        keywords = {kw.arg: kw.value for kw in assignments[0].value.keywords}
        self.assertEqual(ast.literal_eval(keywords["val_interval"]), 1)


if __name__ == "__main__":
    unittest.main()
