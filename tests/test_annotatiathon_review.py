"""Regression tests for the 30-frame candidate and export contract."""
import json
from pathlib import Path
import tempfile
import unittest

from Bird_HKE.tools.annotatiathon_review.core import (
    build_candidates, accepted_runs, export_runs, valid_annotation, FrameResolver,
)


def row(i, video="video", valid=True):
    return {"image": f"eBird/species/{video}/{video}_f{i:08d}.jpg",
            "joints": [[12, 14], [20, 23], [25, 30], [40, 50] if valid else [-1,-1]],
            "joints_vis": [1, 0, .5, 1], "joints_valid": [1, 1, 1, int(valid)],
            "bbox": [1, 2, 99, 100]}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def prepare(self, rows):
        for r in rows:
            p = self.root / "images" / r["image"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"test frame")
        return build_candidates(rows, FrameResolver(self.root).resolve)

    def test_adjacent_accepts_merge_and_rejection_splits(self):
        clips, _ = self.prepare([row(i) for i in range(120)])
        self.assertEqual(len(clips), 4)
        decisions = {c["id"]: {"status": "accepted"} for c in clips}
        self.assertEqual([(r["start"], r["end"]) for r in accepted_runs(clips, decisions)], [(0,119)])
        decisions[clips[1]["id"]] = {"status": "rejected"}
        self.assertEqual([(r["start"], r["end"]) for r in accepted_runs(clips, decisions)], [(0,29),(60,119)])
        decisions.pop(clips[1]["id"])
        self.assertEqual(len(accepted_runs(clips, decisions)), 2)

    def test_gaps_and_invalid_rows_break_continuity(self):
        rows = [row(i, valid=i!=30) for i in range(91) if i!=61]
        clips, issues = self.prepare(rows)
        self.assertEqual([(c["start"],c["end"]) for c in clips], [(0,29),(31,60)])
        self.assertEqual(issues["invalid/incomplete annotation"],1)
        self.assertEqual(issues["short contiguous remainder"],29)

    def test_duplicate_frame_is_never_selected(self):
        clips, issues = self.prepare([row(i) for i in range(61)]+[row(30)])
        self.assertEqual([(c["start"],c["end"]) for c in clips],[(0,29),(31,60)])
        self.assertEqual(issues["duplicate frame"],2)

    def test_occluded_valid_coordinates_are_not_missing(self):
        self.assertTrue(valid_annotation(row(0)))
        self.assertFalse(valid_annotation(row(0,valid=False)))

    def test_different_videos_never_merge(self):
        clips, _ = self.prepare([row(i,"one") for i in range(30)] + [row(i,"two") for i in range(30,60)])
        runs = accepted_runs(clips,{c["id"]:{"status":"accepted"} for c in clips})
        self.assertEqual(len(runs),2)

    def test_export_preserves_records_and_original_frame_names(self):
        rows = [row(i) for i in range(60)]
        clips, _ = self.prepare(rows)
        result = export_runs(self.root / "out", clips, {c["id"]:{"status":"accepted"} for c in clips}, "hash")
        path = Path(result["path"])
        manifest = json.loads((path/"manifest.json").read_text())
        self.assertEqual(manifest["clip_count"],1)
        self.assertEqual(manifest["frame_count"],60)
        entry = manifest["clips"][0]
        self.assertEqual(json.loads((path/entry["annotation"]).read_text()), rows)
        self.assertEqual(len(list((path/entry["frames_directory"]).glob("*.jpg"))),60)
        self.assertIsNone(entry["fps"])


if __name__ == "__main__":
    unittest.main()
