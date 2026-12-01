"""Detection cache contract: exact boxes, provenance and invalidation."""
import tempfile
import unittest
from pathlib import Path

from Bird_HKE.tools.detection_cache import (
    cache_path, identity, load_cache, normalize_boxes, write_cache,
)


class SharedDetectionCacheTests(unittest.TestCase):
    def test_roundtrip_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "bird.mp4"
            video.write_bytes(b"synthetic-video")
            settings = {"weights_sha256": "weights-a", "filter": {"MAX_ENDPOINT_FILL": 2}}
            expected = identity(video, settings)
            target = cache_path(root / "shared_detections", video)
            boxes = [[(10, 20, 40, 50)], [], [(11.5, 20, 41, 50)]]
            write_cache(target, expected, boxes, 25.0)
            original = target.read_bytes()
            for _ in range(23):
                self.assertEqual(load_cache(target, expected, 3, 25.0),
                                 [[[10., 20., 40., 50.]], [], [[11.5, 20., 41., 50.]]])
            self.assertEqual(target.read_bytes(), original)
            with self.assertRaises(ValueError):
                load_cache(target, expected, 4, 25.)
            with self.assertRaises(ValueError):
                load_cache(target, expected, 3, 30.)
            changed = {"weights_sha256": "weights-b", "filter": settings["filter"]}
            with self.assertRaises(ValueError):
                load_cache(target, identity(video, changed))
            video.write_bytes(b"changed-video")
            with self.assertRaises(ValueError):
                load_cache(target, identity(video, settings))

    def test_reject_invalid_geometry(self):
        for boxes in ([[[0, 0, float("nan"), 1]]], [[[0,0,0,1]]],
                      [[[0,0,1,1],[1,1,2,2]]]):
            with self.assertRaises(ValueError):
                normalize_boxes(boxes, 1)


if __name__ == "__main__":
    unittest.main()
