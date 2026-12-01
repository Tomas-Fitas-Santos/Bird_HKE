"""Run bird detection once per input video, shared by every pose architecture."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Bird_HKE"))

from lib.config import cfg, update_config
from lib.config.default import _C
from tools.bird_detector import BirdDetector
from tools.utils import get_yolo_model, read_video_frames
from tools.detection_cache import cache_path, detector_settings, identity, load_cache, write_cache


def prepare(config_file):
    run = json.loads(config_file.read_text(encoding="utf-8"))
    configs, videos = run["configs"], run["videos"]
    if not configs or not videos:
        raise ValueError("Empty evaluation matrix")
    names = [Path(v["video"]).stem.casefold() for v in videos]
    if len(set(names)) != len(names):
        raise ValueError("Video names must be unique within the batch")
    # Reject mismatched detector settings rather than silently choose one.
    def args_for(path):
        return SimpleNamespace(cfg=path, opts=[], modelDir="", logDir="")
    update_config(cfg, args_for(configs[0]))
    settings = detector_settings(cfg)
    for path in configs[1:]:
        other = _C.clone()
        update_config(other, args_for(path))
        if detector_settings(other) != settings:
            raise ValueError(f"Detector configuration differs: {path}")
    root = config_file.parent / "shared_detections"
    model = None
    for i, entry in enumerate(videos, 1):
        video = entry["video"]
        expected = identity(video, settings)
        target = cache_path(root, video)
        if target.is_file():
            load_cache(target, expected)
            print(f"[{i}/{len(videos)}] CACHE HIT: {target}", flush=True)
            continue
        if model is None:
            model = get_yolo_model()
            if model is None:
                raise RuntimeError("Unable to load shared detector")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(videos)}] DETECT ONCE: {video}", flush=True)
        frames, fps, _ = read_video_frames(video)
        if not frames:
            raise ValueError(f"Empty video: {video}")
        boxes = BirdDetector(model, target.parent).detect_and_filter(frames, fps)
        if len(boxes) != len(frames):
            raise ValueError("Detector output does not match decoded frames")
        write_cache(target, expected, boxes, fps)
        print(f"Saved shared detections: {target}", flush=True)
        del frames, boxes
        gc.collect()
    print(f"READY: {len(videos)} shared detection caches in {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.config.resolve())


if __name__ == "__main__":
    main()
