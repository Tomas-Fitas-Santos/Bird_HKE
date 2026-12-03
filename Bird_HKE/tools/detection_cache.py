"""Versioned, validated detection cache for a shared video evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from importlib.metadata import version


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detector_settings(config):
    weights = Path(config.TEST.DETECT_MODEL_FILE).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Detector weights not found: {weights}")
    return {
        "weights_sha256": file_sha256(weights),
        "filter": dict(config.DETECTION),
        "detector_source_sha256": file_sha256(Path(__file__).with_name("bird_detector.py")),
        "ultralytics_version": version("ultralytics"),
    }


def identity(video, settings):
    return {"schema_version": 1, "video_sha256": file_sha256(video), "detector": settings}


def cache_path(root, video):
    return Path(root) / Path(video).stem / "detections.json"


def normalize_boxes(boxes, frame_count):
    if not isinstance(boxes, list) or len(boxes) != frame_count:
        raise ValueError("Detection cache frame count mismatch")
    output = []
    for frame in boxes:
        if not isinstance(frame, (list, tuple)) or len(frame) > 1:
            raise ValueError("Expected zero or one filtered bird box per frame")
        converted = []
        for box in frame:
            if len(box) != 4:
                raise ValueError("Expected four xyxy coordinates")
            coords = [float(v) for v in box]
            if not all(math.isfinite(v) for v in coords) or coords[2] <= coords[0] or coords[3] <= coords[1]:
                raise ValueError(f"Invalid cached bird box: {coords}")
            converted.append(coords)
        output.append(converted)
    return output


def load_cache(path, expected, frame_count=None, fps=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["identity"] != expected:
        raise ValueError(f"Stale detection cache: {path}. Use a fresh batch for changed inputs/settings.")
    return _validate_cache_data(data, path, frame_count, fps)


def load_frozen_cache(path, video, expected_sha256, frame_count=None, fps=None):
    """Replay an explicitly pinned historical cache, without regenerating detections.

    Callers must establish its provenance before pinning the hash. The default
    load_cache path continues to require exact current detector identity.
    """
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Frozen detection cache bytes changed: {path}")
    data = json.loads(raw)
    ident = data["identity"]
    if ident.get("schema_version") != 1 or ident.get("video_sha256") != file_sha256(video):
        raise ValueError(f"Frozen detection cache video identity mismatch: {path}")
    if not isinstance(ident.get("detector"), dict):
        raise ValueError(f"Missing original detector provenance: {path}")
    return _validate_cache_data(data, path, frame_count, fps)


def _validate_cache_data(data, path, frame_count=None, fps=None):
    count = data["frame_count"]
    rate = float(data["fps"])
    if not isinstance(count, int) or count <= 0 or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid cached video metadata: {path}")
    if frame_count is not None and count != frame_count:
        raise ValueError(f"Cached frame count differs from decoded video: {path}")
    if fps is not None and not math.isclose(rate, fps, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Cached FPS differs from decoded video: {path}")
    return normalize_boxes(data["boxes"], count)


def write_cache(path, expected, boxes, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"identity": expected, "frame_count": len(boxes), "fps": float(fps),
            "boxes": normalize_boxes(boxes, len(boxes))}
    if not boxes or not math.isfinite(float(fps)) or fps <= 0:
        raise ValueError("Cannot cache an empty or invalid video")
    fd, name = tempfile.mkstemp(prefix=".detections-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
