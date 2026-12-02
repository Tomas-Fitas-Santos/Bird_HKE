"""Local Annotatiathon review: contiguous 30-frame candidates and lossless exports."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

FRAME_RE = re.compile(r"^(?P<video>.+)_f(?P<frame>\d+)\.[^.]+$", re.I)
BLOCK = 30


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temp = Path(stream.name)
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temp.replace(path)


def valid_annotation(row):
    """Require four valid coordinates; occluded but annotated points are eligible."""
    try:
        p = row["joints"]
        v = row["joints_vis"]
        if len(p) != 4 or len(v) != 4:
            return False
        v = [float(x[0] if isinstance(x, (list, tuple)) else x) for x in v]
        flags = row.get("joints_valid")
        if flags is not None:
            if len(flags) != 4:
                return False
            flags = [float(x[0] if isinstance(x, (list, tuple)) else x) for x in flags]
        for i, point in enumerate(p):
            if len(point) != 2 or not all(math.isfinite(float(x)) and float(x) >= 0 for x in point):
                return False
            if v[i] not in (0, .5, 1):
                return False
            if flags is not None:
                if not math.isfinite(flags[i]) or flags[i] <= 0:
                    return False
            elif v[i] == 0 and not any(float(x) != 0 for x in point):
                return False
        box = row["bbox"]
        if len(box) == 2 and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in box):
            box = [*box[0], *box[1]]
        if len(box) != 4:
            return False
        x1, y1, x2, y2 = map(float, box)
        return all(map(math.isfinite, (x1, y1, x2, y2))) and x2 > x1 and y2 > y1
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return False


class FrameResolver:
    """Resolve relative dataset paths; fallback only to a unique matching source filename."""
    def __init__(self, dataset, frames_root=None):
        self.dataset = Path(dataset).resolve()
        self.frames_root = Path(frames_root).resolve() if frames_root else None
        self.roots = list(dict.fromkeys([self.dataset / "images", self.dataset,
                                        *([self.frames_root] if self.frames_root else [])]))
        self.index = None

    def resolve(self, image):
        if not isinstance(image, str) or not image:
            raise ValueError("Missing image path")
        rel = Path(image.replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts or re.match(r"^[A-Za-z]:", image):
            raise ValueError("Expected relative image path")
        matches = set()
        for root in self.roots:
            for candidate in (root / rel, root / Path(*rel.parts[1:]) if rel.parts and rel.parts[0].lower() in
                              ("images", "ebird", "videos") else root / rel):
                if candidate.is_file():
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(root.resolve()):
                        matches.add(resolved)
        if len(matches) == 1:
            return matches.pop()
        if len(matches) > 1:
            raise ValueError("Ambiguous image path")
        if self.index is None:
            self.index = defaultdict(set)
            roots = ([self.frames_root] if self.frames_root else
                     [self.dataset / "images", self.dataset / "videos"])
            for root in roots:
                if root.is_dir():
                    for p in root.rglob("*"):
                        if p.is_file() and FRAME_RE.match(p.name):
                            self.index[p.name].add(p.resolve())
        matches = self.index.get(rel.name, set())
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous source frame")
        return next(iter(matches))


def build_candidates(rows, resolve, block=BLOCK):
    if block != 30:
        raise ValueError("Review units must contain exactly 30 frames")
    groups = defaultdict(list)
    issues = Counter()
    for row in rows:
        try:
            image = row["image"]
            name = Path(image.replace("\\", "/")).name
            match = FRAME_RE.fullmatch(name)
            if not match:
                raise ValueError("Unrecognized frame filename")
            path = resolve(image)
            # Physical source directory + filename prefix prevents cross-video joins.
            key = (str(path.parent), match["video"])
            groups[key].append((int(match["frame"]), path, row))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            issues[str(exc)] += 1
    clips = []
    for key, entries in sorted(groups.items()):
        counts = Counter(index for index, _, _ in entries)
        run = []
        previous = None
        video_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        for index, path, row in sorted(entries, key=lambda x: x[0]):
            if counts[index] != 1 or not valid_annotation(row):
                issues["duplicate frame" if counts[index] != 1 else "invalid/incomplete annotation"] += 1
                issues["short contiguous remainder"] += len(run)
                run = []
                previous = None
                continue
            if previous is not None and index != previous + 1:
                issues["short contiguous remainder"] += len(run)
                run = []
            run.append({"index": index, "path": str(path), "row": row})
            previous = index
            if len(run) == block:
                first, last = run[0]["index"], run[-1]["index"]
                clips.append({"id": f"{video_id}_{first:08d}_{last:08d}", "video_id": video_id,
                              "video": key[1], "directory": key[0], "start": first,
                              "end": last, "frames": run})
                run = []
        issues["short contiguous remainder"] += len(run)
    return clips, dict(issues)


def accepted_runs(clips, decisions):
    """Merge only adjacent accepted windows of one source video."""
    runs = []
    for clip in sorted(clips, key=lambda c: (c["video_id"], c["start"])):
        if decisions.get(clip["id"], {}).get("status") != "accepted":
            continue
        if runs and runs[-1]["video_id"] == clip["video_id"] and runs[-1]["end"] + 1 == clip["start"]:
            runs[-1]["end"] = clip["end"]
            runs[-1]["clips"].append(clip)
        else:
            runs.append({"video_id": clip["video_id"], "video": clip["video"],
                         "directory": clip["directory"], "start": clip["start"],
                         "end": clip["end"], "clips": [clip]})
    return runs


def export_runs(output, clips, decisions, dataset_hash):
    """Write an immutable export snapshot; original frames/rows remain untouched."""
    runs = accepted_runs(clips, decisions)
    if not runs:
        raise ValueError("No accepted clips to export")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    stage = Path(tempfile.mkdtemp(prefix=".export-", dir=output))
    target = output / f"evaluation_{stamp}"
    manifest = []
    try:
        for run in runs:
            folder_name = f'{run["video_id"]}_{run["start"]:08d}_{run["end"]:08d}'
            folder = stage / folder_name
            frames_dir = folder / "frames"
            frames_dir.mkdir(parents=True)
            rows, mapping = [], []
            for clip in run["clips"]:
                for frame in clip["frames"]:
                    source = Path(frame["path"])
                    dest = frames_dir / source.name
                    if dest.exists():
                        raise ValueError("Duplicate output frame name")
                    shutil.copy2(source, dest)
                    rows.append(frame["row"])
                    mapping.append({"frame_index": frame["index"], "source": str(source),
                                    "exported_image": f"frames/{source.name}"})
            if len(rows) != run["end"] - run["start"] + 1:
                raise ValueError("Non-contiguous export")
            annotation = folder / "annot" / f"{folder_name}.json"
            atomic_json(annotation, rows)
            entry = {"clip_id": folder_name, "source_video": run["video"],
                     "source_directory": run["directory"], "first_frame": run["start"],
                     "last_frame": run["end"], "frame_count": len(rows),
                     "review_blocks": [c["id"] for c in run["clips"]],
                     "annotation": f"{folder_name}/annot/{folder_name}.json",
                     "frames_directory": f"{folder_name}/frames",
                     "fps": None, "frames": mapping}
            atomic_json(folder / "manifest.json", entry)
            manifest.append(entry)
        atomic_json(stage / "manifest.json", {"annotation_sha256": dataset_hash,
                    "clip_count": len(manifest), "frame_count": sum(e["frame_count"] for e in manifest),
                    "clips": manifest})
        atomic_json(stage / "review_decisions.json", decisions)
        stage.rename(target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"path": str(target), "clips": len(manifest),
            "frames": sum(e["frame_count"] for e in manifest)}
