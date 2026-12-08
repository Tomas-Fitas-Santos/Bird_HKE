#!/usr/bin/env python3
"""Inventory both CERENA clusters and evaluate newly completed structured models.

Run from the local WSL checkout, with the original benchmark and SSH access.
Default is read-only inventory. --apply downloads and evaluates completed runs.
No training or remote files are modified. Existing weights are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model_paths import STRUCTURED_CONFIG_STEMS, run_relative, run_directory

CLUSTERS = (
    ("cluster1", "tomas.santos@cerena-cluster1", "Bird_HKE"),
    ("cluster2", "tomas.santos@cmrp.ist.utl.pt@cerena-cluster2", "pose_estimation_clean/Bird_HKE"),
)
SCENARIO_ORDER = {"FD": 0, "CS": 1, "OS": 2}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def key_for(stem):
    return f"{STRUCTURED_CONFIG_STEMS[stem]}/{stem.rsplit('_', 1)[1]}/seed_2026"


def registry(batch):
    path = batch / "additional_dashboard_runs.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def inventory(host, repo, options):
    lines = ["set -euo pipefail", 'cd "$HOME"/' + shlex.quote(repo),
             'root="${BIRD_HKE_TRAINED_MODELS_ROOT:-Bird_HKE/trained_models}"',
             'root="$(realpath -m "$root")"']
    for stem, model in STRUCTURED_CONFIG_STEMS.items():
        relative = run_relative(model, stem.rsplit("_", 1)[1]).as_posix()
        lines += [
            'd="$root"/' + shlex.quote(relative),
            'if [ -s "$d/final_model.pth" ] && [ -s "$d/model_best.pth" ]; then',
            '  digest="$(sha256sum "$d/model_best.pth")"; digest="${digest%% *}"',
            '  printf "BIRD_STATUS\\t%s\\tcomplete\\t%s\\t%s\\n" ' + shlex.quote(stem) + ' "$digest" "$d/model_best.pth"',
            'elif [ -s "$d/final_model.pth" ]; then',
            '  printf "BIRD_STATUS\\t%s\\tincomplete_artifacts\\t-\\t-\\n" ' + shlex.quote(stem),
            'elif [ -d "$d" ]; then',
            '  printf "BIRD_STATUS\\t%s\\tno_final_checkpoint\\t-\\t-\\n" ' + shlex.quote(stem),
            'else',
            '  printf "BIRD_STATUS\\t%s\\tnot_found\\t-\\t-\\n" ' + shlex.quote(stem),
            'fi',
        ]
    result = subprocess.run(["ssh", *options, host, "bash -s"], input="\n".join(lines)+"\n",
                            text=True, stdout=subprocess.PIPE, check=True)
    records = {}
    for line in result.stdout.splitlines():
        if line.startswith("BIRD_STATUS\t"):
            _, stem, status, digest, path = line.split("\t")
            if stem in records:
                raise RuntimeError(f"Duplicate status {stem} on {host}")
            records[stem] = (status, digest, path)
    if set(records) != set(STRUCTURED_CONFIG_STEMS):
        raise RuntimeError(f"Incomplete inventory from {host}")
    return records


def registered_complete(entry, names, batch, stem):
    if not entry or set(entry.get("completed_videos", [])) != names:
        return False
    model = STRUCTURED_CONFIG_STEMS[stem]
    scenario = stem.rsplit("_", 1)[1]
    root = batch / "results" / run_relative(model, scenario)
    for name in names:
        folder = root / name
        for rel in ("supplemental_receipt.json", "pose_coordinates.npz",
                    "initial/evaluation_metrics.txt", "final/evaluation_metrics.txt",
                    "initial/head_pose_estimation.mp4", "final/head_pose_estimation.mp4"):
            path = folder / rel
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Registered result is missing {path}; inspect before continuing")
        receipt = json.loads((folder / "supplemental_receipt.json").read_text())
        if receipt.get("checkpoint_sha256") != entry["checkpoint_sha256"]:
            raise RuntimeError(f"Receipt/checkpoint mismatch: {folder}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--browser-video", action="store_true")
    args = parser.parse_args()
    batch = args.batch.resolve()
    run = json.loads((batch / "run_config.json").read_text(encoding="utf-8"))
    names = {Path(v["video"]).stem for v in run["videos"]}
    entries = registry(batch)
    with tempfile.TemporaryDirectory(prefix="birdhke_ssh_") as temp:
        options = ["-o", "ControlMaster=auto", "-o", "ControlPersist=120",
                   "-o", f"ControlPath={temp}/%C"]
        sources = {}
        try:
            for label, host, repo in CLUSTERS:
                print(f"Checking {label} ({host})...", flush=True)
                sources[label] = inventory(host, repo, options)
            jobs = []
            for stem in sorted(STRUCTURED_CONFIG_STEMS, key=lambda x: (SCENARIO_ORDER[x.rsplit("_", 1)[1]], x)):
                entry = entries.get(key_for(stem))
                done = registered_complete(entry, names, batch, stem)
                candidates = [(label, host, *sources[label][stem][1:]) for label, host, _ in CLUSTERS
                              if sources[label][stem][0] == "complete"]
                if len({c[2] for c in candidates}) > 1:
                    raise RuntimeError(f"Conflicting completed checkpoints for {stem} on both clusters")
                if entry and candidates and entry["checkpoint_sha256"] != candidates[0][2]:
                    raise RuntimeError(f"Remote checkpoint differs from registered evaluation: {stem}")
                statuses = " | ".join(f"{label}={sources[label][stem][0]}" for label, _, _ in CLUSTERS)
                if done:
                    action = "ALREADY EVALUATED"
                elif candidates:
                    action = "READY TO EVALUATE"
                    jobs.append((stem, candidates[0]))
                else:
                    action = "NOT READY"
                print(f"{stem:12s} {statuses} | {action}", flush=True)
            print(f"New model/scenario runs: {len(jobs)}; up to {len(jobs)*len(names)} new video evaluations", flush=True)
            if not args.apply:
                print("Inventory only; no download or evaluation performed.", flush=True)
                return
            # Verify/copy every selected checkpoint before starting any GPU work.
            ready = []
            for stem, (label, host, digest, remote) in jobs:
                variant, scenario = stem.rsplit("_", 1)
                model = STRUCTURED_CONFIG_STEMS[stem]
                entry = entries.get(key_for(stem))
                target = Path(entry["checkpoint"]).resolve() if entry else run_directory(model, scenario) / "model_best.pth"
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if sha256(target) != digest:
                        raise RuntimeError(f"Local checkpoint differs; refusing overwrite: {target}")
                    print(f"REUSE {target}", flush=True)
                else:
                    temporary = target.with_name(target.name + ".download")
                    if temporary.exists():
                        raise RuntimeError(f"Interrupted download exists; inspect/remove it first: {temporary}")
                    print(f"DOWNLOAD {stem} from {label}", flush=True)
                    subprocess.run(["scp", *options, f"{host}:{remote}", str(temporary)], check=True)
                    if sha256(temporary) != digest:
                        raise RuntimeError(f"Downloaded checkpoint hash mismatch: {temporary}")
                    # Exclusive create via hard link is not guaranteed on every
                    # external drive; the second existence check avoids ordinary collisions.
                    if target.exists():
                        raise RuntimeError(f"Destination appeared during download: {target}")
                    temporary.rename(target)
                ready.append((variant, scenario, target))
        finally:
            for _, host, _ in CLUSTERS:
                subprocess.run(["ssh", *options, "-O", "exit", host], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, check=False)
    for variant, scenario, target in ready:
        subprocess.run([sys.executable, "-u", str(ROOT / "Bird_HKE/tools/add_structured_video_results.py"),
                        "--batch", str(batch), "--variant", variant, "--scenario", scenario,
                        "--weights", str(target), "--no-dashboard"], cwd=ROOT, check=True)
    cmd = [sys.executable, str(ROOT / "Bird_HKE/tools/build_video_dashboard.py"), "--batch", str(batch)]
    if args.browser_video:
        if shutil.which("ffmpeg"):
            cmd.append("--browser-video")
        else:
            print("FFmpeg not available: rebuilding dashboard with original MP4 files", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
