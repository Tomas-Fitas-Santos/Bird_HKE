"""Recalculate the complete five-video benchmark from saved poses, not inference.

Preserve prior metric files and summaries in a timestamped backup. Validate
the entire matrix before changing anything. Update only normalized jitter
(and its explicit epsilon metadata), then regenerate comparison reports.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"Bird_HKE"))

from model_paths import MODEL_FOLDERS, SCENARIOS
from tools.metrics import _temporal_metrics, NORMALIZED_JITTER_EPSILON_PX
from run_all import (_SUMMARY_KEYS, _get_output_dir_from_yaml, _collect_run_results,
                     _write_average_table, _write_hypothesis_os_vs_cs,
                     _write_hypothesis_fd_hrnet)

EPSILONS = (1e-6, .1, .5, 1., 2., 5.)
PHASES = ("initial", "final")
REPORTS = ("run_results_summary.csv", "run_results_average.csv",
           "hypothesis_OS_vs_CS.csv", "hypothesis_FD_HRNet.csv",
           "comparison_metrics.csv", "comparison_averages.csv", "index.html",
           "jitter_recalculation_manifest.json", "jitter_epsilon_sensitivity.csv")


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path, text):
    temp=path.with_name(path.name+".recalc.tmp")
    temp.write_text(text,encoding="utf-8")
    temp.replace(path)


def atomic_csv(path, rows, columns):
    temp=path.with_name(path.name+".recalc.tmp")
    with temp.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def metric_value(text, key):
    lines=[line.partition(":")[2].strip() for line in text.splitlines()
           if line.partition(":")[0].strip()==key and ":" in line]
    if len(lines)!=1:
        raise ValueError(f"Expected one metric {key}, found {len(lines)}")
    return float(lines[0])


def replace_jitter(text, value):
    metric_value(text,"normalized_jitter")
    out=[]
    for line in text.splitlines():
        key=line.partition(":")[0].strip()
        if key=="normalized_jitter":
            out.append(f"normalized_jitter: {value:.10g}")
            out.append(f"normalized_jitter_epsilon_px: {NORMALIZED_JITTER_EPSILON_PX:.10g}")
        elif key!="normalized_jitter_epsilon_px":
            out.append(line)
    return "\n".join(out)+"\n"


def finite_close(a,b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",required=True,type=Path)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    batch=args.batch.resolve()
    run=json.loads((batch/"run_config.json").read_text())
    manifest=json.loads((batch/"video_manifest.json").read_text())
    configs=run["configs"]
    videos=run["videos"]
    if len(configs)!=27 or len(videos)!=5 or len(manifest)!=5:
        raise ValueError("Expected the complete 27-checkpoint, five-video batch")
    vid_manifest={m["alias"]:m for m in manifest}
    with (batch/"run_results_summary.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    keys={(Path(c).stem,Path(v["video"]).stem) for c,v in itertools.product(configs,videos)}
    by_key={(r["config"],r["video"]):r for r in rows}
    if len(keys)!=135 or len(rows)!=135 or set(by_key)!=keys or any("[FAILED]" in r["flags"] for r in rows):
        raise ValueError(f"Benchmark not complete: {len(rows)} rows; missing {sorted(keys-set(by_key))}")
    if NORMALIZED_JITTER_EPSILON_PX!=1.0:
        raise ValueError("Unexpected jitter epsilon")
    for video in videos:
        m=vid_manifest[video["video"]]
        if sha(video["video"])!=m["sha256"] or sha(video["gt"])!=m["ground_truth_sha256"]:
            raise ValueError(f"Video or ground truth changed: {video}")
    expected={(folder,s,f"seed_2026") for folder in MODEL_FOLDERS.values() for s in SCENARIOS}
    found=set()
    pending=[]
    sensitivity=[]
    provenance=[]
    updated=[]
    for c in configs:
        folder=Path(_get_output_dir_from_yaml(c)).resolve()
        relative=folder.relative_to(batch/"results")
        model="/".join(relative.parts[:-2])
        scenario,seed=relative.parts[-2:]
        found.add((model,scenario,seed))
        for v in videos:
            video=Path(v["video"]).stem
            m=vid_manifest[v["video"]]
            source=folder/video/"pose_coordinates.npz"
            row=dict(by_key[(Path(c).stem,video)])
            if set(row)-set(_SUMMARY_KEYS):
                raise ValueError(f"Unknown summary columns: {set(row)-set(_SUMMARY_KEYS)}")
            # Populate fields absent from historical CSV schema without altering
            # any non-jitter values already registered in the summary.
            recovered=_collect_run_results(c,v,run.get("flags",[]))
            for key in _SUMMARY_KEYS:
                if key not in row:
                    row[key]=recovered[key]
            with np.load(source,allow_pickle=False) as data:
                fps=float(data["fps"])
                if not math.isclose(fps,m["fps"],rel_tol=1e-6,abs_tol=1e-6):
                    raise ValueError(f"FPS mismatch: {source}")
                digest=sha(source)
                for phase in PHASES:
                    p=np.asarray(data[phase],dtype=float)
                    if p.shape!=(m["frames"],4,2):
                        raise ValueError(f"Shape mismatch: {source}/{phase}")
                    path=source.parent/phase/"evaluation_metrics.txt"
                    text=path.read_text(encoding="utf-8")
                    if not math.isfinite(metric_value(text,"PCK@0.05_mean")):
                        raise ValueError(f"Missing spatial score: {path}")
                    variants={e:_temporal_metrics(p,None,1/fps,jitter_epsilon=e) for e in EPSILONS}
                    old=variants[1e-6]["normalized_jitter"]
                    new=variants[1.]["normalized_jitter"]
                    before=metric_value(text,"normalized_jitter")
                    if not (finite_close(before,old) or finite_close(before,new)):
                        raise ValueError(f"Saved jitter inconsistent with coordinates: {path}: {before} vs {old}/{new}")
                    if not finite_close(metric_value(text,"prediction_coverage"),variants[1.]["prediction_coverage"]):
                        raise ValueError(f"Coverage mismatch: {path}")
                    if metric_value(text,"jitter_samples")!=variants[1.]["jitter_samples"]:
                        raise ValueError(f"Jitter sample count mismatch: {path}")
                    prior_summary=float(row[phase+"_normalized_jitter"])
                    if not (finite_close(prior_summary,old) or finite_close(prior_summary,new)):
                        raise ValueError(f"Summary jitter inconsistent: {path}")
                    pending.append((path,replace_jitter(text,new)))
                    row[phase+"_normalized_jitter"]=f"{new:.10g}"
                    for eps,result in variants.items():
                        sensitivity.append({"model":model,"scenario":scenario,"seed":seed,
                            "video":video,"phase":phase,"epsilon_px":eps,
                            "normalized_jitter":result["normalized_jitter"],
                            "jitter_samples":result["jitter_samples"],
                            "prediction_coverage":result["prediction_coverage"]})
                    provenance.append({"config":Path(c).stem,"video":video,"phase":phase,
                        "coordinates":str(source.relative_to(batch)),"coordinates_sha256":digest,
                        "previous_jitter":before,"legacy_epsilon_1e-6_jitter":old,"epsilon_1_jitter":new,
                        "jitter_samples":variants[1.]["jitter_samples"],
                        "metric_file":str(path.relative_to(batch))})
            updated.append(row)
        print(f"PASS {Path(c).stem} | five videos, both phases",flush=True)
    if found!=expected or len(pending)!=270:
        raise ValueError("Wrong model/scenario matrix")
    print("VERIFIED 135/135 runs; 270 raw/filtered metric records",flush=True)
    if args.check_only:
        return
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup=batch/"metric_backups"/stamp
    backup.mkdir(parents=True,exist_ok=False)
    for path in [p for p,_ in pending]+[batch/name for name in REPORTS]:
        if path.is_file():
            dest=backup/path.relative_to(batch)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dest)
    print(f"Original metrics and reports backed up: {backup}",flush=True)
    try:
        for path,text in pending:
            atomic_text(path,text)
        atomic_csv(batch/"run_results_summary.csv",updated,_SUMMARY_KEYS)
        _write_average_table(updated,batch/"run_results_average.csv")
        _write_hypothesis_os_vs_cs(updated,batch/"hypothesis_OS_vs_CS.csv")
        _write_hypothesis_fd_hrnet(updated,batch/"hypothesis_FD_HRNet.csv")
        atomic_csv(batch/"jitter_epsilon_sensitivity.csv",sensitivity,list(sensitivity[0]))
        atomic_text(batch/"jitter_recalculation_manifest.json",json.dumps({
            "epsilon_px":1.0,"legacy_epsilon_px":1e-6,
            "formula":"norm(p[t+1]-2*p[t]+p[t-1])/(norm(p[t+1]-p[t-1])/2+epsilon)",
            "ground_truth_independent":True,"validity":"finite nonnegative predicted coordinates in three consecutive frames",
            "model_video_runs":135,"phase_records":270,
            "aggregation":"equal-video-weight means; dashboard uses common available videos per metric",
            "backup":str(backup.relative_to(batch)),"records":provenance
        },indent=2,allow_nan=False)+"\n")
        subprocess.run([sys.executable,str(ROOT/"Bird_HKE/tools/build_video_dashboard.py"),
                        "--batch",str(batch)],cwd=ROOT,check=True)
        for name in REPORTS:
            if not (batch/name).is_file() or not (batch/name).stat().st_size:
                raise ValueError(f"Missing report: {name}")
        with (batch/"comparison_metrics.csv").open(encoding="utf-8-sig",newline="") as stream:
            comparison=list(csv.DictReader(stream))
        if len(comparison)!=270 or any(r["status"]!="completed" for r in comparison):
            raise ValueError("Dashboard result matrix incomplete")
        # Small portable evidence bundle: tables, provenance, all original metric
        # files after the update, and the saved trajectories for further analysis.
        archive=batch/"final_evaluation_epsilon_1.zip"
        temporary=archive.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in REPORTS:
                if name!="index.html":
                    z.write(batch/name,name)
            for name in ("run_config.json","video_manifest.json","checkpoint_manifest.json","historical_detection_replay.json"):
                if (batch/name).is_file():
                    z.write(batch/name,name)
            for path,_ in pending:
                z.write(path,path.relative_to(batch).as_posix())
            for name in sorted({p["coordinates"] for p in provenance}):
                z.write(batch/name,name)
            for v in videos:
                p=Path(v["gt"])
                z.write(p,"ground_truth/"+p.name)
        temporary.replace(archive)
    except BaseException:
        # Restore the prior snapshot if report generation fails.
        for path in [p for p,_ in pending]+[batch/name for name in REPORTS]:
            saved=backup/path.relative_to(batch)
            if saved.is_file():
                shutil.copy2(saved,path)
            elif path.exists():
                path.unlink()
        raise
    print(f"DONE: 135/135 runs, 270 phases, epsilon=1 px; no inference repeated\n{archive}",flush=True)


if __name__=="__main__":
    main()
