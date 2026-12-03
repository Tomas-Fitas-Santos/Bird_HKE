"""Complete the original five-video benchmark without rerunning its 115 successes.

Preflight the four remaining checkpoints, preserve the existing batch and
append only verified results. Run from repository root in the unified environment.
"""
from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"Bird_HKE"))
from model_paths import run_directory, run_relative, trained_models_root
from tools.prepare_video_evaluation import sha256, ConfigLoader
from tools.external_video_inference import build_external_model, predict_external_pose
from tools.rtmpose_video import load_rtmpose_state
from lib.config.default import _C, update_config
from models import get_pose_net
from run_all import (_collect_run_results, _SUMMARY_KEYS, _get_output_dir_from_yaml,
                     _write_average_table, _write_hypothesis_os_vs_cs, _write_hypothesis_fd_hrnet)

MISSING = [("hr-mambavision","FD","hr_mamba_vision_FD")] + [
    ("rtmpose-m",s,f"rtmpose_m_{s}") for s in ("OS","CS","FD")]


def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=_SUMMARY_KEYS,extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def validate_row(row,cfg,vid):
    import math
    folder=Path(_get_output_dir_from_yaml(cfg))/Path(vid["video"]).stem
    for phase in ("initial","final"):
        if not math.isfinite(float(row.get(phase+"_PCK@0.05_mean",""))):
            raise ValueError(f"Missing/nonfinite {phase} metric: {folder}")
        for name in ("evaluation_metrics.txt","head_pose_estimation.mp4"):
            p=folder/phase/name
            if not p.is_file() or not p.stat().st_size:
                raise ValueError(f"Missing output {p}")
    p=folder/"pose_coordinates.npz"
    if not p.is_file() or not p.stat().st_size:
        raise ValueError(f"Missing coordinates {p}")


def migrate_row(row, cfg, vid, flags):
    """Populate only absent columns; retain all previously registered values."""
    unknown = set(row) - set(_SUMMARY_KEYS)
    if unknown:
        raise ValueError(f"Unknown existing summary columns: {unknown}")
    missing = set(_SUMMARY_KEYS) - set(row)
    if missing:
        recovered = _collect_run_results(cfg, vid, flags)
        for name in missing:
            row[name] = recovered[name]
    return row


def verified_output_row(cfg, vid, flags, cache, digest, manifest):
    """Check artifacts and frozen boxes before accepting a completed output."""
    from tools.detection_cache import load_frozen_cache
    import math
    folder = Path(_get_output_dir_from_yaml(cfg))/Path(vid["video"]).stem
    row = _collect_run_results(cfg, vid, flags)
    validate_row(row, cfg, vid)
    for name in ("initial_prediction_coverage", "final_prediction_coverage",
                 "initial_PCK@0.01_mean", "final_PCK@0.01_mean"):
        if not math.isfinite(float(row[name])):
            raise ValueError(f"Missing metric {name}: {folder}")
    boxes = load_frozen_cache(cache, vid["video"], digest, manifest["frames"], manifest["fps"])
    expected = np.asarray([np.asarray(b[0], dtype=np.float64).reshape(2, 2)
                           if b else [[-1., -1.], [-1., -1.]] for b in boxes])
    with np.load(folder/"pose_coordinates.npz", allow_pickle=False) as data:
        if not np.array_equal(data["bboxes"], expected):
            raise ValueError(f"Frozen boxes differ: {folder}")
        if not np.isclose(float(data["fps"]), manifest["fps"], rtol=1e-6, atol=1e-6):
            raise ValueError(f"FPS differs: {folder}")
        for phase in ("initial", "final"):
            if data[phase].shape != (manifest["frames"], 4, 2):
                raise ValueError(f"Pose shape differs: {folder}/{phase}")
    for phase in ("initial", "final"):
        cap = cv2.VideoCapture(str(folder/phase/"head_pose_estimation.mp4"))
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != manifest["frames"]:
                raise ValueError(f"Video frame count differs: {folder}/{phase}")
            if not cap.read()[0]:
                raise ValueError(f"Unreadable video: {folder}/{phase}")
        finally:
            cap.release()
    return row


def receipt_identity(cfg, vid, flags, digest, filter_type, record):
    return {"config_sha256": sha256(cfg), "video_sha256": sha256(vid["video"]),
            "gt_sha256": sha256(vid["gt"]), "detection_sha256": digest,
            "checkpoint_sha256": record["original_sha256"], "flags": flags,
            "filter_type": filter_type, "bbox_expand": vid.get("bbox_expand", 1.0)}


def logged_completion(log, key, out, record):
    """Explicit legacy recovery: require the last matching run to finish."""
    if not log.is_file():
        return False
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    start = [i for i, line in enumerate(lines) if line.strip() == f"RUN {key}"]
    if not start:
        return False
    block = []
    for line in lines[start[-1]+1:]:
        if line.startswith("RUN "):
            break
        block.append(line.strip())
    return (f"Pipeline complete! Results saved to: {out}" in block
            and f"Loading model from {record['inference_checkpoint']}" in block
            and "Replaying explicitly verified historical detection cache" in block)


def prepare_one(batch,model,scenario,stem,detector,frame):
    folder=run_directory(model,scenario)
    native=model=="hr-mambavision"
    best=folder/"model_best.pth" if native else folder/"best_birdgaze_PCK_epoch_100.pth"
    final=folder/"final_model.pth" if native else folder/"epoch_100.pth"
    for path in (best,final):
        if not path.is_file() or path.stat().st_size==0:
            raise FileNotFoundError(path)
    output=batch/"results"/run_relative(model,scenario)
    destination=batch/"configs"/f"{stem}.yaml"
    if native:
        saved=folder/"resolved_config.yaml"
        source=next((ROOT/"Bird_HKE/experiments").glob(f"*/{stem}.yaml"))
        data=yaml.load(source.read_text(),Loader=ConfigLoader)
        trained=yaml.load(saved.read_text(),Loader=ConfigLoader)
        data["MODEL"]=trained["MODEL"]
        data.setdefault("UNCERTAINTY",{}).update(trained.get("UNCERTAINTY",{}))
        data["UNCERTAINTY"]["CALIBRATION_FILE"]=""
    else:
        saved=folder/"birdgaze_training_recipe.json"
        recipe=json.loads(saved.read_text())
        data={"REPRODUCIBILITY":{"SEED":2026},
              "MODEL":{"NAME":model,"IMAGE_SIZE":[256,256],"HEATMAP_SIZE":[64,64],"NUM_JOINTS":4,
                       "INIT_WEIGHTS":False,"PRETRAINED":""},
              "UNCERTAINTY":{"ENABLED":False,"CALIBRATION_FILE":""},
              "TEST":{"POST_PROCESS":True,"FLIP_TEST":True}}
    data["GPUS"]=[0]
    data["TEST"].update(POSE_MODEL_FILE=str(best),DETECT_MODEL_FILE=str(detector),OUTPUT_DIR=str(output))
    data["OUTPUT_DIR"]=str(output)
    if destination.exists():
        if yaml.safe_load(destination.read_text()) != data:
            raise ValueError(f"Existing config differs: {destination}")
    else:
        destination.write_text(yaml.safe_dump(data,sort_keys=False))
    cfg=_C.clone()
    update_config(cfg,SimpleNamespace(cfg=str(destination),opts=[],modelDir="",logDir=""))
    instance=get_pose_net(cfg,is_train=False) if native else build_external_model(model)
    state=torch.load(best,map_location="cpu",weights_only=True) if native else load_rtmpose_state(best)
    instance.load_state_dict(state,strict=True)
    del state
    instance=instance.cuda().eval()
    with torch.inference_mode():
        if native:
            w,h=cfg.MODEL.IMAGE_SIZE
            result=instance(torch.zeros(1,3,h,w,device="cuda"))
            maps=result["location_logits"] if isinstance(result,dict) else result
            assert maps.ndim==4 and maps.shape[1]==4 and torch.isfinite(maps).all()
        else:
            h,w=frame.shape[:2]
            coords,scores=predict_external_pose(model,instance,frame,[w*.1,h*.1,w*.9,h*.9],"cuda")
            assert coords.shape==(1,4,2) and scores.shape==(1,4,1)
    torch.cuda.synchronize()
    del instance
    gc.collect()
    torch.cuda.empty_cache()
    print(f"PASS strict checkpoint + GPU: {model} {scenario}",flush=True)
    return str(destination),{"model":model,"scenario":scenario,"seed":2026,
         "training_config":str(saved),"training_config_sha256":sha256(saved),
         "original_checkpoint":str(best),"original_sha256":sha256(best),
         "inference_checkpoint":str(best),"changes":[],
         "uncertainty":bool(cfg.UNCERTAINTY.ENABLED),
         **({} if native else {"validation_output":"EMA state_dict; native flip-test SimCC decoder",
             "preprocessing":"detector_source_crop_mmpose_RGB_1.25_padding"})}


def verify_historical_detections(batch, prior, videos, vm, current_config):
    """Prove that the frozen boxes equal those consumed by all 115 old runs."""
    from tools.detection_cache import load_frozen_cache, detector_settings, identity
    cfg = _C.clone()
    update_config(cfg, SimpleNamespace(cfg=current_config, opts=[], modelDir="", logDir=""))
    current = detector_settings(cfg)
    verified = {}
    audit = []
    for v in videos:
        name = Path(v["video"]).stem
        path = batch/"shared_detections"/name/"detections.json"
        m = next(x for x in vm if x["alias"] == v["video"])
        digest = sha256(path)
        boxes = load_frozen_cache(path, v["video"], digest, m["frames"], m["fps"])
        expected = np.asarray([np.asarray(b[0], dtype=np.float64).reshape(2,2)
                               if b else [[-1.,-1.],[-1.,-1.]] for b in boxes], dtype=np.float64)
        for config in prior:
            saved = Path(_get_output_dir_from_yaml(config))/name/"pose_coordinates.npz"
            with np.load(saved, allow_pickle=False) as result:
                if not np.array_equal(result["bboxes"], expected):
                    raise ValueError(f"Historical detection boxes differ: {saved}")
                if not np.isclose(float(result["fps"]), m["fps"], rtol=1e-6, atol=1e-6):
                    raise ValueError(f"Historical FPS differs: {saved}")
        original = json.loads(path.read_text(encoding="utf-8"))["identity"]
        if sha256(path) != digest:
            raise ValueError(f"Detection cache changed during audit: {path}")
        differences = {k: {"original":original["detector"].get(k),"current":current.get(k)}
                       for k in sorted(set(original["detector"]) | set(current))
                       if original["detector"].get(k) != current.get(k)}
        verified[name] = digest
        audit.append({"video":name,"cache":str(path),"sha256":digest,
                      "historical_identity":original,"current_identity":identity(v["video"],current),
                      "detector_identity_differences":differences,
                      "matched_previous_runs":len(prior),"frame_count":m["frames"],"fps":m["fps"]})
        print(f"PASS frozen cache: {name} | exact boxes match all {len(prior)} previous runs | "
              f"identity differences: {json.dumps(differences,sort_keys=True)}",flush=True)
    atomic_json(batch/"historical_detection_replay.json",{"mode":"frozen_original_detections",
                "verified_previous_runs":len(prior)*len(videos),"videos":audit})
    return verified


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",required=True,type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--recover-logged-run", action="store_true",
                        help="Recover the known completed HR-MambaVision FD ColumbaPalumbus run from its launcher log")
    args=parser.parse_args()
    batch=args.batch.resolve()
    run_path=batch/"run_config.json"
    manifest_path=batch/"checkpoint_manifest.json"
    summary_path=batch/"run_results_summary.csv"
    run=json.loads(run_path.read_text())
    records=json.loads(manifest_path.read_text())
    videos=run["videos"]
    vm=json.loads((batch/"video_manifest.json").read_text())
    if len(videos)!=5 or len(vm)!=5 or len(run["configs"]) not in (23,27):
        raise ValueError("Expected original 23/27-checkpoint five-video batch")
    for v in videos:
        m=next(x for x in vm if x["alias"]==v["video"])
        if sha256(v["video"])!=m["sha256"] or sha256(v["gt"])!=m["ground_truth_sha256"]:
            raise ValueError("Original video or GT changed")
        if not (batch/"shared_detections"/Path(v["video"]).stem/"detections.json").is_file():
            raise FileNotFoundError("Missing original shared detection cache")
    with summary_path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    keyed={(r["config"],r["video"]):r for r in rows}
    if len(keyed)!=len(rows):
        raise ValueError("Duplicate summary keys")
    added_stems={s for _,_,s in MISSING}
    prior=[c for c in run["configs"] if Path(c).stem not in added_stems]
    if len(prior)!=23:
        raise ValueError("Missing original checkpoint configs")
    for c,v in itertools.product(prior,videos):
        key=(Path(c).stem,Path(v["video"]).stem)
        r=keyed[key]
        if "[FAILED]" in r["flags"]:
            raise ValueError(f"Original benchmark includes failure: {key}")
        validate_row(r,c,v)
    backup=batch/"before_completion"
    backup.mkdir(exist_ok=True)
    for p in (run_path,manifest_path,summary_path):
        if not (backup/p.name).exists():
            shutil.copy2(p,backup/p.name)
    detector=trained_models_root()/"YOLOv8Bird.pt"
    cap=cv2.VideoCapture(videos[0]["video"])
    ok,frame=cap.read()
    cap.release()
    if not ok or not torch.cuda.is_available():
        raise RuntimeError("Video/CUDA unavailable")
    added=[]
    for model,scenario,stem in MISSING:
        config,record=prepare_one(batch,model,scenario,stem,detector,frame)
        added.append(config)
        old=[r for r in records if (r["model"],r["scenario"])==(model,scenario)]
        if old and old[0]["original_sha256"]!=record["original_sha256"]:
            raise ValueError("Checkpoint changed after prior preflight")
        records=[r for r in records if (r["model"],r["scenario"])!=(model,scenario)]+[record]
    frozen = verify_historical_detections(batch, prior, videos, vm, added[0])
    run["configs"]=prior+added
    atomic_json(manifest_path,records)
    atomic_json(run_path,run)
    if args.prepare_only:
        print("READY: all four missing checkpoints passed GPU preflight")
        return
    flags=run.get("flags",[])
    filter_type=run.get("filter_type","one_euro")
    config_by_stem={Path(c).stem:c for c in run["configs"]}
    video_by_stem={Path(v["video"]).stem:v for v in videos}
    for key,row in keyed.items():
        migrate_row(row, config_by_stem[key[0]], video_by_stem[key[1]], flags)
    atomic_csv(summary_path,list(keyed.values()))
    records_by_stem={stem:next(r for r in records if (r["model"],r["scenario"])==(model,scenario))
                     for model,scenario,stem in MISSING}
    for c,v in itertools.product(added,videos):
        key=(Path(c).stem,Path(v["video"]).stem)
        if key in keyed and "[FAILED]" not in keyed[key]["flags"]:
            validate_row(keyed[key],c,v)
            print(f"SKIP verified {key}",flush=True)
            continue
        out=Path(_get_output_dir_from_yaml(c))/key[1]
        record=records_by_stem[key[0]]
        cache=batch/"shared_detections"/key[1]/"detections.json"
        m=next(x for x in vm if x["alias"]==v["video"])
        identity=receipt_identity(c,v,flags,frozen[key[1]],filter_type,record)
        receipt=out/"completion_receipt.json"
        has_receipt=receipt.is_file() and json.loads(receipt.read_text())==identity
        legacy=(args.recover_logged_run and key==("hr_mamba_vision_FD","ColumbaPalumbus")
                and logged_completion(batch/"launcher_remaining_models.log",key,out,record))
        if has_receipt or legacy:
            row=verified_output_row(c,v,flags,cache,frozen[key[1]],m)
            atomic_json(receipt,identity)
            keyed[key]=row
            atomic_csv(summary_path,list(keyed.values()))
            print(f"RECOVERED {key} — {len(keyed)}/135 completed rows",flush=True)
            continue
        if out.exists():
            # Never mistake an interrupted output for a successful run.
            import time
            out.rename(out.with_name(out.name+f".incomplete_{time.time_ns()}"))
        cmd=[sys.executable,"Bird_HKE/main.py","--cfg",c,"--video",v["video"],
             "--gt",v["gt"],"--bbox-expand",str(v.get("bbox_expand",1.0)),
             "--filter_type",run.get("filter_type","one_euro"),*flags,
             "--detection-cache",str(batch/"shared_detections"/key[1]/"detections.json"),
             "--frozen-detection-sha256",frozen[key[1]]]
        print(f"RUN {key}",flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
        row=verified_output_row(c,v,flags,cache,frozen[key[1]],m)
        atomic_json(receipt,identity)
        keyed[key]=row
        atomic_csv(summary_path,list(keyed.values()))
        print(f"VERIFIED {len(keyed)}/135 completed rows",flush=True)
    expected={(Path(c).stem,Path(v["video"]).stem) for c,v in itertools.product(run["configs"],videos)}
    if set(keyed)!=expected or len(expected)!=135:
        raise ValueError("Incomplete or unexpected result keys")
    ordered=[keyed[(Path(c).stem,Path(v["video"]).stem)] for c,v in itertools.product(run["configs"],videos)]
    atomic_csv(summary_path,ordered)
    _write_average_table(ordered,batch/"run_results_average.csv")
    _write_hypothesis_os_vs_cs(ordered,batch/"hypothesis_OS_vs_CS.csv")
    _write_hypothesis_fd_hrnet(ordered,batch/"hypothesis_FD_HRNet.csv")
    print("DONE — 135/135 verified model-video runs (27 checkpoints × 5 videos)",flush=True)


if __name__=="__main__":
    main()
