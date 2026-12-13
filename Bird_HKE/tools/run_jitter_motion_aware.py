#!/usr/bin/env python3
"""Independent motion-aware jitter validation; preserves all previous results."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]


def figures(tables,out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    names=("raw_acceleration","nj","nj_jerk","nj_residual","temporal_adaptive",
           "temporal_adaptive_scale","geometry_similarity","image_motion","image_motion_relative")
    plt.rcParams.update({"font.size":9,"legend.fontsize":7,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
        fig.savefig(out/f"{name}.png",bbox_inches="tight",dpi=220)
        plt.close(fig)
    def plot(a,d,title,quantity="auc"):
        for name in names:
            z=d[d.metric==name].sort_values("sigma_px")
            if len(z):
                a.plot(z.sigma_px,z[quantity],marker="o",ms=3,label=name.replace("_"," "))
        a.set(title=title,xlabel="Nominal noise level (px)",ylabel="AUROC" if quantity=="auc" else "Common-centre coverage",ylim=(0,1.03))
        if quantity=="auc":
            a.axhline(.5,ls=":",color=".5")
    if "synthetic_discrimination" in tables:
        d=tables["synthetic_discrimination"]
        d=d[d.grouping=="source+noise_kind"]
        fig,ax=plt.subplots(2,2,figsize=(7.1,5.4),layout="constrained")
        for a,(source,scope,nk) in zip(ax.ravel(),[
                ("synthetic_3d","coordinate_common","iid"),("synthetic_3d","coordinate_common","shared_translation"),
                ("synthetic_render","image_common","iid"),("synthetic_render","image_common","shared_translation")]):
            plot(a,d[(d.source==source)&(d.scope==scope)&(d.noise_kind==nk)],f"{source.replace('_',' ')}: {nk}")
        ax[0,0].legend(ncol=2);ax[1,0].legend(ncol=2)
        save(fig,"synthetic_discrimination")
    if "real_discrimination" in tables:
        d=tables["real_discrimination"]
        d=d[d.grouping=="source+noise_kind"]
        fig,ax=plt.subplots(2,2,figsize=(7.1,5.4),layout="constrained")
        for a,(source,nk) in zip(ax.ravel(),[(r,k) for r in ("real_annotation","real_prediction") for k in ("iid","shared_translation")]):
            plot(a,d[(d.source==source)&(d.scope=="image_common")&(d.noise_kind==nk)],f"{source.replace('_',' ')}: {nk}")
        ax[0,0].legend(ncol=2)
        save(fig,"real_shared_image_support")
        fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
        for a,nk in zip(ax,("iid","shared_translation")):
            for scope in ("temporal_common","coordinate_common","image_temporal_common","image_common"):
                z=d[(d.source=="real_annotation")&(d.noise_kind==nk)&(d.metric=="nj")&(d.scope==scope)].sort_values("sigma_px")
                a.plot(z.sigma_px,z.centre_coverage,marker="o",ms=3,label=scope.replace("_"," "))
            a.set(title=nk,xlabel="Nominal noise level (px)",ylabel="Common-centre coverage",ylim=(0,1.03))
        ax[0].legend()
        save(fig,"real_coverage")
    if "real_correlations" in tables:
        d=tables["real_correlations"]
        d=d[(d.level=="macro_video")&(d.scope=="image_common")&(d.scenario=="FD")&(d.grouping=="speed_group")]
        fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
        groups=["very_slow","slow","normal","fast","very_fast"]
        for a,target in zip(ax,("reference_speed","reference_acceleration")):
            for name in names:
                z=d[(d.metric==name)&(d.target==target)].set_index("group").reindex(groups)
                if z.rho.notna().any():
                    a.plot(range(5),z.rho,marker="o",ms=3,label=name.replace("_"," "))
            a.axhline(0,ls=":",color=".5")
            a.set(xticks=range(5),xticklabels=["V. slow","Slow","Normal","Fast","V. fast"],
                title=target.replace("_"," "),ylabel="Macro-video Spearman rho",ylim=(-1.05,1.05))
        ax[0].legend(ncol=2)
        save(fig,"real_motion_confounding")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,default=ROOT/"Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000")
    parser.add_argument("--video-root",type=Path)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--mode",choices=("all","synthetic","real"),default="all")
    parser.add_argument("--allow-pending",action="store_true")
    parser.add_argument("--check-only",action="store_true",help="Verify all required files, hashes, detector scales and video decoding before running experiments")
    parser.add_argument("--seed",type=int,default=2028)
    parser.add_argument("--repetitions",type=int,default=30)
    parser.add_argument("--image-repetitions",type=int,default=12)
    parser.add_argument("--snippet-repetitions",type=int,default=12)
    parser.add_argument("--window",type=int,default=32)
    parser.add_argument("--bootstraps",type=int,default=2000)
    parser.add_argument("--flow-max-side",type=int,default=1280,help="0 = native resolution")
    parser.add_argument("--flow-preset",choices=("medium","fast"),default="medium")
    parser.add_argument("--opencv-threads",type=int,default=4)
    args=parser.parse_args()
    if min(args.repetitions,args.image_repetitions,args.snippet_repetitions,args.bootstraps,args.opencv_threads)<1 or args.window<20 or args.flow_max_side<0:
        parser.error("Invalid counts/window/flow size")
    import cv2
    import numpy as np
    import pandas as pd
    from tools.jitter_validation.motion_aware import describe,ALL
    from tools.jitter_validation.motion_aware_synthetic import synthetic_runs,MOTIONS,NOISE_KINDS
    from tools.jitter_validation.motion_aware_real import real_runs,real_correlations,video_auc_differences,file_hash
    from tools.jitter_validation.motion_aware_stats import aggregate_pairs,monotonic_pairs,cross_conditions
    cv2.setNumThreads(args.opencv_threads)
    if args.check_only:
        from tools.jitter_validation.candidate_real import load_batch
        from tools.jitter_validation.real import read_json
        from tools.jitter_validation.motion_aware_real import locate_video
        from tools.jitter_validation.image_motion import video_frames
        from tools.jitter_validation.motion_aware_synthetic import pose_motion
        from tools.jitter_validation.motion_aware import coordinate_scores
        g,_=pose_motion("compound",1.)
        coordinate_scores(g,30.,100.)
        cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        if args.mode in ("all","real"):
            batch=args.batch.resolve()
            refs,pred,cohort,scales,missing,provenance=load_batch(batch,args.allow_pending)
            for entry in read_json(batch/"video_manifest.json"):
                name=Path(entry["alias"]).stem
                path,digest=locate_video(entry,args.video_root)
                iterator=video_frames(path,refs[name][2])
                try:
                    first=next(iterator)
                finally:
                    iterator.close()
                print(f"PASS {name}: {len(refs[name][0])} frames, {refs[name][2]:g} FPS, "
                      f"{first.shape[1]}x{first.shape[0]}, detector scale {scales[name][0]:.2f}px, SHA-256 verified")
            print(f"PASS {len(pred)} raw prediction runs; pending: {missing}")
        print("PREFLIGHT COMPLETE: no outputs written.")
        return 0
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output=(args.output_dir or ROOT/"Bird_HKE/videos_experiments/jitter_motion_aware"/stamp).resolve()
    batch=args.batch.resolve()
    if output.is_relative_to(batch):
        parser.error("Output must be outside frozen video batch")
    output.mkdir(parents=True,exist_ok=False)
    csvdir=output/"csv";csvdir.mkdir()
    manifest=output/"manifest.json"
    flow=dict(max_side=args.flow_max_side,preset=args.flow_preset,
              fb_abs=1.,fb_rel=.05,min_texture=5.,photo_max=30.)
    metadata=dict(status="running",mode=args.mode,batch=str(batch),seed=args.seed,
        repetitions=args.repetitions,image_repetitions=args.image_repetitions,
        snippet_repetitions=args.snippet_repetitions,window=args.window,bootstraps=args.bootstraps,
        allow_pending=args.allow_pending,candidates=list(ALL),motions=list(MOTIONS),
        noise_kinds=list(NOISE_KINDS),definition=describe(),flow=flow,opencv_threads=args.opencv_threads,
        selection="Exploratory; no selection by model rankings. Report conditional discrimination with coverage.",
        started_utc=stamp,git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        source_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in
            [Path(__file__),*sorted((Path(__file__).parent/"jitter_validation").glob("*.py"))]},
        versions={p:importlib.metadata.version(p) for p in ("numpy","scipy","pandas","matplotlib")},
        opencv_version=cv2.__version__,tables={})
    def record():
        manifest.write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n")
    # Write each condition/video separately. Large tables are compressed
    # directly and not retained in RAM across all experiments.
    large={"synthetic_pairs","synthetic_native","real_pairs","real_native","real_centres",
           "cross_motion_discrimination","synthetic_monotonicity","real_monotonicity"}
    schemas={}
    def append(records):
        for name,frame in records.items():
            if frame.empty:
                continue
            path=csvdir/(name+(".csv.gz" if name in large else ".csv"))
            cols=list(frame.columns)
            if name in schemas:
                if set(cols)!=set(schemas[name]):
                    raise ValueError(f"CSV schema changed for {name}: {cols} vs {schemas[name]}")
                frame=frame[schemas[name]]
            else:
                schemas[name]=cols
            new=not path.exists()
            frame.to_csv(path,mode="a",header=new,index=False,compression="gzip" if name in large else None)
            meta=metadata["tables"].setdefault(name,dict(path=str(path.relative_to(output)),rows=0))
            meta["rows"]+=len(frame)
    def read(name):
        return pd.read_csv(output/metadata["tables"][name]["path"],low_memory=False)
    start=time.monotonic()
    record()
    try:
        print(f"Output: {output}",flush=True)
        if args.mode in ("all","synthetic"):
            for records in synthetic_runs(args.repetitions,args.image_repetitions,args.seed,flow,
                                          progress=lambda s:print(s,flush=True)):
                append(records);record()
        if args.mode in ("all","real"):
            for records in real_runs(batch,args.allow_pending,args.seed,args.window,args.snippet_repetitions,
                                     flow,args.video_root,progress=lambda s:print(s,flush=True)):
                append(records);record()
        print("Aggregating paired noise discrimination, coverage and motion confounding",flush=True)
        small={}
        if "synthetic_pairs" in metadata["tables"]:
            s=read("synthetic_pairs")
            agg=aggregate_pairs(s,[["source","noise_kind"],["source","motion","strength","appearance","noise_kind"]])
            small["synthetic_discrimination"]=agg
            append({"synthetic_discrimination":agg})
            mono=monotonic_pairs(s,["source","motion","strength","appearance","noise_kind","rep"])
            append({"synthetic_monotonicity":mono})
            del mono
            # Keep full cross-motion stress results for the three main
            # corruption families, across both coordinate and image scopes.
            for source,x in s[s.noise_kind.isin(["iid","ar1","shared_translation"])].groupby("source"):
                cross=cross_conditions(x,["motion","strength","appearance"])
                cross.insert(0,"source",source)
                append({"cross_motion_discrimination":cross})
                z=cross.groupby(["source","scope","metric","noise_kind","sigma_px"],as_index=False).agg(
                    mean_auc=("auc","mean"),worst_auc=("auc","min"),
                    n_defined=("auc","count"),n_total=("auc","size"),
                    fraction_below_half=("auc",lambda a:float((a.dropna()<.5).mean()) if a.notna().any() else np.nan))
                append({"cross_motion_summary":z})
            del s
        if "real_pairs" in metadata["tables"]:
            s=read("real_pairs")
            agg=aggregate_pairs(s,[["source","noise_kind"],["source","noise_kind","video"]])
            small["real_discrimination"]=agg
            append({"real_discrimination":agg,"real_auc_video_differences":video_auc_differences(agg,args.seed,args.bootstraps),
                    "real_monotonicity":monotonic_pairs(s,["source","video","snippet","noise_kind","rep"])})
            del s
        if "real_centres" in metadata["tables"]:
            c=real_correlations(read("real_centres"),args.seed,args.bootstraps)
            small["real_correlations"]=c;append({"real_correlations":c})
            v=read("real_model_summary")
            v=v[v.joint==-1]
            # Do not silently average across different available video sets;
            # explicit counts allow identification of incomplete scope coverage.
            summary=v.groupby(["model","scenario","scope","metric"],as_index=False).agg(
                mean=("value","mean"),n_videos=("value","count"),
                n_centres=("n_centres","sum"),n_eligible=("n_eligible","sum"))
            append({"real_model_equal_video_means":summary})
        figures(small,output/"figures")
        for name,frame in small.items():
            if "discrimination" not in name:
                continue
            grouping="source+noise_kind"
            d=frame[(frame.grouping==grouping)&(frame.noise_kind=="iid")]
            for (source,scope),z in d.groupby(["source","scope"]):
                if scope not in ("coordinate_common","image_common"):
                    continue
                print(f"\n{source} / {scope}: Gaussian AUROC (conditional on reported coverage)",flush=True)
                print(z.pivot(index="metric",columns="sigma_px",values="auc").round(3).to_string())
        for info in metadata["tables"].values():
            info["sha256"]=file_hash(output/info["path"])
        metadata.update(status="complete",elapsed_seconds=time.monotonic()-start)
        record()
        print(f"MOTION-AWARE VALIDATION COMPLETE: {output}",flush=True)
    except Exception as exc:
        metadata.update(status="failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.monotonic()-start)
        record()
        raise
    return 0


if __name__=="__main__":
    raise SystemExit(main())
