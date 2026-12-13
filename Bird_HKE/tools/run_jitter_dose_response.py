#!/usr/bin/env python3
"""Paired jitter dose-response validation. CPU only; no optical flow or inference."""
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


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def real_cases(refs,pred,cohort,scales,window):
    import numpy as np
    from tools.jitter_validation.dose_metrics import common_valid
    # Full-video dose response uses every FD architecture. Also retain
    # short non-overlapping windows, where random cancellation is less
    # likely to average out. No architecture chosen by its ranking.
    for video,(g,gv,fps) in refs.items():
        L=scales[video][0]
        sources=[("real_annotation","reference",np.where(gv[...,None],g,np.nan))]
        sources += [("real_prediction",m,np.where(pred[("FD",m,video)][1][...,None],
                           pred[("FD",m,video)][0],np.nan)) for m in cohort.get("FD",[])]
        for source,model,p in sources:
            for family,starts,n in (("full_video",[0],len(p)),
                                  ("snippet",range(0,len(p)-window+1,window),window)):
                for start in starts:
                    x=p[start:start+n]
                    if len(x)<7 or not common_valid(np.isfinite(x).all(axis=-1)).any():
                        continue
                    yield dict(source=source,family=family,video=video,model=model,
                        motion="observed",speed=-1.,duration_ms=-1.,phase=0.,
                        trajectory_seed=0,fps=float(fps),L=L,start_frame=start),x


def model_scores(refs,pred,cohort,scales):
    import pandas as pd
    import numpy as np
    from tools.jitter_validation.dose_metrics import METRICS,common_valid,local_costs,aggregate
    rows=[]
    for scenario,models in cohort.items():
        for video,(g,gv,fps) in refs.items():
            shared=np.logical_and.reduce([pred[(scenario,m,video)][1] for m in models])
            common=common_valid(shared)
            for m in models:
                p,pv=pred[(scenario,m,video)]
                p=np.where(pv[...,None],p,np.nan)
                costs=local_costs(p,fps,scales[video][0])
                for scope,mask in (("native",common_valid(pv)),
                                   ("common_prediction",common),
                                   ("common_reference",common&common_valid(gv))):
                    for joint in (-1,0,1,2,3):
                        jm=mask if joint==-1 else mask&(np.arange(4)[None,:]==joint)
                        n=int(jm.sum())
                        score=aggregate(costs,jm,axes=(0,1))
                        rows.extend(dict(model=m,scenario=scenario,video=video,scope=scope,
                            joint=joint,n_centres=n,metric=k,value=float(v)) for k,v in score.items())
    df=pd.DataFrame(rows)
    # Equal weight per source video, never a frame-weighted pool.
    summary=df[df.joint==-1].groupby(["model","scenario","scope","metric"],as_index=False).agg(
        mean=("value","mean"),n_videos=("value","count"),n_centres=("n_centres","sum"))
    return df,summary


def acquisition():
    import numpy as np
    import pandas as pd
    from tools.jitter_validation.dose_experiments import biological_motion
    from tools.jitter_validation.dose_metrics import local_costs,aggregate,LEVELS
    from tools.jitter_validation.candidate_experiments import motion
    rows=[]
    # Exactly the same continuous 5 Hz error and motion at each FPS.
    # No interpolation of saved real predictions.
    for kind in ("stationary","uniform","curved","saccade","peck_train","erratic_tracking"):
        for fps in (15,25,30,60,120):
            g=(biological_motion(kind,4.,.15,0.,fps=fps) if kind in
               ("saccade","peck_train","erratic_tracking") else motion(kind,4.,fps=fps))
            t=np.arange(len(g))/fps
            e=np.column_stack((np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t)))
            for scale in (.25,.5,1.,2.,4.):
                p=scale*(g[:,None,:]+np.asarray(LEVELS)[None,:,None]*e[:,None,:])
                v=aggregate(local_costs(p,fps,100.*scale),np.ones((len(g)-6,1),bool))
                rows.extend(dict(motion=kind,fps=fps,spatial_scale=scale,sigma_px=sig,
                    metric=k,value=float(x[i])) for k,x in v.items() for i,sig in enumerate(LEVELS))
    return pd.DataFrame(rows)


def figures(summary,curves,out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    names=("nj","raw_acceleration","nj_jerk","nj_residual","nj_paired","nj_balanced",
           "nj_balanced_context","nj_rms","nj_rms_context","nj_rms_scale","nj_energy_scale")
    plt.rcParams.update({"font.size":9,"legend.fontsize":7,"pdf.fonttype":42})
    def save(fig,name):
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
        fig.savefig(out/f"{name}.png",bbox_inches="tight",dpi=180)
        plt.close(fig)
    # Primary result: fraction of successful complete noise sweeps,
    # separated by baseline source; all entries are paired comparisons.
    for (source,family),d in summary.groupby(["source","family"]):
        z=d[d.noise_kind.isin(["iid","ar1","impulse","burst"])]
        if z.empty:
            continue
        fig,ax=plt.subplots(1,2,figsize=(8,4.2),layout="constrained")
        for a,k,title in zip(ax,("paired_strictly_increasing","adjacent_increase"),
                            ("Entire sweep strictly increasing","Adjacent dose increases")):
            pivot=z.pivot(index="metric",columns="noise_kind",values=k).reindex(names)
            pivot.plot.barh(ax=a,xlim=(0,1),legend=(a is ax[0]))
            a.set(xlabel="Fraction",ylabel="",title=title)
        save(fig,f"monotonicity_{source}_{family}")
    # Show actual means in their own units on individual fixed trajectories.
    # Do not place acceleration, energy and NJ amplitudes on one y scale.
    for kind in ("stationary","uniform","sharp_reversal","peck_train","erratic_tracking"):
        z=curves[(curves.source=="synthetic")&(curves.motion==kind)&(curves.noise_kind=="iid")]
        if z.empty:
            continue
        case=z.case_id.iloc[0];z=z[z.case_id==case]
        fig,ax=plt.subplots(2,3,figsize=(8.2,4.9),layout="constrained")
        for a,k in zip(ax.ravel(),("nj","nj_balanced","nj_context","nj_rms","nj_rms_scale","nj_energy_scale")):
            x=z[z.metric==k].sort_values("sigma_px")
            a.plot(x.sigma_px,x["mean"],marker="o",ms=2)
            a.fill_between(x.sigma_px.to_numpy(float),x.p025.to_numpy(float),x.p975.to_numpy(float),alpha=.18)
            a.set(title=k,xlabel="Nominal noise (px)",ylabel="Score")
        fig.suptitle(f"{kind}: one fixed underlying trajectory")
        save(fig,f"dose_{kind}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,default=ROOT/"Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--mode",choices=("all","synthetic","real"),default="all")
    parser.add_argument("--allow-pending",action="store_true")
    parser.add_argument("--seed",type=int,default=2029)
    parser.add_argument("--repetitions",type=int,default=100)
    parser.add_argument("--snippet-repetitions",type=int,default=20)
    parser.add_argument("--full-video-repetitions",type=int,default=30)
    parser.add_argument("--window",type=int,default=32)
    parser.add_argument("--batch-reps",type=int,default=12)
    parser.add_argument("--bootstraps",type=int,default=2000)
    parser.add_argument("--save-trials",action="store_true",help="Optional large trial-level compressed tables")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    if min(args.repetitions,args.snippet_repetitions,args.full_video_repetitions,
           args.batch_reps,args.bootstraps)<1 or args.window<7:
        parser.error("Positive counts and window >= 7 required")
    import numpy as np
    import pandas as pd
    from tools.jitter_validation.dose_metrics import describe,METRICS,LEVELS
    from tools.jitter_validation.dose_experiments import synthetic_cases,NOISE_KINDS,SYNTHETIC_KINDS
    from tools.jitter_validation.dose_stats import dose_case,macro_summary,video_paired_differences
    from tools.jitter_validation.candidate_real import load_batch
    batch=args.batch.resolve()
    loaded=load_batch(batch,args.allow_pending) if args.mode in ("all","real") else None
    if args.check_only:
        print(f"PASS: {len(list(synthetic_cases()))} synthetic conditions; {len(METRICS)} metrics; {len(LEVELS)} doses")
        if loaded is not None:
            refs,pred,cohort,scales,missing,prov=loaded
            print(f"PASS: {len(pred)} registered raw model/video evaluations, {len(refs)} videos; missing={missing}")
        return 0
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output=(args.output_dir or ROOT/"Bird_HKE/videos_experiments/jitter_dose_response"/stamp).resolve()
    if output.is_relative_to(batch):
        parser.error("Output must be outside frozen video batch")
    output.mkdir(parents=True,exist_ok=False)
    csvdir=output/"csv";csvdir.mkdir()
    manifest=output/"manifest.json"
    meta=dict(status="running",mode=args.mode,batch=str(batch),seed=args.seed,
        repetitions=args.repetitions,snippet_repetitions=args.snippet_repetitions,
        full_video_repetitions=args.full_video_repetitions,window=args.window,batch_reps=args.batch_reps,
        bootstraps=args.bootstraps,allow_pending=args.allow_pending,save_trials=args.save_trials,
        metrics=list(METRICS),definition=describe(),noise_kinds=list(NOISE_KINDS),
        real_snippet_noise_kinds=["iid","ar1","burst","shared_translation"],
        selection="Primary: paired response within fixed underlying trajectory, not cross-motion AUROC or architecture rankings.",
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        source_sha256={str(p.relative_to(ROOT)):hash_file(p) for p in
          [Path(__file__),*sorted((Path(__file__).parent/"jitter_validation").glob("*.py"))]},
        versions={p:importlib.metadata.version(p) for p in ("numpy","scipy","pandas","matplotlib")},
        started_utc=stamp,tables={})
    schemas={}
    compressed={"condition_summary","dose_curves","adjacent_steps","energy_identity","local_decreases",
                "trial_scores","acquisition"}
    def record():
        manifest.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    def append(records):
        for name,frame in records.items():
            if frame.empty:
                continue
            path=csvdir/(name+(".csv.gz" if name in compressed else ".csv"))
            cols=list(frame.columns)
            if name in schemas:
                if set(cols)!=set(schemas[name]):
                    raise ValueError(f"CSV schema mismatch for {name}: {cols}")
                frame=frame[schemas[name]]
            else:
                schemas[name]=cols
            new=not path.exists()
            frame.to_csv(path,mode="a",header=new,index=False,
                         compression={"method":"gzip","compresslevel":3} if name in compressed else None)
            v=meta["tables"].setdefault(name,dict(path=str(path.relative_to(output)),rows=0))
            v["rows"]+=len(frame)
    def read(name):
        return pd.read_csv(output/meta["tables"][name]["path"],low_memory=False)
    start=time.monotonic();record()
    try:
        # Use reproducible independent streams per case, unaffected by
        # --mode or skipped cases. Same perturbations for all metrics.
        def run_case(info,g,index,source_id,reps,kinds):
            info=dict(video="",model="",start_frame=-1,**{})|info
            info["case_id"]=f"{source_id}_{index:05d}"
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,source_id,index]))
            rec=dose_case(g,info,rng,reps,kinds,args.batch_reps,args.save_trials)
            append(rec)
        if args.mode in ("all","synthetic"):
            cases=list(synthetic_cases())
            for i,(info,g) in enumerate(cases):
                print(f"Synthetic {i+1}/{len(cases)}: {info['family']} / {info['motion']} / {info['speed']}",flush=True)
                kinds=NOISE_KINDS if g.shape[1]>1 else SYNTHETIC_KINDS
                run_case(info,g,i,1,args.repetitions,kinds)
                record()
            append({"acquisition":acquisition()});record()
        if loaded is not None:
            refs,pred,cohort,scales,missing,provenance=loaded
            meta["real_data"]=dict(cohort=cohort,missing=missing,source_video_ids=list(refs))
            append({"input_provenance":provenance})
            a,b=model_scores(refs,pred,cohort,scales)
            append({"real_model_scores":a,"real_model_equal_video_means":b})
            cases=list(real_cases(refs,pred,cohort,scales,args.window))
            for i,(info,g) in enumerate(cases):
                print(f"Real {i+1}/{len(cases)}: {info['video']} / {info['model']} / {info['family']} / {info['start_frame']}",flush=True)
                full=info["family"]=="full_video"
                reps=args.full_video_repetitions if full else args.snippet_repetitions
                kinds=NOISE_KINDS if full else ("iid","ar1","burst","shared_translation")
                run_case(info,g,i,2,reps,kinds)
                record()
        print("Summarizing primary paired dose-response results",flush=True)
        s=read("condition_summary")
        # Empty string identifiers are read as NaN. Real model identifiers
        # and case IDs remain explicit. All groupings keep true sources.
        macro=macro_summary(s)
        append({"macro_summary":macro,
                "video_paired_differences":video_paired_differences(s,args.seed,args.bootstraps)})
        by_motion=s[s.source=="synthetic"].groupby(["family","motion","noise_kind","metric"],as_index=False).agg(
            n_conditions=("case_id","count"),
            expected_monotone=("expected_nondecreasing","mean"),
            paired_strictly_increasing=("paired_strictly_increasing","mean"),
            adjacent_increase=("adjacent_increase","mean"),
            mean_downward_variation=("mean_downward_variation","mean"),
            worst_paired_strictly_increasing=("paired_strictly_increasing","min"))
        append({"synthetic_motion_summary":by_motion})
        c=read("dose_curves")
        figures(macro,c,output/"figures")
        for (source,family),d in macro[macro.noise_kind.isin(["iid","ar1"])].groupby(["source","family"]):
            print(f"\n{source}/{family}: proportion of strictly increasing full sweeps")
            print(d.pivot(index="metric",columns="noise_kind",values="paired_strictly_increasing").round(4).to_string())
        for info in meta["tables"].values():
            info["sha256"]=hash_file(output/info["path"])
        meta.update(status="complete",elapsed_seconds=time.monotonic()-start)
        record()
        print(f"DOSE-RESPONSE VALIDATION COMPLETE: {output}",flush=True)
    except Exception as exc:
        meta.update(status="failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.monotonic()-start)
        record()
        raise
    return 0


if __name__=="__main__":
    raise SystemExit(main())
