#!/usr/bin/env python3
"""Factorial acceleration/jerk NJ comparison with shared velocity normalization."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]

from tools.run_jitter_dose_response import hash_file,real_cases


def model_results(refs,pred,cohort,scales):
    import numpy as np
    import pandas as pd
    from tools.jitter_validation.jerk_factorial_metrics import local_costs,aggregate,common_valid
    rows=[];coverage=[]
    for scenario,models in cohort.items():
        for video,(g,gv,fps) in refs.items():
            shared=np.logical_and.reduce([pred[(scenario,m,video)][1] for m in models])
            for m in models:
                p,pv=pred[(scenario,m,video)]
                p=np.where(pv[...,None],p,np.nan)
                costs=local_costs(p,fps,scales[video][0])
                for scope,valid in (("native",pv),("common_prediction",shared),
                                    ("common_reference",shared&gv)):
                    mask=common_valid(valid)
                    counts={f"centres_{2*r+1}":int(common_valid(valid,r).sum()) for r in (1,3,4,6,7)}
                    coverage.append(dict(model=m,scenario=scenario,video=video,scope=scope,**counts,
                        fraction_vs_3=counts["centres_15"]/counts["centres_3"] if counts["centres_3"] else np.nan))
                    for joint in (-1,0,1,2,3):
                        jm=mask if joint==-1 else mask&(np.arange(4)[None,:]==joint)
                        result=aggregate(costs,jm,axes=(0,1))
                        rows.extend(dict(model=m,scenario=scenario,video=video,scope=scope,joint=joint,
                            n_centres=int(jm.sum()),metric=k,value=float(v)) for k,v in result.items())
    d=pd.DataFrame(rows)
    summary=d[d.joint==-1].groupby(["model","scenario","scope","metric"],as_index=False).agg(
        mean=("value","mean"),n_videos=("value","count"),n_centres=("n_centres","sum"))
    return dict(real_model_scores=d,real_model_equal_video_means=summary,support_coverage=pd.DataFrame(coverage))


def acquisition():
    import numpy as np
    import pandas as pd
    from tools.jitter_validation.jerk_factorial_metrics import local_costs,aggregate
    from tools.jitter_validation.dose_experiments import biological_motion
    from tools.jitter_validation.candidate_experiments import motion
    rows=[]
    for kind in ("stationary","uniform","curved","saccade","peck_train","erratic_tracking"):
        for fps in (15,25,30,60,120):
            g=(biological_motion(kind,4.,.15,0.,fps=fps) if kind in
               ("saccade","peck_train","erratic_tracking") else motion(kind,4.,fps=fps))
            t=np.arange(len(g))/fps
            e=np.column_stack((np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t)))
            for scale in (.25,.5,1.,2.,4.):
                doses=np.array([0.,.25,1.,4.,8.])
                p=scale*(g[:,None,:]+doses[None,:,None]*e[:,None,:])
                v=aggregate(local_costs(p,fps,100.*scale),np.ones((len(g)-14,1),bool))
                rows.extend(dict(motion=kind,fps=fps,spatial_scale=scale,sigma_px=sig,
                    metric=k,value=float(x[i])) for k,x in v.items() for i,sig in enumerate(doses))
    return pd.DataFrame(rows)


def figures(macro,trade,dir_summary,curves,out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    names=("raw_acceleration","nj","nj_jerk","nj_reg5_g050",
           "nj_acc_reg4_g050","nj_jerk_reg4_g050","nj_mix_reg4_g050",
           "nj_acc_reg5_g050","nj_jerk_reg5_g050","nj_mix_reg5_g050",
           "nj_acc_reg5_g100","nj_jerk_reg5_g100","nj_mix_reg5_g100")
    plt.rcParams.update({"font.size":9,"legend.fontsize":7,"pdf.fonttype":42})
    def save(fig,name):
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
        fig.savefig(out/f"{name}.png",bbox_inches="tight",dpi=180)
        plt.close(fig)
    # Matched factorial panels: identical regressions and exponents.
    from tools.jitter_validation.jerk_factorial_metrics import name,GAMMAS,REGRESSIONS,NUMERATORS
    d=macro[(macro.source=="real_prediction")&(macro.family=="full_video")]
    if len(d):
        y=d.groupby("metric")[["paired_strictly_increasing","adjacent_increase",
                              "mean_downward_variation"]].mean()
        fig,ax=plt.subplots(2,3,figsize=(9,5.3),layout="constrained")
        for i,k in enumerate(REGRESSIONS):
            for j,measure in enumerate(("paired_strictly_increasing","adjacent_increase","mean_downward_variation")):
                a=ax[i,j]
                for n in NUMERATORS:
                    a.plot(GAMMAS,[y.loc[name(n,k,g),measure] for g in GAMMAS],
                           marker="o",ms=3,label=n)
                a.set(title=f"Reg{k}: {measure.replace('_',' ')}",xlabel="Normalization exponent",
                      ylabel="Fraction")
        ax[0,0].legend()
        save(fig,"matched_numerator_comparison")
    # Trade-off, not a single combined score: more attenuation is stronger
    # normalization, but its desired strength is a scientific choice.
    x=trade[(trade.noise_kind=="alternating_transverse")&(trade.sigma_px==1)&(trade.speed_px_frame==16)]
    d=macro[(macro.source=="real_prediction")&(macro.family=="full_video")]
    if len(d):
        y=d.groupby("metric",as_index=False)[["paired_strictly_increasing","adjacent_increase",
                                               "mean_downward_variation"]].mean()
        z=x.merge(y,on="metric")
        fig,ax=plt.subplots(1,2,figsize=(8,3.8),layout="constrained")
        for a,k in zip(ax,("paired_strictly_increasing","adjacent_increase")):
            for _,r in z[z.metric.isin(names)].iterrows():
                a.scatter(r.ratio_to_stationary,r[k],s=20)
                a.annotate(r.metric.replace("nj_",""),(r.ratio_to_stationary,r[k]),fontsize=6,xytext=(2,2),textcoords="offset points")
            a.set(xlabel="Jitter score at 16 px/frame / stationary score",ylabel=k.replace("_"," "))
        save(fig,"normalization_tradeoff")
    fig,ax=plt.subplots(1,3,figsize=(9,3.2),layout="constrained")
    for a,nk in zip(ax,("alternating_transverse","iid","ar1")):
        d=trade[(trade.noise_kind==nk)&(trade.sigma_px==1)]
        for k in names:
            z=d[d.metric==k].sort_values("speed_px_frame")
            a.plot(z.speed_px_frame,z.ratio_to_stationary,marker="o",ms=2,label=k)
        a.set(title=nk,xlabel="Genuine velocity (px/frame)",ylabel="Ratio to stationary")
    ax[0].legend(ncol=1)
    save(fig,"movement_normalization")
    for (source,family),d in macro.groupby(["source","family"]):
        z=d[d.noise_kind.isin(["iid","ar1","impulse","burst"])]
        if z.empty:
            continue
        fig,ax=plt.subplots(1,2,figsize=(8,4.2),layout="constrained")
        for a,k in zip(ax,("paired_strictly_increasing","adjacent_increase")):
            z.pivot(index="metric",columns="noise_kind",values=k).reindex(names).plot.barh(ax=a,xlim=(0,1),legend=(a is ax[0]))
            a.set(xlabel="Fraction",ylabel="",title=k.replace("_"," "))
        save(fig,f"monotonicity_{source}_{family}")
    for source,d in dir_summary.groupby("source"):
        if source!="synthetic":
            d=d[d.family=="full_video"]
        d=d[d.test.isin(["add_jitter","remove_jitter_add_bias","constant_offset_noisy","additional_spike","frequency_0.1_to_0.2"])]
        if d.empty:
            continue
        z=d.groupby(["metric","test"],as_index=False).correct.mean()
        fig,ax=plt.subplots(figsize=(7,4.3),layout="constrained")
        z.pivot(index="metric",columns="test",values="correct").reindex(names).plot.barh(ax=ax,xlim=(0,1))
        ax.set(xlabel="Fraction with expected score direction",ylabel="")
        save(fig,f"direction_{source}")
    for kind in ("stationary","sharp_reversal","peck_train","erratic_tracking"):
        z=curves[(curves.source=="synthetic")&(curves.motion==kind)&(curves.noise_kind=="iid")]
        if z.empty:
            continue
        z=z[z.case_id==z.case_id.iloc[0]]
        fig,ax=plt.subplots(2,3,figsize=(8,4.8),layout="constrained")
        for a,k in zip(ax.ravel(),("nj","nj_reg5_g050","nj_acc_reg5_g050","nj_jerk_reg5_g050","nj_mix_reg5_g050","nj_mix_reg5_g100")):
            q=z[z.metric==k].sort_values("sigma_px")
            a.plot(q.sigma_px,q["mean"],marker="o",ms=2)
            a.fill_between(q.sigma_px.to_numpy(float),q.p025.to_numpy(float),q.p975.to_numpy(float),alpha=.18)
            a.set(title=k,xlabel="Nominal noise (px)",ylabel="NJ")
        fig.suptitle(kind)
        save(fig,f"dose_{kind}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,default=ROOT/"Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--mode",choices=("all","synthetic","real"),default="all")
    parser.add_argument("--allow-pending",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--seed",type=int,default=2031)
    parser.add_argument("--repetitions",type=int,default=50)
    parser.add_argument("--full-video-repetitions",type=int,default=30)
    parser.add_argument("--snippet-repetitions",type=int,default=12)
    parser.add_argument("--direction-repetitions",type=int,default=8)
    parser.add_argument("--window",type=int,default=32)
    parser.add_argument("--batch-reps",type=int,default=8)
    parser.add_argument("--bootstraps",type=int,default=2000)
    parser.add_argument("--full-only",action="store_true",help="Omit real snippets; keep all full real videos and synthetic conditions")
    args=parser.parse_args()
    if min(args.repetitions,args.full_video_repetitions,args.snippet_repetitions,args.direction_repetitions,
           args.batch_reps,args.bootstraps)<1 or args.window<15:
        parser.error("Positive counts and window >=15 required")
    import numpy as np
    import pandas as pd
    from tools.jitter_validation.jerk_factorial_metrics import METRICS,describe,common_valid
    from tools.jitter_validation.jerk_factorial_stats import dose_case,direction_suite,movement_tradeoff,direction_macro,factorial_contrasts
    from tools.jitter_validation.jerk_factorial_context import context_suite,turn_noise_suite
    from tools.jitter_validation.dose_experiments import synthetic_cases,NOISE_KINDS,SYNTHETIC_KINDS
    from tools.jitter_validation.dose_stats import macro_summary,video_paired_differences
    from tools.jitter_validation.dose_metrics import LEVELS
    from tools.jitter_validation.candidate_real import load_batch
    batch=args.batch.resolve()
    data=load_batch(batch,args.allow_pending) if args.mode in ("all","real") else None
    synth=list(synthetic_cases()) if args.mode in ("all","synthetic") else []
    if args.check_only:
        print(f"PASS: {len(METRICS)} metrics, {len(synth)} synthetic conditions, {len(LEVELS)} dose levels")
        if data:
            refs,pred,cohort,scales,missing,prov=data
            print(f"PASS: {len(pred)} raw model/video evaluations, {len(refs)} videos; missing={missing}")
        return 0
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output=(args.output_dir or ROOT/"Bird_HKE/videos_experiments/jitter_jerk_factorial"/stamp).resolve()
    if output.is_relative_to(batch):
        parser.error("Output must be outside frozen video batch")
    output.mkdir(parents=True,exist_ok=False)
    csvdir=output/"csv";csvdir.mkdir()
    manifest=output/"manifest.json"
    meta=dict(status="running",mode=args.mode,batch=str(batch),seed=args.seed,
        repetitions=args.repetitions,full_video_repetitions=args.full_video_repetitions,
        snippet_repetitions=args.snippet_repetitions,direction_repetitions=args.direction_repetitions,
        window=args.window,batch_reps=args.batch_reps,bootstraps=args.bootstraps,full_only=args.full_only,
        allow_pending=args.allow_pending,metrics=list(METRICS),dose_levels=list(LEVELS),definition=describe(),
        selection="Matched numerator contrasts within identical regression and exponent; paired dose response AND velocity context. No tuning against architecture rankings.",
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        source_sha256={str(p.relative_to(ROOT)):hash_file(p) for p in
          [Path(__file__),Path(__file__).with_name("run_jitter_dose_response.py"),
           *sorted((Path(__file__).parent/"jitter_validation").glob("*.py"))]},
        versions={k:__import__("importlib.metadata",fromlist=["version"]).version(k) for k in ("numpy","pandas","scipy","matplotlib")},
        started_utc=stamp,tables={},skipped_cases=[])
    schemas={}
    compressed={"condition_summary","dose_curves","adjacent_steps","denominator_response","direction_trials","acquisition","local_failure_decomposition"}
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
                    raise ValueError(f"CSV schema mismatch {name}: {cols}")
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
        def run_case(info,g,index,source_id,reps,kinds,directions):
            info=dict(video="",model="",start_frame=-1)|info
            info["case_id"]=f"{source_id}_{index:05d}"
            if not common_valid(np.isfinite(g).all(axis=-1)).any():
                meta["skipped_cases"].append(info)
                return
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,source_id,index,0]))
            append(dose_case(g,info,rng,reps,kinds,args.batch_reps))
            if directions:
                rng=np.random.default_rng(np.random.SeedSequence([args.seed,source_id,index,1]))
                append({"direction_trials":direction_suite(g,info,rng,args.direction_repetitions)})
        for i,(info,g) in enumerate(synth):
            print(f"Synthetic {i+1}/{len(synth)}: {info['family']} / {info['motion']} / {info['speed']}",flush=True)
            run_case(info,g,i,1,args.repetitions,NOISE_KINDS if g.shape[1]>1 else SYNTHETIC_KINDS,True)
            record()
        if data:
            refs,pred,cohort,scales,missing,prov=data
            meta["real_data"]=dict(cohort=cohort,missing=missing,source_video_ids=list(refs))
            append({"input_provenance":prov});append(model_results(refs,pred,cohort,scales))
            cases=[(info,g) for info,g in real_cases(refs,pred,cohort,scales,args.window)
                   if not args.full_only or info["family"]=="full_video"]
            for i,(info,g) in enumerate(cases):
                full=info["family"]=="full_video"
                print(f"Real {i+1}/{len(cases)}: {info['video']} / {info['model']} / {info['family']} / {info['start_frame']}",flush=True)
                run_case(info,g,i,2,args.full_video_repetitions if full else args.snippet_repetitions,
                         NOISE_KINDS if full else ("iid","ar1","burst","shared_translation"),full)
                record()
        print("Summarizing dose response and direction tests",flush=True)
        s=read("condition_summary")
        macro=macro_summary(s)
        append({"macro_summary":macro,"video_paired_differences":video_paired_differences(s,args.seed,args.bootstraps),
                "factorial_contrasts":factorial_contrasts(s,args.seed,args.bootstraps)})
        by_motion=s[s.source=="synthetic"].groupby(["family","motion","noise_kind","metric"],as_index=False).agg(
            n_conditions=("case_id","count"),expected_monotone=("expected_nondecreasing","mean"),
            paired_strictly_increasing=("paired_strictly_increasing","mean"),
            adjacent_increase=("adjacent_increase","mean"),mean_downward_variation=("mean_downward_variation","mean"),
            worst_paired_strictly_increasing=("paired_strictly_increasing","min"))
        append({"synthetic_motion_summary":by_motion})
        trade=movement_tradeoff(args.seed,args.repetitions)
        direction=direction_macro(read("direction_trials"))
        append({"movement_tradeoff":trade,"direction_summary":direction,"acquisition":acquisition(),
                "acceleration_context":context_suite(),"turn_noise_response":turn_noise_suite()})
        figures(macro,trade,direction,read("dose_curves"),output/"figures")
        for (source,family),d in macro[macro.noise_kind.isin(["iid","ar1"])].groupby(["source","family"]):
            print(f"\n{source}/{family}: proportion of strictly increasing full sweeps")
            print(d.pivot(index="metric",columns="noise_kind",values="paired_strictly_increasing").round(4).to_string())
        for info in meta["tables"].values():
            info["sha256"]=hash_file(output/info["path"])
        meta.update(status="complete",elapsed_seconds=time.monotonic()-start)
        record();print(f"JERK FACTORIAL VALIDATION COMPLETE: {output}",flush=True)
    except Exception as exc:
        meta.update(status="failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.monotonic()-start)
        record();raise
    return 0


if __name__=="__main__":
    raise SystemExit(main())
