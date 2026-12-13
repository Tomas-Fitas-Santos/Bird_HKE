#!/usr/bin/env python3
"""Compare candidate jitter metrics without changing production evaluation."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]


def reports(data,out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tools.jitter_validation.candidates import METRICS
    out.mkdir(parents=True,exist_ok=True)
    labels={"raw_acceleration":"Raw acceleration","nj":"Original NJ","nj_path":"NJ-path",
        "nj_jerk":"NJ-jerk","residual_px":"Residual (px)","nj_residual":"NJ-residual",
        "nj_residual_scale":"NJ-residual-scale","head_relative_residual":"Head-relative residual",
        "spectral_raw":"High-band RMS","sparc_cost":"-SPARC",
        "sparc_stationary_zero":"-SPARC (stationary=0)"}
    styles={m:style for m,style in zip(METRICS,["-","-","--","-.","--","-","-.",":",":","--",":"])}
    def save(fig,name):
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
        fig.savefig(out/f"{name}.png",bbox_inches="tight",dpi=220)
        plt.close(fig)
    def lines(ax,d,x,y,metrics):
        for m in metrics:
            z=d[d.metric==m].sort_values(x)
            ax.plot(z[x],z[y],marker="o",ms=3,linestyle=styles[m],label=labels[m])
    plot_metrics=("raw_acceleration","nj","nj_path","nj_jerk","nj_residual",
                  "nj_residual_scale","head_relative_residual","sparc_stationary_zero")
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"legend.fontsize":7,
                         "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    d=data["synthetic_discrimination"]
    d=d[(d.grouping=="family+noise_kind")&(d.scope=="operational")]
    fig,ax=plt.subplots(2,2,figsize=(7.1,5.3),layout="constrained")
    for a,(family,nk) in zip(ax.ravel(),[(f,k) for f in ("original","stress") for k in ("iid","ar1")]):
        lines(a,d[(d.family==family)&(d.noise_kind==nk)],"sigma_px","auc",plot_metrics)
        a.axhline(.5,ls=":",color=".5")
        a.set(title=f"{family}: {nk}",xlabel="Noise SD (px/axis)",ylabel="AUROC",ylim=(0,1.03))
    ax[0,0].legend(ncol=2)
    save(fig,"synthetic_auroc")
    # Same metric, actual perturbation-response fractions; no unit mixing.
    f=data["local_decrease_fractions"]
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
    for a,family in zip(ax,("original","stress")):
        for m in ("raw_acceleration","nj","nj_path","nj_jerk","nj_residual","nj_residual_scale"):
            z=f[(f.family==family)&(f.noise_kind=="ar1")].groupby("sigma_px")[m].mean()
            a.plot(z.index,z,marker="o",ms=3,label=labels[m])
        a.set(title=family,xlabel="Correlated noise SD (px/axis)",ylabel="Fraction of centres with lower score",ylim=(0,1))
    ax[0].legend(ncol=2)
    save(fig,"local_failure_rates")
    if "real_discrimination" in data:
        d=data["real_discrimination"]
        d=d[(d.grouping=="reference_kind+noise_kind")&(d.scope=="operational")]
        fig,ax=plt.subplots(2,2,figsize=(7.1,5.3),layout="constrained")
        for a,(ref,nk) in zip(ax.ravel(),[(r,k) for r in ("raw_annotation","cubic_proxy") for k in ("iid","ar1")]):
            lines(a,d[(d.reference_kind==ref)&(d.noise_kind==nk)],"sigma_px","auc",plot_metrics)
            a.axhline(.5,ls=":",color=".5")
            a.set(title=f"{ref.replace('_',' ')}: {nk}",xlabel="Noise SD (px/axis)",ylabel="AUROC",ylim=(0,1.03))
        ax[0,0].legend(ncol=2)
        save(fig,"real_derived_auroc")
        c=data["real_correlations"]
        c=c[(c.level=="macro_video")&(c.scope=="common_centres")&
            (c.grouping=="speed_group")&(c.scenario=="FD")]
        groups=["very_slow","slow","normal","fast","very_fast"]
        fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
        for a,target in zip(ax,("reference_speed","reference_acceleration")):
            for m in ("raw_acceleration","nj","nj_path","nj_jerk","nj_residual","nj_residual_scale"):
                z=c[(c.target==target)&(c.metric==m)].set_index("group").reindex(groups)
                a.plot(range(5),z.rho,marker="o",ms=3,label=labels[m])
            a.axhline(0,color=".5",ls=":")
            a.set(xticks=range(5),xticklabels=["V. slow","Slow","Normal","Fast","V. fast"],
                  ylabel="Macro-video Spearman rho",title=target.replace("_"," "),ylim=(-1.05,1.05))
        ax[0].legend(ncol=2)
        save(fig,"real_motion_confounding")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,default=ROOT/"Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--mode",choices=("all","synthetic"),default="all")
    parser.add_argument("--allow-pending",action="store_true")
    parser.add_argument("--seed",type=int,default=2027,help="Fresh paired noise realizations, not the original validation seed")
    parser.add_argument("--repetitions",type=int,default=100)
    parser.add_argument("--snippet-repetitions",type=int,default=20)
    parser.add_argument("--window",type=int,default=32)
    parser.add_argument("--bootstraps",type=int,default=2000)
    args=parser.parse_args()
    if min(args.repetitions,args.snippet_repetitions,args.bootstraps)<1 or args.window<20:
        parser.error("Positive repetition counts and window >=20 required")
    import pandas as pd
    from tools.jitter_validation.candidates import describe,METRICS,LOCAL
    from tools.jitter_validation.candidate_experiments import (
        synthetic_candidates,paired_discrimination,monotonicity,cross_motion,ranking_summary,STRESS,NOISE_KINDS)
    from tools.jitter_validation.candidate_real import real_candidates
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output=(args.output_dir or ROOT/"Bird_HKE/videos_experiments/jitter_candidates"/stamp).resolve()
    batch=args.batch.resolve()
    if output.is_relative_to(batch):
        parser.error("Output must be outside frozen video batch")
    output.mkdir(parents=True,exist_ok=False)
    csvdir=output/"csv";csvdir.mkdir()
    manifest=output/"manifest.json"
    meta=dict(status="running",mode=args.mode,batch=str(batch),seed=args.seed,
        repetitions=args.repetitions,snippet_repetitions=args.snippet_repetitions,
        window=args.window,bootstraps=args.bootstraps,allow_pending=args.allow_pending,
        candidates=list(METRICS),stress_motions=list(STRESS),noise_kinds=list(NOISE_KINDS),
        definition=describe(),started_utc=stamp,
        selection="Exploratory candidate comparison; no automatic winner, no tuning against model rankings",
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),*sorted((Path(__file__).parent/"jitter_validation").glob("*.py"))]},
        versions={p:importlib.metadata.version(p) for p in ("numpy","scipy","pandas","matplotlib")})
    def record():
        manifest.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    def write(records):
        for name,frame in records.items():
            path=csvdir/f"{name}.csv"
            frame.to_csv(path,index=False)
            meta.setdefault("tables",{})[name]=dict(rows=len(frame),path=str(path.relative_to(output)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        record()
    start=time.monotonic()
    record()
    try:
        print(f"Output: {output}",flush=True)
        print("1/4: Controlled trajectory and stress-case experiments",flush=True)
        data=synthetic_candidates(args.repetitions,args.seed)
        write(data)
        print("2/4: Shared-support discrimination and monotonicity",flush=True)
        s=data["synthetic_scores"]
        ids=["family","motion","speed_parameter","noise_kind","rep"]
        discr=paired_discrimination(s,ids,[["family","noise_kind"],
            ["family","motion","speed_parameter","noise_kind"]])
        mono=monotonicity(s,ids)
        cross=cross_motion(s)
        cross_summary=cross.groupby(["clean_family","noisy_family","scope","metric","sigma_px"],as_index=False).agg(
            mean_auc=("auc","mean"),worst_auc=("auc","min"),defined_pairs=("auc","count"),
            fraction_auc_below_half=("auc",lambda x:float((x.dropna()<.5).mean())))
        added=dict(synthetic_discrimination=discr,synthetic_monotonicity=mono,
            cross_motion_discrimination=cross,cross_motion_summary=cross_summary,
            synthetic_auc_vs_original=ranking_summary(discr))
        # Save condition-level tables without losing individual realizations.
        groups={"synthetic_scores":["family","motion","speed_parameter","noise_kind","sigma_px"],
                "local_decrease_fractions":["family","motion","speed_parameter","noise_kind","sigma_px"],
                "reference_noise":["family","motion","speed_parameter","reference_sigma_px"],
                "epsilon_sensitivity":["family","motion","speed_parameter","sigma_px","epsilon_px","alpha"],
                "frequency":["motion","cycles_per_frame","rms_per_axis_px"]}
        for name,keys in groups.items():
            v=data[name].groupby(keys,dropna=False)[[k for k in data[name].select_dtypes("number").columns
                    if k not in keys and k!="rep"]].agg(["mean","std","count"])
            v.columns=["_".join(c) for c in v.columns]
            added[name+"_summary"]=v.reset_index()
        data.update(added);write(added)
        if args.mode=="all":
            print("3/4: Real-derived perturbations and shared raw model trajectories",flush=True)
            real,cohort=real_candidates(batch,args.allow_pending,args.seed,args.window,
                                         args.snippet_repetitions,args.bootstraps)
            meta["real_data"]=cohort
            data.update(real);write(real)
        else:
            print("3/4: Real data explicitly skipped",flush=True)
        print("4/4: Generate comparison figures",flush=True)
        reports(data,output/"figures")
        for family in ("original","stress"):
            x=discr[(discr.grouping=="family+noise_kind")&(discr.family==family)&
                    (discr.noise_kind=="iid")&(discr.scope=="operational")]
            print(f"\n{family}: iid noise AUROC (operational comparison)")
            print(x.pivot(index="metric",columns="sigma_px",values="auc").round(3).to_string())
        if "real_discrimination" in data:
            x=data["real_discrimination"]
            x=x[(x.grouping=="reference_kind+noise_kind")&(x.reference_kind=="raw_annotation")&
                (x.noise_kind=="iid")&(x.scope=="operational")]
            print("\nRaw annotation perturbations: iid AUROC")
            print(x.pivot(index="metric",columns="sigma_px",values="auc").round(3).to_string())
        meta.update(status="complete",elapsed_seconds=time.monotonic()-start)
        record()
        print(f"CANDIDATE VALIDATION COMPLETE: {output}",flush=True)
    except Exception as exc:
        meta.update(status="failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.monotonic()-start)
        record()
        raise
    return 0


if __name__=="__main__":
    raise SystemExit(main())
