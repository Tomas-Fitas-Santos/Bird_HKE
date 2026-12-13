#!/usr/bin/env python3
"""Run the independent normalized-jitter validation; CPU only, no inference."""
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
DEFAULT_BATCH=ROOT/"Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000"
DEFAULT_OUTPUT=ROOT/"Bird_HKE/videos_experiments/jitter_validation"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,default=DEFAULT_BATCH)
    parser.add_argument("--output-dir",type=Path,help="New output directory; never overwrites an existing run")
    parser.add_argument("--mode",choices=("all","synthetic"),default="all")
    parser.add_argument("--allow-pending",action="store_true",help="Allow absent HRFormer/HRVMamba only; all other model/video runs required")
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--repetitions",type=int,default=100)
    parser.add_argument("--snippet-repetitions",type=int,default=20)
    parser.add_argument("--bootstraps",type=int,default=2000)
    parser.add_argument("--window",type=int,default=32)
    args=parser.parse_args()
    if min(args.repetitions,args.snippet_repetitions,args.bootstraps)<1 or args.window<20:
        parser.error("Positive repetition counts and window >= 20 required")
    from tools.jitter_validation.core import EPSILONS
    from tools.jitter_validation.synthetic import (synthetic, discrimination, monotonicity,
        cross_motion_discrimination, NOISE, SPEEDS, MOTIONS)
    from tools.jitter_validation.real import real_validation
    from tools.jitter_validation.report import plots, tables
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output=(args.output_dir or DEFAULT_OUTPUT/stamp).resolve()
    batch=args.batch.resolve()
    # Protect the frozen batch: no analysis writes to any path inside it.
    if output.is_relative_to(batch):
        parser.error("Output must be outside the evaluation batch")
    output.mkdir(parents=True,exist_ok=False)
    print(f"Output: {output}",flush=True)
    metadata=dict(status="running",mode=args.mode,batch=str(batch),seed=args.seed,
        repetitions=args.repetitions,snippet_repetitions=args.snippet_repetitions,
        bootstraps=args.bootstraps,window=args.window,allow_pending=args.allow_pending,
        epsilon_px=1.,epsilon_sweep_px=list(EPSILONS),noise_sd_per_axis_px=list(NOISE),
        speed_parameters_px_per_frame_at_30fps=list(SPEEDS),synthetic_motions=list(MOTIONS),
        spectral_cutoff_cycles_per_frame=.25,lag_search_frames=5,
        raw_prediction_phase="initial",synthetic_noise_summary="empirical 2.5/97.5 percentiles, not confidence intervals",
        correlation_summary="mean of source-video Spearman correlations; resample source videos, descriptive with few videos",
        started_utc=stamp,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),*sorted((Path(__file__).parent/"jitter_validation").glob("*.py"))]},
        versions={p:importlib.metadata.version(p) for p in ("numpy","scipy","pandas","matplotlib")})
    manifest=output/"manifest.json"
    def record():
        manifest.write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n")
    record()
    start=time.monotonic()
    try:
        # Commit completed intermediate tables immediately so that an issue
        # with real-data loading cannot destroy the controlled experiments.
        print("1/4: Controlled synthetic and geometric experiments",flush=True)
        data=synthetic(args.repetitions,args.seed)
        print("2/4: Discrimination and paired noise monotonicity",flush=True)
        data["synthetic_discrimination"]=discrimination(data["synthetic_motion"])
        data["synthetic_monotonicity"]=monotonicity(data["synthetic_motion"],
            ["motion","speed_parameter","noise_kind","rep"])
        data["cross_motion_discrimination"]=cross_motion_discrimination(data["synthetic_motion"])
        # Human-readable condition summaries; raw rows remain available.
        import pandas as pd
        groups={
            "synthetic_motion": ["motion","speed_parameter","noise_kind","sigma_px"],
            "reference_noise": ["motion","speed_parameter","prediction_sigma_px","reference_sigma_px"],
            "epsilon_synthetic": ["motion","speed_parameter","sigma_px","epsilon_px"],
            "frequency": ["motion","cycles_per_frame","rms_per_axis_px"],
            "synthetic_monotonicity": ["motion","speed_parameter","noise_kind","metric"],
        }
        for name,keys in groups.items():
            numeric=[k for k in data[name].select_dtypes(include="number").columns
                     if k not in keys and k!="rep"]
            grouped=data[name].groupby(keys,dropna=False)
            summary=grouped[numeric].agg(["mean","std","count"])
            summary.columns=["_".join(c) for c in summary.columns]
            data[name+"_summary"]=summary.reset_index()
        csv_dir=output/"csv"
        csv_dir.mkdir()
        def write_tables(records):
            for name,frame in records.items():
                target=csv_dir/f"{name}.csv"
                frame.to_csv(target,index=False)
                metadata.setdefault("tables",{})[name]=dict(rows=len(frame),
                    path=str(target.relative_to(output)),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            record()
        write_tables(data)
        if args.mode=="all":
            print("3/4: Raw video trajectories and real-derived perturbations",flush=True)
            real,cohort=real_validation(batch,args.allow_pending,args.seed,args.bootstraps,args.window,args.snippet_repetitions)
            # Rank sensitivity using equal-video-weight means, separately for
            # each scenario and validity scope. No pooling unequal scenarios.
            from tools.jitter_validation.core import rho
            e=real["real_epsilon"]
            avg=e.groupby(["scenario","scope","model","epsilon_px"],as_index=False).nj.mean()
            ranks=[]
            for (scenario,scope),g in avg.groupby(["scenario","scope"]):
                pivot=g.pivot(index="model",columns="epsilon_px",values="nj")
                for eps in pivot.columns:
                    ranks.append(dict(scenario=scenario,scope=scope,epsilon_px=eps,
                        rank_rho_vs_epsilon_1=rho(pivot[eps],pivot[1.]),n_models=len(pivot)))
            real["real_epsilon_equal_video_means"]=avg
            real["real_epsilon_rank_sensitivity"]=pd.DataFrame(ranks)
            data.update(real)
            metadata["real_data"]=cohort
            write_tables(real)
            print(f"Real cohort: {cohort['cohort']}; missing: {cohort['missing']}",flush=True)
        print("4/4: Manuscript and supplementary figures/tables",flush=True)
        plots(data,output/"figures")
        tables(data,output/"latex")
        # Export a compact readout with no unsupported interpretation.
        d=data["synthetic_discrimination"]
        d=d[(d.scope=="mixed_motion")&(d.noise_kind=="iid")&
            d.metric.isin(["nj","raw_acceleration","acceleration_error","spectral_raw"])]
        print("\nMixed-motion AUROC (higher = more effective discrimination):")
        print(d.pivot(index="metric",columns="sigma_px",values="auc").round(3).to_string())
        if args.mode=="all":
            c=data["real_correlations"]
            c=c[(c.level=="macro_video")&(c.scope=="common_triplets")&
                (c.scenario=="FD")&(c.grouping=="speed_group")]
            print("\nFD macro-video correlations with NJ:")
            print(c.pivot(index="metric",columns="group",values="rho").round(3).to_string())
        metadata["status"]="complete"
        metadata["elapsed_seconds"]=time.monotonic()-start
        record()
        print(f"VALIDATION COMPLETE: {output}",flush=True)
        return 0
    except Exception as exc:
        metadata.update(status="failed",error=f"{type(exc).__name__}: {exc}",
                        elapsed_seconds=time.monotonic()-start)
        record()
        raise


if __name__=="__main__":
    raise SystemExit(main())
