"""Read-only comparison on raw saved predictions and real-derived noise tests."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from model_paths import FINAL_MODEL_IDS, ADDITIONAL_FD_MODEL_FOLDERS, run_relative
from .real import load_reference, read_json, sha, PENDING, PERCENTILES, REGIMES, regime
from .core import point_metrics, triplets, mean, rho, norm, trajectory_metrics
from .synthetic import unit_noise, NOISE
from .candidates import scores, local_scores, head_scale, five_valid, METRICS, LOCAL, sparc_cost
from .candidate_experiments import paired_discrimination, monotonicity


def load_batch(batch,allow_pending):
    refs={}; pred={}; boxes={}; provenance=[]; cohort={}; missing=[]
    for entry in read_json(batch/"video_manifest.json"):
        video,g,v,fps,path=load_reference(batch,entry)
        if video in refs or not np.isfinite(fps) or fps<=0:
            raise ValueError(f"Bad video: {video}")
        refs[video]=(g,v,fps)
        provenance.append(dict(kind="reference",video=video,path=str(path),sha256=sha(path)))
    if not refs:
        raise ValueError("Empty video manifest")
    table=pd.read_csv(batch/"comparison_metrics.csv",dtype={"seed":str})
    table=table[(table.phase=="initial")&(table.status=="completed")]
    completed=set(zip(table.model,table.scenario,table.seed,table.video))
    for scenario in ("FD","OS","CS"):
        for model in FINAL_MODEL_IDS:
            if scenario!="FD" and model in ADDITIONAL_FD_MODEL_FOLDERS:
                continue
            relative=run_relative(model,scenario)
            model_folder="/".join(relative.parts[:-2])
            paths=[batch/"results"/relative/video/"pose_coordinates.npz" for video in refs]
            registered=[(model_folder,scenario,"seed_2026",video) in completed for video in refs]
            exists=[p.is_file() for p in paths]
            if model in PENDING and allow_pending and not any(registered) and not any(exists):
                missing.append(dict(model=model,scenario=scenario,reason="not yet evaluated"))
                continue
            if not all(exists) or not all(registered):
                raise ValueError(f"Incomplete or unregistered raw prediction matrix: {model}/{scenario}; files={exists}, registered={registered}")
            cohort.setdefault(scenario,[]).append(model)
            for video,path in zip(refs,paths):
                g,v,fps=refs[video]
                with np.load(path,allow_pickle=False) as data:
                    p=np.asarray(data["initial"],float)
                    if p.shape!=g.shape or not np.isclose(float(data["fps"]),fps,rtol=1e-6,atol=1e-6):
                        raise ValueError(f"Shape/FPS mismatch {path}")
                    if "bboxes" not in data:
                        raise ValueError(f"Missing frozen detector boxes in {path}; no GT-box fallback permitted")
                    b=np.asarray(data["bboxes"],float)
                if b.shape!=(len(g),2,2):
                    raise ValueError(f"Detector boxes shape mismatch {path}: {b.shape}")
                if video in boxes and not np.array_equal(b,boxes[video],equal_nan=True):
                    raise ValueError(f"Detector boxes differ across models for {video}: {path}; establish one shared frozen detection reference before comparison")
                boxes[video]=b
                valid=np.isfinite(p).all(axis=2)&(p>=0).all(axis=2)
                if not five_valid(valid).any():
                    raise ValueError(f"No valid five-frame predictions: {path}")
                saved=table[(table.model==model_folder)&(table.scenario==scenario)&
                            (table.seed=="seed_2026")&(table.video==video)]
                calc=mean(point_metrics(p,fps)["nj"][triplets(valid)])
                if len(saved)!=1 or not np.isclose(calc,float(saved.iloc[0]["normalized_jitter_legacy"] if "normalized_jitter_legacy" in saved.columns else saved.iloc[0]["normalized_jitter"]),rtol=2e-6,atol=1e-8):
                    raise ValueError(f"Archived three-frame NJ does not match raw poses: {path}")
                pred[(scenario,model,video)]=(p,valid)
                provenance.append(dict(kind="prediction",model=model,scenario=scenario,video=video,
                    path=str(path),sha256=sha(path),archived_nj=float(saved.iloc[0]["normalized_jitter_legacy"] if "normalized_jitter_legacy" in saved.columns else saved.iloc[0]["normalized_jitter"]),
                    verified_three_frame_nj=calc))
    if not pred:
        raise ValueError("No complete registered predictions")
    scales={video:head_scale(b) for video,b in boxes.items()}
    return refs,pred,cohort,scales,missing,pd.DataFrame(provenance)


def real_candidates(batch,allow_pending,seed,window=32,reps=20,bootstraps=2000):
    refs,pred,cohort,scales,missing,provenance=load_batch(batch,allow_pending)
    rng=np.random.default_rng(seed+1)
    point_rows=[]; summaries=[]; windows=[]; perturb=[]; durations=[]
    scales_frame=pd.DataFrame([dict(video=k,head_px=x[0],valid_detector_frames=x[1],
        total_frames=len(refs[k][0]),fps=refs[k][2]) for k,x in scales.items()])
    # Establish bins once using real reference speed and acceleration,
    # never using candidate scores or model predictions.
    speeds=[]; accels=[]
    for g,v,fps in refs.values():
        m=point_metrics(g,fps,g)
        mask=five_valid(v)
        speeds.extend(m["reference_speed"][1:-1][mask])
        accels.extend(m["reference_acceleration"][1:-1][mask])
    if not speeds:
        raise ValueError("No visible five-frame reference centres")
    speed_edges=np.percentile(speeds,PERCENTILES)
    acc_edges=np.percentile(accels,PERCENTILES)
    bins=pd.DataFrame([dict(quantity=quantity,group=label,lower=edges[i],upper=edges[i+1],
        n_reference_centres=int(np.sum(regime(vals,edges)==label)))
        for quantity,edges,vals in (("speed",speed_edges,np.asarray(speeds)),("acceleration",acc_edges,np.asarray(accels)))
        for i,label in enumerate(REGIMES)])
    for video,(g,gv,fps) in refs.items():
        head=scales[video][0]
        # Real-derived perturbations, separated by raw annotation vs fitted
        # proxy, and independent vs correlated noise. No claim of exact GT.
        for joint in range(4):
            for start in range(0,len(g)-window+1,window):
                stop=start+window
                if not gv[start:stop,joint].all():
                    continue
                raw=g[start:stop,joint]
                t=np.linspace(-1,1,window)
                fit=np.polynomial.polynomial.polyval(t,np.polynomial.polynomial.polyfit(t,raw,3)).T
                group=regime([mean(point_metrics(raw,fps,raw)["reference_speed"])],speed_edges)[0]
                for rep in range(reps):
                    for noise_kind in ("iid","ar1"):
                        noise=unit_noise(rng,len(raw),noise_kind)
                        for ref_kind,ref in (("raw_annotation",raw),("cubic_proxy",fit)):
                            for sig in NOISE:
                                perturb.append(dict(video=video,joint=joint,start=start,
                                    snippet=f"{video}:{joint}:{start}:{ref_kind}",
                                    reference_kind=ref_kind,speed_group=group,noise_kind=noise_kind,
                                    rep=rep,sigma_px=sig,fps=fps,head_px=head,
                                    fit_rmse_px=float(np.sqrt(np.mean(norm(raw-fit)**2))),
                                    **scores(ref+sig*noise,fps,head)))
        for scenario,models in cohort.items():
            shared=np.ones(gv.shape,bool)
            for model in models:
                shared &= pred[(scenario,model,video)][1]
            common=five_valid(shared)
            matched_common=five_valid(shared&gv)
            for model in models:
                p,pv=pred[(scenario,model,video)]
                met=local_scores(p,fps,head)
                all_pred=five_valid(pv)
                matched=five_valid(pv&gv)
                ref_met=point_metrics(p,fps,g)
                i,j=np.where(all_pred)
                frame=pd.DataFrame(dict(model=model,scenario=scenario,video=video,
                    frame=i+2,joint=j,common_prediction=common[i,j],
                    matched_reference=matched[i,j],common_reference=matched_common[i,j]))
                for k,values in met.items():
                    frame[k]=values[i,j]
                for k in ("reference_speed","reference_acceleration","reference_turn_deg",
                          "acceleration_error","velocity_error","position_error"):
                    frame[k]=np.where(matched[i,j],ref_met[k][1:-1][i,j],np.nan)
                frame["speed_group"]=np.where(matched[i,j],regime(frame.reference_speed,speed_edges),"unmatched")
                frame["acceleration_group"]=np.where(matched[i,j],regime(frame.reference_acceleration,acc_edges),"unmatched")
                point_rows.append(frame)
                for scope,mask in (("all_predicted",all_pred),("common_prediction",common),
                                   ("common_reference",matched_common)):
                    for joint in (-1,0,1,2,3):
                        jm=mask if joint==-1 else mask&(np.arange(4)[None,:]==joint)
                        summaries.append(dict(model=model,scenario=scenario,video=video,scope=scope,
                            joint=joint,n_centres=int(jm.sum()),**{k:mean(x[jm]) for k,x in met.items()}))
                # All candidates compared on exactly the same non-overlapping
                # valid segments. Two separate scopes: no GT vs matched GT.
                for joint in range(4):
                    for start in range(0,len(g)-window+1,window):
                        stop=start+window
                        if not shared[start:stop,joint].all():
                            continue
                        pp=p[start:stop,joint]
                        gg=g[start:stop,joint]
                        row=dict(model=model,scenario=scenario,video=video,joint=joint,
                            start=start,n_frames=window,fps=fps,head_px=head,
                            common_reference=bool(gv[start:stop,joint].all()),**scores(pp,fps,head))
                        if row["common_reference"]:
                            gt=trajectory_metrics(pp,gg,fps,spectral=False,lag=True)
                            row.update({k:gt[k] for k in ("position_error","velocity_error",
                                "acceleration_error","reference_speed","reference_acceleration","lag_frames")})
                            row["speed_group"]=regime([gt["reference_speed"]],speed_edges)[0]
                        windows.append(row)
                # Compare SPARC's duration/cutoff effects, independent of GT.
                for n in (16,32,64,128):
                    for joint in range(4):
                        for start in range(0,len(g)-n+1,n):
                            if not shared[start:start+n,joint].all():
                                continue
                            pp=p[start:start+n,joint]
                            speed=norm(np.diff(pp,axis=0))*fps
                            for fc in (5.,10.,20.):
                                durations.append(dict(model=model,scenario=scenario,video=video,joint=joint,
                                    start=start,n_frames=n,seconds=(n-1)/fps,cutoff_hz=fc,
                                    sparc_cost=sparc_cost(speed,fps,fc=fc),
                                    stationary=bool(np.all(speed==0))))
    points=pd.concat(point_rows,ignore_index=True)
    windows=pd.DataFrame(windows)
    perturb=pd.DataFrame(perturb)
    if windows.empty or perturb.empty:
        raise ValueError("No complete real trajectory windows/perturbations; review window length and masks")
    ps=pd.DataFrame(summaries)
    out=dict(real_centres=points,real_local_summary=ps,real_windows=windows,
        real_perturbations=perturb,real_bins=bins,detector_scales=scales_frame,
        sparc_duration_cutoff=pd.DataFrame(durations),input_provenance=provenance)
    # Equal video weights, independently of number of frames. Keep coverage.
    ls=ps[ps.joint==-1]
    out["real_local_equal_video_means"]=ls.groupby(["model","scenario","scope"],as_index=False)[list(LOCAL)].mean()
    agg=[]
    for keys,d in windows.groupby(["model","scenario","video"]):
        for metric in METRICS:
            agg.append(dict(zip(("model","scenario","video"),keys),metric=metric,
                n_windows=len(d),n_defined=int(d[metric].notna().sum()),value=mean(d[metric])))
    vw=pd.DataFrame(agg)
    out["real_window_video_means"]=vw
    out["real_window_equal_video_means"]=vw.groupby(["model","scenario","metric"],as_index=False).agg(
        mean=("value","mean"),n_videos=("value","count"),n_windows=("n_windows","sum"),n_defined=("n_defined","sum"))
    # Correlation comparisons based on the same local centres/segments and
    # macro-video bootstrap; never use frame counts as independent samples.
    cor=[]
    def correlations(d,candidates,columns,group_col,scope):
        for keys,x in d.groupby(["scenario",group_col]):
            scenario,group=keys
            for metric in candidates:
                for target in columns:
                    rs=[]
                    for video,vd in x.groupby("video"):
                        # Pairwise finite for each metric; standard SPARC is
                        # additionally compared on common defined windows below.
                        r=rho(vd[metric],vd[target])
                        rs.append(r)
                        cor.append(dict(level="video",scope=scope,scenario=scenario,grouping=group_col,
                            group=group,video=video,metric=metric,target=target,rho=r,n_rows=len(vd)))
                    a=np.asarray(rs,float);a=a[np.isfinite(a)]
                    lo=hi=np.nan
                    if len(a)>1:
                        lo,hi=np.quantile(rng.choice(a,size=(bootstraps,len(a)),replace=True).mean(axis=1),[.025,.975])
                    cor.append(dict(level="macro_video",scope=scope,scenario=scenario,grouping=group_col,
                        group=group,metric=metric,target=target,rho=mean(a),n_videos=len(a),
                        n_rows=len(x),ci_low=lo,ci_high=hi))
    cp=points[points.common_reference].copy()
    cp["all"]="all"
    for group in ("speed_group","acceleration_group","all"):
        correlations(cp,LOCAL,("reference_speed","reference_acceleration","reference_turn_deg",
                     "acceleration_error","velocity_error","position_error"),group,"common_centres")
    ww=windows[windows.common_reference].copy()
    if not ww.empty:
        ww["all"]="all"
        ww["absolute_lag_frames"]=ww.lag_frames.abs()
        for scope,d,metrics in (("common_windows_operational",ww,tuple(k for k in METRICS if k!="sparc_cost")),
                                 ("common_windows_standard_sparc",ww.dropna(subset=list(METRICS)),METRICS)):
            for group in ("speed_group","all"):
                correlations(d,metrics,("reference_speed","reference_acceleration","acceleration_error",
                    "velocity_error","position_error","absolute_lag_frames"),group,scope)
    out["real_correlations"]=pd.DataFrame(cor)
    ids=["snippet","rep","noise_kind"]
    discr=paired_discrimination(perturb,ids,[["reference_kind","noise_kind"],
        ["reference_kind","noise_kind","speed_group"],["reference_kind","noise_kind","video"]])
    out["real_discrimination"]=discr
    out["real_monotonicity"]=monotonicity(perturb,ids)
    # Paired macro-video AUROC differences against original NJ. Resample
    # source-video differences, not windows/replicates as independent data.
    d=discr[discr.grouping=="reference_kind+noise_kind+video"]
    keys=["reference_kind","noise_kind","video","scope","sigma_px"]
    d=d.merge(d[d.metric=="nj"][keys+["auc"]].rename(columns={"auc":"nj_auc"}),on=keys,validate="many_to_one")
    d["delta"]=d.auc-d.nj_auc
    diffs=[]
    for key,z in d.groupby(["reference_kind","noise_kind","scope","sigma_px","metric"]):
        a=z.delta.dropna().to_numpy()
        lo=hi=np.nan
        if len(a)>1:
            lo,hi=np.quantile(rng.choice(a,size=(bootstraps,len(a)),replace=True).mean(axis=1),[.025,.975])
        diffs.append(dict(zip(("reference_kind","noise_kind","scope","sigma_px","metric"),key),
            mean_video_auc_difference_vs_nj=mean(a),n_videos=len(a),ci_low=lo,ci_high=hi))
    out["real_auc_video_differences"]=pd.DataFrame(diffs)
    return out,dict(cohort=cohort,missing=missing,videos=list(refs),window_frames=window,
        reference_note="Historical annotations and cubic proxies are imperfect references, not independent exact truth.")
