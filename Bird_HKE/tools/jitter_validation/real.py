"""Read-only validation on the frozen video batch and annotated trajectory snippets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from model_paths import FINAL_MODEL_IDS, ADDITIONAL_FD_MODEL_FOLDERS, run_relative
from .core import EPSILONS, point_metrics, trajectory_metrics, triplets, norm, mean, rho
from .synthetic import NOISE, discrimination, monotonicity

PERCENTILES = (0,10,45,75,95,100)
REGIMES = ("very_slow","slow","normal","fast","very_fast")
PENDING = {"hrformer-b","hrvmamba-base"}
CORRELATES = ("raw_acceleration","acceleration_error","velocity_error","position_error",
              "reference_speed","reference_acceleration","reference_turn_deg","reference_nj")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_reference(batch,record):
    video=Path(record["alias"]).stem
    path=batch/"ground_truth"/f"{video}.json"
    if not path.is_file():
        path=Path(record["ground_truth_snapshot"])
    if sha(path)!=record["ground_truth_sha256"]:
        raise ValueError(f"Reference hash mismatch: {path}")
    rows=read_json(path)
    if len(rows)!=int(record["frames"]):
        raise ValueError(f"Reference frame count mismatch: {path}")
    points=[]; visible=[]
    for row in rows:
        p=np.asarray(row["joints"],float)
        v=np.asarray(row["joints_vis"],float).reshape(-1)
        if p.shape!=(4,2) or v.shape!=(4,):
            raise ValueError(f"Bad annotation shape in {path}")
        valid=np.isfinite(p).all(axis=1)&(p>=0).all(axis=1)
        if row.get("joints_valid") is not None:
            valid &= np.asarray(row["joints_valid"]).reshape(4)>0
        else:
            valid &= np.any(p!=0,axis=1)|(v>0)
        points.append(p)
        visible.append(valid&(v>0))
    return video,np.asarray(points),np.asarray(visible),float(record["fps"]),path


def regime(values,edges):
    values=np.asarray(values,float)
    # Tied percentile boundaries remain tied; report empty groups rather
    # than artificially splitting identical speeds.
    ids=np.searchsorted(edges[1:-1],values,side="left")
    return np.asarray(REGIMES,dtype=object)[ids]


def file_rows(p,g,valid_pred,valid_ref,fps,common,edges,acc_edges):
    m=point_metrics(p,fps,g)
    all_valid=triplets(valid_pred)
    matched=triplets(valid_pred&valid_ref)
    i,j=np.where(all_valid)
    rows=pd.DataFrame({"frame":i+1,"joint":j})
    for key in ("nj","raw_acceleration","second_difference","chord_px","speed"):
        rows[key]=m[key][i,j]
    for key in CORRELATES:
        if key in rows:
            continue
        rows[key]=np.where(matched[i,j],m[key][i,j],np.nan)
    rows["matched_reference"]=matched[i,j]
    rows["common_reference"]=common[i,j]
    rows["speed_group"]=np.where(matched[i,j],regime(m["reference_speed"][i,j],edges),"unmatched")
    rows["acceleration_group"]=np.where(matched[i,j],regime(m["reference_acceleration"][i,j],acc_edges),"unmatched")
    return rows


def real_validation(batch,allow_pending,seed,bootstraps=2000,window=32,snippet_reps=20):
    manifest=read_json(batch/"video_manifest.json")
    source_rows=[]
    refs={}
    for entry in manifest:
        video,g,v,fps,path=load_reference(batch,entry)
        if video in refs or fps<=0 or not np.isfinite(fps):
            raise ValueError(f"Invalid video manifest entry: {video}")
        refs[video]=(g,v,fps)
        source_rows.append(dict(kind="reference",video=video,path=str(path),sha256=sha(path)))
    if not refs:
        raise ValueError("No reference videos")
    dashboard=pd.read_csv(batch/"comparison_metrics.csv",dtype={"seed":str})
    dashboard=dashboard[(dashboard.phase=="initial")&(dashboard.status=="completed")]
    completed=set(zip(dashboard.model,dashboard.scenario,dashboard.seed,dashboard.video))
    cohort={}
    predictions={}
    missing=[]
    for scenario in ("FD","OS","CS"):
        for model in FINAL_MODEL_IDS:
            if scenario!="FD" and model in ADDITIONAL_FD_MODEL_FOLDERS:
                continue
            folder=batch/"results"/run_relative(model,scenario)
            relative=run_relative(model,scenario)
            model_folder="/".join(relative.parts[:-2])
            paths=[folder/video/"pose_coordinates.npz" for video in refs]
            registered=[(model_folder,scenario,"seed_2026",video) in completed for video in refs]
            exists=[p.is_file() for p in paths]
            if model in PENDING and allow_pending and not any(registered) and not any(exists):
                missing.append(dict(model=model,scenario=scenario,reason="pending training/evaluation"))
                continue
            if not all(exists) or not all(registered):
                raise ValueError(f"Incomplete or unregistered raw predictions: {model}/{scenario}, files={exists}, registered={registered}")
            cohort.setdefault(scenario,[]).append(model)
            for video,path in zip(refs,paths):
                g,v,fps=refs[video]
                with np.load(path,allow_pickle=False) as data:
                    p=np.asarray(data["initial"],float)
                    if p.shape!=g.shape or not np.isclose(float(data["fps"]),fps,rtol=1e-6,atol=1e-6):
                        raise ValueError(f"Coordinate shape/FPS mismatch: {path}")
                valid=np.isfinite(p).all(axis=2)&(p>=0).all(axis=2)
                if not triplets(valid).any():
                    raise ValueError(f"No valid predicted triplets: {path}")
                # Independently reconcile the exact raw prediction NJ recorded
                # by the original evaluator. No use of final/filtered poses.
                calc=mean(point_metrics(p,fps)["nj"][triplets(valid)])
                saved=dashboard[(dashboard.model==model_folder)&(dashboard.scenario==scenario)&
                                (dashboard.seed=="seed_2026")&(dashboard.video==video)]
                if len(saved)!=1:
                    raise ValueError(f"Ambiguous dashboard row: {path}")
                previous=float(saved.iloc[0]["normalized_jitter_legacy"] if "normalized_jitter_legacy" in saved.columns else saved.iloc[0]["normalized_jitter"])
                if not np.isclose(calc,previous,rtol=2e-6,atol=1e-8):
                    raise ValueError(f"Saved raw NJ mismatch: {path}: {calc} vs {previous}")
                predictions[(scenario,model,video)]=(p,valid)
                source_rows.append(dict(kind="raw_prediction",model=model,scenario=scenario,
                    video=video,path=str(path),sha256=sha(path),recomputed_nj=calc,archived_nj=previous))
    # Define bins exactly once from visible reference triplets, not repeated
    # model predictions. Use mean adjacent SPEED, not net chord magnitude.
    speed_values=[]; acceleration_values=[]
    for g,v,fps in refs.values():
        m=point_metrics(g,fps,g)
        mask=triplets(v)
        speed_values.extend(m["reference_speed"][mask])
        acceleration_values.extend(m["reference_acceleration"][mask])
    if not speed_values:
        raise ValueError("No visible reference triplets")
    edges=np.percentile(speed_values,PERCENTILES)
    acc_edges=np.percentile(acceleration_values,PERCENTILES)
    bins=pd.DataFrame([dict(quantity=quantity,group=label,percentile_low=PERCENTILES[i],
                percentile_high=PERCENTILES[i+1],lower=e[i],upper=e[i+1],
                n_reference_triplets=int(np.sum(regime(vals,e)==label)))
            for quantity,e,vals in (("speed_px_s",edges,np.asarray(speed_values)),
                                     ("acceleration_px_s2",acc_edges,np.asarray(acceleration_values)))
            for i,label in enumerate(REGIMES)])
    frames=[];windows=[];epsilon=[];summary=[];snippets=[]
    rng=np.random.default_rng(seed+1)
    for video,(g,v,fps) in refs.items():
        # Non-overlapping windows; raw annotations and cubic fitted proxy
        # are both retained. These are pseudo-references, not exact truth.
        for joint in range(4):
            for start in range(0,len(g)-window+1,window):
                stop=start+window
                if not v[start:stop,joint].all():
                    continue
                raw=g[start:stop,joint]
                t=np.linspace(-1,1,window)
                fit=np.polynomial.polynomial.polyval(t,np.polynomial.polynomial.polyfit(t,raw,3)).T
                # polyval with tensor=True returns coordinates x time.
                if fit.shape!=raw.shape:
                    raise ValueError(f"Polynomial shape mismatch {fit.shape}")
                raw_speed=mean(point_metrics(raw,fps,raw)["reference_speed"])
                label=regime([raw_speed],edges)[0]
                for rep in range(snippet_reps):
                    noise=rng.standard_normal(raw.shape)
                    for ref_kind,ref in (("raw_annotation",raw),("cubic_proxy",fit)):
                        for sigma in NOISE:
                            m=trajectory_metrics(ref+sigma*noise,ref,fps)
                            snippets.append(dict(video=video,joint=joint,start=start,
                                snippet=f"{video}:{joint}:{start}:{ref_kind}",
                                reference_kind=ref_kind,motion=label,noise_kind="iid",rep=rep,
                                sigma_px=sigma,raw_reference_speed=raw_speed,
                                fit_rmse_px=float(np.sqrt(np.mean(norm(raw-fit)**2))),**m))
        for scenario,models in cohort.items():
            shared=v.copy()
            for model in models:
                shared &= predictions[scenario,model,video][1]
            common=triplets(shared)
            for model in models:
                p,pv=predictions[scenario,model,video]
                m=point_metrics(p,fps,g)
                rows=file_rows(p,g,pv,v,fps,common,edges,acc_edges)
                rows.insert(0,"video",video);rows.insert(0,"scenario",scenario);rows.insert(0,"model",model)
                frames.append(rows)
                for scope,mask in (("all_predicted",triplets(pv)),("matched_reference",triplets(pv&v)),
                                   ("common_reference",common)):
                    for joint in (-1,0,1,2,3):
                        jm=mask if joint==-1 else mask & (np.arange(4)[None,:]==joint)
                        # All-predicted scope deliberately has no GT-dependent values.
                        metrics=("nj","raw_acceleration") if scope=="all_predicted" else ("nj","raw_acceleration","acceleration_error","velocity_error","position_error")
                        summary.append(dict(model=model,scenario=scenario,video=video,scope=scope,
                            joint=joint,n_triplets=int(jm.sum()),
                            **{k:mean(m[k][jm]) for k in metrics}))
                    for eps in EPSILONS:
                        vals=m["second_difference"]/(m["chord_px"]+eps)
                        epsilon.append(dict(model=model,scenario=scenario,video=video,scope=scope,
                            epsilon_px=eps,n_triplets=int(mask.sum()),nj=mean(vals[mask]),
                            epsilon_dominated_fraction=mean((m["chord_px"]<=eps)[mask])))
                # Standard MPJVE over all adjacent pairs on common validity.
                pair=shared[:-1]&shared[1:]
                ve=norm(np.diff(p,axis=0)-np.diff(g,axis=0))*fps
                summary[-5]["note"]="Triplet velocity error averages two adjacent pair errors"
                for joint in (-1,0,1,2,3):
                    pm=pair if joint==-1 else pair&(np.arange(4)[None,:]==joint)
                    summary.append(dict(model=model,scenario=scenario,video=video,
                        scope="common_reference_pairs",joint=joint,n_pairs=int(pm.sum()),velocity_error=mean(ve[pm])))
                for joint in range(4):
                    for start in range(0,len(g)-window+1,window):
                        stop=start+window
                        if not shared[start:stop,joint].all():
                            continue
                        pp,gg=p[start:stop,joint],g[start:stop,joint]
                        w=trajectory_metrics(pp,gg,fps,lag=True)
                        windows.append(dict(model=model,scenario=scenario,video=video,joint=joint,start=start,
                            frames=window,fps=fps,speed_group=regime([w["reference_speed"]],edges)[0],**w))
    f=pd.concat(frames,ignore_index=True)
    w=pd.DataFrame(windows)
    correlations=[]
    # Macro-average source-video correlations and resample whole source videos.
    # These are descriptive; five videos cannot establish population-level validity.
    def correlate(data,group_col,cols,scope):
        for (scenario,group),d in data.groupby(["scenario",group_col]):
            if group=="unmatched":
                continue
            for metric in cols:
                video_rhos=[]
                for video,vd in d.groupby("video"):
                    r=rho(vd.nj,vd[metric])
                    video_rhos.append(r)
                    correlations.append(dict(level="video",scope=scope,scenario=scenario,grouping=group_col,
                        group=group,video=video,metric=metric,rho=r,n_rows=len(vd)))
                vr=np.asarray(video_rhos)
                vr=vr[np.isfinite(vr)]
                ci=(np.nan,np.nan)
                if len(vr)>=2:
                    samples=rng.choice(vr,size=(bootstraps,len(vr)),replace=True).mean(axis=1)
                    ci=np.quantile(samples,[.025,.975])
                correlations.append(dict(level="macro_video",scope=scope,scenario=scenario,grouping=group_col,
                    group=group,metric=metric,rho=mean(vr),pooled_rho=rho(d.nj,d[metric]),
                    n_rows=len(d),n_videos=len(vr),ci_low=ci[0],ci_high=ci[1]))
    matched=f[f.common_reference]
    for group in ("speed_group","acceleration_group"):
        correlate(matched,group,CORRELATES,"common_triplets")
    if len(w):
        correlate(w,"speed_group",["raw_acceleration","acceleration_error","velocity_error","position_error",
                                    "spectral_raw","spectral_residual","lag_frames"],"common_windows")
        # Absolute lag is an error magnitude; signed lag remains in raw exports.
        w["absolute_lag_frames"]=w.lag_frames.abs()
        correlate(w,"speed_group",["absolute_lag_frames"],"common_windows")
    # Per-model and per-keypoint relationships (no pseudo-replicated p-values).
    detailed=[]
    for keys,d in matched.groupby(["scenario","model","video","joint","speed_group"]):
        for metric in CORRELATES:
            detailed.append(dict(zip(("scenario","model","video","joint","speed_group"),keys),
                                 metric=metric,rho=rho(d.nj,d[metric]),n_rows=len(d)))
    snippets=pd.DataFrame(snippets)
    outputs=dict(real_triplets=f,real_windows=w,real_summary=pd.DataFrame(summary),
        real_epsilon=pd.DataFrame(epsilon),real_bins=bins,real_correlations=pd.DataFrame(correlations),
        real_correlations_detailed=pd.DataFrame(detailed),real_perturbations=snippets,
        input_provenance=pd.DataFrame(source_rows))
    if len(snippets):
        # Split proxy type for all discrimination statistics; don't mix
        # potentially noisy reference and fitted proxy.
        outputs["real_perturbation_discrimination"]=pd.concat([
            discrimination(d,("motion","noise_kind")).assign(reference_kind=kind)
            for kind,d in snippets.groupby("reference_kind")],ignore_index=True)
        outputs["real_perturbation_monotonicity"]=monotonicity(snippets,["snippet","rep"])
    return outputs,dict(cohort=cohort,missing=missing,video_count=len(refs),
                        source_video_ids=list(refs),window_frames=window,
                        snippet_noise_repetitions=snippet_reps,bootstrap_repetitions=bootstraps,
                        reference_warning="Historical annotations may contain model-assisted annotation noise; fitted snippets are proxy references, not independent truth.")
