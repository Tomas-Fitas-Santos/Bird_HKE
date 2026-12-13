"""Frozen real-video evaluation for the motion-aware metric candidates."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .candidate_real import load_batch
from .real import read_json,PERCENTILES,REGIMES,regime
from .core import point_metrics,mean,rho
from .motion_aware import window_valid,ALL
from .image_motion import TrialGroup,stream_flow,video_frames
from .motion_aware_synthetic import noise_groups,distortion_group,summarize_distortion
from .motion_aware_stats import pair_group,model_group,SCOPES


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def locate_video(entry,video_root=None):
    video=Path(entry["alias"]).stem
    options=[Path(entry["alias"]),Path(entry.get("source",entry["alias"]))]
    if video_root is not None:
        root=Path(video_root)
        options.extend([root/video/f"{video}.mp4",root/f"{video}.mp4"])
    for p in dict.fromkeys(options):
        if p.is_file():
            digest=file_hash(p)
            if digest!=entry["sha256"]:
                raise ValueError(f"Frozen video SHA-256 mismatch: {p}")
            return p,digest
    raise FileNotFoundError(f"No original verified video for {video}; use --video-root. Tried {options}")


def real_runs(batch,allow_pending,seed,window,reps,flow_kwargs,video_root=None,progress=print):
    refs,pred,cohort,scales,missing,provenance=load_batch(batch,allow_pending)
    entries={Path(x["alias"]).stem:x for x in read_json(batch/"video_manifest.json")}
    rng=np.random.default_rng(seed+1)
    speeds=[];accels=[]
    for g,v,fps in refs.values():
        m=point_metrics(g,fps,g)
        mask=window_valid(v,4)[1:-1]
        speeds.extend(m["reference_speed"][mask]);accels.extend(m["reference_acceleration"][mask])
    if not speeds:
        raise ValueError("No visible nine-frame reference centres")
    speed_edges=np.percentile(speeds,PERCENTILES)
    acc_edges=np.percentile(accels,PERCENTILES)
    bins=pd.DataFrame([dict(quantity=quantity,group=label,lower=edges[i],upper=edges[i+1],
         n_centres=int(np.sum(regime(vals,edges)==label)))
        for quantity,edges,vals in (("speed",speed_edges,np.asarray(speeds)),("acceleration",acc_edges,np.asarray(accels)))
        for i,label in enumerate(REGIMES)])
    yield dict(real_input_provenance=provenance,real_bins=bins,
        detector_scales=pd.DataFrame([dict(video=k,detector_scale_px=s[0],valid_box_frames=s[1])
            for k,s in scales.items()]))
    for video,(g,gv,fps) in refs.items():
        progress(f"Real video: {video}")
        path,digest=locate_video(entries[video],video_root)
        head=scales[video][0]
        labels=[];ps=[]
        for scenario,models in cohort.items():
            for model in models:
                p,pv=pred[scenario,model,video]
                ps.append(np.where(pv[...,None],p,np.nan))
                labels.append(dict(video=video,scenario=scenario,model=model))
        model_trials=TrialGroup(0,np.stack(ps,axis=1),labels,head,fps)
        groups=[];distortions=[]
        for start in range(0,len(g)-window+1,window):
            stop=start+window
            raw=np.where(gv[start:stop,:,None],g[start:stop],np.nan)
            if window_valid(gv[start:stop],4).any():
                # Raw annotations only: polynomial fitting would move landmarks
                # away from actual image features and favour a temporal model.
                meta=dict(source="real_annotation",video=video,reference_kind="raw_annotation",
                          snippet=f"{video}:{start}:annotation",start_frame=start)
                groups.extend(noise_groups(raw,head,fps,rng,reps,meta,
                    kinds=("iid","ar1","one_landmark","shared_translation"),start=start))
                # Image fidelity failure cases need complete four-point paths.
                if gv[start:stop].all():
                    d,ref=distortion_group(raw,head,fps,meta)
                    d.start+=start
                    distortions.append((d,ref))
            # Also inject noise into a fixed external reference architecture.
            # This tests discrimination without relying on reference points at all.
            key=("FD","hrnet-w32",video)
            if key in pred:
                base,bv=pred[key]
                if window_valid(bv[start:stop],4).any():
                    rawp=np.where(bv[start:stop,:,None],base[start:stop],np.nan)
                    meta=dict(source="real_prediction",video=video,reference_kind="raw_hrnet_w32_prediction",
                              snippet=f"{video}:{start}:hrnet",start_frame=start)
                    groups.extend(noise_groups(rawp,head,fps,rng,reps,meta,
                        kinds=("iid","ar1","shared_translation"),start=start))
        flow=stream_flow(video_frames(path,fps),[model_trials]+groups+[d for d,_ in distortions],
                         len(g),**flow_kwargs)
        centres,summary=model_group(model_trials,g,gv)
        centres["speed_group"]=np.where(centres.reference_valid,
            regime(centres.reference_speed,speed_edges),"unmatched")
        centres["acceleration_group"]=np.where(centres.reference_valid,
            regime(centres.reference_acceleration,acc_edges),"unmatched")
        paired=[];native=[]
        for group in groups:
            a,b=pair_group(group);paired.append(a);native.append(b)
        results=dict(real_centres=centres,real_model_summary=summary,
                     real_flow_provenance=pd.DataFrame([dict(video=video,path=str(path),sha256=digest,**flow)]))
        if paired:
            results["real_pairs"]=pd.concat(paired,ignore_index=True)
            results["real_native"]=pd.concat(native,ignore_index=True)
        if distortions:
            results["real_distortions"]=pd.concat([summarize_distortion(d,ref) for d,ref in distortions],ignore_index=True)
        yield results
    # Return cohort metadata via a final one-row-per-model CSV rather than
    # relying on a generator return value.
    yield dict(real_cohort=pd.DataFrame([dict(scenario=s,model=m,status="included")
        for s,ms in cohort.items() for m in ms]+[
        dict(scenario=x["scenario"],model=x["model"],status=x["reason"]) for x in missing]))


def real_correlations(centres,seed,bootstraps):
    rng=np.random.default_rng(seed+2)
    rows=[]
    for scope,metrics in SCOPES.items():
        if scope not in centres:
            continue
        d=centres[centres[scope]&centres.reference_valid].copy()
        d["overall"]="all"
        for grouping in ("speed_group","acceleration_group","overall"):
            for (scenario,group),z in d.groupby(["scenario",grouping]):
                if group=="unmatched":
                    continue
                for metric in metrics:
                    for target in ("reference_speed","reference_acceleration","reference_turn_deg",
                                   "position_error","velocity_error","acceleration_error"):
                        rr=[]
                        for video,x in z.groupby("video"):
                            r=rho(x[metric],x[target]);rr.append(r)
                            rows.append(dict(level="video",scope=scope,scenario=scenario,grouping=grouping,
                                group=group,video=video,metric=metric,target=target,rho=r,n_centres=len(x)))
                        a=np.asarray(rr,float);a=a[np.isfinite(a)]
                        lo=hi=np.nan
                        if len(a)>1:
                            lo,hi=np.quantile(rng.choice(a,size=(bootstraps,len(a)),replace=True).mean(axis=1),[.025,.975])
                        rows.append(dict(level="macro_video",scope=scope,scenario=scenario,
                            grouping=grouping,group=group,metric=metric,target=target,rho=mean(a),
                            n_videos=len(a),n_centres=len(z),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)


def video_auc_differences(agg,seed,bootstraps):
    rng=np.random.default_rng(seed+3)
    d=agg[agg.grouping=="source+noise_kind+video"].copy()
    keys=["source","noise_kind","video","scope","sigma_px"]
    d=d.merge(d[d.metric=="nj"][keys+["auc"]].rename(columns={"auc":"nj_auc"}),on=keys,validate="many_to_one")
    d["delta"]=d.auc-d.nj_auc
    rows=[]
    for key,z in d.groupby(["source","noise_kind","scope","sigma_px","metric"]):
        a=z.delta.dropna().to_numpy();lo=hi=np.nan
        if len(a)>1:
            lo,hi=np.quantile(rng.choice(a,size=(bootstraps,len(a)),replace=True).mean(axis=1),[.025,.975])
        rows.append(dict(zip(("source","noise_kind","scope","sigma_px","metric"),key),
            mean_video_auc_difference_vs_nj=mean(a),n_videos=len(a),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)
