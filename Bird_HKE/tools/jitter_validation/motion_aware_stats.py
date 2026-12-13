"""Shared-support comparisons for motion-aware candidates."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .core import mean, auc_clean_corrupt, rho, norm, point_metrics
from .motion_aware import BASE,TEMPORAL,GEOMETRIC,COORD,IMAGE,ALL,coordinate_scores,window_valid,valid_points

SCOPES={
    "temporal_common":BASE+TEMPORAL,
    "coordinate_common":COORD,
    "image_temporal_common":BASE+TEMPORAL+IMAGE,
    "image_common":ALL,
}


def evaluate_group(group):
    vals,selected=coordinate_scores(group.poses,group.fps,group.head)
    if group.forward is not None:
        vals.update(group.image_scores())
    # All candidates use the same nine-frame per-landmark support, even
    # those with shorter formulas. Never cross an unavailable frame.
    valid=window_valid(valid_points(group.poses),4)
    return {k:np.where(valid,x,np.nan) for k,x in vals.items()},valid,selected


def pair_group(group):
    """Vectorized paired comparisons with common temporal support.

    Clean/noisy pairs can have different flow reliability. Intersect their
    masks before computing both scores, and report how much support was lost.
    """
    vals,valid,selected=evaluate_group(group)
    clean={x["rep"]:i for i,x in enumerate(group.labels) if x["sigma_px"]==0}
    noisy=[i for i,x in enumerate(group.labels) if x["sigma_px"]!=0]
    baseline=[clean[group.labels[i]["rep"]] for i in noisy]
    labels=pd.DataFrame([group.labels[i] for i in noisy])
    eligible=valid[:,noisy]&valid[:,baseline]
    axes=(0,2)
    ne=eligible.sum(axis=axes)
    out=[]; support=[]
    def avg(a,mask):
        count=mask.sum(axis=axes)
        total=np.where(mask,a,0.).sum(axis=axes)
        return np.divide(total,count,out=np.full(len(noisy),np.nan),where=count>0)
    pairs={k:(x[:,baseline],x[:,noisy]) for k,x in vals.items()}
    for k,(a,b) in pairs.items():
        ca=eligible&np.isfinite(a); cb=eligible&np.isfinite(b)
        support.append(labels.assign(metric=k,n_eligible=ne,
            clean_n=ca.sum(axis=axes),noisy_n=cb.sum(axis=axes),
            clean_native=avg(a,ca),noisy_native=avg(b,cb)))
    for scope,metrics in SCOPES.items():
        if any(k not in vals for k in metrics):
            continue
        mask=eligible.copy()
        for k in metrics:
            a,b=pairs[k]
            mask &= np.isfinite(a)&np.isfinite(b)
        n=mask.sum(axis=axes)
        coverage=np.divide(n,ne,out=np.full(len(noisy),np.nan),where=ne>0)
        for k in metrics:
            a,b=pairs[k]
            out.append(labels.assign(scope=scope,metric=k,n_centres=n,
                n_eligible=ne,n_possible=(len(group.poses)-8)*4,
                coverage=coverage,clean_score=avg(a,mask),noisy_score=avg(b,mask),
                local_decrease=avg(b<a-1e-10,mask),local_increase=avg(b>a+1e-10,mask)))
    return pd.concat(out,ignore_index=True),pd.concat(support,ignore_index=True)


def aggregate_pairs(frame,groupings):
    """AUC on paired-support sequence means, separately by scope and noise."""
    out=[]
    for columns in groupings:
        keys=list(columns)+["scope","metric","sigma_px"]
        for key,d in frame.groupby(keys,dropna=False):
            a=d.clean_score.to_numpy();b=d.noisy_score.to_numpy()
            valid=np.isfinite(a)&np.isfinite(b)
            delta=b[valid]-a[valid]
            out.append(dict(grouping="+".join(columns),**dict(zip(keys,key)),
                n_pairs=len(d),n_defined=int(valid.sum()),
                pair_coverage=float(valid.mean()),
                centre_coverage=d.n_centres.sum()/d.n_eligible.sum() if d.n_eligible.sum() else np.nan,
                auc=auc_clean_corrupt(a[valid],b[valid]),
                paired_increase=mean(delta>1e-10),paired_decrease=mean(delta<-1e-10),
                paired_tie=mean(abs(delta)<=1e-10),local_decrease=mean(d.local_decrease)))
    return pd.DataFrame(out)


def monotonic_pairs(frame,ids):
    """Strict monotonicity only if every level uses the full eligible support."""
    keys=list(ids)+["scope","metric"]
    z=frame.pivot(index=keys,columns="sigma_px",
                  values=["noisy_score","clean_score","n_centres","n_eligible"])
    x=z["noisy_score"].to_numpy()
    a=z["clean_score"].to_numpy()
    n=z["n_centres"].to_numpy();ne=z["n_eligible"].to_numpy()
    valid=np.isfinite(x).all(axis=1)&np.isfinite(a).all(axis=1)
    full=(n==ne).all(axis=1)&(ne==ne[:,:1]).all(axis=1)&(ne[:,0]>0)
    dif=np.diff(np.column_stack((a[:,0],x)),axis=1)
    out=z.index.to_frame(index=False)
    out["all_levels_defined"]=valid
    out["full_common_support"]=full
    out["nondecreasing"]=np.where(valid&full,(dif>=-1e-10).all(axis=1),np.nan)
    out["strictly_increasing"]=np.where(valid&full,(dif>1e-10).all(axis=1),np.nan)
    out["conditional_nondecreasing"]=np.where(valid,(dif>=-1e-10).all(axis=1),np.nan)
    return out


def cross_conditions(frame,condition_cols,levels=(.25,1.,4.)):
    """Cross-motion discrimination using finite paired-support means.

    Clean sequence means can differ across noise levels due to gating;
    compare only at a fixed level and record support coverage.
    """
    rows=[]
    d=frame[frame.sigma_px.isin(levels)]
    for keys,z in d.groupby(["scope","metric","noise_kind","sigma_px"],dropna=False):
        conditions=list(z.groupby(condition_cols,dropna=False))
        for a,c in conditions:
            for b,n in conditions:
                if not isinstance(a,tuple):
                    a=(a,)
                if not isinstance(b,tuple):
                    b=(b,)
                cc=c.clean_score.dropna();nn=n.noisy_score.dropna()
                rows.append(dict(zip(("scope","metric","noise_kind","sigma_px"),keys),
                    **{"clean_"+k:v for k,v in zip(condition_cols,a)},
                    **{"noisy_"+k:v for k,v in zip(condition_cols,b)},
                    n_clean=len(cc),n_noisy=len(nn),
                    clean_coverage=mean(c.coverage),noisy_coverage=mean(n.coverage),
                    auc=auc_clean_corrupt(cc,nn)))
    return pd.DataFrame(rows)


def model_group(group,g,gv):
    """Raw-model local rows and per-video summaries; reference used only
    for the diagnostic correlations and the optional matched-reference mask.
    """
    vals,valid,selected=evaluate_group(group)
    p=group.poses
    rows=[]; summaries=[]
    n=len(p)
    # Reference visibility never enters the primary GT-independent scores.
    rv=window_valid(gv,4)
    for scenario in sorted({x["scenario"] for x in group.labels}):
        inds=[i for i,x in enumerate(group.labels) if x["scenario"]==scenario]
        common_pred=valid[:,inds].all(axis=1)
        masks={}
        for scope,metrics in SCOPES.items():
            if any(k not in vals for k in metrics):
                continue
            mask=common_pred.copy()
            for k in metrics:
                mask &= np.isfinite(vals[k][:,inds]).all(axis=1)
            masks[scope]=mask
        for i in inds:
            meta=group.labels[i]
            ref=point_metrics(p[:,i],group.fps,g)
            ii,jj=np.where(valid[:,i])
            df=pd.DataFrame(dict(**meta,frame=ii,joint=jj,
                reference_valid=rv[ii,jj],adaptive_window=selected[:,i][ii,jj]))
            for k,x in vals.items():
                df[k]=x[:,i][ii,jj]
            for k in ("reference_speed","reference_acceleration","reference_turn_deg",
                      "acceleration_error","velocity_error","position_error"):
                q=np.full(gv.shape,np.nan)
                q[1:-1]=ref[k]
                df[k]=np.where(rv[ii,jj],q[ii,jj],np.nan)
            for scope,mask in masks.items():
                df[scope]=mask[ii,jj]
            rows.append(df)
            for k,x in vals.items():
                masks_here={"native":valid[:,i]&np.isfinite(x[:,i])}
                for scope,mask in masks.items():
                    if k in SCOPES[scope]:
                        masks_here[scope]=mask
                        masks_here[scope+"_reference"]=mask&rv
                for scope,mask in masks_here.items():
                    for joint in (-1,0,1,2,3):
                        jm=mask if joint==-1 else mask&(np.arange(4)[None,:]==joint)
                        eligible=valid[:,i] if scope=="native" else common_pred
                        if scope.endswith("_reference"):
                            eligible=eligible&rv
                        if joint!=-1:
                            eligible=eligible&(np.arange(4)[None,:]==joint)
                        ne=int(eligible.sum())
                        summaries.append(dict(**meta,scope=scope,metric=k,joint=joint,
                            n_centres=int(jm.sum()),n_eligible=ne,
                            coverage=float(jm.sum()/ne) if ne else np.nan,value=mean(x[:,i][jm])))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(summaries)
