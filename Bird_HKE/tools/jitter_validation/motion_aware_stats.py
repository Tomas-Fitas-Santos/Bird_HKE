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
    """One row per perturbation, candidate, scope, with paired common mask.

    Clean/noisy pairs can have different flow reliability. Intersect their
    masks before computing both scores, and report how much support was lost.
    This is essential: the metric must not benefit from dropping hard errors.
    """
    vals,valid,selected=evaluate_group(group)
    clean={x["rep"]:i for i,x in enumerate(group.labels) if x["sigma_px"]==0}
    out=[]; support=[]
    for i,meta in enumerate(group.labels):
        if meta["sigma_px"]==0:
            continue
        j=clean[meta["rep"]]
        eligible=valid[:,i]&valid[:,j]
        # Native means and coverage (not the primary cross-metric comparison).
        for k,x in vals.items():
            a=x[:,j];b=x[:,i]
            ca=eligible&np.isfinite(a); cb=eligible&np.isfinite(b)
            support.append(dict(**meta,metric=k,n_eligible=int(eligible.sum()),
                clean_n=int(ca.sum()),noisy_n=int(cb.sum()),
                clean_native=mean(a[ca]),noisy_native=mean(b[cb])))
        for scope,metrics in SCOPES.items():
            if any(k not in vals for k in metrics):
                continue
            mask=eligible.copy()
            for k in metrics:
                mask &= np.isfinite(vals[k][:,i])&np.isfinite(vals[k][:,j])
            n=int(mask.sum());ne=int(eligible.sum())
            for k in metrics:
                a=vals[k][:,j][mask];b=vals[k][:,i][mask]
                out.append(dict(**meta,scope=scope,metric=k,
                    n_centres=n,n_eligible=ne,n_possible=(len(group.poses)-8)*4,
                    coverage=n/ne if ne else np.nan,
                    clean_score=mean(a),noisy_score=mean(b),
                    local_decrease=mean(b<a-1e-10),
                    local_increase=mean(b>a+1e-10)))
    return pd.DataFrame(out),pd.DataFrame(support)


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
    """Compare successive noise levels only when their centre support counts
    equal the full eligible counts. Otherwise report monotonicity separately
    as conditional on varying coverage, not as strict same-centre evidence.
    """
    rows=[]
    for key,d in frame.groupby(list(ids)+["scope","metric"],dropna=False):
        d=d.sort_values("sigma_px")
        x=d.noisy_score.to_numpy()
        if len(x)==0:
            continue
        # A true clean-to-noisy monotonicity comparison also includes the
        # clean score. Pair-specific clean means can differ when gating.
        valid=np.isfinite(x).all() and np.isfinite(d.clean_score).all()
        full=bool((d.n_centres==d.n_eligible).all() and d.n_eligible.nunique()==1
                  and d.n_eligible.iloc[0]>0)
        dif=np.diff(np.r_[d.clean_score.iloc[0],x]) if valid else np.array([np.nan])
        rows.append(dict(zip(list(ids)+["scope","metric"],key),
            all_levels_defined=valid,full_common_support=full,
            nondecreasing=bool((dif>=-1e-10).all()) if valid and full else np.nan,
            strictly_increasing=bool((dif>1e-10).all()) if valid and full else np.nan,
            conditional_nondecreasing=bool((dif>=-1e-10).all()) if valid else np.nan))
    return pd.DataFrame(rows)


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
