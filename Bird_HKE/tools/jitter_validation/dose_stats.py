"""Summaries of paired dose response; no pooled cross-motion selection."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .core import norm,auc_clean_corrupt
from .dose_metrics import LEVELS,METRICS,ENERGY,local_costs,common_valid,aggregate
from .dose_experiments import noise_batch

LEVELS_ARRAY=np.asarray(LEVELS)
LOCAL_DIAGNOSTICS=("nj","nj_context","nj_paired","nj_balanced","nj_balanced_context",
                   "nj_rms_scale","nj_energy_scale","nj_rms_jerk_scale","nj_rms_residual_scale")


def _tolerance(x):
    # Unit-aware floating-point tie tolerance, never an arbitrary px cutoff.
    return 1e-12*np.maximum(1e-12,np.max(np.abs(x),axis=-1,keepdims=True))


def response_summary(values,meta):
    """values: (repetition, dose) for one candidate and fixed baseline."""
    x=np.asarray(values,float)
    if x.ndim!=2 or x.shape[1]!=len(LEVELS) or not np.isfinite(x).all():
        raise ValueError(f"Bad dose matrix: {x.shape}")
    tol=_tolerance(x)
    diff=np.diff(x,axis=1)
    up=diff>tol;down=diff< -tol
    mu=x.mean(axis=0)
    md=np.diff(mu)
    mtol=float(_tolerance(mu[None])[0,0])
    positive=np.maximum(diff,0).sum(axis=1)
    negative=np.maximum(-diff,0).sum(axis=1)
    total=positive+negative
    down_frac=np.divide(negative,total,out=np.zeros_like(total),where=total>tol[:,0])
    span=x.max(axis=1)-x.min(axis=1)
    worst_drop=np.maximum(0,-diff.min(axis=1))
    relative_drop=np.divide(worst_drop,span,out=np.zeros_like(span),where=span>tol[:,0])
    # Dimensionless response slope ratio; finite positive low-dose slope
    # required. A negative high-dose slope is not silently clipped.
    low=(x[:,7]-x[:,0])/(LEVELS[7]-LEVELS[0])  # 0 -> 1 px
    high=(x[:,-1]-x[:,11])/(LEVELS[-1]-LEVELS[11]) # 4 -> 8 px
    ratio=np.divide(high,low,out=np.full_like(high,np.nan),where=low>tol[:,0])
    mean_low=(mu[7]-mu[0])/LEVELS[7]
    mean_high=(mu[-1]-mu[11])/(LEVELS[-1]-LEVELS[11])
    # Spearman along ordered doses; ties retained. Flat paths undefined.
    ranks=rankdata(x,axis=1)
    centred=ranks-ranks.mean(axis=1,keepdims=True)
    t=np.arange(len(LEVELS),dtype=float);t-=t.mean()
    den=np.linalg.norm(centred,axis=1)*np.linalg.norm(t)
    rr=np.divide(centred@t,den,out=np.full(len(x),np.nan),where=den>0)
    def finite_mean(z):
        z=z[np.isfinite(z)]
        return float(z.mean()) if len(z) else np.nan
    summary=dict(**meta,repetitions=len(x),
        expected_nondecreasing=bool((md>=-mtol).all()),
        expected_strictly_increasing=bool((md>mtol).all()),
        expected_decreasing_steps=int((md<-mtol).sum()),
        paired_nondecreasing=float((~down.any(axis=1)).mean()),
        paired_strictly_increasing=float(up.all(axis=1).mean()),
        adjacent_increase=float(up.mean()),adjacent_decrease=float(down.mean()),
        adjacent_tie=float((~up&~down).mean()),
        mean_downward_variation=float(down_frac.mean()),
        mean_relative_worst_drop=float(relative_drop.mean()),
        mean_spearman=finite_mean(rr),defined_spearman=int(np.isfinite(rr).sum()),
        clean_mean=mu[0],max_dose_mean=mu[-1],mean_dose_gain=mu[-1]-mu[0],
        mean_low_slope=mean_low,mean_high_slope=mean_high,
        high_to_low_slope_ratio=mean_high/mean_low if mean_low>mtol else np.nan,
        median_trial_slope_ratio=float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else np.nan,
        fraction_positive_final_gain=float((x[:,-1]-x[:,0]>tol[:,0]).mean()))
    curves=[];adj=[]
    # Batch quantiles and Mann-Whitney ranks across dose columns.
    # This is identical to the scalar rank-based AUC, including half ties.
    n=len(x)
    delta_all=x-x[:,:1]
    lo_all,hi_all=np.quantile(x,[.025,.975],axis=0)
    dlo_all,dhi_all=np.quantile(delta_all,[.025,.975],axis=0)
    step_lo,step_hi=np.quantile(diff,[.025,.975],axis=0)
    auc_zero=(rankdata(np.concatenate((np.broadcast_to(x[:,:1],x.shape),x),axis=0),axis=0)[n:].sum(axis=0)-n*(n+1)/2)/(n*n)
    auc_step=(rankdata(np.concatenate((x[:,:-1],x[:,1:]),axis=0),axis=0)[n:].sum(axis=0)-n*(n+1)/2)/(n*n)
    # Empirical spread, not a population confidence interval.
    for i,lev in enumerate(LEVELS):
        delta=delta_all[:,i]
        lo,hi=lo_all[i],hi_all[i]
        dlo,dhi=dlo_all[i],dhi_all[i]
        curves.append(dict(**meta,sigma_px=lev,n=len(x),mean=mu[i],
            sd=float(x[:,i].std(ddof=1)) if len(x)>1 else np.nan,p025=lo,p975=hi,
            mean_change=float(delta.mean()),change_p025=dlo,change_p975=dhi,
            paired_increase_vs_zero=float((delta>tol[:,0]).mean()),
            paired_decrease_vs_zero=float((delta<-tol[:,0]).mean()),
            auc_vs_zero=float(auc_zero[i])))
        if i:
            d=diff[:,i-1]
            adj.append(dict(**meta,from_sigma_px=LEVELS[i-1],to_sigma_px=lev,
                expected_increase=bool(md[i-1]>mtol),mean_delta=float(d.mean()),
                p025=float(step_lo[i-1]),p975=float(step_hi[i-1]),
                paired_increase=float(up[:,i-1].mean()),paired_decrease=float(down[:,i-1].mean()),
                paired_tie=float((~up[:,i-1]&~down[:,i-1]).mean()),
                auc=float(auc_step[i-1])))
    return summary,curves,adj


def dose_case(g,meta,rng,reps,kinds,batch_reps=12,save_trials=False,epsilon=1.,alpha=.01):
    """Evaluate every dose on unchanged valid support, one fixed motion.

    g shape T,J,2. A batch shape T,B,dose,J,2 keeps peak memory bounded.
    Full sequences are scored over all valid centres and joints.
    """
    g=np.asarray(g,float)
    valid=np.isfinite(g).all(axis=-1)
    fixed=common_valid(valid)
    ncentres=int(fixed.sum())
    if not ncentres:
        raise ValueError("No common seven-frame centres")
    mask=fixed[:,None,None,:]
    fps,L=float(meta["fps"]),float(meta["L"])
    totals=[];curves=[];adjacent=[];energy=[];local=[];trials=[]
    for kind in kinds:
        samples={k:[] for k in METRICS}
        actual=[];local_parts={k:[] for k in LOCAL_DIAGNOSTICS}
        # Diagnostics: exact antithetic expectation identity for fixed scale
        # energy. This is separate from the independent-noise primary test.
        anti={k:[] for k in ENERGY};unit={k:[] for k in ENERGY}
        base=aggregate(local_costs(g,fps,L,epsilon,alpha),fixed,axes=(0,1))
        for start in range(0,reps,batch_reps):
            b=min(batch_reps,reps-start)
            e=noise_batch(g,rng,kind,b)
            p=g[:,None,None,:,:]+e[:,:,None,:,:]*LEVELS_ARRAY[None,None,:,None,None]
            vals=local_costs(p,fps,L,epsilon,alpha)
            score=aggregate(vals,mask,axes=(0,3))
            for k,x in score.items():
                samples[k].append(x)
            # Actual RMS Euclidean displacement on the original valid
            # observations, not just eligible centres. Unit patterns are
            # fixed, so actual RMS grows exactly linearly with nominal dose.
            q=np.where(valid[:,None,:],norm(e)**2,0.)
            actual.append(np.sqrt(q.sum(axis=(0,2))/valid.sum()))
            for k in LOCAL_DIAGNOSTICS:
                x=vals[k]
                if k in ENERGY:
                    x=x*x
                tol=1e-12*np.maximum(1e-12,np.max(np.where(mask,np.abs(x),0.),axis=2,keepdims=True))
                down=(np.diff(x,axis=2)<-tol)&mask
                local_parts[k].append(down.sum(axis=(0,3))/ncentres)
            del vals,p,score
            # Linear-difference energies only: the +- error pair is an
            # algebraic diagnostic of the expectation identity, not an
            # extra independently sampled trial or selection criterion.
            u=aggregate(local_costs(e,fps,L,epsilon,alpha),fixed[:,None,:],axes=(0,2))
            minus=g[:,None,:,:]-e
            neg=aggregate(local_costs(minus,fps,L,epsilon,alpha),fixed[:,None,:],axes=(0,2))
            for k in ENERGY:
                unit[k].append(u[k])
                # At sigma=1 (index 7), exact antithetic energy average.
                plus=samples[k][-1][:,7]
                anti[k].append((plus+neg[k])/2-base[k]-u[k])
        amp=np.concatenate(actual)
        common=dict(**meta,noise_kind=kind,n_centres=ncentres,n_valid_positions=int(valid.sum()),
                    mean_unit_rms_px=float(amp.mean()))
        for k in METRICS:
            x=np.concatenate(samples[k],axis=0)
            m=dict(**common,metric=k)
            s,c,a=response_summary(x,m)
            totals.append(s);curves.extend(c);adjacent.extend(a)
            if k in LOCAL_DIAGNOSTICS:
                d=np.concatenate(local_parts[k],axis=0)
                for i,lev in enumerate(LEVELS[1:]):
                    local.append(dict(**m,from_sigma_px=LEVELS[i],to_sigma_px=lev,
                        mean_local_decrease_fraction=float(d[:,i].mean())))
            if k in ENERGY:
                u=np.concatenate(unit[k]);err=np.concatenate(anti[k])
                for i,lev in enumerate(LEVELS):
                    expected=base[k]+lev**2*u.mean()
                    energy.append(dict(**m,sigma_px=lev,clean_energy=float(base[k]),
                        predicted_mean_energy=float(expected),observed_mean_energy=float(x[:,i].mean()),
                        interaction_mean=float(x[:,i].mean()-expected),
                        antithetic_sigma1_max_abs_error=float(np.max(np.abs(err)))))
            if save_trials:
                # Kept optional because condition summaries already contain
                # all primary statistics and raw trial files can be large.
                for rep,row in enumerate(x):
                    trials.append(dict(**m,rep=rep,unit_rms_px=float(amp[rep]),
                        **{f"dose_{i:02d}":float(v) for i,v in enumerate(row)}))
    result=dict(condition_summary=pd.DataFrame(totals),dose_curves=pd.DataFrame(curves),
        adjacent_steps=pd.DataFrame(adjacent),energy_identity=pd.DataFrame(energy),
        local_decreases=pd.DataFrame(local))
    if save_trials:
        result["trial_scores"]=pd.DataFrame(trials)
    return result


def macro_summary(s):
    """Equal-condition means; raw video observations are not independent."""
    columns=["expected_nondecreasing","expected_strictly_increasing","paired_nondecreasing",
        "paired_strictly_increasing","adjacent_increase","adjacent_decrease","adjacent_tie",
        "mean_downward_variation","mean_relative_worst_drop","mean_spearman",
        "fraction_positive_final_gain"]
    keys=["source","family","noise_kind","metric"]
    # Real snippets: first average within each video (and model for raw
    # predictions), then within video; finally average source videos.
    real=s[s.source!="synthetic"].copy()
    syn=s[s.source=="synthetic"]
    out=[]
    if len(syn):
        a=syn.groupby(keys,as_index=False)[columns].mean()
        counts=syn.groupby(keys,as_index=False).size().rename(columns={"size":"n_conditions"})
        a=a.merge(counts,on=keys);a["n_videos"]=0;out.append(a)
    if len(real):
        by_model=real.groupby(keys+["video","model"],dropna=False,as_index=False)[columns].mean()
        by_video=by_model.groupby(keys+["video"],as_index=False)[columns].mean()
        a=by_video.groupby(keys,as_index=False)[columns].mean()
        counts=real.groupby(keys,as_index=False).size().rename(columns={"size":"n_conditions"})
        nv=by_video.groupby(keys,as_index=False).size().rename(columns={"size":"n_videos"})
        out.append(a.merge(counts,on=keys).merge(nv,on=keys))
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame()


def video_paired_differences(s,seed,bootstraps=2000):
    """Paired differences vs original NJ; bootstrap source videos only."""
    real=s[s.source!="synthetic"].copy()
    if real.empty:
        return pd.DataFrame()
    measures=["paired_strictly_increasing","adjacent_increase","mean_downward_variation"]
    keys=["source","family","video","model","noise_kind","case_id"]
    baseline=real[real.metric=="nj"][keys+measures].rename(columns={k:k+"_nj" for k in measures})
    d=real.merge(baseline,on=keys,validate="many_to_one")
    for k in measures:
        d[k]=d[k]-d[k+"_nj"]
    groups=["source","family","noise_kind","metric"]
    by_model=d.groupby(groups+["video","model"],as_index=False,dropna=False)[measures].mean()
    by_video=by_model.groupby(groups+["video"],as_index=False)[measures].mean()
    rng=np.random.default_rng(seed+99)
    rows=[]
    for key,z in by_video.groupby(groups):
        for k in measures:
            x=z[k].dropna().to_numpy()
            lo=hi=np.nan
            if len(x)>1:
                lo,hi=np.quantile(rng.choice(x,size=(bootstraps,len(x)),replace=True).mean(axis=1),[.025,.975])
            rows.append(dict(zip(groups,key),measure=k,mean_difference_vs_nj=float(x.mean()) if len(x) else np.nan,
                n_videos=len(x),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)
