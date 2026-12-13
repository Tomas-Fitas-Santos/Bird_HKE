"""Paired dose, direction and velocity-context tests on common 15-frame support."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .core import norm
from .dose_metrics import LEVELS
from .dose_stats import response_summary
from .dose_experiments import noise_batch as _noise_batch
from .jerk_factorial_metrics import METRICS,FACTORIAL,common_valid,local_costs,aggregate,factor_components

DOSES=np.asarray(LEVELS,float)
FREQUENCIES=(.025,.05,.1,.2,.3,.4,.5)
SPEEDS=(0.,.25,1.,4.,16.,32.)


def noise_batch(g,rng,kind,reps):
    # A spike intended to affect the numerator must be on eligible
    # 15-frame support, not merely somewhere in a seven-frame window.
    if kind!="impulse":
        return _noise_batch(g,rng,kind,reps)
    candidates=np.argwhere(common_valid(np.isfinite(g).all(axis=-1)))
    if not len(candidates):
        raise ValueError("No valid spike centre")
    pick=candidates[rng.integers(len(candidates),size=reps)]
    x=np.zeros((len(g),reps,g.shape[1],2))
    x[pick[:,0]+7,np.arange(reps),pick[:,1],:]=rng.choice([-1.,1.],size=(reps,2))
    return x


def dose_case(g,meta,rng,reps,kinds,batch_reps=8):
    """Same fixed error realization, all doses, fixed validity mask."""
    valid=np.isfinite(g).all(axis=-1)
    fixed=common_valid(valid)
    ncentres=int(fixed.sum())
    if not ncentres:
        raise ValueError("No 15-frame centres")
    mask=fixed[:,None,None,:]
    rows=[];curves=[];steps=[];denom_rows=[];failure_rows=[]
    for kind in kinds:
        samples={k:[] for k in METRICS}
        denominators={k:[] for k in ("chord","context","reg4","reg5")}
        numerators={k:[] for k in ("acc","jerk","mix")};actual=[]
        diag_keys=("nj",)+FACTORIAL
        diag={k:np.zeros((4,len(LEVELS)-1),float) for k in diag_keys}
        for start in range(0,reps,batch_reps):
            b=min(batch_reps,reps-start)
            e=noise_batch(g,rng,kind,b)
            p=g[:,None,None,:,:]+e[:,:,None,:,:]*DOSES[None,None,:,None,None]
            costs=local_costs(p,meta["fps"],meta["L"])
            v=aggregate(costs,mask,axes=(0,3))
            for k,x in v.items():
                samples[k].append(x)
            nums,s=factor_components(p)
            # Decompose failures against each candidate's actual numerator.
            changes={}
            for key,a in nums.items():
                da=np.diff(a,axis=2)
                at=1e-12*np.maximum(1.,np.max(np.where(mask,np.abs(a),0.),axis=2,keepdims=True))
                changes[key]=(da,at)
            for k in diag_keys:
                key="acc" if k=="nj" else k.split("_")[1]
                da,at=changes[key]
                x=costs[k]
                xt=1e-12*np.maximum(1.,np.max(np.where(mask,np.abs(x),0.),axis=2,keepdims=True))
                down=(np.diff(x,axis=2)<-xt)&mask
                categories=(down,down&(da<-at),down&(da>at),down&(abs(da)<=at))
                diag[k]+=np.stack([z.sum(axis=(0,1,3)) for z in categories])
            del costs,v
            m=aggregate({**nums,**s},mask,axes=(0,3))
            for k in numerators:
                numerators[k].append(m[k])
            for k in denominators:
                denominators[k].append(m[k])
            actual.append(np.sqrt(np.where(valid[:,None,:],norm(e)**2,0.).sum(axis=(0,2))/valid.sum()))
        common=dict(**meta,noise_kind=kind,n_centres=ncentres,
            n_valid_positions=int(valid.sum()),mean_unit_rms_px=float(np.concatenate(actual).mean()))
        for k in METRICS:
            x=np.concatenate(samples[k],axis=0)
            s,c,a=response_summary(x,dict(**common,metric=k))
            rows.append(s);curves.extend(c);steps.extend(a)
        for k,counts in diag.items():
            for i,lev in enumerate(LEVELS[1:]):
                total,nd,nu,nt=counts[:,i]/(reps*ncentres)
                failure_rows.append(dict(**common,metric=k,from_sigma_px=LEVELS[i],to_sigma_px=lev,
                    local_decrease_fraction=total,numerator_decrease_fraction=nd,
                    numerator_increase_fraction=nu,numerator_tie_fraction=nt))
        nums={k:np.concatenate(v,axis=0) for k,v in numerators.items()}
        for k,parts in denominators.items():
            x=np.concatenate(parts,axis=0)
            for i,lev in enumerate(LEVELS):
                denom_rows.append(dict(**common,estimator=k,sigma_px=lev,
                    mean_movement=float(x[:,i].mean()),mean_acceleration=float(nums["acc"][:,i].mean()),
                    mean_jerk=float(nums["jerk"][:,i].mean()),mean_mix=float(nums["mix"][:,i].mean()),
                    movement_change=float((x[:,i]-x[:,0]).mean()),
                    acceleration_change=float((nums["acc"][:,i]-nums["acc"][:,0]).mean()),
                    jerk_change=float((nums["jerk"][:,i]-nums["jerk"][:,0]).mean()),
                    mix_change=float((nums["mix"][:,i]-nums["mix"][:,0]).mean())))
    return dict(condition_summary=pd.DataFrame(rows),dose_curves=pd.DataFrame(curves),
        adjacent_steps=pd.DataFrame(steps),denominator_response=pd.DataFrame(denom_rows),
        local_failure_decomposition=pd.DataFrame(failure_rows))


def _unit_rms(e,valid):
    rms=np.sqrt(np.where(valid,norm(e)**2,0.).sum()/valid.sum())
    if rms<=0:
        raise ValueError("Zero perturbation")
    return e/rms


def direction_suite(g,meta,rng,reps=8):
    """Explicit increases, decreases and invariances on fixed motion.

    The known perturbation is an experimental oracle, never a metric input.
    For real baselines only the injected change is known; do not interpret
    its roughness as the model's total error against unknown true motion.
    """
    valid=np.isfinite(g).all(axis=-1);mask=common_valid(valid)
    n=len(g);j=g.shape[1];t=np.arange(n,dtype=float)
    if not mask.any():
        raise ValueError("No 15-frame centres")
    fps,L=meta["fps"],meta["L"]
    rows=[]
    def record(label,expected,a,b,rep,oracle=True):
        # a and b are additive errors applied to the same g.
        pair=np.stack((g+a,g+b),axis=1)
        vals=aggregate(local_costs(pair,fps,L),mask[:,None,:],axes=(0,2))
        def rough(e):
            d=(e[2:]-2*e[1:-1]+e[:-2])[6:-6]
            return float(np.mean(norm(d[mask])))
        def rms(e):
            return float(np.sqrt(np.mean(norm(e[valid])**2)))
        before,after=rough(a),rough(b)
        na,_=factor_components(a);nb,_=factor_components(b)
        ja,jb=float(np.mean(na["jerk"][mask])),float(np.mean(nb["jerk"][mask]))
        for k,x in vals.items():
            delta=float(x[1]-x[0])
            tol=1e-10*max(1.,abs(float(x[0])),abs(float(x[1])))
            observed="increase" if delta>tol else "decrease" if delta< -tol else "same"
            rows.append(dict(**meta,test=label,rep=rep,expected=expected,observed=observed,
                metric=k,before=float(x[0]),after=float(x[1]),delta=delta,
                correct=float(expected==observed) if expected!="diagnostic" else np.nan,
                injected_rms_before=rms(a),injected_rms_after=rms(b),
                injected_roughness_before=before,injected_roughness_after=after,
                injected_jerk_before=ja,injected_jerk_after=jb,
                n_centres=int(mask.sum()),oracle="known_added_error_only"))
    zero=np.zeros_like(g)
    for rep in range(reps):
        e=_unit_rms(noise_batch(g,rng,"iid",1)[:,0],valid)
        # Controlled removal/addition of the SAME noise realization.
        record("add_jitter","increase",.5*e,2*e,rep)
        record("remove_jitter","decrease",2*e,.5*e,rep)
        # Removing flicker while increasing spatial bias should still
        # reduce jitter, despite worse positional accuracy.
        offset=np.broadcast_to(rng.choice([-1.,1.],size=(1,j,2))*8,g.shape)
        record("remove_jitter_add_bias","decrease",2*e,.5*e+offset,rep)
        record("constant_offset_clean","same",zero,offset,rep)
        record("constant_offset_noisy","same",e,e+offset,rep)
        # Affine drift has zero second difference, but changes the
        # observed motion denominator. This is diagnostic, not a demanded
        # invariance of movement-normalized NJ.
        drift=np.broadcast_to((t/(n-1))[:,None,None]*rng.choice([-1.,1.],size=(1,j,2))*8,g.shape)
        record("linear_drift","diagnostic",e,e+drift,rep)
        # Exactly equal Euclidean RMS for circular sinusoidal error;
        # its second-difference magnitude increases up to Nyquist.
        phase=rng.uniform(0,2*np.pi,(1,j))
        def periodic(f):
            angle=2*np.pi*f*t[:,None]+phase
            return np.stack((np.cos(angle),np.sin(angle)),axis=-1)
        for f0,f1 in zip(FREQUENCIES[:-1],FREQUENCIES[1:]):
            record(f"frequency_{f0:g}_to_{f1:g}","increase",periodic(f0),periodic(f1),rep)
        # More spike occurrences at fixed amplitude, disjoint supports.
        candidates=np.argwhere(mask)
        pick=candidates[rng.integers(len(candidates))]
        eligible=candidates[(abs(candidates[:,0]-pick[0])>=15)|(candidates[:,1]!=pick[1])]
        if len(eligible):
            second=eligible[rng.integers(len(eligible))]
            a=zero.copy();a[pick[0]+7,pick[1]]=rng.choice([-1.,1.],2)*2
            b=a.copy();b[second[0]+7,second[1]]=rng.choice([-1.,1.],2)*2
            record("additional_spike","increase",a,b,rep)
        # Equal amplitude but different random jitter realization is not
        # expected to have exactly equal roughness: diagnostic only.
        e2=_unit_rms(noise_batch(g,rng,"iid",1)[:,0],valid)
        record("equal_rms_new_realization","diagnostic",e,e2,rep)
        # Construct an ambiguity: remove observed movement by replacing
        # some of it with a stationary prediction. This may reduce NJ
        # while increasing the error relative to the baseline. Do not
        # treat attenuation as known removal of genuine prediction jitter.
        if rep==0:
            with np.errstate(invalid="ignore"):
                count=valid.sum(axis=0)[:,None]
                centre=np.divide(np.where(valid[...,None],g,0.).sum(axis=0),count,
                    out=np.zeros((j,2)),where=count>0)
            record("motion_attenuation","diagnostic",zero,.5*(centre[None]-g),rep)
    return pd.DataFrame(rows)


def movement_tradeoff(seed=2030,reps=100):
    """Same additive noise patterns, different uniform genuine velocities.

    This is the intended movement-relative property, not a pooled AUC.
    Also report exact alternating transverse motion: its chord, context
    and odd-length symmetric regression slopes contain no flicker.
    Even-length Reg4 can retain some alternating noise in its slope.
    """
    rng=np.random.default_rng(seed+101)
    t=np.arange(121,dtype=float)
    rows=[]
    for kind in ("alternating_transverse","iid","ar1"):
        e=np.zeros((len(t),reps,1,2))
        if kind=="alternating_transverse":
            e[...,1]=(-1.)**t[:,None,None]*rng.choice([-1.,1.],(1,reps,1))
        else:
            e=noise_batch(np.zeros((len(t),1,2)),rng,kind,reps)
        for amp in (.25,1.,4.,8.):
            all_scores={}
            for speed in SPEEDS:
                g=np.column_stack((speed*t,np.zeros_like(t)))[:,None,:]
                p=g[:,None]+amp*e
                v=aggregate(local_costs(p,30.,100.),np.ones((len(t)-14,1,1),bool),axes=(0,2))
                all_scores[speed]=v
            for k in METRICS:
                base=all_scores[0.][k]
                for i,speed in enumerate(SPEEDS):
                    x=all_scores[speed][k]
                    tol=1e-10*np.maximum(1.,np.abs(base))
                    rel=np.divide(x,base,out=np.full_like(x,np.nan),where=base>tol)
                    prev=all_scores[SPEEDS[i-1]][k] if i else base
                    rows.append(dict(noise_kind=kind,sigma_px=amp,speed_px_frame=speed,metric=k,
                        mean=float(x.mean()),mean_stationary=float(base.mean()),
                        ratio_to_stationary=float(x.mean()/base.mean()) if base.mean()>0 else np.nan,
                        mean_paired_ratio=float(np.nanmean(rel)) if np.isfinite(rel).any() else np.nan,
                        fraction_decrease_vs_previous=float((x<prev-tol).mean()),
                        fraction_increase_vs_previous=float((x>prev+tol).mean())))
    return pd.DataFrame(rows)


def direction_macro(d):
    # Equal condition weighting; real data first averaged per video/model.
    keys=["source","family","test","expected","metric"]
    a=d.groupby(keys+["case_id","video","model"],dropna=False,as_index=False).agg(
        correct=("correct","mean"),mean_delta=("delta","mean"),
        observed_increase=("observed",lambda x:(x=="increase").mean()),
        observed_same=("observed",lambda x:(x=="same").mean()),
        observed_decrease=("observed",lambda x:(x=="decrease").mean()))
    cols=["correct","mean_delta","observed_increase","observed_same","observed_decrease"]
    syn=a[a.source=="synthetic"].groupby(keys,as_index=False)[cols].mean()
    real=a[a.source!="synthetic"].groupby(keys+["video","model"],dropna=False,as_index=False)[cols].mean()
    real=real.groupby(keys+["video"],as_index=False)[cols].mean().groupby(keys,as_index=False)[cols].mean()
    return pd.concat([syn,real],ignore_index=True)


def factorial_contrasts(s,seed,bootstraps=2000):
    """Matched numerator differences at each identical denominator/exponent.

    Primary units are synthetic motion conditions and real source videos.
    Noise realizations are identical across candidates inside a condition;
    no confidence intervals treating all frames or snippets as independent.
    """
    from .jerk_factorial_metrics import name,REGRESSIONS,GAMMAS
    measures=["paired_strictly_increasing","adjacent_increase",
              "mean_downward_variation","expected_nondecreasing"]
    keys=["source","family","video","model","noise_kind","case_id"]
    groups=["source","family","noise_kind"]
    rng=np.random.default_rng(seed+300)
    rows=[]
    for reg in REGRESSIONS:
        for gamma in GAMMAS:
            for n1,n0 in (("jerk","acc"),("mix","acc"),("mix","jerk")):
                k1,k0=name(n1,reg,gamma),name(n0,reg,gamma)
                a=s[s.metric==k1][keys+measures]
                b=s[s.metric==k0][keys+measures].rename(columns={k:k+"_base" for k in measures})
                d=a.merge(b,on=keys,validate="one_to_one")
                if len(d)!=len(a) or len(d)!=len(b):
                    raise ValueError(f"Unmatched numerator conditions: {k1}, {k0}")
                for k in measures:
                    d[k]=d[k].astype(float)-d[k+"_base"].astype(float)
                syn=d[d.source=="synthetic"]
                real=d[d.source!="synthetic"]
                by_model=real.groupby(groups+["video","model"],dropna=False,as_index=False)[measures].mean()
                by_video=by_model.groupby(groups+["video"],as_index=False)[measures].mean()
                for subset,unit in ((syn,"motion_condition"),(by_video,"source_video")):
                    for key,z in subset.groupby(groups):
                        for measure in measures:
                            x=z[measure].dropna().to_numpy(float)
                            lo=hi=np.nan
                            if unit=="source_video" and len(x)>1:
                                lo,hi=np.quantile(rng.choice(x,size=(bootstraps,len(x)),replace=True).mean(axis=1),[.025,.975])
                            rows.append(dict(zip(groups,key),regression=reg,gamma=gamma,
                                numerator=n1,baseline_numerator=n0,metric=k1,baseline_metric=k0,
                                measure=measure,mean_difference=float(x.mean()) if len(x) else np.nan,
                                fraction_positive=float((x>1e-12).mean()) if len(x) else np.nan,
                                fraction_negative=float((x<-1e-12).mean()) if len(x) else np.nan,
                                unit=unit,n_units=len(x),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)
