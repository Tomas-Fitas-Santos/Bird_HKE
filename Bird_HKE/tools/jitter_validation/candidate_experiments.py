"""Controlled candidate comparison with paired corruptions and held-out stress cases."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .core import norm, mean, auc_clean_corrupt, rho, trajectory_metrics
from .synthetic import clean_motion, unit_noise, MOTIONS, SPEEDS, NOISE
from .candidates import scores, local_scores, METRICS, LOCAL, OPERATIONAL, ALPHA

HEAD=100.
STRESS=("sharp_reversal","short_peck","rapid_rotation","fast_oscillation")
NOISE_KINDS=("iid","ar1","alternating","impulse")


def motion(kind,speed,fps=30,duration=4):
    if kind in MOTIONS:
        return clean_motion(kind,speed,fps,duration)
    t=np.arange(int(round(duration*fps))+1)/fps
    s=30*speed
    z=np.zeros_like(t)
    if kind=="sharp_reversal":
        x,y=s*np.minimum(t,duration-t),z
    elif kind=="short_peck":
        # Smooth 150 ms out-and-back pulse, with genuine high acceleration.
        q=(t-duration/2)/.075
        x,y=s*.075*np.where(abs(q)<=1,(1+np.cos(np.pi*q))/2,0),z
    elif kind=="rapid_rotation":
        # Smooth 180-degree rotation in 200 ms, otherwise stationary.
        q=np.clip((t-duration/2+.1)/.2,0,1)
        theta=np.pi*(3*q*q-2*q*q*q)
        radius=s*.2/np.pi
        x,y=radius*np.sin(theta),radius*(1-np.cos(theta))
    elif kind=="fast_oscillation":
        w=2*np.pi*5
        x,y=s/w*np.sin(w*t),z
    else:
        raise ValueError(kind)
    return np.column_stack((x,y))+256


def noise(rng,n,kind):
    if kind!="impulse":
        return unit_noise(rng,n,kind)
    # Isolated spike: level is displacement amplitude per coordinate,
    # not a Gaussian SD. Same spike used for each level.
    e=np.zeros((n,2))
    e[rng.integers(2,n-2)]=rng.choice([-1.,1.],size=2)
    return e


def synthetic_candidates(reps,seed):
    rng=np.random.default_rng(seed)
    rows=[]; local=[]; reference=[]; epsilon=[]; frequency=[]; acquisition=[]; failures=[]
    conditions=[(k,s,"original") for k in MOTIONS
                for s in ((0.,) if k=="stationary" else SPEEDS)]
    conditions += [(k,s,"stress") for k in STRESS for s in SPEEDS]
    for k,s,family in conditions:
        g=motion(k,s)
        clean=scores(g,30,HEAD)
        center_clean=local_scores(g,30,HEAD)
        for rep in range(reps):
            for nk in NOISE_KINDS:
                e=noise(rng,len(g),nk)
                for sig in NOISE:
                    p=g+sig*e
                    vals=scores(p,30,HEAD)
                    rows.append(dict(family=family,motion=k,speed_parameter=s,rep=rep,
                        noise_kind=nk,sigma_px=sig,**vals))
                    if sig:
                        current=local_scores(p,30,HEAD)
                        local.append(dict(family=family,motion=k,speed_parameter=s,rep=rep,
                            noise_kind=nk,sigma_px=sig,**{
                              metric:float(np.mean(current[metric]<center_clean[metric]-1e-10))
                              for metric in LOCAL}))
            # Reference contamination: identical predictions, independent
            # corrupted references. Candidate scores never receive reference.
            e=unit_noise(rng,len(g))
            er=unit_noise(rng,len(g))
            p=g+.5*e
            vals=scores(p,30,HEAD)
            truth=trajectory_metrics(p,g,30,spectral=False)
            for sig in NOISE:
                ref=g+sig*er
                obs=trajectory_metrics(p,ref,30,spectral=False)
                reference.append(dict(family=family,motion=k,speed_parameter=s,rep=rep,
                    reference_sigma_px=sig,**vals,
                    acceleration_error=obs["acceleration_error"],velocity_error=obs["velocity_error"],
                    true_acceleration_error=truth["acceleration_error"],true_velocity_error=truth["velocity_error"]))
            # Epsilon/alpha sensitivity on paired independent Gaussian noise.
            for sig in (.25,1.,4.):
                p=g+sig*e
                for eps in (.1,.5,1.,2.,5.):
                    v=local_scores(p,30,HEAD,epsilon=eps,alpha=eps/HEAD)
                    epsilon.append(dict(family=family,motion=k,speed_parameter=s,rep=rep,
                        sigma_px=sig,epsilon_px=eps,alpha=eps/HEAD,**{m:mean(x) for m,x in v.items()}))
        # Deliberately invalid motion fidelity despite potentially low scores.
        ref=g[5:-5]
        variants=[("perfect",0.,ref),("constant",0.,np.broadcast_to(ref.mean(axis=0),ref.shape))]
        variants += [("delay_frames",j,g[5-j:len(g)-5-j]) for j in (1,2,3,5)]
        variants += [("amplitude_factor",j,ref.mean(axis=0)+j*(ref-ref.mean(axis=0))) for j in (.25,.5,.75)]
        variants += [("offset_px",j,ref+np.array([j,0.])) for j in (2.,8.,20.)]
        variants += [("linear_drift_px",j,ref+np.linspace(0,j,len(ref))[:,None]*np.array([1.,0.])) for j in (2.,8.,20.)]
        for j in (3,7,11):
            h=j//2
            variants.append(("moving_average",j,np.stack([g[i-h:i+h+1].mean(axis=0) for i in range(5,len(g)-5)])))
        for kind,level,p in variants:
            gt=trajectory_metrics(p,ref,30,spectral=False,lag=True)
            failures.append(dict(family=family,motion=k,speed_parameter=s,distortion=kind,
                level=level,**scores(p,30,HEAD),position_error=gt["position_error"],
                velocity_error=gt["velocity_error"],acceleration_error=gt["acceleration_error"],
                lag_frames=gt["lag_frames"]))
    for k in ("stationary","uniform","curved","reversal","rapid_rotation"):
        g=motion(k,4.)
        t=np.arange(len(g))[:,None]
        for rep in range(reps):
            phase=rng.uniform(0,2*np.pi,2)
            for f in (.01,.025,.05,.1,.2,.3,.4,.5):
                e=np.sin(2*np.pi*f*t+phase) if f<.5 else (-1.)**t*np.ones((1,2))
                e/=np.sqrt(np.mean(e**2,axis=0))
                for amp in (.5,2.):
                    frequency.append(dict(motion=k,rep=rep,cycles_per_frame=f,
                        rms_per_axis_px=amp,**scores(g+amp*e,30,HEAD)))
    for k in (*MOTIONS,*STRESS):
        for fps in (15,25,30,60,120):
            g=motion(k,4.,fps)
            t=np.arange(len(g))/fps
            e=np.column_stack((np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t)))
            for scale in (.25,.5,1.,2.,4.):
                for amp in (0.,1.,2.):
                    acquisition.append(dict(motion=k,fps=fps,spatial_scale=scale,
                        amplitude_original_px=amp,noise_frequency_hz=5.,
                        **scores(scale*(g+amp*e),fps,HEAD*scale)))
    return {name:pd.DataFrame(items) for name,items in (
        ("synthetic_scores",rows),("local_decrease_fractions",local),
        ("reference_noise",reference),("epsilon_sensitivity",epsilon),
        ("frequency",frequency),("scale_fps",acquisition),("failure_cases",failures))}


def paired_discrimination(data,ids,groups):
    """Report coverage and paired AUROC on identical finite sample pairs.

    Operational metrics include explicit zero-speed SPARC extension. A
    separate common-defined analysis includes unmodified SPARC, and drops
    the same undefined pairs for all comparators.
    """
    out=[]
    for group in groups:
        for key,d in data.groupby(group,dropna=False):
            if not isinstance(key,tuple):
                key=(key,)
            meta=dict(zip(group,key))
            base=d[d.sigma_px==0]
            for sig in sorted(d.sigma_px.unique()):
                if sig==0:
                    continue
                pair=d[d.sigma_px==sig].merge(base,on=ids,suffixes=("_noisy","_clean"),validate="one_to_one")
                if not len(pair):
                    continue
                for scope,metrics in (("operational",OPERATIONAL),("standard_sparc_common",METRICS)):
                    valid=np.ones(len(pair),bool)
                    for m in metrics:
                        valid &= np.isfinite(pair[m+"_clean"])&np.isfinite(pair[m+"_noisy"])
                    for m in metrics:
                        a=pair.loc[valid,m+"_clean"].to_numpy()
                        b=pair.loc[valid,m+"_noisy"].to_numpy()
                        delta=b-a
                        out.append(dict(grouping="+".join(group),**meta,scope=scope,
                            metric=m,sigma_px=sig,n_total=len(pair),n_pairs=int(valid.sum()),
                            coverage=float(valid.mean()),auc=auc_clean_corrupt(a,b),
                            paired_increase=mean(delta>1e-10),paired_decrease=mean(delta<-1e-10),
                            paired_tie=mean(abs(delta)<=1e-10),mean_delta=mean(delta)))
    return pd.DataFrame(out)


def monotonicity(data,ids):
    out=[]
    for metric in METRICS:
        pivot=data.pivot(index=ids,columns="sigma_px",values=metric)
        dif=np.diff(pivot.to_numpy(),axis=1)
        valid=np.isfinite(dif).all(axis=1)
        z=pivot.index.to_frame(index=False)
        z["metric"]=metric
        z["defined_all_levels"]=valid
        z["nondecreasing"]=np.where(valid,(dif>=-1e-10).all(axis=1),np.nan)
        z["strictly_increasing"]=np.where(valid,(dif>1e-10).all(axis=1),np.nan)
        z["fraction_increasing"]=np.where(valid,np.mean(dif>1e-10,axis=1),np.nan)
        out.append(z)
    return pd.concat(out,ignore_index=True)


def cross_motion(data):
    """Clean of one motion vs noisy of another, preserving stress-family labels."""
    out=[]
    d=data[data.noise_kind=="iid"]
    conditions=list(d.groupby(["family","motion","speed_parameter"]))
    for (cf,cm,cs),c in conditions:
        c=c[c.sigma_px==0]
        for (nf,nm,ns),n in conditions:
            for sig in (.25,1.,4.):
                z=n[n.sigma_px==sig]
                for scope,metrics in (("operational",OPERATIONAL),("standard_sparc_common",METRICS)):
                    a=c[list(metrics)].dropna()
                    b=z[list(metrics)].dropna()
                    for metric in metrics:
                        out.append(dict(clean_family=cf,clean_motion=cm,clean_speed=cs,
                            noisy_family=nf,noisy_motion=nm,noisy_speed=ns,sigma_px=sig,scope=scope,
                            metric=metric,auc=auc_clean_corrupt(a[metric],b[metric]),
                            n_clean=len(a),n_noisy=len(b)))
    return pd.DataFrame(out)


def ranking_summary(discrimination):
    """No scalar winner score: separate noise level, family and support."""
    d=discrimination[discrimination.grouping=="family+noise_kind"].copy()
    baseline=d[d.metric=="nj"][["family","noise_kind","scope","sigma_px","auc"]].rename(columns={"auc":"nj_auc"})
    d=d.merge(baseline,on=["family","noise_kind","scope","sigma_px"],validate="many_to_one")
    d["auc_difference_vs_nj"]=d.auc-d.nj_auc
    return d
