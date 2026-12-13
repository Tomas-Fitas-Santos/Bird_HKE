"""Controlled experiments with exact clean trajectories and paired perturbations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .core import EPSILONS, point_metrics, trajectory_metrics, auc_clean_corrupt, interval, mean

NOISE = (0., .25, .5, 1., 2., 4.)
SPEEDS = (.25, 1., 4., 16.)  # nominal px/frame at 30 FPS
MOTIONS = ("stationary","uniform","accelerating","curved","pause_burst","reversal")
COMPARE = ("nj","raw_acceleration","acceleration_error","velocity_error",
           "spectral_raw","spectral_residual","position_error")


def clean_motion(kind,speed,fps=30,duration=4):
    # The same continuous motion is sampled at all FPS. 'speed' is a
    # displacement parameter at 30 FPS, not a measured average speed.
    t = np.arange(int(round(duration*fps))+1)/fps
    s = 30*speed
    z = np.zeros_like(t)
    if kind=="stationary":
        x,y = z,z
    elif kind=="uniform":
        x,y = s*t,z
    elif kind=="accelerating":
        x,y = s*t*t/duration,z
    elif kind=="curved":
        w = 2*np.pi/duration
        x,y = s/w*np.sin(w*t),s/w*(1-np.cos(w*t))
    elif kind=="pause_burst":
        q = np.clip((t-duration*.35)/(duration*.2),0,1)
        x,y = s*duration*.2*(3*q*q-2*q*q*q),z
    elif kind=="reversal":
        w = 2*np.pi/duration
        x,y = s/w*np.sin(w*t),z
    else:
        raise ValueError(kind)
    return np.column_stack((x,y))+256


def unit_noise(rng,n,kind="iid"):
    if kind=="iid":
        return rng.standard_normal((n,2))
    if kind=="ar1":
        x = rng.standard_normal((n,2))
        for i in range(1,n):
            x[i] = .9*x[i-1]+np.sqrt(1-.9**2)*x[i]
        return x
    if kind=="alternating":
        return (-1.)**np.arange(n)[:,None]*rng.choice([-1.,1.],size=(1,2))
    raise ValueError(kind)


def synthetic(reps,seed):
    rng = np.random.default_rng(seed)
    motion_rows, reference_rows, epsilon_rows, frequency_rows, failure_rows, scale_rows, geometry_rows = [],[],[],[],[],[],[]
    for kind in MOTIONS:
        for speed in ((0.,) if kind=="stationary" else SPEEDS):
            g = clean_motion(kind,speed)
            base = trajectory_metrics(g,g,30)
            clean_point = point_metrics(g,30)
            clean_second = g[2:]-2*g[1:-1]+g[:-2]
            for rep in range(reps):
                for noise_kind in ("iid","ar1","alternating"):
                    e = unit_noise(rng,len(g),noise_kind)
                    for sigma in NOISE:
                        p = g+sigma*e
                        m = trajectory_metrics(p,g,30)
                        a = point_metrics(p,30)
                        error_second = sigma*(e[2:]-2*e[1:-1]+e[:-2])
                        dot = np.sum(clean_second*error_second,axis=1)
                        # Relative score can fall when the perturbation cancels
                        # true acceleration, enlarges the chord, or both.
                        numerator_change = a["second_difference"]-clean_point["second_difference"]
                        chord_change = a["chord_px"]-clean_point["chord_px"]
                        nj_change = a["nj"]-clean_point["nj"]
                        motion_rows.append(dict(motion=kind,speed_parameter=speed,rep=rep,
                            noise_kind=noise_kind,sigma_px=sigma,**m,
                            clean_nj=base["nj"],clean_raw_acceleration=base["raw_acceleration"],
                            delta_nj=m["nj"]-base["nj"],
                            delta_raw_acceleration=m["raw_acceleration"]-base["raw_acceleration"],
                            mean_clean_chord_px=mean(clean_point["chord_px"]),
                            mean_noisy_chord_px=mean(a["chord_px"]),
                            triplet_nj_decrease_fraction=mean(nj_change < -1e-10),
                            triplet_numerator_decrease_fraction=mean(numerator_change < -1e-10),
                            triplet_chord_increase_fraction=mean(chord_change > 1e-10),
                            triplet_noise_opposes_true_acceleration_fraction=mean(dot < -1e-10),
                            triplet_nj_decrease_despite_numerator_increase_fraction=mean(
                                (nj_change < -1e-10)&(numerator_change > 1e-10))))
                        if noise_kind=="iid":
                            for eps in EPSILONS:
                                j = a["second_difference"]/(a["chord_px"]+eps)
                                epsilon_rows.append(dict(motion=kind,speed_parameter=speed,rep=rep,
                                    sigma_px=sigma,epsilon_px=eps,nj=mean(j),maximum=float(j.max()),
                                    p95=float(np.quantile(j,.95)),
                                    epsilon_dominated_fraction=float(np.mean(a["chord_px"]<=eps))))
                # Same prediction and same unit reference error across sigma.
                en = unit_noise(rng,len(g))
                er = unit_noise(rng,len(g))
                for ps in (0.,.5,2.):
                    p = g+ps*en
                    truth = trajectory_metrics(p,g,30)
                    for rs in NOISE:
                        r = g+rs*er
                        m = trajectory_metrics(p,r,30)
                        reference_rows.append(dict(motion=kind,speed_parameter=speed,rep=rep,
                            prediction_sigma_px=ps,reference_sigma_px=rs,**m,
                            true_acceleration_error=truth["acceleration_error"],
                            true_velocity_error=truth["velocity_error"],
                            true_spectral_residual=truth["spectral_residual"]))
    # Frequency response: fixed RMS per-axis sinusoid; random phase. Nyquist
    # uses exact alternation rather than a phase-dependent degeneracy.
    for kind in ("stationary","uniform","curved","reversal"):
        g = clean_motion(kind,4.)
        for rep in range(reps):
            phase = rng.uniform(0,2*np.pi,2)
            for f in (.01,.025,.05,.1,.2,.3,.4,.5):
                t = np.arange(len(g))[:,None]
                e = np.sin(2*np.pi*f*t+phase)
                if f==.5:
                    e = (-1.)**t*np.ones((1,2))
                e /= np.sqrt(np.mean(e**2,axis=0))
                for amp in (.5,2.):
                    m = trajectory_metrics(g+amp*e,g,30)
                    frequency_rows.append(dict(motion=kind,rep=rep,cycles_per_frame=f,
                         rms_per_axis_px=amp,numerator_gain=4*np.sin(np.pi*f)**2,**m))
    # Deterministic failure cases: lag uses a common central support so that
    # no edge padding, wraparound or unequal duration explains the results.
    for kind in MOTIONS:
        for speed in ((0.,) if kind=="stationary" else SPEEDS):
            g = clean_motion(kind,speed)
            ref = g[5:-5]
            variants = [("perfect",0.,ref.copy()),
                        ("constant",0.,np.broadcast_to(ref.mean(axis=0),ref.shape).copy())]
            for k in (1,2,3,5):
                variants.append(("delay",float(k),g[5-k:len(g)-5-k]))
            for k in (.25,.5,.75):
                variants.append(("attenuation",k,ref.mean(axis=0)+k*(ref-ref.mean(axis=0))))
            for k in (2.,8.,20.):
                variants.append(("offset_px",k,ref+np.array([k,0.])))
                variants.append(("linear_drift_px",k,ref+np.linspace(0,k,len(ref))[:,None]*np.array([1.,0.])))
            # Synthetic distortion only, never applied to evaluated models.
            for k in (3,7,11):
                h=k//2
                p=np.stack([g[i-h:i+h+1].mean(axis=0) for i in range(5,len(g)-5)])
                variants.append(("moving_average_window",float(k),p))
            for variant,level,p in variants:
                m=trajectory_metrics(p,ref,30,lag=True)
                failure_rows.append(dict(motion=kind,speed_parameter=speed,distortion=variant,level=level,**m))
    # Sample the same continuous clean motion (and fixed continuous
    # sinusoidal error) at different frame rates, and scale ALL coordinates
    # including error. Keep epsilon fixed in image-pixel units.
    for kind in MOTIONS:
        for fps in (15,25,30,60,120):
            g = clean_motion(kind,4.,fps)
            t = np.arange(len(g))/fps
            e = np.column_stack((np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t)))
            for scale in (.25,.5,1.,2.,4.):
                for amp in (0.,1.,2.):
                    m = trajectory_metrics(scale*(g+amp*e),scale*g,fps)
                    scale_rows.append(dict(motion=kind,fps=fps,spatial_scale=scale,
                        noise_amplitude_original_px=amp,noise_frequency_hz=5.,**m))
    # Exact triplet geometry: independently vary magnitude ratio, previous
    # magnitude and turn. No arbitrary noise assumptions.
    for a in (.1,.5,1.,2.,5.,10.,20.):
        for ratio in (0.,.25,.5,1.,2.,4.):
            for theta in (0,15,30,60,90,120,150,165,180):
                b=a*ratio
                u=np.array([a,0.])
                v=b*np.array([np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))])
                p=np.array([[0.,0.],u,u+v])
                m=point_metrics(p,30)
                for eps in EPSILONS:
                    geometry_rows.append(dict(previous_px=a,next_px=b,ratio=ratio,turn_deg=theta,
                        epsilon_px=eps,nj=float(m["second_difference"][0]/(m["chord_px"][0]+eps)),
                        raw_acceleration=float(m["raw_acceleration"][0]),
                        chord_px=float(m["chord_px"][0])))
    return {k:pd.DataFrame(v) for k,v in (
        ("synthetic_motion",motion_rows),("reference_noise",reference_rows),
        ("epsilon_synthetic",epsilon_rows),("frequency",frequency_rows),
        ("failure_cases",failure_rows),("scale_fps",scale_rows),("geometry",geometry_rows))}


def discrimination(frame,group_columns=("motion","speed_parameter","noise_kind")):
    """Within-condition and across-motion AUROC; paired score change.

    AUROC is descriptive for the chosen mixture of clean and corrupted
    conditions. Identical noise realizations at all amplitudes allow direct
    within-replicate monotonicity checks.
    """
    out=[]
    for group_keys in (list(group_columns),["noise_kind"]):
        for key,d in frame.groupby(group_keys,dropna=False):
            if not isinstance(key,tuple):
                key=(key,)
            meta=dict(zip(group_keys,key))
            base=d[d.sigma_px==0]
            for sig in sorted(d.sigma_px.unique()):
                if sig==0:
                    continue
                noisy=d[d.sigma_px==sig]
                for metric in COMPARE:
                    if metric not in d:
                        continue
                    pair_cols=[c for c in ("motion","speed_parameter","noise_kind","rep","snippet") if c in d]
                    pair=noisy.merge(base,on=pair_cols,suffixes=("_noisy","_clean"),validate="one_to_one")
                    a=pair[metric+"_clean"].to_numpy()
                    b=pair[metric+"_noisy"].to_numpy()
                    delta=b-a
                    eps=1e-10
                    valid=np.isfinite(delta)
                    out.append(dict(scope="within_motion" if len(group_keys)>1 else "mixed_motion",
                        **meta,sigma_px=sig,metric=metric,auc=auc_clean_corrupt(a,b),
                        paired_increase_fraction=mean(delta[valid]>eps),
                        paired_decrease_fraction=mean(delta[valid]<-eps),
                        delta_mean=mean(delta),n_pairs=int(valid.sum()),
                        delta_p025=interval(delta)["p025"],delta_p975=interval(delta)["p975"]))
    return pd.DataFrame(out)


def monotonicity(frame, ids):
    out=[]
    for metric in COMPARE:
        if metric not in frame:
            continue
        pivot=frame.pivot(index=ids,columns="sigma_px",values=metric)
        delta=np.diff(pivot.to_numpy(),axis=1)
        valid=np.isfinite(delta).all(axis=1)
        result=pivot.index.to_frame(index=False)
        result["metric"]=metric
        result["nondecreasing"]=np.where(valid,(delta>=-1e-10).all(axis=1),np.nan)
        result["strictly_increasing"]=np.where(valid,(delta>1e-10).all(axis=1),np.nan)
        result["fraction_increasing_steps"]=np.where(valid,np.mean(delta>1e-10,axis=1),np.nan)
        out.append(result)
    return pd.concat(out,ignore_index=True)


def cross_motion_discrimination(frame):
    """Compare clean motion of one condition to noisy motion of another.
    
    Each motion-speed condition contributes equal replicate counts.
    This exposes confusions (e.g. clean rapid reversals vs stationary noise)
    that a pooled AUROC can conceal.
    """
    out=[]
    d=frame[frame.noise_kind=="iid"]
    conditions=list(d.groupby(["motion","speed_parameter"]))
    for (cm,cs),clean in conditions:
        clean=clean[clean.sigma_px==0]
        for (nm,ns),noisy in conditions:
            for sigma in (0.25,1.,4.):
                z=noisy[noisy.sigma_px==sigma]
                for metric in ("nj","raw_acceleration","spectral_raw","acceleration_error"):
                    out.append(dict(clean_motion=cm,clean_speed_parameter=cs,
                        noisy_motion=nm,noisy_speed_parameter=ns,sigma_px=sigma,
                        metric=metric,auc=auc_clean_corrupt(clean[metric],z[metric]),
                        clean_mean=mean(clean[metric]),noisy_mean=mean(z[metric]),
                        n_clean=len(clean),n_noisy=len(z)))
    return pd.DataFrame(out)
