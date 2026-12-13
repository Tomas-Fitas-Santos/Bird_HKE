"""Controlled acceleration-versus-velocity context tests.

Use true velocities and errors only to construct and label synthetic paths.
No oracle movement or reference coordinates enter any candidate score.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .jerk_factorial_metrics import local_costs,factor_components,aggregate,METRICS

SPEEDS=(0.,.25,1.,4.,16.,32.)
ANGLES=(0.,15.,45.,90.,135.,180.)
AMPLITUDES=(.25,1.,4.,8.)


def turn_path(speed,angle,n=41):
    """Piecewise uniform translation with an instantaneous turn at t=0.

    Both sides have the same speed. The sampled centre is the turn vertex.
    Angle in degrees; coordinates are in pixels.
    """
    t=np.arange(n,dtype=float)-n//2
    th=np.deg2rad(angle)
    before=np.column_stack((speed*t,np.zeros_like(t)))
    after=speed*t[:,None]*np.array([np.cos(th),np.sin(th)])
    return np.where((t<=0)[:,None],before,after)


def context_suite():
    """Exact matched-acceleration and matched-angle clean-motion controls.

    Same central acceleration may have different plausibility in different
    motion contexts. These tests quantify the intended weighting, not a
    claim that high-speed accelerations are always genuine.
    """
    rows=[]
    def record(test,speed,angle,p,amplitude=0.):
        idx=len(p)//2-7
        N,S=factor_components(p)
        costs=local_costs(p,30.,100.)
        mean=aggregate(costs,np.ones(len(p)-14,bool))
        for k,x in costs.items():
            rows.append(dict(test=test,speed_px_frame=speed,turn_angle_deg=angle,
                spike_amplitude_px=amplitude,central_acceleration_px=N["acc"][idx],central_jerk_px=N["jerk"][idx],central_mix_px=N["mix"][idx],
                chord_px=S["chord"][idx],context_px=S["context"][idx],
                reg4_px=S["reg4"][idx],reg5_px=S["reg5"][idx],
                metric=k,central_score=float(x[idx]),sequence_score=float(mean[k])))
    for speed in SPEEDS:
        # Fixed absolute localization spike during different true speeds.
        for amp in AMPLITUDES:
            p=turn_path(speed,0.)
            p[len(p)//2,1]+=amp
            record("fixed_spike_different_speed",speed,0.,p,amp)
        if speed==0:
            continue
        # Equal noise-to-motion ratio. Unlike the fixed absolute spike,
        # here the injected amplitude grows proportionally to velocity.
        # Full normalization approaches invariance above epsilon; partial
        # normalization intentionally retains some absolute sensitivity.
        for ratio in (.05,.25,1.):
            p=turn_path(speed,0.)
            p[len(p)//2,1]+=ratio*speed
            record(f"fixed_relative_spike_{ratio:g}",speed,0.,p,ratio*speed)
        # Same turning angle at different speeds: A = 2 v sin(theta/2).
        for angle in ANGLES:
            record("fixed_turn_angle_different_speed",speed,angle,turn_path(speed,angle))
        # Same absolute acceleration from genuine turn at different speeds.
        # Feasible only when A <= 2 v.
        for target in (.5,2.,8.):
            if target<=2*speed:
                angle=np.rad2deg(2*np.arcsin(target/(2*speed)))
                record(f"fixed_clean_acceleration_{target:g}",speed,angle,turn_path(speed,angle))
    return pd.DataFrame(rows)


def turn_noise_suite(directions=32):
    """Paired centre/sequence response to a spike on a true sharp turn.

    Use a uniform angular grid of error directions. This intentionally
    includes errors that oppose genuine acceleration and errors that
    reinforce it. Grid points are not independent biological observations.
    """
    if directions<4 or directions%2:
        raise ValueError("An even number of at least four directions is required")
    rows=[]
    phi=2*np.pi*np.arange(directions)/directions
    unit=np.column_stack((np.cos(phi),np.sin(phi)))
    for speed in SPEEDS[1:]:
        for angle in ANGLES:
            g=turn_path(speed,angle)
            centre=len(g)//2
            idx=centre-7
            mask=np.ones((len(g)-14,1),bool)
            clean=local_costs(g[:,None,:],30.,100.)
            clean_seq=aggregate(clean,mask)
            N,S=factor_components(g)
            for amp in AMPLITUDES:
                p=np.broadcast_to(g[:,None,:],(len(g),directions,2)).copy()
                p[centre]+=amp*unit
                noisy=local_costs(p,30.,100.)
                noisy_seq=aggregate(noisy,mask)
                for k,x in noisy.items():
                    for scope,baseline,values in (
                        ("centre",float(clean[k][idx,0]),x[idx]),
                        ("sequence",float(clean_seq[k][0]),noisy_seq[k])):
                        d=values-baseline
                        tol=1e-10*max(1.,abs(baseline),float(np.max(np.abs(values))))
                        rows.append(dict(speed_px_frame=speed,turn_angle_deg=angle,
                            clean_acceleration_px=float(N["acc"][idx]),clean_jerk_px=float(N["jerk"][idx]),spike_amplitude_px=amp,
                            directions=directions,metric=k,scope=scope,clean_score=baseline,
                            mean_score=float(values.mean()),mean_change=float(d.mean()),
                            fraction_increase=float((d>tol).mean()),
                            fraction_decrease=float((d<-tol).mean()),
                            fraction_same=float((abs(d)<=tol).mean()),
                            min_change=float(d.min()),max_change=float(d.max())))
    return pd.DataFrame(rows)
