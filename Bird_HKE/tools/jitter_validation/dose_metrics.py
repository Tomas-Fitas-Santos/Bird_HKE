"""Coordinate-only normalized jitter candidates for paired dose-response tests.

All local values use common seven-position support. Fixed detector scale
is supplied from the shared frozen detection cache, never annotations.
No clean reference or noise amplitude enters any candidate formula.
"""
from __future__ import annotations
import numpy as np
from .core import norm
from .candidates import local_scores

LEVELS=(0.,.05,.1,.2,.3,.5,.75,1.,1.5,2.,3.,4.,6.,8.)
ALPHA=.01
MEAN=("raw_acceleration","nj","nj_path","nj_jerk","nj_residual","nj_residual_scale",
      "nj_context","nj_cancellation","nj_paired","nj_balanced","nj_balanced_context",
      "nj_balanced_scale","nj_mean_scale","nj_mean_context_scale")
RMS=("nj_rms","nj_rms_context","nj_rms_scale","nj_rms_context_scale",
     "nj_rms_balanced","nj_rms_balanced_context","nj_rms_jerk_scale","nj_rms_residual_scale")
ENERGY=("nj_energy_scale","nj_energy_jerk_scale","nj_energy_residual_scale")
METRICS=MEAN+RMS+ENERGY


def common_valid(valid):
    v=np.asarray(valid,bool)
    if len(v)<7:
        raise ValueError("Seven consecutive positions required")
    return np.logical_and.reduce([v[k:len(v)-6+k] for k in range(7)])


def cancellation(a,b):
    # Triangle defect; numerical clipping preserves the analytical bounds.
    x,y=norm(a),norm(b)
    return np.clip((x+y-norm(a+b))/2,0,np.minimum(x,y))


def local_costs(p,fps,L,epsilon=1.,alpha=ALPHA):
    """p has shape (T,...,2); return arrays of length T-6.

    Cancellation uses three adjacent acceleration vectors. RMS/energy
    candidates share their local magnitudes; aggregation differs below.
    """
    p=np.asarray(p,float)
    if p.ndim<2 or p.shape[-1]!=2 or len(p)<7:
        raise ValueError("Expected (T,...,2), T>=7")
    if not all(np.isfinite(v) and v>0 for v in (fps,L,epsilon,alpha)):
        raise ValueError("Invalid scale/FPS/epsilon")
    a,b,c,d,e,f,g=[p[k:len(p)-6+k] for k in range(7)]
    am=(d-c)-(c-b)
    ac=(e-d)-(d-c)
    ap=(f-e)-(e-d)
    A=norm(ac)
    chord=norm(e-c)/2
    ctx=(norm(c-a)+norm(g-e))/4
    left,right=cancellation(am,ac),cancellation(ac,ap)
    defect=np.maximum(0,(norm(am)+A+norm(ap)-norm(am+ac+ap))/3)
    paired=np.minimum(A,left+right)
    balanced=np.minimum(A,2*np.minimum(left,right))
    old={k:x[1:-1] for k,x in local_scores(p,fps,L,epsilon,alpha).items()}
    # Symmetric third-difference magnitude from previous NJ-jerk, and
    # fourth difference residual from previous five-frame candidate.
    # For exact energy expansion use squared vector components, not
    # the square of a mean of two vector norms.
    jerk_sq=(norm(ac-am)**2+norm(ap-ac)**2)/2
    jerk=np.sqrt(jerk_sq)
    res=norm(ap-2*ac+am)/6
    out={k:old[k] for k in ("raw_acceleration","nj","nj_path","nj_jerk","nj_residual","nj_residual_scale")}
    out.update(nj_context=A/(ctx+epsilon),
        nj_cancellation=defect/(chord+epsilon),
        nj_paired=paired/(chord+epsilon),
        nj_balanced=balanced/(chord+epsilon),
        nj_balanced_context=balanced/(ctx+epsilon),
        nj_balanced_scale=balanced/(chord+alpha*L),
        nj_mean_scale=A/L,
        nj_mean_context_scale=A/(ctx+alpha*L),
        nj_rms=A/(chord+epsilon),
        nj_rms_context=A/(ctx+epsilon),
        nj_rms_scale=A/L,
        nj_rms_context_scale=A/(ctx+alpha*L),
        nj_rms_balanced=balanced/(chord+epsilon),
        nj_rms_balanced_context=balanced/(ctx+epsilon),
        nj_rms_jerk_scale=jerk/L,
        nj_rms_residual_scale=res/L,
        nj_energy_scale=A/L,
        nj_energy_jerk_scale=jerk/L,
        nj_energy_residual_scale=res/L)
    return out


def aggregate(costs,mask,axes=(0,)):
    """Mean, RMS or mean squared energy over identical eligible centres.

    mask may broadcast over repetitions/noise levels; it must be
    established from baseline validity, not from the noisy coordinates.
    """
    out={}
    for k in METRICS:
        x=costs[k]
        m=np.broadcast_to(mask,x.shape)
        n=m.sum(axis=axes)
        if np.any(m&~np.isfinite(x)):
            raise ValueError(f"Nonfinite {k} on eligible support")
        z=np.where(m,x,0.)
        if k in RMS or k in ENERGY:
            z=z*z
        v=np.divide(z.sum(axis=axes),n,out=np.full(np.shape(n),np.nan,dtype=float),where=n>0)
        out[k]=np.sqrt(v) if k in RMS else v
    return out


def describe():
    return dict(levels_px=list(LEVELS),epsilon_px=1.,alpha=ALPHA,
        support="seven consecutive positions; identical centres for all candidates",
        acceleration="a_t=p[t+1]-2*p[t]+p[t-1]",
        chord="norm(p[t+1]-p[t-1])/2",
        context="(norm(p[t-1]-p[t-3])+norm(p[t+3]-p[t+1]))/4",
        cancellation="C(a,b)=(norm(a)+norm(b)-norm(a+b))/2; clip roundoff only",
        cancellation_window="(sum of three acceleration norms - norm of their sum)/3",
        paired="min(norm(a_t), C(a[t-1],a_t)+C(a_t,a[t+1]))",
        balanced="min(norm(a_t),2*min(C(a[t-1],a_t),C(a_t,a[t+1])))",
        scale="median maximum side of frozen detector boxes, common across model runs",
        energy="mean squared linear difference divided by fixed L squared; for zero-mean additive noise its expectation increases quadratically. RMS is sqrt of energy, not the same expectation theorem.",
        selection="same underlying movement, fixed error pattern scaled through amplitude levels; no reference inside metric")
