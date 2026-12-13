"""Partial movement normalization on fixed common 13-frame support.

No reference coordinates enter the metric. Movement estimates use only
predictions; optional spatial floor uses the common frozen detector size.
"""
from __future__ import annotations
import numpy as np
from .core import norm
from .dose_metrics import local_costs as previous_costs

RADIUS=6
GAMMAS=(.25,.5,.75,1.)
DENOMS=("chord","context","reg3","reg5")
BASE=("raw_acceleration","nj","nj_mean_scale","nj_jerk","nj_residual","nj_balanced")
def name(denom,gamma):
    return f"nj_{denom}_g{int(round(100*gamma)):03d}"
PARTIAL=tuple(name(d,g) for d in DENOMS for g in GAMMAS if (d,g)!=("chord",1.))
SCALE=("nj_reg3_g050_scale","nj_reg5_g050_scale")
METRICS=BASE+PARTIAL+SCALE


def common_valid(valid,radius=RADIUS):
    v=np.asarray(valid,bool)
    if len(v)<2*radius+1:
        return np.zeros((0,*v.shape[1:]),bool)
    return np.logical_and.reduce([v[k:len(v)-2*radius+k] for k in range(2*radius+1)])


def regression_velocity(p,offsets):
    """OLS slope per frame, centred to avoid translation cancellation."""
    n=len(p);t=np.asarray(offsets,float);t-=t.mean()
    w=t/np.sum(t*t)
    anchor=p[RADIUS+offsets[0]:n-RADIUS+offsets[0]]
    out=np.zeros_like(anchor,dtype=float)
    for k,c in zip(offsets,w):
        out+=c*(p[RADIUS+k:n-RADIUS+k]-anchor)
    return out


def components(p):
    p=np.asarray(p,float)
    if len(p)<13 or p.shape[-1]!=2:
        raise ValueError("13 consecutive positions required")
    n=len(p)
    def at(k):
        return p[RADIUS+k:n-RADIUS+k]
    A=norm((at(1)-at(0))-(at(0)-at(-1)))
    scales=dict(chord=norm(at(1)-at(-1))/2,
                context=(norm(at(-1)-at(-3))+norm(at(3)-at(1)))/4)
    for k in (3,5):
        left=regression_velocity(p,list(range(-k-1,-1)))
        right=regression_velocity(p,list(range(2,k+2)))
        scales[f"reg{k}"]=(norm(left)+norm(right))/2
    return A,scales


def normalized(A,S,epsilon,gamma):
    if not 0<=gamma<=1 or not np.isfinite(epsilon) or epsilon<=0:
        raise ValueError("Invalid exponent or floor")
    return (A/epsilon)/np.power(1+S/epsilon,gamma)


def local_costs(p,fps,L):
    if not np.isfinite(L) or L<=0:
        raise ValueError("Invalid fixed detector scale")
    p=np.asarray(p,float)
    A,S=components(p)
    prev=previous_costs(p,fps,L)
    out={k:prev[k][3:-3] for k in BASE}
    for d in DENOMS:
        for gamma in GAMMAS:
            if (d,gamma)==("chord",1.):
                continue
            out[name(d,gamma)]=normalized(A,S[d],1.,gamma)
    for d in ("reg3","reg5"):
        out[name(d,.5)+"_scale"]=normalized(A,S[d],.01*L,.5)
    return out


def aggregate(costs,mask,axes=(0,)):
    out={}
    for k,x in costs.items():
        m=np.broadcast_to(mask,x.shape)
        if np.any(m&~np.isfinite(x)):
            raise ValueError(f"Nonfinite {k} on eligible support")
        n=m.sum(axis=axes)
        out[k]=np.divide(np.where(m,x,0.).sum(axis=axes),n,
                         out=np.full(np.shape(n),np.nan,dtype=float),where=n>0)
    return out


def describe():
    return dict(support="13 consecutive valid positions, common across candidates",
        acceleration="A=norm(p[t+1]-2*p[t]+p[t-1])",
        denominator="epsilon*(1+S/epsilon)^gamma",gammas=list(GAMMAS),
        movement_estimators=dict(chord="norm(p[t+1]-p[t-1])/2",
            context="(norm(p[t-1]-p[t-3])+norm(p[t+3]-p[t+1]))/4",
            reg3="mean norms of OLS slopes on offsets [-4,-3,-2] and [2,3,4]",
            reg5="mean norms of OLS slopes on offsets [-6,-5,-4,-3,-2] and [2,3,4,5,6]"),
        epsilon_px=1.,scale_variants_epsilon="0.01 * fixed detector scale",
        asymptotic="For A,S both linear in large dose, gamma<1 grows as sigma^(1-gamma); not a finite-dose monotonicity guarantee.")
