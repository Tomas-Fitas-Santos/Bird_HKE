"""Factorial numerator/normalization comparison on common 15-frame support.

Acceleration A, symmetric half-scaled jerk K, and their equal mixture H.
The same disjoint regression denominators are used for all three.
No reference, fitted noise distribution, or architecture identity is used.
"""
from __future__ import annotations
import numpy as np
from .core import norm
from .partial_metrics import normalized,aggregate,common_valid as _valid,local_costs as previous_costs

RADIUS=7
GAMMAS=(.5,.75,1.)
NUMERATORS=("acc","jerk","mix")
REGRESSIONS=(4,5)
BASE=("raw_acceleration","nj","nj_mean_scale","nj_jerk","nj_residual","nj_balanced",
      "nj_reg5_g050","nj_reg5_g075","nj_reg5_g100","jerk_mean_scale","mix_mean_scale")

def name(n,k,g):
    return f"nj_{n}_reg{k}_g{int(round(100*g)):03d}"

FACTORIAL=tuple(name(n,k,g) for n in NUMERATORS for k in REGRESSIONS for g in GAMMAS)
METRICS=BASE+FACTORIAL

def common_valid(valid,radius=RADIUS):
    return _valid(valid,radius)

def factor_components(p):
    p=np.asarray(p,float)
    if p.ndim<2 or p.shape[-1]!=2 or len(p)<15:
        raise ValueError("15 consecutive 2D positions required")
    T=len(p)
    def at(k):
        return p[RADIUS+k:T-RADIUS+k]
    # Adjacent first differences avoid unnecessary large coordinate sums.
    u0,u1,u2,u3=(at(k+1)-at(k) for k in (-2,-1,0,1))
    am,a,ap=u1-u0,u2-u1,u3-u2
    A=norm(a)
    K=(norm(a-am)+norm(ap-a))/4
    N=dict(acc=A,jerk=K,mix=(A+K)/2)
    def slope(offsets):
        t=np.asarray(offsets,float);t-=t.mean()
        w=t/(t@t)
        anchor=at(offsets[0])
        out=np.zeros_like(anchor)
        for k,c in zip(offsets,w):
            out+=c*(at(k)-anchor)
        return out
    S=dict(chord=norm(at(1)-at(-1))/2,
           context=(norm(at(-1)-at(-3))+norm(at(3)-at(1)))/4)
    for k in REGRESSIONS:
        S[f"reg{k}"]=(norm(slope(list(range(-k-2,-2))))+
                     norm(slope(list(range(3,k+3)))))/2
    return N,S

def components(p):
    """Compatibility with the controlled acceleration-context suite."""
    n,s=factor_components(p)
    return n["acc"],s

def local_costs(p,fps,L):
    if not np.isfinite(L) or L<=0:
        raise ValueError("Invalid scale")
    N,S=factor_components(p)
    prev=previous_costs(p,fps,L)
    # Previous 13-frame scores trimmed by one frame on both ends.
    out={k:prev[k][1:-1] for k in BASE if k in prev}
    out.update(jerk_mean_scale=N["jerk"]/L,mix_mean_scale=N["mix"]/L)
    for n in NUMERATORS:
        for k in REGRESSIONS:
            for g in GAMMAS:
                out[name(n,k,g)]=normalized(N[n],S[f"reg{k}"],1.,g)
    return out

def describe():
    return dict(support="15 consecutive valid positions, common across all metrics",
        numerator=dict(acc="A=norm(a_t)",jerk="K=(norm(a_t-a[t-1])+norm(a[t+1]-a_t))/4",
                       mix="H=(A+K)/2"),
        acceleration="a_t=p[t+1]-2*p[t]+p[t-1]",
        calibration="A and K have the same gain for ideal alternating flicker; equal weighting fixed in advance",
        denominator="epsilon*(1+S/epsilon)^gamma",epsilon_px=1.,gammas=list(GAMMAS),
        regression_offsets=dict(reg4=[[-6,-5,-4,-3],[3,4,5,6]],
                                reg5=[[-7,-6,-5,-4,-3],[3,4,5,6,7]]),
        regression="mean of norms of two OLS slopes, identical across numerator choices; disjoint from all five numerator positions",
        previous_reg5="previous acceleration-based 13-frame Reg5, evaluated on common 15-frame support",
        baseline="fixed-scale A/K/H, original NJ, previous NJ-jerk, NJ-residual, NJ-balanced and previous Reg5 exponents",
        caveat="K and H retain sensitivity to genuine abrupt movement; no guarantee of monotonicity on individual perturbations")
