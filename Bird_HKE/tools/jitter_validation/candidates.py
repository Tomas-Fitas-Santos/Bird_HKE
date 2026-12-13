"""Candidate ground-truth-independent scores. All scores are costs (lower is smoother).

Local candidates share exactly the five-frame support centred at t.
SPARC is a segment score, evaluated on the same input segment, not a local
score. The sign is reversed for discrimination comparisons.
"""
from __future__ import annotations
import numpy as np
from .core import norm, mean, spectral_high_rms

ALPHA=.01
METRICS=("raw_acceleration","nj","nj_path","nj_jerk","residual_px",
         "nj_residual","nj_residual_scale","head_relative_residual",
         "spectral_raw","sparc_cost","sparc_stationary_zero")
LOCAL=METRICS[:8]
# Operational comparison includes a separately labelled extension of SPARC
# at zero speed. Standard SPARC is evaluated on its defined common subset.
OPERATIONAL=tuple(k for k in METRICS if k!="sparc_cost")


def five_valid(v):
    v=np.asarray(v,bool)
    if len(v)<5:
        return np.empty((0,*v.shape[1:]),bool)
    return v[:-4]&v[1:-3]&v[2:-2]&v[3:-1]&v[4:]


def head_scale(boxes):
    """Median maximum side of frozen detector boxes; no annotation use."""
    b=np.asarray(boxes,float)
    if b.ndim!=3 or b.shape[1:]!=(2,2):
        raise ValueError(f"Expected detector boxes (T,2,2): {b.shape}")
    d=b[:,1]-b[:,0]
    valid=np.isfinite(b).all(axis=(1,2))&(b>=0).all(axis=(1,2))&(d>0).all(axis=1)
    if not valid.any():
        raise ValueError("No valid detector boxes for head scale")
    return float(np.median(d[valid].max(axis=1))),int(valid.sum())


def local_scores(p,fps,head_px,epsilon=1.,alpha=ALPHA):
    p=np.asarray(p,float)
    if len(p)<5 or p.ndim<2 or p.shape[-1]!=2:
        raise ValueError("Expected at least five 2D coordinates")
    if not all(np.isfinite(x) and x>0 for x in (fps,head_px,epsilon,alpha)):
        raise ValueError("Invalid scale, fps or epsilon")
    a,b,c,d,e=p[:-4],p[1:-3],p[2:-2],p[3:-1],p[4:]
    u=c-b
    v=d-c
    accel=v-u
    chord=norm(u+v)/2
    path=(norm(u)+norm(v))/2
    outside=(norm(b-a)+norm(e-d))/2
    # Mean magnitudes of adjacent third differences, centred symmetrically.
    # Normalize by average of all four one-frame path magnitudes.
    jerk=(norm(d-3*c+3*b-a)+norm(e-3*d+3*c-b))/2
    jerk_path=(path+outside)/2
    # 1/6 fourth difference; quadratic/cubic polynomials are annihilated.
    # Compute in differences to reduce cancellation of large offsets.
    residual=norm((e-d)-3*(d-c)+3*(c-b)-(b-a))/6
    return dict(raw_acceleration=norm(accel)*fps**2,
                nj=norm(accel)/(chord+epsilon),
                nj_path=norm(accel)/(path+epsilon),
                nj_jerk=jerk/(jerk_path+epsilon),
                residual_px=residual,
                nj_residual=residual/(outside+epsilon),
                nj_residual_scale=residual/(outside+alpha*head_px),
                head_relative_residual=residual/head_px)


def sparc_cost(speed,fps,padlevel=4,fc=10.,threshold=.05):
    """Positive spectral arc length (negative published SPARC).
    
    Independent implementation of the published spectral arc length
    algorithm: normalized FFT, adaptive last threshold crossing, arc
    length on the contiguous low-frequency interval. Limit to Nyquist.
    Ref: Balasubramanian et al. (2015), doi:10.1186/s12984-015-0090-9;
    authors' example: github.com/siva82kb/SPARC/blob/master/scripts/smoothness.py.
    Undefined zero-speed or degenerate spectral support returns NaN.
    """
    s=np.asarray(speed,float)
    if s.ndim!=1 or len(s)<4 or not np.isfinite(s).all() or np.any(s<0):
        return np.nan
    if not np.isfinite(fps) or fps<=0 or not np.isfinite(fc) or fc<=0 or not 0<threshold<1:
        raise ValueError("Invalid SPARC settings")
    if not np.any(s>0):
        return np.nan
    nfft=2**(int(np.ceil(np.log2(len(s))))+padlevel)
    f=np.fft.rfftfreq(nfft,1/fps)
    mag=np.abs(np.fft.rfft(s,nfft))
    mag/=mag[0]  # DC is the maximum for nonnegative speed
    above=np.flatnonzero((f<=min(fc,fps/2))&(mag>=threshold))
    if not len(above) or above[-1]<1:
        return np.nan
    k=int(above[-1])+1
    return float(np.hypot(np.diff(f[:k])/f[k-1],np.diff(mag[:k])).sum())


def scores(p,fps,head_px,epsilon=1.,alpha=ALPHA,fc=10.):
    p=np.asarray(p,float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():
        raise ValueError("Segment must contain finite 2D coordinates")
    out={k:mean(x) for k,x in local_scores(p,fps,head_px,epsilon,alpha).items()}
    speed=norm(np.diff(p,axis=0))*fps
    cost=sparc_cost(speed,fps,fc=fc)
    out.update(spectral_raw=spectral_high_rms(p),sparc_cost=cost,
               sparc_stationary_zero=0. if np.all(speed==0) else cost)
    return out


def describe():
    return dict(alpha=ALPHA,epsilon_px=1.,synthetic_head_px=100.,
        sparc=dict(sign="negative of published SPARC, lower is smoother",
                   padding=4,max_cutoff_hz=10.,amplitude_threshold=.05,
                   stationary="undefined; separate operational variant assigns zero only to exactly stationary segments",
                   reference="https://doi.org/10.1186/s12984-015-0090-9"),
        local_support="same five consecutive positions; local scores averaged over centres 2 through T-3",
        segment_support="SPARC and spectral RMS evaluated on identical full segments",
        head_scale="median maximum side of exact common detector boxes per video, not GT")
