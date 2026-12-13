"""Numerical primitives for the independent normalized-jitter validation.

Coordinates are image pixels. Temporal derivatives use seconds. Synthetic
coordinates are allowed to be negative; real-data validity is passed explicitly.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

EPSILONS = (1e-6, .1, .5, 1., 2., 5.)
EPSILON = 1.
METRICS = ("nj", "raw_acceleration", "acceleration_error", "velocity_error",
           "position_error", "spectral_raw", "spectral_residual", "lag_frames")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def mean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float("nan")


def triplets(valid):
    return valid[:-2] & valid[1:-1] & valid[2:]


def point_metrics(p, fps, reference=None, epsilon=EPSILON):
    """Arrays at triplet centres; masks are applied by the caller."""
    p = np.asarray(p, dtype=float)
    if p.ndim < 2 or p.shape[-1] != 2 or len(p) < 3:
        raise ValueError("Expected at least three 2D positions")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid fps/epsilon")
    u = p[1:-1] - p[:-2]
    v = p[2:] - p[1:-1]
    d = v - u
    span = norm((u + v) / 2)
    result = dict(nj=norm(d) / (span + epsilon), raw_acceleration=norm(d) * fps**2,
                  second_difference=norm(d), chord_px=span,
                  speed=(norm(u) + norm(v)) * fps / 2)
    if reference is not None:
        g = np.asarray(reference, dtype=float)
        if p.shape != g.shape:
            raise ValueError("Reference/prediction shape mismatch")
        gu = g[1:-1] - g[:-2]
        gv = g[2:] - g[1:-1]
        gd = gv - gu
        denom = norm(gu) * norm(gv)
        cosine = np.divide(np.sum(gu * gv, axis=-1), denom,
                           out=np.full_like(denom, np.nan), where=denom > 1e-12)
        result.update(
            acceleration_error=norm(d-gd)*fps**2,
            # Mean of the two adjacent velocity-error magnitudes, on matched
            # triplets. Separate full valid-pair MPJVE is available below.
            velocity_error=(norm(u-gu)+norm(v-gv))*fps/2,
            position_error=norm(p[1:-1]-g[1:-1]),
            reference_speed=(norm(gu)+norm(gv))*fps/2,
            reference_acceleration=norm(gd)*fps**2,
            reference_turn_deg=np.degrees(np.arccos(np.clip(cosine,-1,1))),
            reference_nj=norm(gd)/(norm((gu+gv)/2)+epsilon))
    return result


def mpjve(p,g,fps):
    return mean(norm(np.diff(p,axis=0)-np.diff(g,axis=0))*fps)


def spectral_high_rms(p, cutoff=.25):
    """High-band RMS (px), after removing an affine trend per coordinate.

    Two-sided power via rFFT with correct DC/Nyquist weights, normalized by
    Parseval. Rectangular window: finite-window leakage remains possible.
    Cutoff is cycles/frame, NOT a constant physical frequency across FPS.
    """
    p = np.asarray(p,dtype=float)
    n = len(p)
    if p.shape != (n,2) or n < 8 or not np.isfinite(p).all():
        return float("nan")
    t = np.arange(n,dtype=float)
    t -= t.mean()
    q = p-p.mean(axis=0)
    q -= t[:,None]*(t@q)/(t@t)
    f = np.fft.rfft(q,axis=0)
    power = np.sum(np.abs(f)**2,axis=1)
    weights = np.full(len(power),2.)
    weights[0] = 1.
    if n%2 == 0:
        weights[-1] = 1.
    return float(np.sqrt(np.sum((power*weights)[np.fft.rfftfreq(n)>=cutoff])/n**2))


def lag_estimate(p,g,max_lag=5):
    """Signed frame delay by velocity matching on a fixed interior support.

    Positive means the prediction follows the reference late. Remove mean
    velocity and compare normalized vector sequences (cosine similarity).
    Flat/ambiguous objectives return NaN, not a spurious zero or boundary lag.
    """
    p,g = np.asarray(p,float),np.asarray(g,float)
    if p.shape != g.shape or p.ndim != 2 or p.shape[1]!=2 or not (np.isfinite(p).all() and np.isfinite(g).all()):
        return float("nan"),float("nan")
    a,b = np.diff(p,axis=0),np.diff(g,axis=0)
    m = int(max_lag)
    if len(a) < 2*m+8:
        return float("nan"),float("nan")
    b = b[m:len(b)-m]
    b = b-b.mean(axis=0)
    bn = np.linalg.norm(b)
    scores = []
    for k in range(-m,m+1):
        x = a[m+k:len(a)-m+k]
        x = x-x.mean(axis=0)
        den = np.linalg.norm(x)*bn
        scores.append(float(np.sum(x*b)/den) if den>1e-10 else np.nan)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        return float("nan"),float("nan")
    order = np.argsort(scores)
    best = int(order[-1])
    if scores[best]-scores[order[-2]] < 1e-6:
        return float("nan"),float(scores[best])
    return float(best-m),float(scores[best])


def trajectory_metrics(p,g,fps,epsilon=EPSILON, *, spectral=True, lag=False):
    a = point_metrics(p,fps,g,epsilon)
    result = {k:mean(a[k]) for k in ("nj","raw_acceleration","acceleration_error",
                                    "velocity_error","position_error","reference_speed",
                                    "reference_acceleration","reference_nj")}
    result["velocity_error"] = mpjve(p,g,fps)
    result["position_error"] = mean(norm(p-g))
    if spectral:
        result["spectral_raw"] = spectral_high_rms(p)
        result["spectral_residual"] = spectral_high_rms(p-g)
    if lag:
        result["lag_frames"],result["lag_similarity"] = lag_estimate(p,g)
    return result


def auc_clean_corrupt(clean, corrupt):
    """Probability that a corrupted sample scores above a clean one; half ties."""
    a,b = np.asarray(clean,float),np.asarray(corrupt,float)
    a,b = a[np.isfinite(a)],b[np.isfinite(b)]
    if not len(a) or not len(b):
        return float("nan")
    ranks = rankdata(np.r_[a,b])
    return float((ranks[len(a):].sum()-len(b)*(len(b)+1)/2)/(len(a)*len(b)))


def rho(a,b):
    a,b = np.asarray(a,float),np.asarray(b,float)
    mask = np.isfinite(a)&np.isfinite(b)
    a,b = a[mask],b[mask]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:
        return float("nan")
    return float(spearmanr(a,b).statistic)


def interval(x):
    x = np.asarray(x,float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0,mean=np.nan,sd=np.nan,p025=np.nan,p975=np.nan)
    return dict(n=int(len(x)),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else np.nan,
                p025=float(np.quantile(x,.025)),p975=float(np.quantile(x,.975)))
