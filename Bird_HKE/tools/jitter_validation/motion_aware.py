"""Motion-aware jitter candidates, independent of reference annotations.

Input layout: (time, ..., 4 landmarks, 2). NaN marks unavailable positions.
All returned local scores have full time length, with unavailable centres NaN.
The comparison harness separately intersects supports; scores are never
computed by substituting reference coordinates for missing predictions.
"""
from __future__ import annotations
import numpy as np
from .core import norm
from .candidates import local_scores

BASE=("raw_acceleration","nj","nj_path","nj_jerk","nj_residual","nj_residual_scale","head_relative_residual")
TEMPORAL=("temporal_robust5","temporal_robust7","temporal_robust9",
          "temporal_adaptive","temporal_adaptive_scale","temporal_adaptive_head")
GEOMETRIC=("geometry_translation","geometry_similarity","geometry_similarity_motion")
COORD=BASE+TEMPORAL+GEOMETRIC
IMAGE=("image_motion","image_motion_relative")
ALL=COORD+IMAGE
ALPHA=.01
RADII=(2,3,4)


def valid_points(p):
    return np.isfinite(p).all(axis=-1)


def window_valid(v,radius):
    v=np.asarray(v,bool)
    out=np.zeros_like(v)
    if len(v)>2*radius:
        out[radius:-radius]=np.logical_and.reduce(
            [v[k:len(v)-2*radius+k] for k in range(2*radius+1)])
    return out


def _pad(values,n,radius):
    out=np.full((n,*values.shape[1:]),np.nan)
    out[radius:n-radius]=values
    return out


def _poly_window(p,radius,head):
    """Leave-centre-out quadratic fit. Window CV uses only neighbours.

    Select windows with PRESS residuals from an ordinary quadratic fit
    on the neighbours; then perform two Huber IRLS updates for prediction.
    Coordinates are centred at the neighbour mean to improve conditioning.
    All steps are vectorized across time, sample, and landmark dimensions.
    """
    n=len(p)
    offsets=np.r_[np.arange(-radius,0),np.arange(1,radius+1)]
    x=offsets/radius
    X=np.column_stack((np.ones_like(x),x,x*x))
    pinv=np.linalg.pinv(X)
    leverage=np.sum(X*pinv.T,axis=1)
    # Shape (T-2r, ..., neighbours, 2).
    y=np.stack([p[radius+k:n-radius+k] for k in offsets],axis=-2)
    centre=p[radius:n-radius]
    good=np.isfinite(y).all(axis=(-1,-2))&np.isfinite(centre).all(axis=-1)
    y=np.where(good[...,None,None],y,0.)
    offset=y.mean(axis=-2,keepdims=True)
    y=y-offset
    beta=np.einsum("ij,...jk->...ik",pinv,y)
    error=y-np.einsum("ij,...jk->...ik",X,beta)
    cv=np.mean(norm(error)/(1-leverage),axis=-1)
    # Fixed floor 0.1% of the detector scale avoids an unstable zero
    # residual scale. It scales with the image, never with the target error.
    for _ in range(2):
        residual=norm(y-np.einsum("ij,...jk->...ik",X,beta))
        scale=np.maximum(1.4826*np.median(residual,axis=-1),.001*head)
        w=np.minimum(1.,1.345*scale[...,None]/np.maximum(residual,1e-12))
        gram=np.einsum("ki,...k,kj->...ij",X,w,X)
        rhs=np.einsum("ki,...k,...kj->...ij",X,w,y)
        beta=np.linalg.solve(gram,rhs)
    estimate=beta[...,0,:]+offset[...,0,:]
    r=norm(centre-estimate)
    r=np.where(r<1e-10*head,0.,r)
    # Adjacent outside displacements on each side; never cross the centre.
    d=norm(np.diff(y,axis=-2))
    outside=np.concatenate((d[...,:radius-1],d[...,radius:]),axis=-1)
    speed=np.median(outside,axis=-1)
    return tuple(_pad(np.where(good,v,np.nan),n,radius) for v in (r,speed,cv))


def temporal_scores(p,head,eps=1.,alpha=ALPHA):
    p=np.asarray(p,float)
    if len(p)<9 or not np.isfinite(head) or head<=0 or eps<=0 or alpha<=0:
        raise ValueError("Nine positions and positive normalization scales required")
    r,s,cv=map(np.stack,zip(*[_poly_window(p,k,head) for k in RADII]))
    # Require all three windows for the adaptive score. Prefer larger
    # support on exact CV ties. The central observed value does not enter
    # the selection criterion, the fitted trajectory or its scale.
    good=np.isfinite(cv).all(axis=0)
    # Penalize longer support only via its actual neighbour prediction error.
    # Near-ties within 0.01% of head scale prefer the longer window.
    best=np.min(np.where(np.isfinite(cv),cv,np.inf),axis=0)
    eligible=np.isfinite(cv)&(cv<=best[None]+.0001*head)
    idx=np.max(np.where(eligible,np.arange(3).reshape((3,)+(1,)*(cv.ndim-1)),0),axis=0)
    rr=np.take_along_axis(r,idx[None],axis=0)[0]
    ss=np.take_along_axis(s,idx[None],axis=0)[0]
    rr=np.where(good,rr,np.nan); ss=np.where(good,ss,np.nan)
    return {
        "temporal_robust5":r[0]/(s[0]+eps),
        "temporal_robust7":r[1]/(s[1]+eps),
        "temporal_robust9":r[2]/(s[2]+eps),
        "temporal_adaptive":rr/(ss+eps),
        "temporal_adaptive_scale":rr/(ss+alpha*head),
        "temporal_adaptive_head":rr/head,
    },np.where(good,2*np.asarray(RADII)[idx]+1,np.nan)


def _loo_transform(src,dst,j,head,similarity=True):
    """Orientation-preserving least-squares 2D similarity from three peers.

    Use complex multiplication (rotation + scale) with a translation.
    Three peers must be finite in both frames; target must be finite.
    Degenerate peer spread and extreme scale estimates are undefined.
    """
    peers=[k for k in range(4) if k!=j]
    a=src[...,peers,:]; b=dst[...,peers,:]
    good=np.isfinite(a).all(axis=(-1,-2))&np.isfinite(b).all(axis=(-1,-2))
    good &= np.isfinite(src[...,j,:]).all(axis=-1)&np.isfinite(dst[...,j,:]).all(axis=-1)
    a=np.where(good[...,None,None],a,0.)
    b=np.where(good[...,None,None],b,0.)
    az=a[...,0]+1j*a[...,1]; bz=b[...,0]+1j*b[...,1]
    ac=az.mean(axis=-1); bc=bz.mean(axis=-1)
    a0=az-ac[...,None]; b0=bz-bc[...,None]
    denom=np.sum(np.abs(a0)**2,axis=-1)
    if similarity:
        good &= denom>=3*(.005*head)**2
        k=np.divide(np.sum(np.conj(a0)*b0,axis=-1),denom,
                    out=np.ones_like(ac),where=denom>0)
        good &= (np.abs(k)>=.25)&(np.abs(k)<=4.)
    else:
        k=np.ones_like(ac)
    z=src[...,j,0]+1j*src[...,j,1]
    estimate=bc+k*(z-ac)
    target=dst[...,j,0]+1j*dst[...,j,1]
    error=np.abs(target-estimate)
    # Do not let floating-point cancellation manufacture a ranking between
    # mathematically exact similarity transformations.
    error=np.where(error<1e-10*head,0.,error)
    return np.where(good,error,np.nan)


def geometric_scores(p,head,alpha=ALPHA):
    """Bidirectional leave-one-landmark-out compensation, no image use."""
    n=len(p)
    trans=[]; sim=[]
    for j in range(4):
        for target,similarity in ((trans,False),(sim,True)):
            f=_loo_transform(p[:-2],p[1:-1],j,head,similarity)
            b=_loo_transform(p[2:],p[1:-1],j,head,similarity)
            target.append((f+b)/2)
    tr=np.stack(trans,axis=-1); si=np.stack(sim,axis=-1)
    # Surrounding peer motion, excluding target landmark and centre frame,
    # for the optional motion-relative geometry score.
    outside=(norm(p[1:-3]-p[:-4])+norm(p[4:]-p[3:-1]))/2
    peer_speed=np.stack([np.median(outside[..., [k for k in range(4) if k!=j]],axis=-1)
                        for j in range(4)],axis=-1)
    return {"geometry_translation":_pad(tr/head,n,1),
            "geometry_similarity":_pad(si/head,n,1),
            "geometry_similarity_motion":_pad(si[1:-1]/(peer_speed+alpha*head),n,2)}


def coordinate_scores(p,fps,head):
    p=np.asarray(p,float)
    if p.ndim<3 or p.shape[-2:]!=(4,2) or len(p)<9:
        raise ValueError("Expected (T,...,4,2), T>=9")
    baseline=local_scores(p,fps,head)
    result={k:_pad(baseline[k],len(p),2) for k in BASE}
    temporal,selected=temporal_scores(p,head)
    result.update(temporal)
    result.update(geometric_scores(p,head))
    return result,selected


def describe():
    return dict(local_comparison_support="nine consecutive positions, same centres; geometry also requires valid peers",
        temporal="quadratic leave-centre-out fits in 5/7/9 frames; two Huber IRLS updates; choose by neighbour PRESS, longer on near tie",
        epsilon_px=1.,alpha_detector=.01,robust_fit_floor_fraction=.001,
        geometry="bidirectional leave-one-landmark-out translation and orientation-preserving similarity; scale range 0.25--4, minimum peer RMS spread 0.005 detector scale",
        normalization="fixed median frozen detector-box maximum side; not assumed to be anatomical head diameter",
        image="bidirectional dense optical flow, confidence gates independent of annotation; missing score is NaN")
