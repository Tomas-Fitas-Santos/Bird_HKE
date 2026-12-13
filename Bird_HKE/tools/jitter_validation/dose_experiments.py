"""Movement and error generators for paired, gradually amplified jitter."""
from __future__ import annotations
import numpy as np
from .core import norm
from .synthetic import clean_motion,unit_noise,MOTIONS,SPEEDS
from .candidate_experiments import motion,STRESS
from .motion_aware_synthetic import pose_motion

NOISE_KINDS=("iid","ar1","alternating","impulse","burst","heteroscedastic",
             "motion_dependent","shared_translation")
SYNTHETIC_KINDS=NOISE_KINDS[:-1]
FINE_PHASES=(0.,.5)
DURATIONS=(.025,.075,.15,.3)


def _smoothstep(t,start,duration):
    q=np.clip((t-start)/duration,0.,1.)
    return q*q*(3-2*q)


def biological_motion(kind,speed,event_duration,phase,fps=30,duration=4.,seed=11):
    """Illustrative continuous paths, not measured avian biomechanics.

    Event duration and camera sampling phase are independently specified.
    speed is a displacement parameter in px per nominal 30-FPS frame.
    """
    t=np.arange(int(round(duration*fps))+1)/fps
    shift=phase/fps
    amp=8*speed
    start=duration*.35+shift
    z=np.zeros_like(t)
    if kind=="saccade":
        x=amp*_smoothstep(t,start,event_duration);y=.3*x
    elif kind=="saccade_train":
        x=z.copy();y=z.copy()
        for i,(dx,dy) in enumerate(((1,.2),(-.7,.7),(1,-.8),(-1,.1))):
            q=_smoothstep(t,.5+i*.72+shift,event_duration)
            x+=amp*dx*q;y+=amp*dy*q
    elif kind=="peck_train":
        x=z.copy();y=z.copy()
        for i in range(5):
            q=(t-(.4+i*.7+shift))/(event_duration/2)
            pulse=np.where(abs(q)<=1,(1+np.cos(np.pi*q))/2,0.)
            x+=amp*pulse;y+=.4*amp*pulse
    elif kind=="head_bob":
        # Alternating hold/thrust; smooth within the moving phase.
        q=(t+shift)/event_duration
        x=amp*(np.floor(q)+_smoothstep(q%1,.55,.45))*.22
        y=.15*amp*np.sin(2*np.pi*q)
    elif kind=="erratic_tracking":
        # Independent random direction changes and pauses on a continuous
        # time grid; event durations can be shorter than a camera interval.
        rng=np.random.default_rng(seed)
        x=z.copy();y=z.copy()
        at=.2+shift
        while at<duration:
            angle=rng.uniform(-np.pi,np.pi)
            d=event_duration*rng.uniform(.5,1.5)
            step=amp*rng.uniform(.25,1.2)
            q=_smoothstep(t,at,d)
            x+=step*np.cos(angle)*q;y+=step*np.sin(angle)*q
            at+=d+rng.uniform(.015,.25)
    elif kind=="abrupt_stop":
        # Genuine uniform motion followed by abrupt/gradual deceleration.
        elapsed=t-start
        u=np.clip(elapsed,0,event_duration)
        x=30*speed*(np.minimum(elapsed,0)+u-u*u/(2*event_duration))
        y=.25*x
    elif kind=="turn":
        # Piecewise integrated velocity; turn angle and duration fixed
        # by condition. Angular transition is continuous even at high speed.
        dense=np.arange(0,duration+1/1000,1/1000)
        theta=np.pi*.85*_smoothstep(dense,start,event_duration)
        xx=np.r_[0,np.cumsum(np.cos(theta[:-1]))]/1000*30*speed
        yy=np.r_[0,np.cumsum(np.sin(theta[:-1]))]/1000*30*speed
        x=np.interp(t,dense,xx);y=np.interp(t,dense,yy)
    else:
        raise ValueError(kind)
    return np.column_stack((x,y))+256


def synthetic_cases():
    # Previous exact single-point motions, including severe stress cases.
    for kind in (*MOTIONS,*STRESS):
        for speed in ((0.,) if kind=="stationary" else SPEEDS):
            g=motion(kind,speed)
            yield dict(source="synthetic",family="legacy",motion=kind,speed=speed,
                       duration_ms=-1.,phase=0.,trajectory_seed=0,fps=30.,L=100.),g[:,None,:]
    # Sample rapid events at two distinct camera phases. The finest events
    # are deliberately unresolved at 30 FPS, so ambiguity is not hidden.
    for kind in ("saccade","saccade_train","peck_train","head_bob","erratic_tracking","abrupt_stop","turn"):
        for speed in (1.,8.):
            for d in DURATIONS:
                for phase in FINE_PHASES:
                    seeds=(11,29) if kind=="erratic_tracking" else (11,)
                    for seed in seeds:
                        g=biological_motion(kind,speed,d,phase,seed=seed)
                        yield dict(source="synthetic",family="bird_like",motion=kind,speed=speed,
                                   duration_ms=1000*d,phase=phase,trajectory_seed=seed,fps=30.,L=100.),g[:,None,:]
    for kind in ("stationary","translation","sharp_reversal","peck","yaw","pitch","compound","oscillation"):
        for strength in ((0.,) if kind=="stationary" else (.5,1.5)):
            g,_=pose_motion(kind,strength)
            yield dict(source="synthetic",family="projected_3d",motion=kind,speed=strength,
                       duration_ms=-1.,phase=0.,trajectory_seed=0,fps=30.,L=100.),g


def noise_batch(g,rng,kind,reps):
    """Return fixed additive unit patterns (T,B,J,2), then scale externally.

    Levels are nominal per-axis SD/amplitude; actual RMS displacement is
    separately measured on valid observations. No re-drawing across dose.
    Each noise model is zero-mean conditional on baseline (random signs or
    centred Gaussian), even when its temporal envelope is motion dependent.
    """
    n,j,_=g.shape
    shape=(n,reps,j,2)
    if kind=="iid":
        return rng.standard_normal(shape)
    if kind=="ar1":
        x=rng.standard_normal(shape)
        for t in range(1,n):
            x[t]=.9*x[t-1]+np.sqrt(1-.9**2)*x[t]
        return x
    if kind=="alternating":
        return (-1.)**np.arange(n)[:,None,None,None]*rng.choice([-1.,1.],size=(1,reps,j,2))
    if kind=="shared_translation":
        return np.broadcast_to(rng.standard_normal((n,reps,1,2)),shape)
    if kind=="impulse":
        x=np.zeros(shape)
        # One spike on an actually valid centre where possible.
        valid=np.isfinite(g).all(axis=-1)
        candidates=np.argwhere(np.logical_and.reduce([valid[k:n-6+k] for k in range(7)]))
        if not len(candidates):
            raise ValueError("No valid spike centre")
        pick=candidates[rng.integers(len(candidates),size=reps)]
        x[pick[:,0]+3,np.arange(reps),pick[:,1],:]=rng.choice([-1.,1.],size=(reps,2))
        return x
    if kind=="burst":
        x=rng.standard_normal(shape)
        mask=np.zeros((n,reps,1,1))
        width=max(3,round(.15*n))
        for b in range(reps):
            start=int(rng.integers(0,n-width+1))
            mask[start:start+width,b]=1
        return x*mask
    if kind=="heteroscedastic":
        phase=rng.uniform(0,2*np.pi,(1,reps,1,1))
        envelope=.2+1.6*(1+np.sin(np.arange(n)[:,None,None,None]*2*np.pi/n+phase))/2
        return rng.standard_normal(shape)*envelope
    if kind=="motion_dependent":
        # Speed is used only to generate stress-test noise, never to score.
        d=norm(np.diff(g,axis=0))
        v=np.zeros((n,j))
        v[:-1]+=np.nan_to_num(d,nan=0.)/2
        v[1:]+=np.nan_to_num(d,nan=0.)/2
        scale=np.quantile(v,.9)
        envelope=.2+1.6*np.minimum(v/max(scale,1e-8),1.)
        return rng.standard_normal(shape)*envelope[:,None,:,None]
    raise ValueError(kind)
