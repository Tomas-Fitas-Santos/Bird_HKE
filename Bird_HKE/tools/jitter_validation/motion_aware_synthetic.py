"""Four-landmark perspective motion and rendered-image stress experiments."""
from __future__ import annotations
import numpy as np
import cv2
import pandas as pd
from .core import norm,mean,point_metrics
from .synthetic import unit_noise,NOISE
from .image_motion import TrialGroup,stream_flow
from .motion_aware_stats import evaluate_group,pair_group
from .motion_aware import COORD,ALL

HEAD=100.
DURATION=2.
MOTIONS=("stationary","translation","acceleration","sharp_reversal","peck",
         "inplane_rotation","scale","yaw","pitch","compound","oscillation")
NOISE_KINDS=("iid","ar1","one_landmark","shared_translation","shared_ar1",
             "shared_rotation","shared_scale","impulse","alternating")
PLANAR=np.array([[-35.,-9.,0.],[8.,-24.,0.],[31.,7.,0.],[-5.,24.,0.]])
NONPLANAR=PLANAR.copy()
NONPLANAR[:,2]=[4.,15.,-12.,-5.]
CORNERS=np.array([[-50.,-50.,0.],[50.,-50.,0.],[50.,50.,0.],[-50.,50.,0.]])


def pose_motion(kind,strength,fps=30,duration=DURATION,planar=False):
    """Project a rigid four-point configuration through a pinhole camera.

    The nonplanar points and planar textured proxy are separate simulation
    models, not estimates of actual bird anatomy. Coordinates in pixels.
    """
    t=np.arange(int(round(duration*fps))+1)/fps
    q=t/duration
    n=len(t)
    xy=np.zeros((n,2));angles=np.zeros((n,3));z=np.full(n,400.)
    pulse=np.clip((t-duration/2+.1)/.2,0,1)
    smooth=3*pulse**2-2*pulse**3
    if kind=="stationary":
        pass
    elif kind=="translation":
        xy[:,0]=strength*40*(2*q-1)
        xy[:,1]=strength*12*(2*q-1)
    elif kind=="acceleration":
        xy[:,0]=strength*80*(q*q-.5)
    elif kind=="sharp_reversal":
        xy[:,0]=strength*80*(1-2*abs(q-.5)-.5)
    elif kind=="peck":
        h=(t-duration/2)/.075
        xy[:,0]=strength*30*np.where(abs(h)<=1,(1+np.cos(np.pi*h))/2,0.)
        angles[:,2]=strength*.35*np.where(abs(h)<=1,(1+np.cos(np.pi*h))/2,0.)
    elif kind=="inplane_rotation":
        angles[:,2]=strength*1.6*(smooth-.5)
    elif kind=="scale":
        z*=1+strength*.22*np.sin(2*np.pi*q)
    elif kind=="yaw":
        angles[:,1]=strength*1.3*(smooth-.5)
    elif kind=="pitch":
        angles[:,0]=strength*1.3*(smooth-.5)
    elif kind=="compound":
        angles[:,0]=strength*.35*np.sin(2*np.pi*q)
        angles[:,1]=strength*.7*np.sin(2*np.pi*q)
        angles[:,2]=strength*.6*np.cos(2*np.pi*q)
        xy[:,0]=strength*30*np.sin(2*np.pi*q)
        xy[:,1]=strength*15*np.cos(2*np.pi*q)
        z*=1+strength*.12*np.sin(2*np.pi*q)
    elif kind=="oscillation":
        xy[:,0]=strength*8*np.sin(2*np.pi*5*t)
        angles[:,2]=strength*.25*np.sin(2*np.pi*5*t)
    else:
        raise ValueError(kind)
    def project(points):
        result=[]
        for (ax,ay,az),shift,depth in zip(angles,xy,z):
            c,s=np.cos,np.sin
            rx=np.array([[1,0,0],[0,c(ax),-s(ax)],[0,s(ax),c(ax)]])
            ry=np.array([[c(ay),0,s(ay)],[0,1,0],[-s(ay),0,c(ay)]])
            rz=np.array([[c(az),-s(az),0],[s(az),c(az),0],[0,0,1]])
            p=points@(rz@ry@rx).T+np.r_[shift,depth]
            if np.any(p[:,2]<=0):
                raise ValueError("Behind camera")
            result.append(400*p[:,:2]/p[:,2,None]+160)
        return np.asarray(result)
    return project(PLANAR if planar else NONPLANAR),project(CORNERS)


def render_frames(corners,seed,condition="textured",size=320):
    """Render a textured planar proxy under the actual projective motion.

    The metric only receives these grayscale frames, never the homography.
    Low-texture, blur and partial occlusion conditions are deliberate
    degradations, not a physical bird renderer.
    """
    rng=np.random.default_rng(seed)
    tex=rng.integers(30,226,size=(128,128),dtype=np.uint8)
    tex=cv2.GaussianBlur(tex,(3,3),.65)
    for x in range(12,120,23):
        cv2.circle(tex,(x,(x*7)%105+10),5,int(30+(x*13)%195),-1)
    if condition=="low_texture":
        tex[:]=140
    bg=cv2.GaussianBlur(rng.integers(30,90,size=(size,size),dtype=np.uint8),(7,7),2.)
    src=np.array([[0,0],[127,0],[127,127],[0,127]],np.float32)
    mask=np.full(tex.shape,255,np.uint8)
    for i,quad in enumerate(corners):
        H=cv2.getPerspectiveTransform(src,quad.astype(np.float32))
        patch=cv2.warpPerspective(tex,H,(size,size),flags=cv2.INTER_LINEAR)
        visible=cv2.warpPerspective(mask,H,(size,size),flags=cv2.INTER_NEAREST)>0
        frame=np.where(visible,patch,bg).astype(np.uint8)
        if condition=="blur" and abs(i-(len(corners)-1)/2)<len(corners)*.12:
            frame=cv2.GaussianBlur(frame,(11,11),3.)
        if condition=="occlusion" and abs(i-(len(corners)-1)/2)<len(corners)*.18:
            frame[115:205,150:190]=95
        yield frame


def _noise(g,rng,kind):
    n=len(g)
    if kind=="iid":
        return rng.standard_normal(g.shape)
    if kind=="ar1":
        return np.stack([unit_noise(rng,n,"ar1") for _ in range(4)],axis=1)
    if kind=="alternating":
        return (-1.)**np.arange(n)[:,None,None]*rng.choice([-1.,1.],size=(1,4,2))
    if kind=="one_landmark":
        e=np.zeros_like(g)
        candidates=np.flatnonzero(np.isfinite(g).all(axis=-1).any(axis=0))
        if not len(candidates):
            raise ValueError("No landmark available for corruption")
        j=int(rng.choice(candidates));e[:,j]=rng.standard_normal((n,2))
        return e
    if kind=="shared_translation":
        return np.broadcast_to(rng.standard_normal((n,1,2)),g.shape)
    if kind=="shared_ar1":
        return np.broadcast_to(unit_noise(rng,n,"ar1")[:,None,:],g.shape)
    if kind=="impulse":
        e=np.zeros_like(g);e[int(rng.integers(4,n-4)),int(rng.integers(4))]=rng.choice([-1.,1.],2)
        return e
    if kind in ("shared_rotation","shared_scale"):
        # Draw one parameter for all landmarks per frame. Normalize its
        # typical induced displacement to the requested pixel amplitude.
        return rng.standard_normal(n)
    raise ValueError(kind)


def corrupt(g,e,kind,sigma):
    if sigma==0:
        return g.copy()
    if kind in ("shared_rotation","shared_scale"):
        c=g.mean(axis=1,keepdims=True)
        q=g-c
        scale=np.sqrt(np.mean(q*q))
        angle=sigma*e/max(scale,1e-8)
        if kind=="shared_scale":
            return c+q*np.exp(angle[:,None,None])
        a=angle[:,None]
        return c+np.stack((q[...,0]*np.cos(a)-q[...,1]*np.sin(a),
                           q[...,0]*np.sin(a)+q[...,1]*np.cos(a)),axis=-1)
    return g+sigma*e


def noise_groups(g,head,fps,rng,reps,meta,kinds=NOISE_KINDS,start=0,missing=None):
    """Batch each noise family; draws shared across all amplitude levels."""
    groups=[]
    for kind in kinds:
        samples=[];labels=[]
        for rep in range(reps):
            e=_noise(g,rng,kind)
            for sigma in NOISE:
                p=corrupt(g,e,kind,sigma)
                if missing is not None:
                    p=np.where(missing[...,None],p,np.nan)
                samples.append(p)
                labels.append(dict(**meta,noise_kind=kind,rep=rep,sigma_px=sigma,
                    injected_rmse_px=float(np.sqrt(mean(norm(p-g)**2)))))
        groups.append(TrialGroup(start,np.stack(samples,axis=1),labels,head,fps))
    return groups


def distortion_group(g,head,fps,meta):
    """Use a shared interior segment; delays have no padding/wraparound."""
    ref=g[5:-5]
    variants=[("perfect",0.,ref.copy()),
              ("constant",0.,np.broadcast_to(ref.mean(axis=0),ref.shape).copy())]
    variants += [("delay_frames",j,g[5-j:len(g)-5-j]) for j in (1,3,5)]
    variants += [("attenuation",j,ref.mean(axis=0)+j*(ref-ref.mean(axis=0))) for j in (.25,.5)]
    variants += [("offset_px",j,ref+np.array([j,0.])) for j in (2.,8.)]
    variants += [("linear_drift_px",j,ref+np.linspace(0,j,len(ref))[:,None,None]*np.array([1.,0.])) for j in (2.,8.)]
    for j in (3,7):
        h=j//2
        variants.append(("moving_average",j,np.stack([g[i-h:i+h+1].mean(axis=0) for i in range(5,len(g)-5)])))
    missing=ref.copy();missing[len(ref)//3:len(ref)//2,1]=np.nan
    variants.append(("missing_landmark",1.,missing))
    labels=[dict(**meta,distortion=k,level=v) for k,v,_ in variants]
    return TrialGroup(5,np.stack([p for _,_,p in variants],axis=1),labels,head,fps),ref


def summarize_distortion(group,ref):
    vals,valid,_=evaluate_group(group)
    rows=[]
    for i,meta in enumerate(group.labels):
        p=group.poses[:,i]
        err=point_metrics(p,group.fps,ref)
        for k,x in vals.items():
            eligible=valid[:,i]&valid[:,0]
            m=eligible&np.isfinite(x[:,i])&np.isfinite(x[:,0])
            rows.append(dict(**meta,metric=k,n_centres=int(m.sum()),n_eligible=int(eligible.sum()),
                n_possible=(len(p)-8)*4,score=mean(x[:,i][m]),clean_score=mean(x[:,0][m]),
                native_score=mean(x[:,i]),position_error=mean(norm(p-ref)),
                acceleration_error=mean(err["acceleration_error"]),velocity_error=mean(err["velocity_error"])))
    return pd.DataFrame(rows)


def acquisition_cases():
    rows=[]
    for kind in ("stationary","compound","yaw","peck","oscillation"):
        for fps in (15,25,30,60,120):
            g,_=pose_motion(kind,1.,fps)
            t=np.arange(len(g))/fps
            e=np.column_stack((np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t)))[:,None,:]
            for scale in (.25,.5,1.,2.,4.):
                for amp in (0.,1.):
                    p=scale*(g+amp*e)
                    group=TrialGroup(0,p[:,None], [{}], HEAD*scale,fps)
                    v,_,_=evaluate_group(group)
                    rows.append(dict(motion=kind,fps=fps,spatial_scale=scale,
                        amplitude_original_px=amp,**{k:mean(x) for k,x in v.items()}))
    return pd.DataFrame(rows)


def synthetic_runs(reps,image_reps,seed,flow_kwargs,progress=print):
    """Yield per-condition results for memory-bounded export."""
    rng=np.random.default_rng(seed)
    for kind in MOTIONS:
        for strength in ((0.,) if kind=="stationary" else (.5,1.5)):
            g,_=pose_motion(kind,strength)
            meta=dict(source="synthetic_3d",motion=kind,strength=strength,appearance="coordinate_only")
            progress(f"3D coordinates: {kind}, {strength}")
            pairs=[];native=[]
            for group in noise_groups(g,HEAD,30,rng,reps,meta):
                a,b=pair_group(group);pairs.append(a);native.append(b)
            d,ref=distortion_group(g,HEAD,30,meta)
            yield dict(synthetic_pairs=pd.concat(pairs,ignore_index=True),
                       synthetic_native=pd.concat(native,ignore_index=True),
                       synthetic_distortions=summarize_distortion(d,ref))
    # Render the same known planar 3D projection under challenging image
    # appearances. Coordinate-only nonplanar experiments remain separate.
    image_conditions=[(k,1.,"textured") for k in MOTIONS]
    image_conditions += [("stationary",0.,"low_texture"),("peck",1.,"blur"),
                         ("yaw",1.,"occlusion")]
    image_kinds=("iid","ar1","one_landmark","shared_translation","shared_rotation","impulse")
    for kind,strength,appearance in image_conditions:
        g,corners=pose_motion(kind,strength,planar=True)
        meta=dict(source="synthetic_render",motion=kind,strength=strength,appearance=appearance)
        progress(f"Rendered images: {kind}, {appearance}")
        groups=noise_groups(g,HEAD,30,rng,image_reps,meta,kinds=image_kinds)
        d,ref=distortion_group(g,HEAD,30,meta)
        flow=stream_flow(render_frames(corners,seed,appearance),groups+[d],len(g),**flow_kwargs)
        pairs=[];native=[]
        for group in groups:
            a,b=pair_group(group);pairs.append(a);native.append(b)
        clean_image=groups[0].image_scores()["image_motion"][:,0]
        visibility=np.ones(g.shape[:-1],bool)
        if appearance=="occlusion":
            tt=np.arange(len(g))
            visibility &= ~((abs(tt-(len(g)-1)/2)<len(g)*.18)[:,None]&
                (g[...,0]>=150)&(g[...,0]<190)&(g[...,1]>=115)&(g[...,1]<205))
        central=np.zeros_like(visibility);central[4:-4]=True
        diag=[]
        for label,mask in (("visible",visibility&central),("occluded",~visibility&central)):
            finite=mask&np.isfinite(clean_image)
            diag.append(dict(**meta,visibility=label,n_centres=int(mask.sum()),
                n_defined=int(finite.sum()),coverage=float(finite.sum()/mask.sum()) if mask.any() else np.nan,
                image_score=mean(clean_image[finite])))
        yield dict(synthetic_pairs=pd.concat(pairs,ignore_index=True),
                   synthetic_native=pd.concat(native,ignore_index=True),
                   synthetic_distortions=summarize_distortion(d,ref),
                   synthetic_flow_diagnostics=pd.DataFrame(diag),
                   flow_provenance=pd.DataFrame([dict(**meta,**flow)]))
    yield dict(acquisition=acquisition_cases())
    # Explicit acquisition sensitivity of image-assisted candidates.
    # Same continuous trajectory, rendering, and 5 Hz perturbation.
    image_acq=[]
    for kind in ("compound","yaw"):
        for fps in (15,30,60):
            g,corners=pose_motion(kind,1.,fps,planar=True)
            t=np.arange(len(g))/fps
            error=np.column_stack((np.sin(2*np.pi*5*t),np.cos(2*np.pi*5*t)))[:,None,:]
            for scale in (.5,1.,2.):
                progress(f"Image acquisition: {kind}, {fps} fps, {scale}x")
                # Pixel-centre mapping matches cv2 resizing convention.
                p=np.stack([((g+amp*error)+.5)*scale-.5 for amp in (0.,1.)],axis=1)
                group=TrialGroup(0,p,[dict(amp=0.),dict(amp=1.)],HEAD*scale,fps)
                frames=(cv2.resize(f,(round(320*scale),round(320*scale)),
                                    interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
                        for f in render_frames(corners,seed))
                stream_flow(frames,[group],len(g),**flow_kwargs)
                values,valid,_=evaluate_group(group)
                for k,v in values.items():
                    mask=valid[:,0]&valid[:,1]&np.isfinite(v[:,0])&np.isfinite(v[:,1])
                    image_acq.append(dict(motion=kind,fps=fps,spatial_scale=scale,metric=k,
                        n_centres=int(mask.sum()),n_eligible=int((valid[:,0]&valid[:,1]).sum()),
                        clean_score=mean(v[:,0][mask]),noisy_score=mean(v[:,1][mask])))
    yield dict(image_acquisition=pd.DataFrame(image_acq))
