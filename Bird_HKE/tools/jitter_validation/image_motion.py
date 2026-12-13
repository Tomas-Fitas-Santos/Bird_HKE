"""Streaming, shared optical-flow evidence for motion-compensated jitter.

Dense DIS optical flow is computed from grayscale frames only, once per
direction per adjacent pair. No GT keypoints, boxes or model parameters
enter the flow computation. Fields are not stored for whole videos.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import cv2
from .core import norm


@dataclass
class TrialGroup:
    start: int
    poses: np.ndarray  # T,B,4,2; missing positions represented by NaN
    labels: list[dict]
    head: float
    fps: float
    # Raw directional prediction-transfer error, in original image pixels.
    forward: np.ndarray | None = field(default=None,repr=False)
    backward: np.ndarray | None = field(default=None,repr=False)

    def allocate(self):
        if self.poses.ndim!=4 or self.poses.shape[-2:]!=(4,2) or self.poses.shape[1]!=len(self.labels):
            raise ValueError(f"Invalid trial batch: {self.poses.shape}")
        self.forward=np.full(self.poses.shape[:-1],np.nan,dtype=np.float32)
        self.backward=np.full_like(self.forward,np.nan)

    def image_scores(self):
        if self.forward is None or self.backward is None:
            raise ValueError("Flow not evaluated")
        residual=(self.forward.astype(float)+self.backward.astype(float))/2
        p=self.poses
        # Same outside-motion definition as earlier five-frame residual.
        outside=(norm(p[1:-3]-p[:-4])+norm(p[4:]-p[3:-1]))/2
        relative=np.full_like(residual,np.nan)
        relative[2:-2]=residual[2:-2]/(outside+.01*self.head)
        return {"image_motion":residual/self.head,"image_motion_relative":relative}


def grayscale(frame,max_side):
    a=np.asarray(frame)
    if a.ndim==3:
        a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    if a.ndim!=2 or a.dtype!=np.uint8:
        raise ValueError("Expected uint8 RGB/BGR or grayscale image")
    h,w=a.shape
    scale=min(1.,max_side/max(h,w)) if max_side else 1.
    nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    if (nh,nw)!=(h,w):
        a=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_AREA)
    return a,np.array([nw/w,nh/h],float)


def bilinear(field,points):
    """Sample on the final spatial axes of a 2D image or H,W,C field."""
    field=np.asarray(field)
    p=np.asarray(points,float)
    h,w=field.shape[:2]
    finite=np.isfinite(p).all(axis=-1)
    good=finite&(p[...,0]>=0)&(p[...,0]<w-1)&(p[...,1]>=0)&(p[...,1]<h-1)
    x=np.where(good,p[...,0],0.)
    y=np.where(good,p[...,1],0.)
    x0=x.astype(np.int64);y0=y.astype(np.int64)
    dx=x-x0;dy=y-y0
    if field.ndim==3:
        dx=dx[...,None];dy=dy[...,None]
    val=(field[y0,x0]*(1-dx)*(1-dy)+field[y0,x0+1]*dx*(1-dy)+
         field[y0+1,x0]*(1-dx)*dy+field[y0+1,x0+1]*dx*dy)
    return np.where(good[...,None] if field.ndim==3 else good,val,np.nan)


def texture(gray):
    # Local standard deviation in intensity units; excludes textureless
    # regions which can give apparently consistent but meaningless flow.
    a=gray.astype(np.float32)
    mu=cv2.boxFilter(a,-1,(9,9),normalize=True)
    mu2=cv2.boxFilter(a*a,-1,(9,9),normalize=True)
    return np.sqrt(np.maximum(mu2-mu*mu,0.))


def transfer(source, target, flow, reverse, gray0, gray1, tex0, tex1, scale,
             fb_abs=1.,fb_rel=.05,min_texture=5.,photo_max=30.):
    """Warp source coordinates with flow and compare to target predictions.

    Gate only image evidence at source and its flow endpoint: forward-back
    consistency, texture and photometric error. Target coordinates must
    exist, but their residual does not determine reliability. Thresholds
    are fixed before analysis, in resized image pixels/intensity units.
    """
    # cv2 resize maps pixel centres, not the upper-left pixel corners.
    s=(source+.5)*scale-.5
    delta=bilinear(flow,s)
    endpoint=s+delta
    back=bilinear(reverse,endpoint)
    fb=norm(delta+back)
    limit=fb_abs+fb_rel*norm(delta)
    photo=np.abs(bilinear(gray0,s)-bilinear(gray1,endpoint))
    good=(np.isfinite(source).all(axis=-1)&np.isfinite(target).all(axis=-1)&
          (fb<=limit)&(photo<=photo_max)&(bilinear(tex0,s)>=min_texture)&
          (bilinear(tex1,endpoint)>=min_texture))
    residual=norm(target-((endpoint+.5)/scale-.5))
    return np.where(good,residual,np.nan).astype(np.float32)


def stream_flow(frames,groups,expected_frames,max_side=1280,preset="medium",
                fb_abs=1.,fb_rel=.05,min_texture=5.,photo_max=30.):
    """Compute each bidirectional field once, query all active trial batches.

    Memory is O(frame area + stored poses/residuals), not O(video length *
    frame area). Segment start indices are in original decoded frame order.
    """
    if expected_frames<2 or not groups:
        raise ValueError("Nonempty video and trials required")
    if min_texture<0 or photo_max<0 or fb_abs<0 or fb_rel<0:
        raise ValueError("Invalid flow gates")
    constants={"medium":cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
               "fast":cv2.DISOPTICAL_FLOW_PRESET_FAST}
    if preset not in constants:
        raise ValueError(preset)
    forward=cv2.DISOpticalFlow_create(constants[preset])
    backward=cv2.DISOpticalFlow_create(constants[preset])
    active=[[] for _ in range(expected_frames-1)]
    for group in groups:
        group.allocate()
        if group.start<0 or group.start+len(group.poses)>expected_frames:
            raise ValueError("Trial exceeds video timeline")
        for t in range(group.start,group.start+len(group.poses)-1):
            active[t].append((group,t-group.start))
    iterator=iter(frames)
    prev,scale=grayscale(next(iterator),max_side)
    tex_prev=texture(prev)
    count=1
    pairs=0
    for current in iterator:
        if count>=expected_frames:
            raise ValueError("Video contains more frames than the frozen manifest")
        curr,s=grayscale(current,max_side)
        if curr.shape!=prev.shape or not np.array_equal(scale,s):
            raise ValueError("Video dimensions changed")
        if active[count-1]:
            f=forward.calc(prev,curr,None)
            b=backward.calc(curr,prev,None)
            tex_curr=texture(curr)
            kw=dict(fb_abs=fb_abs,fb_rel=fb_rel,min_texture=min_texture,photo_max=photo_max)
            for group,t in active[count-1]:
                a,z=group.poses[t],group.poses[t+1]
                group.forward[t+1]=transfer(a,z,f,b,prev,curr,tex_prev,tex_curr,scale,**kw)
                group.backward[t]=transfer(z,a,b,f,curr,prev,tex_curr,tex_prev,scale,**kw)
            pairs+=1
        else:
            tex_curr=texture(curr)
        prev,tex_prev=curr,tex_curr
        count+=1
    if count!=expected_frames:
        raise ValueError(f"Decoded {count} frames, expected {expected_frames}")
    return dict(frames=count,flow_pairs=pairs,working_height=int(prev.shape[0]),
                working_width=int(prev.shape[1]),scale_x=float(scale[0]),scale_y=float(scale[1]),
                preset=preset,fb_abs=fb_abs,fb_rel=fb_rel,min_texture=min_texture,
                photo_max=photo_max,max_side=max_side)


def video_frames(path,expected_fps):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {path}")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isclose(fps,expected_fps,rtol=1e-5,atol=1e-4):
            raise ValueError(f"FPS mismatch for {path}: {fps} vs {expected_fps}")
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()
