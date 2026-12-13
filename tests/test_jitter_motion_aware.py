"""Numerical, coverage and miniature real-video tests for motion-aware jitter."""
from pathlib import Path
import json
import tempfile
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]
from tools.jitter_validation.motion_aware import (
    temporal_scores,coordinate_scores,geometric_scores,window_valid,COORD,ALL)
from tools.jitter_validation.motion_aware_synthetic import (
    pose_motion,render_frames,noise_groups,distortion_group,summarize_distortion)
from tools.jitter_validation.motion_aware_stats import (
    evaluate_group,pair_group,aggregate_pairs,monotonic_pairs,model_group,cross_conditions)
from tools.jitter_validation.image_motion import TrialGroup,transfer,stream_flow,texture
from tools.jitter_validation.motion_aware_real import real_runs,real_correlations,locate_video,file_hash
from tools.jitter_validation.core import point_metrics
from model_paths import run_relative


class MotionAwareJitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_temporal_center_excluded(self):
        t=np.arange(21,dtype=float)
        p=np.stack((t*t*.2+t+100,2*t+100),axis=-1)[:,None,:]+np.array([[[0.,0.],[5,4],[12,3],[7,15]]])
        a,w=temporal_scores(p,100.)
        self.assertAlmostEqual(a["temporal_adaptive_head"][10,0],0.,places=10)
        q=p.copy();q[10,0,0]+=3
        b,z=temporal_scores(q,100.)
        self.assertEqual(w[10,0],z[10,0])
        self.assertAlmostEqual(b["temporal_adaptive_head"][10,0],.03,places=10)
        for k in ("temporal_robust5","temporal_robust7","temporal_robust9"):
            self.assertGreater(b[k][10,0],0.)

    def test_geometry_coherent_motion_and_individual_noise(self):
        g,_=pose_motion("stationary",0.)
        t=np.arange(len(g))
        z=(g-g.mean(axis=1,keepdims=True))
        angle=.2*(-1.)**t
        p=np.stack((z[...,0]*np.cos(angle[:,None])-z[...,1]*np.sin(angle[:,None]),
                    z[...,0]*np.sin(angle[:,None])+z[...,1]*np.cos(angle[:,None])),axis=-1)
        p=p+g.mean(axis=1,keepdims=True)+2*(-1.)**t[:,None,None]
        v=geometric_scores(p,100.)
        self.assertLess(np.nanmax(v["geometry_similarity"]),1e-10)
        self.assertGreater(np.nanmean(v["geometry_translation"]),0.)
        a,_=coordinate_scores(p,30,100)
        self.assertGreater(np.nanmean(a["nj"]),0.)
        p[30,0]+=np.array([3.,0.])
        v=geometric_scores(p,100.)
        self.assertGreater(v["geometry_similarity"][30,0],.029)

    def test_3d_projection_is_not_2d_similarity(self):
        g,_=pose_motion("yaw",1.5)
        v=geometric_scores(g,100.)
        self.assertGreater(np.nanmax(v["geometry_similarity"]),1e-4)

    def test_scale_and_legacy_support(self):
        g,_=pose_motion("compound",1.)
        p=g+np.random.default_rng(42).normal(0,.5,g.shape)
        a,_=coordinate_scores(p,30,100.)
        b,_=coordinate_scores(p*3,30,300.)
        for k in ("temporal_adaptive_scale","temporal_adaptive_head","geometry_similarity",
                  "geometry_similarity_motion"):
            np.testing.assert_allclose(a[k],b[k],rtol=1e-8,atol=1e-10,equal_nan=True)
        old=point_metrics(p,30)
        np.testing.assert_allclose(a["nj"][2:-2],old["nj"][1:-1],rtol=1e-12,atol=1e-10)

    def test_missing_support(self):
        g,_=pose_motion("compound",1.)
        g[20,1]=np.nan
        group=TrialGroup(0,g[:,None],[{}],100.,30.)
        v,mask,_=evaluate_group(group)
        self.assertFalse(mask[16:25,0,1].any())
        self.assertTrue(mask[16:25,0,0].all())
        self.assertTrue(np.isnan(v["geometry_similarity"][20,0]).all())
        self.assertTrue(np.isfinite(v["temporal_adaptive"][20,0,0]))
        self.assertTrue(np.isnan(v["nj"][16:25,0,1]).all())

    def test_exact_flow_transfer(self):
        gray=np.tile(np.arange(32,dtype=np.uint8)[None]*4,(32,1))
        nxt=np.roll(gray,1,axis=1)
        f=np.zeros((32,32,2),np.float32);f[...,0]=1
        b=-f
        tex=np.full(gray.shape,20.,np.float32)
        s=np.array([[[10.,10.],[15.,10.]]])
        target=s+np.array([1.,0.])
        good=transfer(s,target,f,b,gray,nxt,tex,tex,np.ones(2))
        np.testing.assert_allclose(good,0.)
        err=transfer(s,target+np.array([2.,0.]),f,b,gray,nxt,tex,tex,np.ones(2))
        np.testing.assert_allclose(err,2.)
        rejected=transfer(s,target,f,f,gray,nxt,tex,tex,np.ones(2))
        self.assertTrue(np.isnan(rejected).all())

    def test_dense_flow_and_conditional_support(self):
        g,corners=pose_motion("stationary",0.,planar=True)
        clean=g[:21]
        noisy=clean.copy();noisy[:,0,0]+=2*(-1.)**np.arange(len(clean))
        group=TrialGroup(0,np.stack((clean,noisy),axis=1),
            [dict(rep=0,sigma_px=0.,noise_kind="alternating"),
             dict(rep=0,sigma_px=2.,noise_kind="alternating")],100.,30.)
        receipt=stream_flow(render_frames(corners[:21],2028),[group],21,max_side=320,preset="fast")
        self.assertEqual(receipt["flow_pairs"],20)
        pairs,native=pair_group(group)
        d=pairs[(pairs.scope=="image_common")&(pairs.metric=="image_motion")].iloc[0]
        self.assertGreater(d.coverage,.2)
        self.assertGreater(d.noisy_score,d.clean_score)
        # Explicitly textureless frames must not be interpreted as zero jitter.
        flat=[np.full((160,160),100,np.uint8) for _ in range(21)]
        group2=TrialGroup(0,np.ones((21,1,4,2))*80,[{}],100.,30.)
        stream_flow(flat,[group2],21,max_side=160,preset="fast")
        self.assertTrue(np.isnan(group2.image_scores()["image_motion"]).all())

    def test_paired_coverage_and_monotonicity(self):
        g,_=pose_motion("translation",.5)
        groups=noise_groups(g,100.,30.,np.random.default_rng(8),2,
            dict(source="synthetic_3d",motion="translation",strength=.5,appearance="coordinate_only"),
            kinds=("iid",))
        a,b=pair_group(groups[0])
        self.assertTrue((a.n_centres==a.n_eligible).all())
        self.assertEqual(len(a[a.scope=="coordinate_common"]),2*5*len(COORD))
        d=aggregate_pairs(a,[["source","noise_kind"]])
        self.assertTrue(d.auc.between(0,1).all())
        m=monotonic_pairs(a,["source","motion","strength","appearance","noise_kind","rep"])
        self.assertTrue(m.full_common_support.all())
        c=cross_conditions(a,["motion","strength","appearance"])
        self.assertTrue(c.auc.between(0,1).all())
        # Synthetic occlusion of image reliability, same mask for all candidates.
        grp=groups[0]
        grp.allocate();grp.forward[:]=0;grp.backward[:]=0
        grp.forward[20:30,1,0]=np.nan
        a,_=pair_group(grp)
        z=a[(a.scope=="image_common")&(a.rep==0)&(a.sigma_px==.25)]
        self.assertTrue((z.n_centres<z.n_eligible).all())
        self.assertEqual(z.n_centres.nunique(),1)

    def test_reference_independence(self):
        g,_=pose_motion("compound",1.)
        p=g+np.random.default_rng(42).normal(0,.5,g.shape)
        group=TrialGroup(0,p[:,None],[dict(model="example",scenario="FD",video="test")],100.,30.)
        v=np.ones(g.shape[:-1],bool)
        a,sa=model_group(group,g,v)
        b,sb=model_group(group,g+np.random.default_rng(1).normal(size=g.shape),v)
        np.testing.assert_allclose(a[list(COORD)],b[list(COORD)],equal_nan=True)
        self.assertFalse(np.allclose(a.acceleration_error,b.acceleration_error))
        pd.testing.assert_frame_equal(sa[sa.scope=="native"].reset_index(drop=True),
                                      sb[sb.scope=="native"].reset_index(drop=True))

    def test_miniature_real_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"ground_truth").mkdir()
            g,corners=pose_motion("translation",.25,planar=True)
            g=g[:32];corners=corners[:32]
            path=root/"example.avi"
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),30.,(320,320))
            if not writer.isOpened():
                self.skipTest("Local OpenCV build has no MJPG video writer")
            for frame in render_frames(corners,2028):
                writer.write(cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR))
            writer.release()
            ref=root/"ground_truth/example.json"
            ref.write_text(json.dumps([dict(joints=x.tolist(),joints_vis=[1]*4) for x in g]))
            entry=dict(alias=str(path),source=str(path),sha256=file_hash(path),
                ground_truth_snapshot=str(ref),ground_truth_sha256=file_hash(ref),frames=32,fps=30.)
            (root/"video_manifest.json").write_text(json.dumps([entry]))
            boxes=np.repeat(np.array([[[100.,100.],[220.,220.]]]),32,axis=0)
            rows=[]
            for scenario in ("FD","OS","CS"):
                relative=run_relative("hrnet-w32",scenario)
                folder=root/"results"/relative/"example";folder.mkdir(parents=True)
                p=g+np.random.default_rng(4).normal(0,.5,g.shape)
                np.savez(folder/"pose_coordinates.npz",initial=p,final=g,fps=30.,bboxes=boxes)
                rows.append(dict(model="/".join(relative.parts[:-2]),scenario=scenario,seed="seed_2026",
                    video="example",phase="initial",status="completed",
                    normalized_jitter=float(point_metrics(p,30)["nj"].mean())))
            pd.DataFrame(rows).to_csv(root/"comparison_metrics.csv",index=False)
            with patch("tools.jitter_validation.candidate_real.FINAL_MODEL_IDS",("hrnet-w32",)):
                batches=list(real_runs(root,False,2028,32,1,dict(max_side=320,preset="fast"),
                                       progress=lambda x:None))
            result=batches[1]
            self.assertEqual(len(result["real_centres"]),3*24*4)
            self.assertTrue(result["real_centres"].temporal_common.all())
            self.assertTrue(set(ALL).issubset(result["real_centres"].columns))
            self.assertEqual(set(result["real_pairs"].source),{"real_annotation","real_prediction"})
            self.assertTrue(len(real_correlations(result["real_centres"],2028,10))>0)
            self.assertEqual(result["real_flow_provenance"].flow_pairs.iloc[0],31)
            broken=dict(entry,sha256="0"*64)
            with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                locate_video(broken)


if __name__=="__main__":
    unittest.main()
