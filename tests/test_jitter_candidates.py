"""Numerical and miniature data-pipeline tests for candidate jitter metrics."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]
from tools.jitter_validation.candidates import (
    local_scores,scores,sparc_cost,five_valid,head_scale,METRICS,LOCAL)
from tools.jitter_validation.core import point_metrics
from tools.jitter_validation.candidate_experiments import (
    motion,paired_discrimination,monotonicity,synthetic_candidates,cross_motion)
from tools.jitter_validation.candidate_real import real_candidates,load_batch
from tools.jitter_validation.real import sha
from model_paths import run_relative


class JitterCandidateTests(unittest.TestCase):
    def test_exact_five_frame_geometry(self):
        def calc(x):
            p=np.column_stack((x,np.zeros(5)))
            return {k:v[0] for k,v in local_scores(p,30,100.).items()}
        uniform=calc([0,1,2,3,4])
        self.assertTrue(all(v==0 for v in uniform.values()))
        smooth=calc([4,1,0,1,4])
        flicker=calc([1,1,0,1,1])
        sharp=calc([2,1,0,1,2])
        self.assertEqual(smooth["nj"],2.)
        self.assertEqual(flicker["nj"],2.)
        self.assertEqual(sharp["nj"],2.)
        self.assertEqual(smooth["residual_px"],0.)
        self.assertEqual(flicker["residual_px"],1.)
        self.assertAlmostEqual(sharp["residual_px"],2/3)
        self.assertEqual(smooth["nj_jerk"],0.)
        self.assertAlmostEqual(smooth["nj_path"],1.)
        self.assertAlmostEqual(flicker["nj_residual"],1.)

    def test_polynomial_annihilation_and_noise(self):
        t=np.arange(-10.,11.)
        p=np.column_stack((3*t*t+t+100,2*t**3+20))
        self.assertLess(max(local_scores(p,30,100)["residual_px"]),1e-10)
        q=p.copy()
        q[10,0]+=3
        self.assertAlmostEqual(local_scores(q,30,100)["residual_px"][8],3.)

    def test_legacy_equivalence_and_bound(self):
        p=np.random.default_rng(2027).normal(size=(100,4,2))*20
        a=local_scores(p,30,100)
        b=point_metrics(p,30)
        for k in ("nj","raw_acceleration"):
            np.testing.assert_allclose(a[k],b[k][1:-1],rtol=1e-12,atol=1e-10)
        self.assertTrue((a["nj_path"]>=0).all())
        self.assertTrue((a["nj_path"]<2).all())

    def test_scale_invariance(self):
        p=np.random.default_rng(42).normal(size=(40,2))
        a=scores(p,30,100)
        b=scores(p*4,30,400)
        for m in ("nj_residual_scale","head_relative_residual","sparc_cost"):
            self.assertAlmostEqual(a[m],b[m],places=10)
        self.assertAlmostEqual(a["raw_acceleration"]*4,b["raw_acceleration"])
        self.assertNotAlmostEqual(a["nj"],b["nj"])

    def test_sparc_published_example_and_direction_ambiguity(self):
        # Published example from authors' smoothness.py: SPARC -1.41403.
        t=np.arange(-1.,1.,.01)
        self.assertAlmostEqual(sparc_cost(np.exp(-5*t*t),100.),1.41403,places=5)
        t=np.arange(33,dtype=float)
        translation=np.column_stack((5*t,0*t))
        alternating=np.column_stack((5*(t%2),0*t))
        a,b=scores(translation,30,100),scores(alternating,30,100)
        self.assertAlmostEqual(a["sparc_cost"],b["sparc_cost"])
        self.assertEqual(a["nj"],0.)
        self.assertGreater(b["nj"],0.)
        c=scores(np.zeros((32,2)),30,100)
        self.assertTrue(np.isnan(c["sparc_cost"]))
        self.assertEqual(c["sparc_stationary_zero"],0.)

    def test_masks_and_detector_scale(self):
        valid=np.array([True,True,False,True,True,True,True,True])
        np.testing.assert_array_equal(five_valid(valid),[False,False,False,True])
        b=np.array([[[0,0],[100,80]],[[0,0],[200,100]],[[-1,-1],[-1,-1]]])
        self.assertEqual(head_scale(b),(150.,2))
        with self.assertRaises(ValueError):
            head_scale(b[-1:])

    def test_discrimination_common_defined_support(self):
        rows=[]
        for kind in ("stationary","uniform"):
            p=motion(kind,4.)
            n=np.random.default_rng(3).normal(size=p.shape)
            for level in (0.,.25,1.):
                rows.append(dict(motion=kind,noise_kind="iid",rep=0,sigma_px=level,
                                 **scores(p+level*n,30,100.)))
        d=pd.DataFrame(rows)
        ids=["motion","noise_kind","rep"]
        a=paired_discrimination(d,ids,[["noise_kind"]])
        self.assertTrue((a[a.scope=="operational"].n_pairs==2).all())
        self.assertTrue((a[a.scope=="standard_sparc_common"].n_pairs==1).all())
        self.assertTrue(a.auc.between(0,1).all())
        m=monotonicity(d,ids)
        self.assertFalse(m[(m.metric=="sparc_cost")&(m.motion=="stationary")].defined_all_levels.iloc[0])

    def test_synthetic_smoke(self):
        out=synthetic_candidates(1,2027)
        s=out["synthetic_scores"]
        self.assertEqual(len(s),37*4*6)
        self.assertEqual(set(s.family),{"original","stress"})
        self.assertTrue(np.isfinite(s[list(LOCAL)]).all().all())
        z=out["reference_noise"]
        for metric in LOCAL:
            self.assertTrue((z.groupby(["motion","speed_parameter","rep"])[metric].nunique()==1).all())
        # Exercise cross-motion without the entire expensive matrix.
        c=cross_motion(s[(s.motion.isin(["stationary","sharp_reversal"]))&(s.speed_parameter.isin([0,4]))])
        self.assertGreater(len(c),0)

    def test_real_smoke_and_frozen_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"ground_truth").mkdir()
            manifest=[];dashboard=[]
            for video in ("a","b"):
                g=np.repeat(motion("pause_burst",4)[:64,None,:],4,axis=1)
                path=root/"ground_truth"/f"{video}.json"
                path.write_text(json.dumps([dict(joints=x.tolist(),joints_vis=[1]*4) for x in g]))
                manifest.append(dict(alias=f"{video}.mp4",ground_truth_snapshot=str(path),
                    ground_truth_sha256=sha(path),frames=len(g),fps=30))
                b=np.repeat(np.array([[[20.,20.],[120.,100.]]]),len(g),axis=0)
                for scenario in ("FD","OS","CS"):
                    model="hrnet-w32"
                    relative=run_relative(model,scenario)
                    folder=root/"results"/relative/video;folder.mkdir(parents=True)
                    p=g+np.random.default_rng(8).normal(0,.5,g.shape)
                    np.savez(folder/"pose_coordinates.npz",initial=p,final=g,fps=30,bboxes=b)
                    dashboard.append(dict(model="/".join(relative.parts[:-2]),scenario=scenario,
                        seed="seed_2026",video=video,phase="initial",status="completed",
                        normalized_jitter=float(point_metrics(p,30)["nj"].mean())))
            (root/"video_manifest.json").write_text(json.dumps(manifest))
            pd.DataFrame(dashboard).to_csv(root/"comparison_metrics.csv",index=False)
            with patch("tools.jitter_validation.candidate_real.FINAL_MODEL_IDS",("hrnet-w32",)):
                data,meta=real_candidates(root,False,2027,window=32,reps=1,bootstraps=10)
                self.assertEqual(len(data["real_centres"]),3*2*60*4)
                self.assertTrue(data["real_centres"].common_reference.all())
                self.assertTrue((data["detector_scales"].head_px==100).all())
                self.assertEqual(len(meta["videos"]),2)
                self.assertTrue(len(data["real_discrimination"])>0)
                target=root/"results"/run_relative("hrnet-w32","CS")/"a/pose_coordinates.npz"
                with np.load(target,allow_pickle=False) as f:
                    payload={k:f[k] for k in f.files}
                payload["bboxes"]=payload["bboxes"]+1
                np.savez(target,**payload)
                with self.assertRaisesRegex(ValueError,"Detector boxes differ"):
                    load_batch(root,False)


if __name__=="__main__":
    unittest.main()
