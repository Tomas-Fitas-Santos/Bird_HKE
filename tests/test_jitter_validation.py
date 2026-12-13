"""Analytic and miniature end-to-end checks for normalized-jitter validation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]
from tools.jitter_validation.core import (
    point_metrics, trajectory_metrics, triplets, lag_estimate, spectral_high_rms,
    auc_clean_corrupt,
)
from tools.jitter_validation.synthetic import clean_motion, synthetic, discrimination, monotonicity
from tools.jitter_validation.real import load_reference, regime, file_rows, sha, real_validation
from tools.jitter_validation.report import plots, tables


class JitterValidationTests(unittest.TestCase):
    def test_exact_triplet_geometry(self):
        for p,j in [([[0,0],[10,0],[20,0]],0.),
                    ([[0,0],[10,0],[24,0]],4/13),
                    ([[0,0],[2,0],[0,0]],4.),
                    ([[0,0],[10,0],[0,0]],20.)]:
            a=point_metrics(np.asarray(p),30)
            self.assertAlmostEqual(a["nj"][0],j)
        p=np.array([[0,0],[6,0],[-2,0]])
        self.assertAlmostEqual(point_metrics(p,30)["nj"][0],7.)

    def test_same_acceleration_different_motion(self):
        a=point_metrics(np.array([[0,0],[10,0],[24,0]]),30)
        b=point_metrics(np.array([[0,0],[2,0],[0,0]]),30)
        np.testing.assert_allclose(a["raw_acceleration"],b["raw_acceleration"])
        self.assertLess(a["nj"][0],b["nj"][0])

    def test_reference_independence_and_failure_cases(self):
        g=clean_motion("curved",4)
        p=g.copy()
        ref=g+np.random.default_rng(42).normal(size=g.shape)
        a,b=trajectory_metrics(p,g,30),trajectory_metrics(p,ref,30)
        self.assertEqual(a["nj"],b["nj"])
        self.assertEqual(a["raw_acceleration"],b["raw_acceleration"])
        self.assertEqual(a["acceleration_error"],0)
        self.assertGreater(b["acceleration_error"],0)
        offset=trajectory_metrics(p+10,g,30)
        self.assertAlmostEqual(offset["nj"],a["nj"])
        self.assertGreater(offset["position_error"],10)
        const=trajectory_metrics(np.full_like(g,256),g,30)
        self.assertEqual(const["nj"],0.)
        self.assertGreater(const["velocity_error"],0.)

    def test_scale_and_fps(self):
        p=np.array([[0.,0.],[2,0],[5,0]])
        a=point_metrics(p,30)
        b=point_metrics(2*p,60,epsilon=2)
        np.testing.assert_allclose(a["nj"],b["nj"])
        np.testing.assert_allclose(b["raw_acceleration"],a["raw_acceleration"]*8)

    def test_spectral_and_lag(self):
        t=np.arange(128,dtype=float)
        self.assertLess(spectral_high_rms(np.column_stack([t,2*t])),1e-10)
        self.assertGreater(spectral_high_rms(np.column_stack([(-1.)**t,(-1.)**t])),1.)
        g=clean_motion("pause_burst",4)
        self.assertEqual(lag_estimate(g[2:-8],g[5:-5])[0],3.)
        self.assertTrue(np.isnan(lag_estimate(np.ones_like(g),g)[0]))
        uniform=clean_motion("uniform",4)
        self.assertTrue(np.isnan(lag_estimate(uniform,uniform)[0]))

    def test_missing_predictions(self):
        valid=np.array([True,True,False,True,True,True])
        np.testing.assert_array_equal(triplets(valid),[False,False,False,True])
        self.assertAlmostEqual(auc_clean_corrupt([1,2],[3,4]),1.)
        self.assertAlmostEqual(auc_clean_corrupt([1,2],[1,2]),.5)

    def test_real_reference_loading_and_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"ground_truth").mkdir()
            g=np.repeat(clean_motion("uniform",1)[:32,None,:],4,axis=1)
            rows=[dict(joints=x.tolist(),joints_vis=[1,1,1,1]) for x in g]
            rows[5]["joints_vis"][1]=0
            path=root/"ground_truth"/"example.json"
            path.write_text(json.dumps(rows))
            video,ref,v,fps,_=load_reference(root,dict(alias="example.mp4",
                ground_truth_snapshot=str(path),ground_truth_sha256=sha(path),frames=32,fps=30))
            self.assertEqual(video,"example")
            self.assertFalse(v[5,1])
            pred_valid=np.ones_like(v)
            pred_valid[6,0]=False
            common=triplets(v&pred_valid)
            edges=[0,5,10,20,50,100]
            data=file_rows(ref,ref,pred_valid,v,fps,common,edges,edges)
            self.assertEqual(int(data.common_reference.sum()),int(common.sum()))
            self.assertTrue(data.loc[~data.matched_reference,"acceleration_error"].isna().all())
            self.assertTrue(np.isfinite(data.nj).all())
            self.assertEqual(regime([30],edges)[0],"fast")
            # Verify equality with the current production formula without
            # importing its unrelated plotting/model dependencies.
            d=ref[2:]-2*ref[1:-1]+ref[:-2]
            s=ref[2:]-ref[:-2]
            expected=np.linalg.norm(d,axis=2)/(np.linalg.norm(s,axis=2)/2+1.)
            np.testing.assert_allclose(point_metrics(ref,30)["nj"],expected)

    def test_miniature_real_pipeline(self):
        from unittest.mock import patch
        from model_paths import run_relative
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"ground_truth").mkdir()
            manifest=[]; dashboard=[]
            for video in ("a","b"):
                g=np.repeat(clean_motion("pause_burst",4)[:64,None,:],4,axis=1)
                path=root/"ground_truth"/f"{video}.json"
                path.write_text(json.dumps([dict(joints=x.tolist(),joints_vis=[1]*4) for x in g]))
                manifest.append(dict(alias=f"{video}.mp4",ground_truth_snapshot=str(path),
                    ground_truth_sha256=sha(path),frames=len(g),fps=30))
                for scenario in ("FD","OS","CS"):
                    model="hrnet-w32"
                    relative=run_relative(model,scenario)
                    folder=root/"results"/relative/video
                    folder.mkdir(parents=True)
                    p=g+np.random.default_rng(2026).normal(0,.5,g.shape)
                    np.savez(folder/"pose_coordinates.npz",initial=p,final=g,fps=30)
                    dashboard.append(dict(model="/".join(relative.parts[:-2]),scenario=scenario,
                        seed="seed_2026",video=video,phase="initial",status="completed",
                        normalized_jitter=float(point_metrics(p,30)["nj"].mean())))
            (root/"video_manifest.json").write_text(json.dumps(manifest))
            pd.DataFrame(dashboard).to_csv(root/"comparison_metrics.csv",index=False)
            with patch("tools.jitter_validation.real.FINAL_MODEL_IDS",("hrnet-w32",)):
                data,meta=real_validation(root,False,2026,bootstraps=10,window=32,snippet_reps=2)
            self.assertEqual(meta["video_count"],2)
            self.assertEqual(len(data["input_provenance"]),8)
            self.assertEqual(len(data["real_triplets"]),3*2*62*4)
            self.assertTrue(data["real_triplets"].common_reference.all())
            self.assertTrue(len(data["real_perturbations"])>0)
            self.assertTrue(len(data["real_correlations"])>0)
            self.assertEqual(set(data["real_perturbations"].reference_kind),
                             {"raw_annotation","cubic_proxy"})

    def test_miniature_pipeline(self):
        data=synthetic(2,2026)
        data["synthetic_discrimination"]=discrimination(data["synthetic_motion"])
        data["synthetic_monotonicity"]=monotonicity(data["synthetic_motion"],
            ["motion","speed_parameter","noise_kind","rep"])
        self.assertEqual(len(data["synthetic_motion"]),21*2*3*6)
        self.assertEqual(len(data["epsilon_synthetic"]),21*2*6*6)
        self.assertEqual(len(data["reference_noise"]),21*2*3*6)
        self.assertTrue(data["synthetic_discrimination"].auc.between(0,1).all())
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            plots(data,root/"figures")
            tables(data,root/"latex")
            self.assertTrue((root/"figures/main_metric_validation.pdf").stat().st_size>1000)
            self.assertTrue((root/"latex/synthetic_discrimination.tex").is_file())


if __name__=="__main__":
    unittest.main()
