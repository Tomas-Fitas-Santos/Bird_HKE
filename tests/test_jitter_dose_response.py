"""Numerical and paired-sweep regression tests for dose-response validation."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]
from tools.jitter_validation.dose_metrics import (
    LEVELS,METRICS,ENERGY,RMS,cancellation,local_costs,common_valid,aggregate)
from tools.jitter_validation.dose_experiments import synthetic_cases,biological_motion,noise_batch
from tools.jitter_validation.dose_stats import dose_case,response_summary,macro_summary,video_paired_differences
from tools.jitter_validation.core import point_metrics


class DoseResponseTests(unittest.TestCase):
    def test_exact_cancellation(self):
        def calc(x):
            p=np.column_stack((x,np.zeros(7)))
            return {k:v[0] for k,v in local_costs(p,30.,100.).items()}
        u=calc([0,5,10,15,20,25,30])
        self.assertTrue(all(v==0 for v in u.values()))
        rev=calc([0,5,10,15,10,5,0])
        self.assertEqual(rev["nj"],10.)
        self.assertEqual(rev["nj_balanced"],0.)
        step=calc([0,0,0,5,5,5,5])
        self.assertAlmostEqual(step["nj"],5/3.5)
        self.assertEqual(step["nj_balanced"],0.)
        spike=calc([0,0,0,5,0,0,0])
        self.assertEqual(spike["nj"],10.)
        self.assertEqual(spike["nj_paired"],10.)
        self.assertEqual(spike["nj_balanced"],10.)
        self.assertEqual(spike["nj_balanced_context"],10.)
        osc=calc([0,5,0,5,0,5,0])
        self.assertEqual(osc["nj_balanced"],10.)

    def test_cancellation_bounds(self):
        rng=np.random.default_rng(2029)
        a,b=rng.normal(size=(2,1000,2))
        c=cancellation(a,b)
        self.assertTrue((c>=0).all())
        self.assertTrue((c<=np.minimum(np.linalg.norm(a,axis=-1),np.linalg.norm(b,axis=-1))).all())
        p=rng.normal(size=(45,4,2))
        d=local_costs(p,30,100)
        self.assertTrue((d["nj_balanced"]<=d["nj"]+1e-12).all())
        self.assertTrue((d["nj_balanced"]<=d["nj_paired"]+1e-12).all())

    def test_legacy_and_fixed_scale_invariance(self):
        p=np.random.default_rng(1).normal(size=(41,4,2))
        x=local_costs(p,30,100)
        old=point_metrics(p,30)
        for k in ("nj","raw_acceleration"):
            np.testing.assert_allclose(x[k],old[k][2:-2],rtol=1e-12,atol=1e-12)
        y=local_costs(3*p,30,300)
        for k in (*ENERGY,"nj_rms_scale","nj_mean_scale","nj_balanced_scale",
                  "nj_rms_context_scale","nj_rms_jerk_scale","nj_rms_residual_scale"):
            np.testing.assert_allclose(x[k],y[k],rtol=1e-10,atol=1e-12)

    def test_energy_identity_with_arbitrary_motion(self):
        rng=np.random.default_rng(3)
        p=rng.normal(size=(45,4,2))*20
        e=rng.normal(size=p.shape)
        mask=np.ones((39,4),bool)
        def score(z):
            return aggregate(local_costs(z,30.,100.),mask,axes=(0,1))
        g=score(p);u=score(e)
        for sigma in LEVELS:
            plus=score(p+sigma*e);minus=score(p-sigma*e)
            for k in ENERGY:
                self.assertAlmostEqual((plus[k]+minus[k])/2,g[k]+sigma*sigma*u[k],places=11)
            self.assertAlmostEqual(plus["nj_rms_scale"]**2,plus["nj_energy_scale"],places=12)

    def test_fixed_missing_support(self):
        p=np.random.default_rng(4).normal(size=(20,4,2))
        p[7,0]=np.nan
        v=np.isfinite(p).all(axis=-1)
        m=common_valid(v)
        self.assertEqual(m.shape,(14,4))
        self.assertEqual(m[:,0].sum(),7)
        self.assertTrue(m[:,1:].all())
        s=aggregate(local_costs(p,30,100),m,axes=(0,1))
        self.assertTrue(all(np.isfinite(x) for x in s.values()))
        # No centres is undefined, never a spurious zero.
        u=aggregate(local_costs(p,30,100),np.zeros_like(m),axes=(0,1))
        self.assertTrue(all(np.isnan(x) for x in u.values()))

    def test_dose_summary_flat_decreasing_and_increasing(self):
        a=np.array(LEVELS)
        s,_,adj=response_summary(np.stack((a,a*2)),{})
        self.assertEqual(s["paired_strictly_increasing"],1.)
        self.assertTrue(s["expected_strictly_increasing"])
        self.assertEqual(s["mean_downward_variation"],0.)
        self.assertAlmostEqual(s["high_to_low_slope_ratio"],1.)
        self.assertEqual(len(adj),len(LEVELS)-1)
        flat,_,_=response_summary(np.zeros((2,len(a))),{})
        self.assertEqual(flat["paired_strictly_increasing"],0.)
        self.assertEqual(flat["paired_nondecreasing"],1.)
        self.assertEqual(flat["adjacent_tie"],1.)
        dec,_,_=response_summary(np.stack((-a,-a*2)),{})
        self.assertEqual(dec["mean_downward_variation"],1.)
        self.assertEqual(dec["paired_nondecreasing"],0.)

    def test_generators_and_fixed_noise(self):
        cases=list(synthetic_cases())
        self.assertEqual(len(cases),180)
        for info,p in cases:
            self.assertTrue(np.isfinite(p).all())
            self.assertGreaterEqual(len(p),7)
        g=biological_motion("erratic_tracking",8.,.025,.5)[:,None,:]
        for kind in ("iid","ar1","alternating","impulse","burst","heteroscedastic","motion_dependent","shared_translation"):
            e=noise_batch(g,np.random.default_rng(22),kind,3)
            self.assertEqual(e.shape,(len(g),3,1,2))
            self.assertTrue(np.isfinite(e).all())
            np.testing.assert_allclose((g[:,None]+4*e)-(g[:,None]),4*e,atol=1e-12)

    def test_miniature_paired_pipeline(self):
        g=biological_motion("saccade_train",8.,.025,.5)[:41,None,:]
        g[9,0]=np.nan
        info=dict(source="synthetic",family="bird_like",motion="saccade_train",speed=8.,
                  duration_ms=25.,phase=.5,trajectory_seed=11,fps=30.,L=100.,
                  video="",model="",start_frame=-1,case_id="s_0")
        result=dose_case(g,info,np.random.default_rng(7),4,("iid","ar1","impulse"),batch_reps=2,save_trials=True)
        s=result["condition_summary"]
        self.assertEqual(len(s),3*len(METRICS))
        self.assertEqual(len(result["dose_curves"]),3*len(METRICS)*len(LEVELS))
        self.assertTrue(s.adjacent_increase.between(0,1).all())
        self.assertTrue((s.n_centres==common_valid(np.isfinite(g).all(axis=-1)).sum()).all())
        self.assertEqual(len(result["trial_scores"]),3*len(METRICS)*4)
        self.assertLess(result["energy_identity"].antithetic_sigma1_max_abs_error.max(),1e-10)
        self.assertEqual(len(macro_summary(s)),len(s))

    def test_video_level_difference_weights(self):
        rows=[]
        for video,n,delta in (("a",10,.2),("b",1,-.1)):
            for i in range(n):
                for metric,x in (("nj",.5),("nj_balanced",.5+delta)):
                    rows.append(dict(source="real_prediction",family="snippet",video=video,model="x",
                        noise_kind="iid",case_id=f"{video}{i}",metric=metric,
                        paired_strictly_increasing=x,adjacent_increase=x,mean_downward_variation=x))
        d=video_paired_differences(pd.DataFrame(rows),2029,20)
        a=d[(d.metric=="nj_balanced")&(d.measure=="paired_strictly_increasing")].iloc[0]
        self.assertEqual(a.n_videos,2)
        self.assertAlmostEqual(a.mean_difference_vs_nj,.05)


if __name__=="__main__":
    unittest.main()
