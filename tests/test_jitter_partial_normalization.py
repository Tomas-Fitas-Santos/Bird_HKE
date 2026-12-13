"""Regression tests for partial movement normalization and directional tests."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]
from tools.jitter_validation.partial_metrics import (
    METRICS,common_valid,components,normalized,local_costs,aggregate)
from tools.jitter_validation.partial_stats import (
    dose_case,direction_suite,direction_macro,movement_tradeoff)
from tools.jitter_validation.dose_metrics import LEVELS
from tools.jitter_validation.core import point_metrics


class PartialNormalizationTests(unittest.TestCase):
    def test_exact_linear_motion_and_transverse_flicker(self):
        t=np.arange(41.)
        p=np.stack((4*t,(-1.)**t),axis=-1)
        A,S=components(p)
        np.testing.assert_allclose(A,4.)
        for k,x in S.items():
            np.testing.assert_allclose(x,4.,atol=1e-12)
        v=local_costs(p,30.,100.)
        self.assertEqual(len(v),23)
        np.testing.assert_allclose(v["nj"],.8)
        np.testing.assert_allclose(v["nj_reg3_g050"],4/np.sqrt(5))
        np.testing.assert_allclose(v["nj_reg5_g100"],.8)

    def test_disjoint_regression(self):
        t=np.arange(41.)
        p=np.stack((4*t,t),axis=-1)
        a,s=components(p)
        q=p.copy();q[19:22]+=np.array([8.,-3.])
        b,r=components(q)
        idx=20-6
        for k in ("reg3","reg5"):
            self.assertAlmostEqual(s[k][idx],r[k][idx])
        self.assertNotEqual(a[idx-1],b[idx-1])

    def test_invariance_and_old_nj(self):
        p=np.random.default_rng(3).normal(size=(41,4,2))
        a=local_costs(p,30,100)
        b=local_costs(p+np.array([200.,-50.]),30,100)
        for k in METRICS:
            np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(a["nj"],point_metrics(p,30)["nj"][5:-5],atol=1e-12)
        c=local_costs(3*p,30,300)
        for k in ("nj_mean_scale","nj_reg3_g050_scale","nj_reg5_g050_scale"):
            np.testing.assert_allclose(a[k],c[k],atol=1e-12)

    def test_partial_high_dose_scaling(self):
        sig=np.array([1e4,1e6])
        a=normalized(4*sig,2*sig,1.,.5)
        self.assertAlmostEqual(a[1]/a[0],10.,places=3)
        b=normalized(4*sig,2*sig,1.,1.)
        self.assertAlmostEqual(b[1]/b[0],1.,places=3)

    def test_common_support_and_dose_smoke(self):
        p=np.random.default_rng(4).normal(size=(41,4,2))
        p[20,0]=np.nan
        m=common_valid(np.isfinite(p).all(axis=-1))
        self.assertEqual(m.shape,(29,4))
        self.assertEqual(m[:,0].sum(),16)
        info=dict(source="synthetic",family="test",motion="test",speed=1.,duration_ms=100.,
            phase=0.,trajectory_seed=0,fps=30.,L=100.,case_id="s0",video="",model="",start_frame=-1)
        d=dose_case(p,info,np.random.default_rng(3),3,("iid","ar1"),batch_reps=2)
        self.assertEqual(len(d["condition_summary"]),2*len(METRICS))
        self.assertEqual(len(d["dose_curves"]),2*len(METRICS)*len(LEVELS))
        self.assertTrue((d["condition_summary"].n_centres==m.sum()).all())
        f=d["local_failure_decomposition"]
        np.testing.assert_allclose(f.local_decrease_fraction,
            f.numerator_decrease_fraction+f.numerator_increase_fraction+f.numerator_tie_fraction)

    def test_expected_directions(self):
        t=np.arange(41.)
        p=np.stack((t*3,np.zeros_like(t)),axis=-1)[:,None,:]
        info=dict(source="synthetic",family="test",motion="uniform",speed=3.,duration_ms=-1.,
            phase=0.,trajectory_seed=0,fps=30.,L=100.,case_id="s0",video="",model="",start_frame=-1)
        d=direction_suite(p,info,np.random.default_rng(2),reps=2)
        self.assertTrue((d[d.test.str.startswith("constant_offset")].observed=="same").all())
        q=d[d.test=="remove_jitter_add_bias"]
        self.assertTrue((q.injected_rms_after>q.injected_rms_before).all())
        self.assertTrue((q.injected_roughness_after<q.injected_roughness_before).all())
        self.assertTrue((q[q.metric=="raw_acceleration"].observed=="decrease").all())
        f=d[d.test.str.startswith("frequency")]
        np.testing.assert_allclose(f.injected_rms_before,f.injected_rms_after,atol=1e-12)
        self.assertTrue((f.injected_roughness_after>f.injected_roughness_before).all())
        self.assertFalse(direction_macro(d).empty)

    def test_motion_tradeoff(self):
        x=movement_tradeoff(reps=3)
        d=x[(x.noise_kind=="alternating_transverse")&(x.sigma_px==1)&(x.speed_px_frame==16)]
        vals=d.set_index("metric").ratio_to_stationary
        self.assertAlmostEqual(vals["raw_acceleration"],1.)
        self.assertAlmostEqual(vals["nj"],1/17)
        self.assertAlmostEqual(vals["nj_reg3_g050"],1/np.sqrt(17))
        self.assertAlmostEqual(vals["nj_reg5_g100"],1/17)


if __name__=="__main__":
    unittest.main()
