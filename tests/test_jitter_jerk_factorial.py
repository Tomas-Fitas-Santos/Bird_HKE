"""Regression tests for the factorial NJ numerator experiment."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"Bird_HKE"),str(ROOT)]
from tools.jitter_validation.jerk_factorial_metrics import (
    BASE,FACTORIAL,METRICS,common_valid,factor_components,local_costs,aggregate,name)
from tools.jitter_validation.jerk_factorial_stats import (
    dose_case,direction_suite,direction_macro,movement_tradeoff,factorial_contrasts,noise_batch)
from tools.jitter_validation.jerk_factorial_context import turn_path,context_suite,turn_noise_suite
from tools.jitter_validation.partial_metrics import local_costs as previous_costs
from tools.jitter_validation.dose_metrics import LEVELS

def info():
    return dict(source="synthetic",family="test",motion="test",speed=1.,duration_ms=100.,
        phase=0.,trajectory_seed=0,fps=30.,L=100.,case_id="s0",video="",model="",start_frame=-1)

class JerkFactorialTests(unittest.TestCase):
    def test_exact_numerators(self):
        t=np.arange(41.)
        p=np.stack((3*t,2*t),axis=-1)
        n,s=factor_components(p)
        for v in n.values():
            np.testing.assert_allclose(v,0.)
        p=np.stack((t*t,np.zeros_like(t)),axis=-1)
        n,s=factor_components(p)
        np.testing.assert_allclose(n["acc"],2.)
        np.testing.assert_allclose(n["jerk"],0.)
        np.testing.assert_allclose(n["mix"],1.)
        p=np.stack((4*t,(-1.)**t),axis=-1)
        n,s=factor_components(p)
        for v in n.values():
            np.testing.assert_allclose(v,4.)
        np.testing.assert_allclose(s["reg5"],4.)
        # Four samples of alternating transverse noise leave a nonzero
        # slope of magnitude .4 px/frame, unlike symmetric odd windows.
        np.testing.assert_allclose(s["reg4"],np.sqrt(16+.16))

    def test_shared_denominator_and_previous_baselines(self):
        p=np.random.default_rng(1).normal(size=(41,4,2))
        d=local_costs(p,30.,100.)
        self.assertEqual(len(METRICS),29)
        self.assertEqual(len(FACTORIAL),18)
        self.assertEqual(set(d),set(METRICS))
        old=previous_costs(p,30.,100.)
        for k in BASE:
            if k in old:
                np.testing.assert_allclose(d[k],old[k][1:-1])
        for k in (4,5):
            for gamma in (.5,.75,1.):
                a,j,h=(d[name(n,k,gamma)] for n in ("acc","jerk","mix"))
                np.testing.assert_allclose(h,(a+j)/2)

    def test_disjoint_support_and_translation(self):
        p=np.random.default_rng(2).normal(size=(41,4,2))
        n,s=factor_components(p)
        q=p.copy();q[18:23]+=np.random.default_rng(8).normal(size=(5,4,2))*20
        m,z=factor_components(q)
        idx=20-7
        for k in ("reg4","reg5"):
            np.testing.assert_array_equal(s[k][idx],z[k][idx])
        self.assertFalse(np.allclose(n["jerk"][idx],m["jerk"][idx]))
        a,b=local_costs(p,30.,100.),local_costs(p+np.array([500.,-200.]),30.,100.)
        for k in METRICS:
            np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-9)

    def test_frequency_response(self):
        t=np.arange(101.)
        for f in (.025,.1,.25,.5):
            angle=2*np.pi*f*t
            p=np.column_stack((np.cos(angle),np.sin(angle)))
            n,s=factor_components(p)
            a=4*np.sin(np.pi*f)**2
            j=4*np.sin(np.pi*f)**3
            np.testing.assert_allclose(n["acc"],a,atol=1e-12)
            np.testing.assert_allclose(n["jerk"],j,atol=1e-12)

    def test_support_and_spike_placement(self):
        p=np.zeros((41,4,2));p[20,0]=np.nan
        m=common_valid(np.isfinite(p).all(axis=-1))
        self.assertEqual(m.shape,(27,4))
        self.assertEqual(int(m[:,0].sum()),12)
        e=noise_batch(p,np.random.default_rng(2),"impulse",50)
        for b in range(50):
            hits=np.argwhere(np.linalg.norm(e[:,b],axis=-1)>0)
            self.assertEqual(len(hits),1)
            t,j=hits[0]
            self.assertTrue(m[t-7,j])
        v=aggregate(local_costs(p,30.,100.),m,axes=(0,1))
        self.assertTrue(all(np.isfinite(x) for x in v.values()))

    def test_paired_dose_smoke(self):
        p=np.random.default_rng(4).normal(size=(41,4,2))
        p[20,0]=np.nan
        m=common_valid(np.isfinite(p).all(axis=-1))
        d=dose_case(p,info(),np.random.default_rng(5),3,("iid","ar1","impulse"),batch_reps=2)
        s=d["condition_summary"]
        self.assertEqual(len(s),3*len(METRICS))
        self.assertEqual(len(d["dose_curves"]),3*len(METRICS)*len(LEVELS))
        self.assertTrue((s.n_centres==m.sum()).all())
        f=d["local_failure_decomposition"]
        np.testing.assert_allclose(f.local_decrease_fraction,
            f.numerator_decrease_fraction+f.numerator_increase_fraction+f.numerator_tie_fraction)
        self.assertFalse(factorial_contrasts(s,2031,20).empty)

    def test_direction_suite(self):
        t=np.arange(41.)
        p=np.stack((3*t,np.zeros_like(t)),axis=-1)[:,None,:]
        d=direction_suite(p,info(),np.random.default_rng(6),reps=2)
        self.assertTrue((d[d.test.str.startswith("constant_offset")].observed=="same").all())
        q=d[d.test=="remove_jitter_add_bias"]
        self.assertTrue((q.injected_rms_after>q.injected_rms_before).all())
        self.assertTrue((q.injected_roughness_after<q.injected_roughness_before).all())
        self.assertTrue((q.injected_jerk_after<q.injected_jerk_before).all())
        f=d[d.test.str.startswith("frequency")]
        np.testing.assert_allclose(f.injected_rms_before,f.injected_rms_after,atol=1e-12)
        self.assertTrue((f.injected_jerk_after>f.injected_jerk_before).all())
        self.assertFalse(direction_macro(d).empty)

    def test_reversal_and_movement_context(self):
        p=turn_path(16.,180.)
        n,s=factor_components(p);i=len(p)//2-7
        self.assertAlmostEqual(n["acc"][i],32.)
        self.assertAlmostEqual(n["jerk"][i],16.)
        self.assertAlmostEqual(s["chord"][i],0.)
        self.assertAlmostEqual(s["reg4"][i],16.)
        self.assertAlmostEqual(s["reg5"][i],16.)
        d=context_suite()
        self.assertFalse(d.empty)
        d=turn_noise_suite(directions=4)
        np.testing.assert_allclose(d.fraction_increase+d.fraction_decrease+d.fraction_same,1.)
        d=movement_tradeoff(reps=3)
        q=d[(d.noise_kind=="alternating_transverse")&(d.sigma_px==1)&(d.speed_px_frame==16)]
        vals=q.set_index("metric").ratio_to_stationary
        for n in ("acc","jerk","mix"):
            self.assertAlmostEqual(vals[name(n,5,.5)],1/np.sqrt(17))
            self.assertAlmostEqual(vals[name(n,5,1.)],1/17)

    def test_video_level_paired_contrast(self):
        rows=[]
        for video,n,delta in (("a",10,.2),("b",1,-.1)):
            for i in range(n):
                for metric in FACTORIAL:
                    x=.5+(delta if metric.startswith("nj_jerk_") else 0)
                    rows.append(dict(source="real_prediction",family="snippet",video=video,model="x",
                        noise_kind="iid",case_id=f"{video}{i}",metric=metric,paired_strictly_increasing=x,
                        adjacent_increase=x,mean_downward_variation=x,expected_nondecreasing=True))
        d=factorial_contrasts(pd.DataFrame(rows),2031,20)
        a=d[(d.metric=="nj_jerk_reg5_g050")&(d.baseline_numerator=="acc")&
            (d.measure=="paired_strictly_increasing")].iloc[0]
        self.assertEqual(a.n_units,2)
        self.assertAlmostEqual(a.mean_difference,.05)

if __name__=="__main__":
    unittest.main()
