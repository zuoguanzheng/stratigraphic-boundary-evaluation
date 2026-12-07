"""Synthetic checks for donor exclusion and cluster diagnostics."""
import unittest

from diagnostics import dependence, independence


class DiagnosticTests(unittest.TestCase):
    def test_leave_physical_well_out_and_paired_omission(self):
        rows=[]
        for well,error in (("synthetic_A",.375),("synthetic_B",-.375)):
            for seed in (31,32,33):
                rows.append(dict(well=well,seed=seed,layer=1,reference_md_length=4,
                                 upper_error=error,lower_error=error))
        result=independence(rows,{"synthetic_A":0,"synthetic_B":0},thresholds=(.5,),draws=128)
        item=result["thresholds"][0]
        self.assertEqual(result["eligible_point_records"],6)
        self.assertEqual(item["observed"]["point"],0)
        self.assertEqual(item["expected"]["point"],1)
        self.assertEqual(item["difference"]["point"],-1)
        self.assertEqual(item["difference"]["ci_low"],-1)
        self.assertGreater(result["max_bootstrap_fraction_without_donor"],0)
        self.assertLess(item["expected"]["finite_draws"],128)

    def test_strata_do_not_cross_folds(self):
        rows=[dict(well=w,seed=31,layer=1,reference_md_length=4,upper_error=.25,lower_error=.25)
              for w in ("synthetic_A","synthetic_B")]
        result=independence(rows,{"synthetic_A":0,"synthetic_B":1},draws=10)
        self.assertEqual(result["eligible_point_records"],0)
        self.assertIsNone(result["thresholds"][0]["expected"]["point"])
        self.assertEqual(result["thresholds"][0]["expected"]["finite_draws"],0)

    def test_hit_condition_and_duplicate_rejected(self):
        row=dict(well="synthetic_A",seed=31,layer=1,reference_md_length=4,upper_error=.625,lower_error=0)
        with self.assertRaises(ValueError):
            independence([row],{"synthetic_A":0},draws=5)
        row["upper_error"]=.5
        with self.assertRaises(ValueError):
            independence([row,row],{"synthetic_A":0},draws=5)

    def test_boundary_inclusive_length_exceedance_strict(self):
        rows=[dict(well=w,seed=31,layer=1,reference_md_length=5,upper_error=.25,lower_error=-.25)
              for w in ("synthetic_A","synthetic_B","synthetic_C")]
        result=independence(rows,{w:0 for w in ("synthetic_A","synthetic_B","synthetic_C")},draws=10)
        by_limit={x.get("tolerance_m"):x for x in result["thresholds"] if x["kind"]=="absolute"}
        self.assertEqual(by_limit[.375]["observed"]["point"],1)
        self.assertEqual(by_limit[.5]["observed"]["point"],0)

    def test_named_pair_centring_and_variance_identity(self):
        rows=[]
        for layer,offset in ((0,0),(1,10)):
            for well,error in (("synthetic_A",-.5),("synthetic_B",0),("synthetic_C",.5)):
                rows.append(dict(well=well,seed=31,upper_layer=layer,lower_layer=layer+1,
                                 upper_error=offset+error,lower_error=offset+error/2))
        result=dependence(rows,{"synthetic_A":0,"synthetic_B":0,"synthetic_C":0},draws=32)
        metrics=result["by_horizon_separation"][1]["metrics"]
        self.assertAlmostEqual(metrics["correlation"]["point"],1)
        a,b,c=[metrics[name]["point"] for name in ("upper_variance","lower_variance","covariance")]
        self.assertAlmostEqual(a,1/6)
        self.assertAlmostEqual(b,1/24)
        self.assertAlmostEqual(metrics["semivariance"]["point"],(a+b-2*c)/2)


if __name__=="__main__":
    unittest.main()
