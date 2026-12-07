"""Regression tests for key paired-boundary evaluation distinctions."""
import unittest

import numpy as np
import pandas as pd

from demo import MODELS, synthetic_samples
from evaluate import score_samples, stratified_intervals, summarize


def synthetic_case(prediction):
    md = np.arange(81) / 8
    reference = np.searchsorted([2, 6], md, side="right")
    return pd.DataFrame(dict(well="SYN", seed=31, md=md, reference=reference, prediction=prediction(md)))


class EvaluationTests(unittest.TestCase):
    def test_two_hits_can_exceed_length_tolerance(self):
        rows = synthetic_case(lambda x: np.searchsorted([2.5, 5.625], x, side="right"))
        intervals, contacts, counts = score_samples(rows, ["prediction"], 3)
        record = intervals.iloc[0]
        self.assertTrue(record.two_hits)
        self.assertEqual(record.absolute_length_error, 0.875)
        self.assertEqual(record.centre_error, 0.0625)
        result = summarize(intervals, contacts, counts)["models"]["prediction"]
        self.assertEqual(result["boundary_scores"]["f1"], 1)
        self.assertEqual(result["on_common_two_hits"]["exceedances"], 1)
        self.assertEqual(result["joint_target_success"]["successes"], 0)

    def test_extra_transition_prevents_reconstruction(self):
        def prediction(md):
            y = np.searchsorted([2, 6], md, side="right")
            y[(md >= 3) & (md < 3.5)] = 3
            return y

        intervals, _, _ = score_samples(synthetic_case(prediction), ["prediction"], 4)
        row = intervals.iloc[0]
        self.assertTrue(row.upper_hit and row.lower_hit)
        self.assertFalse(row.rebuilt)
        self.assertEqual(row.reconstruction_status, "predicted_endpoints_not_consecutive")
        self.assertIsNone(row.absolute_length_error)

    def test_unknown_reference_breaks_an_interval(self):
        rows = synthetic_case(lambda md: np.searchsorted([2, 6], md, side="right"))
        rows.loc[rows.md.between(3, 3.5), "reference"] = -100
        intervals, targets, counts = score_samples(rows, ["prediction"], 3)
        self.assertTrue(intervals.empty)
        self.assertEqual(counts.tp.sum(), 2)
        self.assertFalse(targets.reference_geometry_complete.any())

    def test_demo_retains_same_denominator_across_models(self):
        rows, _ = synthetic_samples()
        intervals, contacts, counts = score_samples(rows, MODELS, 5)
        result = summarize(intervals, contacts, counts)
        d = result["interval_denominators"]
        self.assertEqual(d, dict(reference_records=46, common_reconstructed_records=44, common_two_hit_records=42))
        self.assertGreater(result["models"]["workflow_a"]["on_common_two_hits"]["exceedances"], 0)
        strata = stratified_intervals(intervals)
        self.assertEqual(set(strata.threshold), {.375, .5, .625, .75})


if __name__ == "__main__":
    unittest.main()
