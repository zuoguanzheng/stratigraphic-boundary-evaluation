"""Regression checks for the public synthetic proposal-scoring workflow."""
import unittest

import numpy as np
import pandas as pd

import replay


def one_site(site="site_1", well="synthetic_1", original=10.625, seed=1):
    return dict(site_id=site, well=well, seed=seed, fold=0, horizon="H1_to_H2",
                original_md=original, reference_md=10., upper_predicted_md=5.5,
                lower_predicted_md=15.5, upper_reference_md=5., lower_reference_md=15.)


class ReplayTests(unittest.TestCase):
    def test_prediction_side_proposals_share_the_native_menu(self):
        candidates = np.array([9., 9.5, 10.5, 11.])
        result = replay.propose_at_site("site_1", 10., (5., 15.), candidates, [(10.5, 9.5), (10.75, 9.)])
        self.assertEqual([row["strategy"] for row in result], list(replay.STRATEGIES))
        self.assertEqual([row["candidate_md"] for row in result], [10.5, 10.5, 9.5])
        self.assertTrue(all(row["candidate_md"] in candidates for row in result))
        no_donors = replay.propose_at_site("site_1", 10., (5., 15.), candidates, [])
        self.assertTrue(all(not row["available"] for row in no_donors))

    def test_position_recovery_can_increase_length_error(self):
        sites = pd.DataFrame([one_site()])
        proposals = pd.DataFrame([dict(site_id="site_1", strategy="A", candidate_md=10.)])
        row = replay.score_proposals(sites, proposals).iloc[0]
        self.assertEqual(row.outcome, "recovered")
        self.assertEqual(row.delta_position_m, .625)
        self.assertEqual(row.original_adjacent_length_error_m, .25)
        self.assertEqual(row.new_adjacent_length_error_m, 1.)
        self.assertEqual(row.delta_length_m, -.75)

    def test_missing_proposal_is_retained(self):
        sites = pd.DataFrame([one_site(), one_site("site_2", "synthetic_2")])
        proposals = pd.DataFrame([dict(site_id="site_1", strategy="A", candidate_md=10.)])
        result = replay.score_proposals(sites, proposals, strategies=["A", "B"])
        self.assertEqual(len(result), 4)
        self.assertEqual(result.available.sum(), 1)
        self.assertEqual(set(result.loc[~result.available, "unavailable_reason"]), {"proposal_not_supplied"})
        self.assertTrue(result.loc[~result.available, "new_error_m"].isna().all())
        availability, summary, comparisons = replay.paired_summary(result, replicates=30)
        self.assertEqual(availability.set_index("strategy").loc["B", "unavailable"], 2)
        self.assertTrue(summary.loc[summary.strategy.eq("B"), "point"].isna().all())
        self.assertTrue(comparisons.point.isna().all())

    def test_explicit_unavailable_requires_reason(self):
        proposals = pd.DataFrame([dict(site_id="site_1", strategy="A", candidate_md=np.nan, available=False)])
        with self.assertRaisesRegex(ValueError, "explicit reason"):
            replay.score_proposals(pd.DataFrame([one_site()]), proposals)

    def test_tolerance_is_inclusive(self):
        proposals = pd.DataFrame([dict(site_id="site_1", strategy="A", candidate_md=10.5)])
        row = replay.score_proposals(pd.DataFrame([one_site()]), proposals).iloc[0]
        self.assertTrue(row.new_hit)

    def test_candidate_must_preserve_neighbour_order(self):
        proposals = pd.DataFrame([dict(site_id="site_1", strategy="A", candidate_md=15.5)])
        with self.assertRaisesRegex(ValueError, "strictly within"):
            replay.score_proposals(pd.DataFrame([one_site()]), proposals)

    def test_exact_random_direction_expectation(self):
        scored = replay.score_proposals(pd.DataFrame([one_site()]), pd.DataFrame([
            dict(site_id="site_1", strategy="A", candidate_md=10.)]))
        row = replay.random_direction_control(scored).iloc[0]
        self.assertEqual(row.allowed_direction_count, 2)
        self.assertEqual(row.expected_length_worse, 1.)
        self.assertEqual(row.expected_recovered, .5)
        self.assertEqual(row.expected_delta_length_m, -1.)

    def test_seed_repeats_stay_in_physical_well_clusters(self):
        def calculate(repeats):
            sites, proposals = [], []
            for well, original, candidate in (("synthetic_1",10.625,10.),("synthetic_2",10.,10.625)):
                for seed in range(repeats):
                    site = f"{well}_{seed}"
                    sites.append(one_site(site, well, original=original, seed=seed))
                    for strategy in ("A", "B"):
                        proposals.append(dict(site_id=site, strategy=strategy,candidate_md=candidate))
            scored = replay.score_proposals(pd.DataFrame(sites),pd.DataFrame(proposals))
            return replay.paired_summary(scored,replicates=300,seed=815)
        _, first, comparisons = calculate(1)
        _, repeated, _ = calculate(3)
        np.testing.assert_allclose(first[["point","ci_low","ci_high"]], repeated[["point","ci_low","ci_high"]])
        self.assertTrue(comparisons.point.eq(0).all())
        self.assertTrue(comparisons.p_holm.eq(1).all())


if __name__ == "__main__":
    unittest.main()
