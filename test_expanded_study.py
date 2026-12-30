import unittest

import numpy as np

from expanded_study import payload_values, summarize, verify_exact


class FilteredSearchTests(unittest.TestCase):
    def test_projection_payload_is_reproducible_and_selective(self):
        docs = np.arange(300, dtype=float).reshape(100, 3)
        first = payload_values(docs, "projection", 42)
        np.testing.assert_array_equal(first, payload_values(docs, "projection", 42))
        self.assertEqual(int(np.sum(first < .05)), 5)
        self.assertEqual(len(np.unique(first)), 100)

    def test_exact_validation_checks_filter_scores_and_ids(self):
        docs = np.arange(20, dtype=float).reshape(-1, 1)
        queries = np.ones((1, 1))
        values = np.arange(20) / 20
        rankings = [[(i, float(i)) for i in range(19, 9, -1)]]
        self.assertEqual(verify_exact(docs, queries, values, 1., rankings)["max_score_error"], 0.)
        wrong = [[(i, float(i)) for i in range(19, 9, -1)]]
        wrong[0][0], wrong[0][1] = (18, 19.), (19, 18.)
        with self.assertRaises(ValueError):
            verify_exact(docs, queries, values, 1., wrong)
        with self.assertRaises(ValueError):
            verify_exact(docs, queries, values, .6, rankings)

    def test_bootstrap_query_mean(self):
        result = summarize(np.array([.25, .25, .25]), 42)
        np.testing.assert_allclose(result["query_bootstrap_95"], [.25, .25])


if __name__ == "__main__":
    unittest.main()
