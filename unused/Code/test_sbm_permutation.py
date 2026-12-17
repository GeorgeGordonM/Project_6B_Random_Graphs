"""Hand-verifiable checks for the production SBM fit and permutation code.

Five vertices: A={1,2,3}, B={4,5}; edges 12,23,45,14.
Edges passed to the fitter use zero-based vertex positions.
From unused/ run python3 -m unittest -v Code.test_sbm_permutation
"""

from collections import Counter
from itertools import combinations
import math
import unittest
from pathlib import Path
import tempfile

from Code.sbm_permutation_test import fit_sbm, monte_carlo_p, read_genders, shuffle_fits, shuffle_ids


LABELS = ("A", "A", "A", "B", "B")
EDGES = ((0, 1), (1, 2), (3, 4), (0, 3))
# Independently counted for every choice of the three A vertices.
HAND_COUNTS = {
    (1, 2, 3): (2, 1, 1),
    (1, 2, 4): (2, 2, 0),
    (1, 2, 5): (1, 3, 0),
    (1, 3, 4): (1, 3, 0),
    (1, 3, 5): (0, 4, 0),
    (1, 4, 5): (2, 1, 1),
    (2, 3, 4): (1, 3, 0),
    (2, 3, 5): (1, 2, 1),
    (2, 4, 5): (1, 3, 0),
    (3, 4, 5): (1, 2, 1),
}
# Closed-form likelihoods from multiplying edge and nonedge factors by hand.
OBSERVED = math.log(3125 / 314928)
SCORE_MIDDLE = math.log((2 / 3) ** 6 * (1 / 3) ** 3)
SCORE_LOW = math.log((1 / 3) * (2 / 3) ** 2 * (1 / 2) ** 6)
SCORE_HIGH = math.log((2 / 3) ** 4 * (1 / 3) ** 2)


class TinySBMChecks(unittest.TestCase):
    def test_observed_counts_and_likelihood_by_hand(self):
        score, blocks = fit_sbm(LABELS, EDGES)
        self.assertEqual(Counter(LABELS), {"A": 3, "B": 2})
        self.assertEqual([(r, s, m, n) for r, s, m, n, p, term in blocks],
                         [("A", "A", 2, 3), ("A", "B", 1, 6), ("B", "B", 1, 1)])
        self.assertEqual([row[4] for row in blocks], [2 / 3, 1 / 6, 1])
        self.assertAlmostEqual(score, OBSERVED, places=12)

    def test_all_ten_label_allocations_against_hand_counts(self):
        expected_scores = {
            (2, 1, 1): OBSERVED, (2, 2, 0): SCORE_MIDDLE,
            (1, 2, 1): SCORE_MIDDLE, (1, 3, 0): SCORE_LOW,
            (0, 4, 0): SCORE_HIGH,
        }
        scores = []
        observed, _ = fit_sbm(LABELS, EDGES)
        for a_vertices in combinations(range(1, 6), 3):
            with self.subTest(a_vertices=a_vertices):
                labels = tuple("A" if i in a_vertices else "B" for i in range(1, 6))
                score, blocks = fit_sbm(labels, EDGES)
                self.assertEqual(tuple(row[2] for row in blocks), HAND_COUNTS[a_vertices])
                self.assertEqual(tuple(row[3] for row in blocks), (3, 6, 1))
                self.assertAlmostEqual(score, expected_scores[HAND_COUNTS[a_vertices]], places=12)
                scores.append(score)
        self.assertEqual(sum(s < observed for s in scores), 7)
        self.assertEqual(sum(s == observed for s in scores), 2)
        self.assertEqual(sum(s > observed for s in scores), 1)

    def test_ten_shuffles_refit_preserve_sizes_and_count_ties(self):
        expected_a = [(3, 4, 5), (3, 4, 5), (2, 4, 5), (1, 2, 3),
                      (3, 4, 5), (1, 2, 4), (1, 2, 4), (1, 2, 3),
                      (2, 4, 5), (1, 4, 5)]
        observed, _ = fit_sbm(LABELS, EDGES)
        scores = []
        for index, labels, score, fit in shuffle_fits(LABELS, EDGES, 10, 20261008):
            self.assertEqual(Counter(labels), {"A": 3, "B": 2})
            a = tuple(i + 1 for i, label in enumerate(labels) if label == "A")
            self.assertEqual(a, expected_a[index - 1])
            self.assertEqual(tuple(row[2] for row in fit), HAND_COUNTS[a])
            scores.append(score)
        self.assertEqual(len(scores), 10)
        self.assertEqual(sum(s > observed for s in scores), 0)
        self.assertEqual(sum(s == observed for s in scores), 3)
        self.assertEqual(monte_carlo_p(observed, scores), (3, 4 / 11))
        self.assertEqual(LABELS, ("A", "A", "A", "B", "B"))
        self.assertEqual(EDGES, ((0, 1), (1, 2), (3, 4), (0, 3)))

    def test_empty_and_complete_graph_boundary_probabilities(self):
        for edges, expected_p in [((), 0), (tuple(combinations(range(5), 2)), 1)]:
            score, fit = fit_sbm(LABELS, edges)
            self.assertEqual(score, 0)
            self.assertTrue(all(row[4] == expected_p for row in fit))

    def test_singleton_group_has_no_possible_internal_edges(self):
        score, fit = fit_sbm(("A", "B", "B"), ((0, 1),))
        self.assertEqual(fit[0][2:5], (0, 0, None))
        self.assertAlmostEqual(score, -2 * math.log(2), places=12)


class GenderPreservingPermutationChecks(unittest.TestCase):
    VERTICES = (10, 20, 30, 40, 50)
    GENDERS = ("F", "M", "M", "F", "M")

    def test_ids_are_bijections_within_gender_and_class_counts_stay_fixed(self):
        gender_by_id = dict(zip(self.VERTICES, self.GENDERS))
        class_by_id = dict(zip(self.VERTICES, LABELS))
        expected = Counter(zip(LABELS, self.GENDERS))
        runs = list(shuffle_ids(self.VERTICES, self.GENDERS, 100, 20261008))
        self.assertEqual(runs, list(shuffle_ids(self.VERTICES, self.GENDERS, 100, 20261008)))
        self.assertGreater(len({ids for _, ids in runs}), 1)
        for _, ids in runs:
            self.assertEqual(set(ids), set(self.VERTICES))
            for source, destination in zip(self.VERTICES, ids):
                self.assertEqual(gender_by_id[source], gender_by_id[destination])
            assignments = tuple(class_by_id[destination] for destination in ids)
            self.assertEqual(Counter(assignments), Counter(LABELS))
            self.assertEqual(Counter(zip(assignments, self.GENDERS)), expected)
        self.assertEqual(self.VERTICES, (10, 20, 30, 40, 50))

    def test_fixed_edge_fit_equals_explicit_id_relabeling(self):
        id_runs = list(shuffle_ids(self.VERTICES, self.GENDERS, 20, 20261008))
        fit_runs = list(shuffle_fits(LABELS, EDGES, 20, 20261008, self.GENDERS))
        index = {node_id: i for i, node_id in enumerate(self.VERTICES)}
        for (shuffle, ids), (fit_shuffle, labels, score, fit) in zip(id_runs, fit_runs):
            self.assertEqual(shuffle, fit_shuffle)
            self.assertEqual(labels, tuple(LABELS[index[node_id]] for node_id in ids))
            relabeled_edges = tuple((index[ids[i]], index[ids[j]]) for i, j in EDGES)
            expected_score, expected_fit = fit_sbm(LABELS, relabeled_edges)
            self.assertAlmostEqual(score, expected_score, places=12)
            self.assertEqual(fit, expected_fit)

    def test_invalid_id_or_gender_inputs_fail(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            list(shuffle_ids((10, 10), ("F", "F"), 1, 1))
        with self.assertRaisesRegex(ValueError, "every vertex"):
            list(shuffle_ids(self.VERTICES, ("F",), 1, 1))

    def test_metadata_is_aligned_by_id_and_rejects_missing_or_mismatched_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.txt"
            path.write_text("20 B M\n10 A F\n")
            self.assertEqual(read_genders(path, (10, 20), ("A", "B")), ("F", "M"))
            with self.assertRaisesRegex(ValueError, "Missing gender"):
                read_genders(path, (10, 30), ("A", "B"))
            with self.assertRaisesRegex(ValueError, "Class mismatch"):
                read_genders(path, (10, 20), ("A", "A"))
            path.write_text("10 A F\n10 A M\n")
            with self.assertRaisesRegex(ValueError, "Duplicate metadata"):
                read_genders(path, (10,), ("A",))


if __name__ == "__main__":
    unittest.main()
