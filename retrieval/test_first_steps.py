import unittest
from first_steps import (cosine, softmax, rank_k, mrr, average_precision,
                         evidence_states, gradient_steps, verify_identity_splits,
                         toy_retrieval)


class TeachingChecks(unittest.TestCase):
    def test_cosine_examples(self):
        for a, b, expected in [([3, 4], [4, 3], .96), ([1, 0], [0, 1], 0),
                               ([3, 4], [-3, -4], -1), ([1, 2], [2, 4], 1)]:
            with self.subTest(expected=expected):
                self.assertAlmostEqual(cosine(a, b), expected)

    def test_invalid_vectors(self):
        for a, b in [([], []), ([1], [1, 2]), ([0, 0], [1, 0])]:
            with self.subTest(a=a):
                with self.assertRaises(ValueError):
                    cosine(a, b)

    def test_nonfinite_softmax(self):
        for scores, temp in [([float("nan")], 1), ([1], float("inf"))]:
            with self.assertRaises(ValueError):
                softmax(scores, temp)

    def test_softmax(self):
        expected = [.6652409558, .2447284711, .0900305732]
        for got, want in zip(softmax([2, 1, 0]), expected):
            self.assertAlmostEqual(got, want, places=8)
        self.assertAlmostEqual(sum(softmax([1002, 1001, 1000])), 1)
        self.assertEqual(softmax([1, 1, 1]), [1 / 3] * 3)

    def test_temperature_and_candidate_dependence(self):
        self.assertGreater(softmax([2, 1, 0], .5)[0], softmax([2, 1, 0], 2)[0])
        self.assertLess(softmax([2, 1, 0, 2])[0], softmax([2, 1, 0])[0])
        with self.assertRaises(ValueError):
            softmax([1], 0)

    def test_gradient(self):
        h = gradient_steps()
        self.assertAlmostEqual(h[1][1], 2.6)
        self.assertAlmostEqual(h[1][3], .64)
        self.assertAlmostEqual(h[2][1], 2.92)
        self.assertAlmostEqual(h[2][3], .0256)
        self.assertAlmostEqual(gradient_steps(.3, 1)[1][3], 31.36)

    def test_ranking(self):
        self.assertEqual(rank_k([1, 2, 4, 5], 1), .25)
        self.assertEqual(rank_k([1, 2, 4, 5], 3), .5)
        self.assertEqual(rank_k([1, 2, 4, 5], 5), 1)
        self.assertAlmostEqual(mrr([1, 2, 4, 5]), .4875)
        with self.assertRaises(ValueError):
            rank_k([1, 2], 1.5)

    def test_cmc_monotonic(self):
        c = [rank_k([1, 2, 4, 5], k) for k in range(1, 8)]
        self.assertEqual(c, sorted(c))

    def test_ap(self):
        self.assertAlmostEqual(average_precision([1, 0, 1, 1, 0]), (1 + 2 / 3 + 3 / 4) / 3)
        self.assertEqual(average_precision([0, 1, 0, 1]), .5)
        with self.assertRaises(ValueError):
            average_precision([0, 0])

    def test_single_positive_ap_equals_rr(self):
        for r in range(1, 21):
            relevant = [0] * 20
            relevant[r - 1] = 1
            self.assertAlmostEqual(average_precision(relevant), 1 / r)

    def test_states(self):
        s = evidence_states(.8, .25)
        self.assertAlmostEqual(s["unknown"], .2)
        self.assertAlmostEqual(s["support"], .2)
        self.assertAlmostEqual(s["contradict"], .6)
        for a in [0, .2, .8, 1]:
            for c in [0, .25, .5, 1]:
                self.assertAlmostEqual(sum(evidence_states(a, c).values()), 1)

    def test_identity_leakage(self):
        self.assertTrue(verify_identity_splits([
            {"vehicle_id": "A", "split": "train"}, {"vehicle_id": "A", "split": "train"},
            {"vehicle_id": "B", "split": "test"}]))
        with self.assertRaises(ValueError):
            verify_identity_splits([{"vehicle_id": "A", "split": "train"},
                                    {"vehicle_id": "A", "split": "test"}])

    def test_toy_retrieval(self):
        front, fused = toy_retrieval()
        self.assertEqual([k for k, _ in front], ["B", "A", "C"])
        self.assertEqual([k for k, _ in fused], ["A", "B", "C"])
        for (_, got), expected in zip(fused, [.8, .5, -.5]):
            self.assertAlmostEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
