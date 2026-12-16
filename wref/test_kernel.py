"""Run: python -m unittest -v test_kernel. No network or reference data."""
import math
import random
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np

import vesper_kernel as kernel


def dp(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (x != y)))
        prev = row
    return prev[-1]


def brute(alleles, w, hap):
    called = [(int(i), Fraction(float(m))) for i, m in zip(hap, w) if i != -1]
    if not called:
        return -1, 0.0
    score, i = min((sum(m * dp(alleles[i], alleles[j]) for j, m in called), i)
                   for i in {a for a, _ in called})
    return i, float(score)


class KernelTests(unittest.TestCase):
    def compare(self, alleles, w, hap):
        h = np.asarray(hap, dtype=np.int32)
        w = np.asarray(w, dtype=np.float64)
        expected = brute(alleles, w, h)
        actual = kernel.solve_bubble(alleles, w, h)
        self.assertEqual(actual[0], expected[0], (alleles, w, h))
        self.assertTrue(math.isclose(actual[1], expected[1], rel_tol=2e-14), (actual, expected))

    def test_random(self):
        rng = random.Random(409)
        for trial in range(1000):
            seq = [bytes(rng.choices(b'ACGT', k=rng.randrange(9)))
                   for _ in range(rng.randrange(1, 10))]
            if trial % 2:
                seq.append(rng.choice(seq))
            hap = rng.choices(range(-1, len(seq)), k=rng.randrange(1, 24))
            weights = [rng.choice([0, 1, 2, 4, rng.random(), 1e-100]) for _ in hap]
            self.compare(seq, weights, hap)

    def test_empty_and_missing(self):
        self.compare([], [], [])
        self.compare([b'A'], [1, 5], [-1, -1])
        self.compare([b'G', b'', b'AAA'], [90, 0, 0], [-1, 2, 1])
        self.compare([b'G', b'', b'AAA'], [0, 2, 3, 15], [0, 1, 2, -1])

    def test_carried_not_positive(self):
        # A zero-weight carrier can supply the unique median.
        self.compare([b'AT', b'ATT', b'ACT', b'GAT'], [0, 1, 1, 1], [0, 1, 2, 3])
        self.compare([b'ATC', b'GTC', b'AGC', b'ATG'], [0, 1, 1, 1], [0, 1, 2, 3])
        self.compare([b'AC', b'A', b'ACT'], [0, 1, 1], [0, 1, 2])
        self.compare([b'X', b'A', b'X', b'X'], [1, 0, 6], [1, 2, 3])
        self.compare([b'AA', b'AA', b'C'], [6, 1], [1, 2])

    def test_near_tie(self):
        self.compare([b'A', b'T'], [1., 1., 2.**-80], [0, 1, 1])
        self.compare([b'A', b'T', b'AT'], [1., 1., 0., 5e-324], [0, 1, 2, 1])
        self.compare([b'AA', b'A', b'AAA'], [0, 5e-324, 5e-324], [0, 1, 2])

    def test_long_repeat_pruned(self):
        seq = [b'AT'*i for i in range(1, 65)]
        with patch.object(kernel, '_distance', wraps=kernel._distance) as distance:
            self.assertEqual(kernel.solve_bubble(seq, np.ones(64), np.arange(64)), (31, 2048.))
            self.assertLessEqual(distance.call_count, 64)

    def test_invalid(self):
        for w, h in [([-1], [0]), ([math.inf],[0]), ([math.nan], [-1]),
                     ([1], [-2]), ([1], [2]), ([1], [0.5]), ([1], [0,1]),
                     ([[1]], [[0]])]:
            with self.assertRaises(ValueError):
                kernel.solve_bubble([b'T', b'G'], np.array(w), np.array(h))


if __name__ == '__main__':
    unittest.main()
