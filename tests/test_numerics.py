"""Reproduce the numbers printed in the book (worked example: stable softmax)."""
import math
import unittest

from aiguide.numerics import logsumexp, softmax


class TestNumerics(unittest.TestCase):
    def test_naive_overflows_but_stable_does_not(self):
        xs = [1000.0, 1001.0, 1002.0]
        with self.assertRaises(OverflowError):
            math.exp(xs[0])
        self.assertAlmostEqual(logsumexp(xs), 1002.4076059644, places=9)

    def test_softmax_values_printed_in_book(self):
        probs = softmax([1000.0, 1001.0, 1002.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        for p, expected in zip(probs, [0.0900306, 0.2447285, 0.6652410]):
            self.assertAlmostEqual(p, expected, places=7)


if __name__ == "__main__":
    unittest.main()
