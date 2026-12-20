"""Reproduce the numbers printed in the book (worked example: stable softmax)."""
import math
import unittest
from pathlib import Path

from aiguide.numerics import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[2]
DEPENDS = ["book/frontmatter/vi/how-to-read.tex", "book/frontmatter/en/how-to-read.tex"]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}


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

    def test_how_to_read_example_prints_computed_values(self):
        """The worked example in "How to use this book" prints the rounded values the code computes, in both editions."""
        xs = [1000.0, 1001.0, 1002.0]
        m = max(xs)
        shifted = [x - m for x in xs]
        self.assertEqual(shifted, [-2.0, -1.0, 0.0])
        printed = [f"\\num{{{logsumexp(xs):.4f}}}"] + [f"\\num{{{p:.4f}}}" for p in softmax(xs)]
        self.assertEqual(printed, ["\\num{1002.4076}", "\\num{0.0900}", "\\num{0.2447}", "\\num{0.6652}"])
        for path, text in TEXTS.items():
            self.assertIn("1000\\lsep 1001\\lsep 1002", text, path)
            self.assertIn("(-2\\lsep -1\\lsep 0)", text, path)
            for item in printed:
                self.assertIn(item, text, f"{path}: {item}")


if __name__ == "__main__":
    unittest.main()
