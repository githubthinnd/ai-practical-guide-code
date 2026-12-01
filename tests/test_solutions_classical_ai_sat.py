"""Appendix E, part Classical AI: knowledge-reasoning:a2 (random 3-SAT at n = 80 and 100). Slow on a cold cache (about 40 minutes,
DPLL on n = 100 takes ~10 s per formula), so it has its own module; results are memoized in code/.memo."""
import math
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/solutions/classical-ai/vi.tex", "book/appendices/solutions/classical-ai/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}

from aiguide import solutions_classical_ai as S
from aiguide.memo import memo_module
from aiguide.refplatform import reference_numbers

SM = memo_module(S)
PRINTED = {80: {4.1: ("0.75", "948"), 4.2: ("0.70", "1289"), 4.3: ("0.55", "1879"), 4.4: ("0.30", "3923")},
           100: {4.1: ("0.85", "8669"), 4.2: ("0.75", "7621"), 4.3: ("0.35", "14146"), 4.4: ("0.25", "14791")}}


class TestSatThreshold(unittest.TestCase):
    @reference_numbers
    def test_a2_cells_and_crossings(self):
        cross = {}
        for n, row in PRINTED.items():
            for r, (p, calls) in row.items():
                cell = SM.sat_threshold(ns=(n,), ratios=(r,))["cells"][(n, r)]
                self.assertEqual(f"{cell['p_sat']:.2f}", p)
                self.assertEqual(cell["median_calls"], int(calls))
                self.assertAlmostEqual(cell["se"], math.sqrt(cell["p_sat"] * (1 - cell["p_sat"]) / 20))
                for t in TEXTS.values():
                    self.assertIn(r"\num{%s}" % p, t)
                    self.assertIn(r"\num{%s}" % calls, t)
        # interpolated half-way ratios, from the printed shares
        for n, expect in ((80, "4.32"), (100, "4.26")):
            pts = [(r, float(PRINTED[n][r][0])) for r in sorted(PRINTED[n])]
            for (r0, p0), (r1, p1) in zip(pts, pts[1:]):
                if p0 >= 0.5 > p1:
                    self.assertEqual(f"{r0 + (p0 - 0.5) / (p0 - p1) * (r1 - r0):.2f}", expect)
            for t in TEXTS.values():
                self.assertIn(r"\num{%s}" % expect, t)
        self.assertLess(abs(4.32 - 4.26), 0.1)                         # smaller than the 0.1 standard error: no trend claimed


if __name__ == "__main__":
    unittest.main()
