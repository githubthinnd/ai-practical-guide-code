"""Appendix E, part Classical AI: knowledge-reasoning:a3 compares answering a query on a precomputed closure with
inferring at query time. Times are measured, so only the relation the argument needs is asserted (here the gap is small: the closure of a 301-triple
graph costs less than the query itself, so the criteria do not quote a ratio)."""
import unittest

from aiguide.refplatform import reference_numbers

EXCLUSIVE = True                        # measures wall-clock time: run alone
DEPENDS = ["book/appendices/solutions/classical-ai/vi.tex", "book/appendices/solutions/classical-ai/en.tex"]

try:
    from aiguide import solutions_classical_ai as S
    from aiguide.cs_foundations import best_time
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs aiguide")
class TestCatalogTiming(unittest.TestCase):
    @reference_numbers
    def test_a3_precomputed_closure_answers_faster(self):
        g = S.make_catalog()
        closed, _ = S.catalog_closure(g)
        per_query_pre = best_time(lambda: S.accessories_for_all(closed, "H"), 5)
        per_query_demand = best_time(lambda: S.accessories_for_all(S.catalog_closure(g)[0], "H"), 5)
        self.assertLess(per_query_pre, per_query_demand)                   # closure once vs. closure at every query


if __name__ == "__main__":
    unittest.main()
