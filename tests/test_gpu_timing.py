"""Wall-clock claims of the chapter "GPU Computing". The printed times and operator shares were measured on the author's
machine; these tests only assert the relations the argument needs, with wide margins."""
import statistics
import unittest
from aiguide.refplatform import reference_numbers

EXCLUSIVE = True                        # measures wall-clock time: run alone

try:
    import torch  # noqa: F401
    from aiguide import gpu as G
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch")
class TestProfile(unittest.TestCase):
    @reference_numbers
    def test_relations(self):
        r = G.profile_step()
        first, rest = r["times"][0], statistics.median(r["times"][1:])
        self.assertGreater(first / rest, 1.5)                 # the first step pays one-off costs (4 to 7 on the author's machine)
        names = [k for k, _ in r["top"]]
        self.assertTrue(any(k in names for k in ("aten::bmm", "aten::mm", "aten::addmm")))   # matrix products near the top
        self.assertLess(r["top"][0][1], 0.6)                  # no single operator dominates
        self.assertGreater(r["n_ops"], 30)


if __name__ == "__main__":
    unittest.main()
