"""Wall-clock claims of the chapter "Model Optimization for Performance and Cost". The printed times were measured on the
author's machine; these tests only assert the relations the argument needs, with wide margins."""
import unittest
from aiguide.refplatform import reference_numbers

EXCLUSIVE = True                        # measures wall-clock time: run alone

try:
    import torch  # noqa: F401
    from aiguide import model_opt as M
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch")
class TestFusionTiming(unittest.TestCase):
    @reference_numbers
    def test_relations(self):
        r = M.fusion_timing()
        self.assertEqual(r["max_abs_diff"], 0.0)
        self.assertGreater(r["mul8_ratio"], 5)          # cheap ops: time grows with the number of memory passes (8.27)
        self.assertGreater(r["tanh"] / r["mul"], 8)      # tanh is far more expensive than a multiplication (26)
        self.assertGreater(r["speedup"], 1.0)           # fusion helps (1.18) ...
        self.assertLess(r["speedup"], 3.0)              # ... but far less than the 10.5x cut in memory traffic


if __name__ == "__main__":
    unittest.main()
