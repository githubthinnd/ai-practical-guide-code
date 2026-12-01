"""Appendix E, part hpc: the profiler shares quoted in the solution of gpu-computing:a3 were measured on the author's machine.
Only the relation the argument needs is asserted, with wide margins: the share of time in matrix products rises with the width."""
import unittest
from aiguide.refplatform import reference_numbers

EXCLUSIVE = True                        # measures wall-clock time: run alone
DEPENDS = ["book/appendices/solutions/hpc/vi.tex", "book/appendices/solutions/hpc/en.tex"]

try:
    import torch  # noqa: F401
    from aiguide import solutions_hpc as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch")
class TestProfileShare(unittest.TestCase):
    @reference_numbers
    def test_a3_share_rises_with_width(self):
        r = S.gpu_a3()
        shares = [r[d]["time_share"] for d in (64, 256, 1024)]
        self.assertEqual(shares, sorted(shares))
        self.assertGreater(shares[2] - shares[0], 0.15)            # about 25% to 59% on the author's machine


if __name__ == "__main__":
    unittest.main()
