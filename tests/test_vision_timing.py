"""Wall-clock claims of the chapter "Computer Vision in Manufacturing and Operations". The printed times were measured on
the author's machine; this test only asserts the relation the argument needs, with a wide margin."""
import unittest

EXCLUSIVE = True                        # measures wall-clock time: run alone

try:
    import torch  # noqa: F401
    from aiguide import vision as V
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch")
class TestLatency(unittest.TestCase):
    def test_relations(self):
        r = V.cpu_latency()
        self.assertLess(r[64], r[1])            # batching lowers the time per image (0.041 ms against 0.067 ms)
        self.assertLess(r[1], 5.0)              # a 6-thousand-parameter CNN on a 32 x 32 image takes far less than 5 ms


if __name__ == "__main__":
    unittest.main()
