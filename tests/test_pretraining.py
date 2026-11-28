"""Reproduce every number printed in the chapter "Pretraining Large Language Models" (torch 2.15.0, CPU, one thread)."""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import pretraining as PT
    from aiguide.memo import memo_module
    PT = memo_module(PT)   # expensive experiments cached on disk, see aiguide/memo.py
except ImportError:                                  # pragma: no cover
    PT = None

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/llm/llm-pretraining"


def _needs_libs():
    if PT is None:
        raise unittest.SkipTest("numpy/scipy/torch not installed; run `make venv`")


class TestObjective(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_cross_entropy_decomposition(self):
        p, q = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.4, 0.2])
        ce = float(-(p * np.log(q)).sum())
        h = float(-(p * np.log(p)).sum())
        self.assertAlmostEqual(ce, 1.054920, places=6)
        self.assertAlmostEqual(h, 1.029653, places=6)
        self.assertAlmostEqual(ce - h, 0.025267, places=6)
        for x, want in ((0.4, 0.916291), (0.2, 1.609438), (0.5, 0.693147), (0.3, 1.203973)):
            self.assertAlmostEqual(-math.log(x), want, places=6)
        self.assertAlmostEqual(0.458145 + 0.274887 + 0.321888, 1.054920, places=6)
        self.assertAlmostEqual(0.5 * math.log(1.25), 0.111572, places=6)
        self.assertAlmostEqual(0.3 * math.log(0.75), -0.086305, places=6)
        self.assertAlmostEqual(0.111572 - 0.086305, 0.025267, places=6)
        self.assertAlmostEqual(1.054920 - 1.029653, 0.025267, places=6)
        self.assertAlmostEqual(math.log(16), 2.7726, places=4)

    def test_language(self):
        lang = PT.Language()
        self.assertAlmostEqual(lang.H, 1.2782, places=4)
        h0, h1 = PT.lower_order_entropies(lang.train)
        self.assertAlmostEqual(h0, 2.0826, places=4)
        self.assertAlmostEqual(h1, 1.5895, places=4)
        self.assertAlmostEqual(float(PT.window_true_losses(lang.P, lang.test).mean()), 1.2744, places=4)


class TestData(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_minhash_by_hand(self):
        A, B = {1, 2, 3, 4}, {2, 3, 4, 5}
        self.assertAlmostEqual(PT.jaccard(A, B), 0.6)
        agree = []
        for a, b in ((1, 0), (3, 1), (2, 3), (5, 2)):
            ha = min((a * x + b) % 7 for x in A)
            hb = min((a * x + b) % 7 for x in B)
            agree.append(ha == hb)
        self.assertEqual(agree, [False, True, True, False])
        self.assertEqual([min((1 * x) % 7 for x in A), min((1 * x) % 7 for x in B)], [1, 2])
        self.assertEqual([min((5 * x + 2) % 7 for x in A), min((5 * x + 2) % 7 for x in B)], [0, 1])

    def test_minhash_estimates_jaccard(self):
        rng = np.random.default_rng(0)
        doc = list(rng.integers(0, 50, 400))
        near = doc[:200] + list(rng.integers(0, 50, 200))
        sa, sb = PT.shingles(doc), PT.shingles(near)
        est = PT.minhash_similarity(PT.minhash_signature(doc, num_hashes=256), PT.minhash_signature(near, num_hashes=256))
        self.assertLess(abs(est - PT.jaccard(sa, sb)), 0.1)

    def test_contamination(self):
        c = PT.contamination()
        self.assertAlmostEqual(c["clean"][0], 1.3198, places=4)
        self.assertAlmostEqual(c["clean"][1], 1.2969, places=4)
        self.assertAlmostEqual(c["contaminated"][0], 0.9767, places=4)
        self.assertAlmostEqual(c["contaminated"][1], 1.3309, places=4)
        self.assertAlmostEqual(c["true_leak"], 1.2893, places=4)
        self.assertAlmostEqual(c["true_leak_se"], 0.0407, places=4)
        self.assertAlmostEqual(c["unique_fraction"], 0.751, places=3)
        self.assertAlmostEqual((1.2893 - 0.9767) / 0.0407, 7.7, delta=0.05)
        self.assertEqual(512 * 256, 131072)
        self.assertAlmostEqual(131072 / 2 ** 19, 0.25)


class TestScaling(unittest.TestCase):
    grid = None

    def setUp(self):
        _needs_libs()

    @classmethod
    def results(cls):
        if cls.grid is None:
            cls.grid = PT.scaling_grid()
        return cls.grid

    @reference_numbers
    def test_grid(self):
        want = {(8, 2 ** 15): 2.1202, (8, 2 ** 17): 1.6871, (8, 2 ** 19): 1.5439, (8, 2 ** 21): 1.3626,
                (16, 2 ** 15): 1.8733, (16, 2 ** 17): 1.6159, (16, 2 ** 19): 1.4372, (16, 2 ** 21): 1.3034,
                (32, 2 ** 15): 1.6891, (32, 2 ** 17): 1.5784, (32, 2 ** 19): 1.3230, (32, 2 ** 21): 1.2840,
                (64, 2 ** 15): 1.6375, (64, 2 ** 17): 1.5275, (64, 2 ** 19): 1.2946, (64, 2 ** 21): 1.2792}
        g = self.results()
        params = {8: 2144, 16: 7360, 32: 27008, 64: 103168}
        for key, loss in want.items():
            self.assertEqual(g[key][0], params[key[0]])
            self.assertAlmostEqual(g[key][1], loss, places=4, msg=str(key))

    def test_fits(self):
        g = self.results()
        free = PT.fit_scaling_law(g)
        self.assertAlmostEqual(free["E"], 0.875, delta=5e-4)
        self.assertAlmostEqual(free["alpha"], 0.441, delta=5e-4)
        self.assertAlmostEqual(free["beta"], 0.264, delta=5e-4)
        self.assertAlmostEqual(free["rmse"], 0.0616, delta=5e-5)
        fixed = PT.fit_scaling_law(g, PT.entropy_rate(PT.make_source()))
        self.assertAlmostEqual(fixed["alpha"], 1.062, delta=5e-4)
        self.assertAlmostEqual(fixed["beta"], 0.658, delta=5e-4)
        self.assertAlmostEqual(fixed["rmse"], 0.0813, delta=5e-5)

    def test_flops(self):
        self.assertEqual(PT.training_flops(103168, 2 ** 21), 103168 * 2 ** 21 * 6)
        self.assertAlmostEqual(PT.training_flops(103168, 2 ** 21) / 1e12, 1.298, places=3)
        for n, tok, want in ((2144, 2 ** 21, 2.70e10), (7360, 2 ** 19, 2.32e10), (27008, 2 ** 17, 2.12e10),
                             (103168, 2 ** 15, 2.03e10), (7360, 2 ** 21, 9.26e10), (27008, 2 ** 19, 8.50e10),
                             (103168, 2 ** 17, 8.11e10), (27008, 2 ** 21, 3.40e11), (103168, 2 ** 19, 3.25e11)):
            self.assertAlmostEqual(PT.training_flops(n, tok) / want, 1.0, delta=0.003)

    def test_compute_optimal_matches_numerical_minimum(self):
        A, B, a, b, C = 400.0, 400.0, 0.34, 0.28, 1e21
        N, D = PT.compute_optimal(C, A, B, a, b)
        self.assertAlmostEqual(6 * N * D / C, 1.0, places=9)
        grid = np.logspace(math.log10(N) - 1, math.log10(N) + 1, 20001)
        loss = A / grid ** a + B / (C / (6 * grid)) ** b
        self.assertAlmostEqual(grid[np.argmin(loss)] / N, 1.0, delta=1e-3)

    def test_chinchilla_worked_example(self):
        E, A, B, a, b, C = 1.69, 406.4, 410.7, 0.34, 0.28, 5.88e23
        self.assertAlmostEqual(PT.training_flops(7e10, 1.4e12) / C, 1.0, places=12)
        self.assertAlmostEqual(PT.training_flops(103168, 2 ** 21) / C, 1 / 4.53e11, delta=0.01 / 4.53e11)
        self.assertAlmostEqual(a * A, 138.176, places=9)
        self.assertAlmostEqual(b * B, 114.996, places=9)
        self.assertAlmostEqual(a * A / (b * B), 1.201572, places=6)
        self.assertAlmostEqual(1.201572 ** (1 / 0.62), 1.344710, places=6)
        self.assertAlmostEqual(b / (a + b), 0.451613, places=6)
        N, D = PT.compute_optimal(C, A, B, a, b)
        self.assertAlmostEqual(N / 1e10, 3.25, places=2)
        self.assertAlmostEqual(D / 1e12, 3.02, places=2)
        self.assertAlmostEqual(1.344710 * 9.8e22 ** 0.451613 / 1e10, 3.25, places=2)
        self.assertEqual(round(D / N), 93)
        L = lambda n, d: E + A / n ** a + B / d ** b
        self.assertAlmostEqual(L(N, D), 1.9300, places=4)
        self.assertAlmostEqual(L(7e10, 1.4e12), 1.9366, places=4)
        self.assertAlmostEqual(L(2.8e11, 3.5e11), 1.9826, places=4)
        self.assertAlmostEqual(L(7e10, 1.4e12) - L(N, D), 0.0067, places=4)
        self.assertAlmostEqual(L(2.8e11, 3.5e11) - L(N, D), 0.053, places=3)
        self.assertAlmostEqual(7e10 / N, 2.15, places=2)
        self.assertAlmostEqual(2.8e11 / N, 8.6, places=1)
        self.assertAlmostEqual(math.sqrt(0.6 * 0.4 / 4), 0.24, places=2)
        self.assertAlmostEqual(math.log(math.factorial(7)) / 7, 1.2179, places=4)

    def test_moe_and_window_by_hand(self):
        d = 4096
        self.assertEqual(2 * d * 4 * d, 134_217_728)
        self.assertEqual(8 * 134_217_728, 1_073_741_824)
        self.assertEqual(2 * 134_217_728, 268_435_456)
        self.assertEqual(32768 ** 2, 1_073_741_824)
        self.assertEqual(32768 * 4096, 134_217_728)


class TestInContextLearning(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_reference(self):
        self.assertAlmostEqual(PT.no_context_reference(), 1.2179, places=4)

    @reference_numbers
    def test_curves_and_figure(self):
        curves = {L: PT.icl_curve(n_layer=L) for L in (1, 2)}
        want = {1: [2.8583, 0.4043, 0.1437, 0.1216, 0.0234, 0.0148, 0.0109, 0.0372, 0.0065, 0.006, 0.0406, 0.0042, 0.0072],
                2: [2.8288, 0.4189, 0.0433, 0.0193, 0.0094, 0.0079, 0.0049, 0.004, 0.0056, 0.0024, 0.0019, 0.0017, 0.0086]}
        for L, values in want.items():
            self.assertEqual([s for s, _ in curves[L]], list(range(0, 3001, 250)))
            for (_, got), w in zip(curves[L], values):
                self.assertAlmostEqual(got, w, delta=5e-5)
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            for L in (1, 2):
                block = re.search(r"%% icl:L%d\n.*?coordinates \{(.*?)\};" % L, text, re.S)
                self.assertIsNotNone(block, f"{lang}: L={L} curve not found")
                pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([round(v, 4) for _, v in pts], want[L])


if __name__ == "__main__":
    unittest.main()
