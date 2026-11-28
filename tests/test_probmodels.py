"""Reproduce every number printed in the chapter "Probabilistic Models: Naive Bayes, Mixture Models and EM" (numpy and
scikit-learn in code/.venv). Binary classes satisfy the Naive Bayes assumption and have an exact Bayes error; synthetic
documents come from known word distributions; mixtures are sampled from known parameters; seeds are fixed."""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import probmodels as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF = 0.00051
CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/machine-learning/probabilistic-models"


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestGenerativeDiscriminative(unittest.TestCase):
    def test_ng_jordan(self):
        r = P.ng_jordan()
        self.assertAlmostEqual(r["bayes"], 0.0776, delta=0.00005)
        self.assertAlmostEqual(r[(0, "bayes_test")], 0.0757, delta=0.00005)
        want = {0: {10: (0.239, 0.318), 20: (0.174, 0.196), 50: (0.129, 0.147), 200: (0.088, 0.112), 2000: (0.076, 0.080),
                    10000: (0.076, 0.076)},
                4: {10: (0.282, 0.338), 20: (0.218, 0.219), 50: (0.185, 0.161), 200: (0.143, 0.114), 2000: (0.132, 0.082),
                    10000: (0.129, 0.076)}}
        for dup, rows in want.items():
            for n, (nb, lr) in rows.items():
                self.assertAlmostEqual(r[(dup, n)][0], nb, delta=HALF, msg=(dup, n))
                self.assertAlmostEqual(r[(dup, n)][1], lr, delta=HALF, msg=(dup, n))

    def test_figure(self):
        pts = P_raw.nj_points()
        for k in ("nb", "lr"):
            for got in figure_points(f"nj:{k}").values():
                self.assertEqual(got, pts[k])

    def test_gaussian_note_and_calibration(self):
        g = P.learning_curves()
        self.assertAlmostEqual(g["nb"][10], 0.470, delta=HALF)
        self.assertAlmostEqual(g["lr"][10], 0.412, delta=HALF)
        self.assertAlmostEqual(g["nb"][2000], 0.258, delta=HALF)
        self.assertAlmostEqual(g["lr"][2000], 0.257, delta=HALF)
        self.assertAlmostEqual(g["bayes"], 0.251, delta=HALF)
        c = P.calibration_binary()
        want = {("nb", 0): (0.194, 0.431), ("lr", 0): (0.206, 0.403), ("nb", 4): (0.387, 0.587), ("lr", 4): (0.214, 0.426)}
        for k, (ll, conf) in want.items():
            self.assertAlmostEqual(c[k]["logloss"], ll, delta=HALF, msg=k)
            self.assertAlmostEqual(c[k]["conf"], conf, delta=HALF, msg=k)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestNaiveBayes(unittest.TestCase):
    def test_spam_by_hand(self):
        e = P_raw.spam_example()
        np.testing.assert_allclose(e["word_prob"][1], [4 / 14, 4 / 14, 4 / 14, 1 / 14, 1 / 14])
        np.testing.assert_allclose(e["word_prob"][0], [2 / 12, 1 / 12, 1 / 12, 4 / 12, 4 / 12])
        for v, w in ((4 / 14, 0.2857), (1 / 14, 0.0714), (2 / 12, 0.1667), (1 / 12, 0.0833), (4 / 12, 0.3333)):
            self.assertAlmostEqual(v, w, delta=0.00005)
        self.assertAlmostEqual(e["joint"][1], 0.002915, delta=0.0000005)
        self.assertAlmostEqual(e["joint"][0], 0.001157, delta=0.0000005)
        self.assertAlmostEqual(e["p_spam"], 0.7158, delta=0.00005)
        self.assertAlmostEqual(P_raw.spam_example_sklearn(), e["p_spam"], places=12)
        # counts behind the hand example: spam totals 9 words, ham 7, vocabulary 5
        self.assertEqual(np.array(P_raw.SPAM_DOCS).sum(), 9)
        self.assertEqual(np.array(P_raw.HAM_DOCS).sum(), 7)
        self.assertEqual(np.array(P_raw.SPAM_DOCS).sum(0).tolist(), [3, 3, 3, 0, 0])
        self.assertEqual(np.array(P_raw.HAM_DOCS).sum(0).tolist(), [1, 0, 0, 3, 3])

    @reference_numbers
    def test_text_experiment(self):
        t = P.text_experiment()
        self.assertAlmostEqual(t["bayes"], 0.0514, delta=0.00005)
        want = {5: (0.474, 0.342, 0.278, 0.207, 0.257), 20: (0.459, 0.295, 0.227, 0.161, 0.201),
                100: (0.431, 0.246, 0.178, 0.110, 0.117), 1000: (0.273, 0.148, 0.108, 0.074, 0.070)}
        for n, row in want.items():
            for a, v in zip((0.0, 0.01, 0.1, 1.0, 10.0), row):
                self.assertAlmostEqual(t["err"][(n, a)], v, delta=HALF, msg=(n, a))
        self.assertEqual(P_raw.unseen_share(), 1.0)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestMixturesAndEM(unittest.TestCase):
    def test_em_by_hand(self):
        e = P_raw.em_hand_example()
        for got, want in zip(e["r1"], (0.982, 0.881, 0.500, 0.002)):
            self.assertAlmostEqual(got, want, delta=HALF)
        for v, w in ((math.exp(-0.5), 0.6065), (math.exp(-4.5), 0.0111), (math.exp(-2), 0.1353), (math.exp(-8), 0.000335)):
            self.assertAlmostEqual(v, w, delta=w * 0.0015)
        np.testing.assert_allclose(e["nk"], [2.365, 1.635], atol=HALF)
        np.testing.assert_allclose(e["pi"], [0.591, 0.409], atol=HALF)
        np.testing.assert_allclose(e["mu"], [1.800, 4.736], atol=HALF)
        np.testing.assert_allclose(e["var"], [0.603, 2.596], atol=HALF)
        self.assertAlmostEqual(e["ll0"], -8.608, delta=HALF)
        self.assertAlmostEqual(e["ll1"], -7.335, delta=HALF)
        self.assertGreater(e["ll1"], e["ll0"])

    def test_elbo_identity(self):
        c = P_raw.elbo_check()
        for k in ("uniform", "estep"):
            self.assertAlmostEqual(c[k]["elbo"] + c[k]["kl"], c["ll"], places=10)
        self.assertAlmostEqual(c["uniform"]["elbo"], -12.676, delta=HALF)
        self.assertAlmostEqual(c["uniform"]["kl"], 4.068, delta=HALF)
        self.assertAlmostEqual(c["estep"]["kl"], 0.0, places=12)
        self.assertAlmostEqual(c["estep"]["elbo"], -8.608, delta=HALF)

    def test_gmm(self):
        g = P.gmm_experiment()
        self.assertTrue(g["monotone"])
        self.assertAlmostEqual(g["best_ll"], -3628.8, delta=0.051)
        self.assertAlmostEqual(g["share_best"], 0.95, places=12)
        self.assertAlmostEqual(g["worst_ll"], -3827.4, delta=0.051)
        self.assertEqual(g["iters_best"], 26)
        self.assertAlmostEqual(g["sk_ll"], -3628.9, delta=0.051)
        self.assertAlmostEqual(g["true_ll"], -3635.8, delta=0.051)
        np.testing.assert_allclose(g["pi"], [0.213, 0.326, 0.461], atol=HALF)
        self.assertAlmostEqual(g["ari_gmm"], 0.872, delta=HALF)
        self.assertAlmostEqual(g["ari_km"], 0.613, delta=HALF)
        want = {1: 8495.6, 2: 7739.5, 3: 7375.3, 4: 7416.6, 5: 7451.8, 6: 7485.2}
        for K, v in want.items():
            self.assertAlmostEqual(g["bic"][K], v, delta=0.051, msg=K)
        self.assertEqual(min(g["bic"], key=g["bic"].get), 3)
        d = 2                                                          # free parameters added per component in 2-D
        self.assertEqual(d + d * (d + 1) // 2 + 1, 6)
        self.assertEqual(round(g["share_best"] * 20), 19)


if __name__ == "__main__":
    unittest.main()
