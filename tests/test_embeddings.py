"""Reproduce every number printed in the chapter "Representation Learning and Embeddings" (torch 2.15.0, CPU)."""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/deep-learning/representation-learning"
TABLE = [[8, 1, 6], [1, 7, 6], [3, 3, 5]]           # rows: wifi, cước, tôi; columns: sóng, phí, bị
COSINES = [0.8, 0.5, 0.1, -0.3]

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import embeddings as E
    from aiguide.memo import memo_module
    E = memo_module(E)   # expensive experiments cached on disk, see aiguide/memo.py
except ImportError:                                  # pragma: no cover
    E = None


def _needs_libs():
    if E is None:
        raise unittest.SkipTest("numpy/torch not installed; run `make venv`")


class TestPMI(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        C = np.array(TABLE, float)
        self.assertEqual(list(C.sum(1)), [15, 14, 11])
        self.assertEqual(list(C.sum(0)), [12, 11, 17])
        self.assertAlmostEqual(E.pmi(8, 15, 12, 40), 0.5754, places=4)
        self.assertAlmostEqual(320 / 180, 1.777778, places=6)
        self.assertAlmostEqual(E.pmi(1, 15, 11, 40), -1.4171, places=4)
        self.assertAlmostEqual(40 / 165, 0.242424, places=6)
        self.assertAlmostEqual(E.pmi(6, 15, 17, 40), -0.0606, places=4)
        self.assertAlmostEqual(240 / 255, 0.941176, places=6)
        self.assertAlmostEqual(E.pmi(5, 11, 17, 40), 0.0672, places=4)
        self.assertAlmostEqual(200 / 187, 1.069519, places=6)
        P = E.ppmi(C)
        np.testing.assert_allclose(P.round(4), [[0.5754, 0, 0], [0, 0.5978, 0.0084], [0, 0, 0.0672]])
        self.assertAlmostEqual(math.sqrt(101) * math.sqrt(86), 93.19871, places=5)
        self.assertAlmostEqual(math.sqrt(101) * math.sqrt(43), 65.90144, places=5)
        self.assertAlmostEqual(E.cosine(C[0], C[1]), 0.5472, places=4)
        self.assertAlmostEqual(51 / 93.19871, 0.5472, places=4)
        self.assertAlmostEqual(E.cosine(C[0], C[2]), 0.8649, places=4)
        self.assertAlmostEqual(57 / 65.90144, 0.8649, places=4)
        self.assertEqual(E.cosine(P[0], P[1]), 0.0)
        self.assertEqual(E.cosine(P[0], P[2]), 0.0)
        self.assertAlmostEqual(math.log(40), 3.689, places=3)

    def test_exercise_c1(self):
        P = E.ppmi(np.array(TABLE, float))
        self.assertAlmostEqual(E.pmi(7, 14, 11, 40), 0.5978, places=4)
        self.assertAlmostEqual(E.pmi(3, 11, 12, 40), -0.0953, places=4)
        self.assertAlmostEqual(E.cosine(P[1], P[2]), 0.0140, places=4)

    def test_population_pmi(self):
        pmi, marginal = E.population_pmi()
        i = E.IDX
        self.assertAlmostEqual(pmi[i["wifi"], i["sóng"]], 0.7324, places=4)
        self.assertAlmostEqual(pmi[i["wifi"], i["cước"]], -0.4463, places=4)
        self.assertAlmostEqual(pmi[i["tôi"], i["wifi"]], 0.0, places=12)
        self.assertAlmostEqual(marginal.sum(), 1.0, places=12)
        self.assertAlmostEqual(4 / 23, 0.174, places=3)

    def test_count_table(self):
        expected = {50: ([0.296, 0.499, 0.512], [0.097, 0.128, 0.133]),
                    200: ([0.521, 0.918, 0.956], [0.083, 0.053, 0.042]),
                    1000: ([0.965, 0.999, 1.000], [0.021, 0.004, 0.000])}
        for n, (mean, sd) in expected.items():
            rows = np.array([list(E.count_methods(n, s).values()) for s in range(10)])
            np.testing.assert_allclose(rows.mean(0), mean, atol=5e-4)
            np.testing.assert_allclose(rows.std(0), sd, atol=5e-4)


class TestSGNS(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_gradient_step(self):
        s_pos, s_neg, loss, grad, w = E.sgns_step([0.5, -0.2], [0.4, 0.3], [-0.3, 0.6], 0.5)
        self.assertAlmostEqual(s_pos, 0.14, places=12)
        self.assertAlmostEqual(s_neg, -0.27, places=12)
        self.assertAlmostEqual(-math.log(E.sigmoid(0.14)), 0.625595, places=6)
        self.assertAlmostEqual(-math.log(E.sigmoid(0.27)), 0.567232, places=6)
        self.assertAlmostEqual(loss, 1.192827, places=6)
        self.assertAlmostEqual(0.625595 + 0.567232, 1.192827, places=6)
        self.assertAlmostEqual(1 - E.sigmoid(0.14), 0.465057, places=6)
        self.assertAlmostEqual(E.sigmoid(-0.27), 0.432907, places=6)
        np.testing.assert_allclose(grad, [-0.315895, 0.120227], atol=5e-7)
        np.testing.assert_allclose(w, [0.657947, -0.260114], atol=5e-7)
        self.assertAlmostEqual(float(w @ [0.4, 0.3]), 0.185145, places=6)
        self.assertAlmostEqual(float(w @ [-0.3, 0.6]), -0.353452, places=6)
        # printed intermediate products are self-consistent
        self.assertAlmostEqual(-0.465057 * 0.4 + 0.432907 * -0.3, -0.315895, places=6)
        self.assertAlmostEqual(-0.465057 * 0.3 + 0.432907 * 0.6, 0.120227, places=6)

    def test_optimum_equals_shifted_pmi(self):
        x = E.sgns_optimum(8, 15, 12 / 40, 5)
        self.assertAlmostEqual(x, -1.0341, places=4)
        self.assertAlmostEqual(8 / 22.5, 0.355556, places=6)
        self.assertAlmostEqual(x, E.pmi(8, 15, 12, 40) - math.log(5), places=12)
        self.assertAlmostEqual(math.log(5), 1.609438, places=6)
        self.assertAlmostEqual(E.pmi(8, 15, 12, 40), 0.575364, places=6)
        self.assertAlmostEqual(0.575364 - 1.609438, -1.034074, places=6)

    def test_fidelity_table(self):
        expected = {200: (0.3667, 0.6747, 0.6), 2000: (0.0985, 0.9566, 1.0), 20000: (0.0321, 0.9951, 1.0)}
        for n, (mae, corr, p4) in expected.items():
            r = E.sgns_fidelity(n)
            self.assertAlmostEqual(r["mae"], mae, places=4)
            self.assertAlmostEqual(r["corr"], corr, places=4)
            self.assertAlmostEqual(r["p4"], p4, places=4)
            if n == 20000:
                self.assertAlmostEqual(r["same"], -0.8657, places=4)
                self.assertAlmostEqual(r["cross"], -2.0924, places=4)
                self.assertAlmostEqual(r["func"], -1.5822, places=4)
        pmi, _ = E.population_pmi()
        self.assertAlmostEqual(pmi[E.IDX["wifi"], E.IDX["sóng"]] - math.log(5), -0.8771, places=4)
        self.assertAlmostEqual(pmi[E.IDX["wifi"], E.IDX["cước"]] - math.log(5), -2.0557, places=4)

    def test_low_dimension_and_smoothed_noise(self):
        r = E.sgns_fidelity(20000, d=2)
        self.assertAlmostEqual(r["corr"], 0.5755, places=4)
        self.assertEqual(r["p4"], 1.0)
        self.assertAlmostEqual(E.sgns_fidelity(20000, alpha=0.75)["mae"], 0.0341, places=4)

    def test_small_corpora_over_seeds(self):
        for n, (mean, sd) in {50: (0.3325, 0.065), 200: (0.597, 0.065), 1000: (0.943, 0.023)}.items():
            rows = [E.sgns_fidelity(n, seed=s)["p4"] for s in range(5)]
            self.assertAlmostEqual(float(np.mean(rows)), mean, delta=5e-4)
            self.assertAlmostEqual(float(np.std(rows)), sd, delta=5e-4)


class TestAutoencoder(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_hand_example(self):
        evals, evecs = np.linalg.eigh(np.array([[3.0, 1.0], [1.0, 3.0]]))
        np.testing.assert_allclose(evals, [2, 4])
        u = np.array([1, 1]) / math.sqrt(2)
        x = np.array([2.0, 0.0])
        z = u @ x
        self.assertAlmostEqual(z, 1.4142, places=4)
        np.testing.assert_allclose(z * u, [1, 1])
        self.assertAlmostEqual(((x - z * u) ** 2).sum(), 2.0, places=12)
        np.testing.assert_allclose((2 * u @ x) * (u / 2), [1, 1])

    @reference_numbers
    def test_linear_autoencoder_is_pca(self):
        r = E.linear_ae_vs_pca()
        ev = r["eigenvalues"].numpy()
        self.assertAlmostEqual(float(ev[0]), 9.225, places=3)
        self.assertAlmostEqual(float(ev[1]), 4.006, places=3)
        self.assertAlmostEqual(float(ev[2:].min()), 0.081, places=3)
        self.assertAlmostEqual(float(ev[2:].max()), 0.103, places=3)
        self.assertAlmostEqual(r["pca"], 0.7320, places=4)
        self.assertAlmostEqual(r["ae"], 0.7320, places=4)
        self.assertLess(abs(r["ae"] - r["pca"]), 1e-4)
        self.assertLess(float(r["angles"].max()), 0.1)
        np.testing.assert_allclose(r["gram"].numpy().round(3), [[2.198, -0.659], [-0.659, 2.389]])

    @reference_numbers
    def test_curve(self):
        r = E.curve_autoencoders()
        self.assertAlmostEqual(r["pca"], 0.0884, places=4)
        self.assertAlmostEqual(r["linear"], 0.0884, places=4)
        np.testing.assert_allclose(r["tanh"], [0.00046, 0.00093, 0.00054], atol=5e-6)
        self.assertTrue(all(94 < r["pca"] / t < 195 for t in r["tanh"]))


class TestContrastive(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_infonce_worked_example(self):
        loss, p = E.info_nce_single(COSINES, 1.0)
        self.assertAlmostEqual(loss, 0.944013, places=6)
        terms = [math.exp(c) for c in COSINES]
        np.testing.assert_allclose(terms, [2.225541, 1.648721, 1.105171, 0.740818], atol=5e-7)
        self.assertAlmostEqual(2.225541 + 1.648721 + 1.105171 + 0.740818, 5.720251, places=6)
        self.assertAlmostEqual(math.log(5.720251), 1.744013, places=6)
        np.testing.assert_allclose(p, [0.3891, 0.2882, 0.1932, 0.1295], atol=5e-5)
        np.testing.assert_allclose(p - [1, 0, 0, 0], [-0.6109, 0.2882, 0.1932, 0.1295], atol=5e-5)
        loss, p = E.info_nce_single(COSINES, 0.1)
        self.assertAlmostEqual(loss, 0.0495, places=4)
        np.testing.assert_allclose(p, [0.9517, 0.0474, 0.0009, 0.0000], atol=5e-5)
        np.testing.assert_allclose((p - [1, 0, 0, 0]) / 0.1, [-0.4827, 0.4738, 0.0087, 0.0002], atol=5e-5)
        self.assertAlmostEqual(math.log(4), 1.386, places=3)
        # batch implementation agrees with the single-anchor version
        q = torch.tensor([[1.0, 0.0]])
        c = torch.tensor(COSINES)
        keys = torch.stack([c, torch.sqrt(1 - c ** 2)], 1)
        logits = (q @ keys.T) / 0.1
        self.assertAlmostEqual(torch.nn.functional.cross_entropy(logits, torch.tensor([0])).item(),
                               E.info_nce_single(COSINES, 0.1)[0], places=5)

    def test_exercise_c2(self):
        loss, p = E.info_nce_single(COSINES, 0.5)
        self.assertAlmostEqual(loss, 0.6451, places=4)
        np.testing.assert_allclose(p, [0.5246, 0.2879, 0.1294, 0.0581], atol=5e-5)

    @reference_numbers
    def test_pca_vs_contrastive(self):
        r = E.pca_vs_contrastive()
        np.testing.assert_allclose(r["eigenvalues"].numpy().round(3), [0.997, 1.031, 3.960, 3.986], atol=1e-3)
        self.assertAlmostEqual(r["pca"][0], 0.0002, places=4)
        self.assertAlmostEqual(r["pca"][1], 0.514, places=3)
        self.assertAlmostEqual(r["contrastive"][0], 0.9993, places=4)
        self.assertAlmostEqual(r["contrastive"][1], 0.971, places=3)
        self.assertAlmostEqual(r["raw"][1], 0.971, places=3)

    def test_infonce_bound_and_figure(self):
        curves = {N: E.infonce_curve(N) for N in E.INFONCE_N}
        for N, curve in curves.items():
            self.assertTrue(all(v < math.log(N) for v in curve))
        self.assertEqual(curves[1024][1], 0.999)
        self.assertEqual([curves[N][-1] for N in E.INFONCE_N], [2.77, 4.823, 6.75])
        self.assertEqual([round(math.log(N), 3) for N in E.INFONCE_N], [2.773, 4.852, 6.931])
        self.assertAlmostEqual(E.gaussian_infonce(0.5, 16)[1], 0.036, places=3)
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            for N in E.INFONCE_N:
                block = re.search(r"%% infonce:N%d\n.*?coordinates \{(.*?)\};" % N, text, re.S)
                self.assertIsNotNone(block, f"{lang}: N={N} curve not found")
                pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([x for x, _ in pts], [float(m) for m in E.INFONCE_MI])
                self.assertEqual([y for _, y in pts], curves[N])
            for N in E.INFONCE_N:
                self.assertIn("{%.4f}" % math.log(N), text)


class TestUsersItemsDocuments(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_als_by_hand(self):
        Q, r = np.array([[1, 0.5], [0.2, 1]]), np.array([2, -1.0])
        np.testing.assert_allclose(Q.T @ Q + 0.1 * np.eye(2), [[1.14, 0.7], [0.7, 1.35]])
        np.testing.assert_allclose(Q.T @ r, [1.8, 0])
        self.assertAlmostEqual(1.14 * 1.35 - 0.7 ** 2, 1.049, places=12)
        p = E.als_user(Q, r, 0.1)
        np.testing.assert_allclose(p, [2.316492, -1.201144], atol=5e-7)
        np.testing.assert_allclose(np.array([2.43, -1.26]) / 1.049, [2.316492, -1.201144], atol=5e-7)
        np.testing.assert_allclose(Q @ p, [1.715920, -0.737846], atol=5e-7)
        self.assertAlmostEqual(2.316492 - 0.600572, 1.715920, places=6)
        self.assertAlmostEqual(0.463298 - 1.201144, -0.737846, places=6)
        self.assertAlmostEqual(0.6 * 1.115348, 0.669209, places=6)
        self.assertAlmostEqual(float(np.array([0.6, 0.6]) @ p), 0.669209, places=6)
        np.testing.assert_allclose(E.als_user(Q, r, 0.0), [2.7778, -1.5556], atol=5e-5)
        np.testing.assert_allclose(E.als_user(Q, r, 1.0), [0.987805, -0.307317], atol=5e-7)   # exercise c3

    def test_mf_table(self):
        expected = {0.02: (1.761, 1.482, 1.835, 1.758, 0.501), 0.05: (1.761, 0.798, 1.647, 1.477, 0.501),
                    0.1: (1.758, 0.583, 2.570, 0.991, 0.502), 0.3: (1.744, 0.527, 0.972, 0.582, 0.502)}
        for obs, row in expected.items():
            r = E.mf_experiment(obs)
            got = (r["mean"], *[r[c][1] for c in E.MF_CONFIGS], r["oracle"])
            np.testing.assert_allclose(got, row, atol=5e-4)
            if obs == 0.1:
                self.assertAlmostEqual(r[(20, 0.01)][0], 0.011, places=3)
        self.assertAlmostEqual(200 * 0.02, 4.0)

    def test_document_pairs(self):
        W = E.train_sgns(E.topic_corpus(20000, 0), epochs=3)[0]
        r = E.disjoint_pair_auc(W, E.short_docs(400, 1))
        self.assertEqual((r["n_same"], r["n_diff"]), (7724, 46244))
        self.assertAlmostEqual(r["auc"], 0.903, places=3)
        self.assertAlmostEqual(r["cos_same"], 0.825, places=3)
        self.assertAlmostEqual(r["cos_diff"], 0.506, places=3)


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_dimension_sweep(self):
        self.assertAlmostEqual(E.bayes_accuracy(E.short_docs(10000, 2)), 0.828, places=3)
        expected = {2: (0.563, 0.929, 0.585, 0.046), 3: (0.794, 0.996, 0.788, 0.027), 4: (0.966, 1.000, 0.827, 0.000),
                    8: (0.972, 1.000, 0.827, 0.000), 16: (0.965, 1.000, 0.828, 0.001)}
        for d, (mean, sd) in E.dimension_sweep().items():
            np.testing.assert_allclose(mean, expected[d][:3], atol=5e-4)
            self.assertAlmostEqual(sd[2], expected[d][3], delta=5e-4)

    def test_procrustes_by_hand(self):
        A, B = np.array([[1, 0], [1, 1.0]]), np.array([[0, 1], [-1, 1.0]])
        self.assertEqual((E.cosine(A[0], B[0]), E.cosine(A[1], B[1])), (0.0, 0.0))
        self.assertAlmostEqual(E.cosine(A[0], A[1]), 0.7071, places=4)
        self.assertAlmostEqual(E.cosine(B[0], B[1]), 0.7071, places=4)
        np.testing.assert_allclose(B.T @ A, [[-1, -1], [2, 1]])
        R = E.procrustes(A, B)
        np.testing.assert_allclose(R, [[0, -1], [1, 0]], atol=1e-12)
        np.testing.assert_allclose(B @ R, A, atol=1e-12)

    def test_two_runs(self):
        r = E.two_runs()
        self.assertAlmostEqual(r["coordinate"], -0.055, places=3)
        self.assertAlmostEqual(r["relational"], 0.9939, places=4)
        self.assertAlmostEqual(r["aligned"], 0.9921, places=4)


if __name__ == "__main__":
    unittest.main()
