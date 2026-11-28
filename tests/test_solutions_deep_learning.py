"""Appendix E, Deep Learning part: every number printed in the worked answers of the [C] exercises."""
import math
import pathlib
import unittest

import numpy as np

from aiguide import solutions_deep_learning as S

DEPENDS = ["book/appendices/solutions/deep-learning/vi.tex", "book/appendices/solutions/deep-learning/en.tex"]
ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]


class Printed(unittest.TestCase):
    def check(self, value, printed: str, places: int | None = None):
        """value rounds to `printed` (decimal places taken from the string) and \\num{printed} is in both files."""
        if places is None:
            places = len(printed.split(".")[1]) if "." in printed and "e" not in printed else 0
        self.assertAlmostEqual(value, float(printed), places=places, msg=printed)
        for text in TEXTS:
            self.assertIn(f"\\num{{{printed}}}", text, msg=printed)

    def in_both(self, snippet: str):
        for text in TEXTS:
            self.assertIn(snippet, text, msg=snippet)


class TestNeuralNetworks(Printed):
    def test_perceptron_or(self):
        w, b, updates = S.perceptron_or()
        self.assertEqual((w, b), ([1.0, 1.0], 0.0))
        self.assertEqual([(u[0], u[1], u[3], u[4]) for u in updates],
                         [(1, (0, 1), [0.0, 1.0], 1.0), (2, (0, 0), [0.0, 1.0], 0.0),
                          (2, (1, 0), [1.0, 1.0], 1.0), (3, (0, 0), [1.0, 1.0], 0.0)])

    def test_backprop_y0(self):
        r0, r1 = S.backprop_y0()
        self.check(r0["loss"], "0.825939")
        self.check(r0["d2"], "0.562177")
        self.check(r1["d2"], "-0.437823")
        self.check(r0["d1"][0], "0.393524")
        self.check(r0["d1"][1], "-0.281088")
        for got, printed in zip(sum(r0["g_W1"], []), ["0.39352", "0.78705", "-0.28109", "-0.56218"]):
            self.check(got, printed)
        for a, b in zip(sum(r0["g_W1"], []), sum(r1["g_W1"], [])):
            self.assertLess(a * b, 0)


class TestPyTorch(Printed):
    def test_memory(self):
        m = S.parameter_memory()
        self.assertAlmostEqual(m["float32"][0], 28)
        self.assertAlmostEqual(m["bfloat16"][0], 14)
        self.check(m["float32"][1], "26.08")
        self.check(m["float16"][1], "13.04")

    def test_bfloat16_rounding(self):
        for x in (1 + 2 ** -7, 1 + 3 * 2 ** -9):
            self.assertEqual(S.bfloat16_round(x), 1.0078125)
        self.assertEqual(S.bfloat16_sum(1.0, 3 * 2 ** -9), 1.0078125)
        self.in_both("\\num{1.0078125}")

    def test_batches(self):
        from aiguide import torch_basics
        sizes = torch_basics.batch_sizes(50000, 128, drop_last=False)
        dropped = torch_basics.batch_sizes(50000, 128, drop_last=True)
        self.assertEqual((len(sizes), sizes[-1], len(dropped), set(dropped)), (391, 80, 390, {128}))
        self.assertEqual(390 * 128 + 80, 50000)


class TestTrainingDeepNets(Printed):
    def test_init(self):
        r = S.init_stds()
        self.check(r["xavier"], "0.0510")
        self.check(r["he"], "0.0625")
        self.check(r["default_std"], "0.0255")
        self.check(r["default_factor"], "0.1667")

    def test_schedule(self):
        from aiguide.deep_training import warmup_cosine
        values = [warmup_cosine(t, 3e-4, 200, 2000, 3e-5) for t in (100, 200, 1100, 2000)]
        for got, printed in zip(values, ["1.5e-4", "3e-4", "1.65e-4", "3e-5"]):
            self.assertAlmostEqual(got, float(printed), places=15)
            self.in_both(f"\\num{{{printed}}}")


class TestCNN(Printed):
    def test_conv(self):
        s1, s2 = S.conv_outputs()
        np.testing.assert_array_equal(s1, [[0, -1, -1], [-1, 1, 3], [2, 0, -2]])
        np.testing.assert_array_equal(s2, [[0, -1], [2, -2]])

    def test_sizes_and_rf(self):
        r = S.conv_layer_and_rf()
        self.assertEqual(r["side"], 32)
        self.check(r["params"], "1216")
        self.assertEqual([x[0] for x in r["rf"]], [3, 5, 6, 10, 14])
        self.assertEqual([x[1] for x in r["rf"]], [1, 1, 2, 2, 2])

    def test_nms_dice(self):
        r = S.nms_and_dice()
        self.assertEqual(r["keep"], [0, 2])
        self.check(r["iou12"], "0.8223")
        self.check(r["iou14"], "0.1429")
        self.check(r["iou34"], "0.0417")
        self.check(r["dice"], "0.6667")


class TestSequenceModels(Printed):
    def test_ar1(self):
        r = S.ar1()
        self.check(r["var"], "5.3333")
        self.check(r["forecast"], "-1.5")
        self.assertEqual(r["mse"], 4)
        self.check(r["r2"], "0.25")

    def test_rnn(self):
        r = S.rnn_w15()
        for got, printed in zip(r["h"], ["0.761594", "0.815218", "0.219210"]):
            self.check(got, printed)
        self.check(r["pre"][0], "1.142391")
        self.check(r["pre"][1], "0.222827")
        self.check(r["factors"][1], "0.503130")
        self.check(r["factors"][2], "1.427920")
        self.check(r["product"], "0.718430")
        self.check(r["threshold"], "0.5774")
        self.check(r["fixed"], "0.8586")
        self.check(r["fixed_factor"], "0.3943")
        self.check(r["h"][1], "0.815")
        self.check(r["factors"][1], "0.503")

    def test_attention(self):
        r = S.attention_s_minus1()
        self.check(r["e"][0], "-1.446041")
        self.check(r["e"][2], "1.142391")
        self.check(r["exp"][0], "0.235501")
        self.check(r["exp"][2], "3.134254")
        self.check(r["sum"], "4.369755")
        for got, printed in zip(r["alpha"], ["0.053893", "0.228846", "0.717261"]):
            self.check(got, printed)
        self.check(r["ctx"], "0.804737")
        self.check(r["alpha"][2], "0.717")
        e = [-1.446041, 0, 1.142391]
        self.assertEqual(max(range(3), key=lambda i: e[i]), 2)


class TestRepresentationLearning(Printed):
    def test_pmi(self):
        r = S.pmi_cosine()
        self.check(r["pmi_cuoc_phi"], "0.5978")
        self.check(r["ratio_cuoc_phi"], "1.818182")
        self.check(r["pmi_toi_song"], "-0.0953")
        self.check(r["ratio_toi_song"], "0.909091")
        self.check(r["ppmi"][1, 2], "0.0084")
        self.check(r["ppmi"][2, 2], "0.0672")
        self.check(r["norm_cuoc"], "0.5979")
        self.check(r["cos"], "0.0140")
        self.assertEqual(r["ppmi"][2, 0], 0.0)

    def test_infonce(self):
        r = S.infonce_half()
        self.check(r["sumexp"], "9.441529")
        self.check(r["loss"], "0.6451")
        for got, printed in zip(r["p"], ["0.5246", "0.2879", "0.1294", "0.0581"]):
            self.check(got, printed)
        for got, printed in zip(r["grad"], ["-0.9508", "0.5758", "0.2587", "0.1163"]):
            self.check(got, printed)
        for tau, printed in ((1.0, "0.472"), (0.5, "0.606"), (0.1, "0.982")):
            self.check(S.infonce_hard_share(tau), printed)
        from aiguide.embeddings import info_nce_single
        self.check(info_nce_single([0.8, 0.5, 0.1, -0.3], 1.0)[0], "0.944")
        self.check(r["loss"], "0.645")
        p01 = info_nce_single([0.8, 0.5, 0.1, -0.3], 0.1)[1][0]
        self.check((1 - p01) / 0.1, "0.4827")
        p1 = info_nce_single([0.8, 0.5, 0.1, -0.3], 1.0)[1][0]
        self.check(1 - p1, "0.6109")

    def test_als(self):
        r = S.als_lambda1()
        np.testing.assert_allclose(r["A"], [[2.04, 0.7], [0.7, 2.25]])
        self.check(r["det"], "4.1")
        self.check(r["adj_b"][0], "4.05")
        self.check(r["adj_b"][1], "-1.26")
        self.check(r["p"][0], "0.987805")
        self.check(r["p"][1], "-0.307317")
        self.check(r["pred"][0], "0.834146")
        self.check(r["pred"][1], "-0.109756")
        n = S.als_norms()
        self.check(n[0.1], "2.609")
        self.check(n[1.0], "1.035")


class TestGenerativeModels(Printed):
    def test_kl(self):
        r = S.kl_terms()
        self.assertEqual(r[(0, 1)], 0)
        self.check(r[(1, 1)], "0.5")
        self.check(r[(0, 0.5)], "0.3181")
        self.check(r[(2, 0.1)], "3.8076")
        self.check(-math.log(0.25), "1.3863")
        self.check(-math.log(0.01), "4.6052")
        self.assertEqual(max(r, key=r.get), (2, 0.1))

    def test_forward(self):
        r = S.forward_constant_beta()
        self.check(r["ab"][10], "0.9044")
        self.check(r["ab"][100], "0.3660")
        self.check(r["ab"][500], "0.0066")
        self.check(r["bound"], "458.21")
        self.assertEqual(r["t_star"], 459)
        self.check(r["ab_before"], "0.01002")
        self.check(r["ab_star"], "0.00992")

    def test_discriminator(self):
        self.assertAlmostEqual(S.optimal_discriminator(1.0), 0.5, places=12)
        for x in (-1.3, 0.2, 2.7):
            self.assertAlmostEqual(S.optimal_discriminator(x), 1 / (1 + math.exp(-(2 - 2 * x))), places=12)
        self.check(S.optimal_discriminator(0.0), "0.8808")


# ==================================================================== [N] exercises
CHAPTER_RL = ROOT / "book/parts/deep-learning/representation-learning/vi.tex"


class TestNNeuralNetworks(Printed):
    def test_n1_perceptron_bound(self):
        X, y, R, g = S.separable_data()
        k = S.perceptron_mistakes(X, y)
        self.assertEqual(k, 25)
        self.assertLessEqual(k, (R / g) ** 2)
        self.check((R / g) ** 2, "1680")
        for seed in range(1, 6):
            X, y, R, g = S.separable_data(n=100, d=3, margin=0.2, seed=seed)
            self.assertLessEqual(S.perceptron_mistakes(X, y), (R / g) ** 2)

    def test_n2_pieces(self):
        self.assertEqual(S.relu_net_pieces([1] * 5, [1] * 5, [-1, -2, -3, -4, -5]), 6)
        self.in_both("$6$ ")
        rng = np.random.default_rng(0)
        for k in (1, 3, 8):
            for _ in range(50):
                self.assertLessEqual(S.relu_net_pieces(rng.normal(size=k), rng.normal(size=k), rng.normal(size=k)), k + 1)
        # (a): two linear layers equal one affine map
        W1, b1, W2, b2 = rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=(2, 4)), rng.normal(size=2)
        x = rng.normal(size=3)
        self.assertTrue(np.allclose(W2 @ (W1 @ x + b1) + b2, (W2 @ W1) @ x + (W2 @ b1 + b2)))


class TestNPyTorch(Printed):
    def test_n1_momentum(self):
        r = S.momentum_no_decay()
        self.assertLess(max(abs(a - b) for a, b in zip(r["w"], r["rec"])), 1e-13)
        self.assertLess(max(abs(a - b) for a, b in zip(r["w"], r["closed"])), 1e-13)
        self.assertLess(max(abs(q - 0.1) for q in r["Q"]), 1e-12)
        self.check(r["Q"][0], "0.1")
        self.check(r["period"], "19.79")
        self.check(r["theta"], "0.3176")
        self.check(r["amp"], "1.0127")
        self.check(r["w"][100], "0.8893")
        self.check(r["w"][2], "0.71")
        self.assertGreater(max(abs(w) for w in r["w"][51:]), 1)
        for eta in (0.5, 2.0, 3.9):
            q = S.momentum_no_decay(eta, 400)["Q"]
            self.assertLess(max(abs(v - eta) for v in q), 1e-9)

    def test_n2_dropout(self):
        r = S.dropout_moments()
        self.check(r["var"], "0.99992")
        self.check(r["mean"], "0.9908")
        self.check((1 - r["mean"]) / r["se"], "0.92")
        self.check(r["se"], "0.01")
        for p in (0.1, 0.3, 0.7):
            self.assertAlmostEqual(S.dropout_moments(p, 200000)["var"], p / (1 - p), delta=0.03 * p / (1 - p) + 0.01)


class TestNTrainingDeepNets(Printed):
    def test_n1_rate(self):
        self.check(99 / 101, "0.9802")
        self.assertEqual(S.gd_quadratic(0.019), 343)
        self.assertEqual(S.gd_quadratic(2 / 101), 444)
        self.assertEqual(S.gd_quadratic(0.0201), -1)
        self.in_both("$444$")
        # the min over eta of max(|1 - eta mu|, |1 - eta L|) is (L - mu)/(L + mu), at 2/(L + mu)
        etas = np.linspace(1e-4, 0.0199, 20000)
        rho = np.maximum(np.abs(1 - etas), np.abs(1 - 100 * etas))
        self.assertAlmostEqual(rho.min(), 99 / 101, places=4)
        self.assertAlmostEqual(etas[rho.argmin()], 2 / 101, places=5)

    def test_n2_relu_moment(self):
        for kind in ("normal", "laplace", "uniform", "rademacher"):
            r = S.relu_second_moment_ratio(kind)
            self.assertTrue(0.4985 <= r < 0.5015, (kind, r))
        self.check(S.relu_second_moment_ratio("normal"), "0.499")
        self.check(S.relu_second_moment_ratio("laplace"), "0.501")
        self.assertEqual(S.relu_second_moment_ratio("aligned"), 1.0)


class TestNCNN(Printed):
    def test_n1_equivariance(self):
        rng = np.random.default_rng(0)
        x, k = rng.normal(size=(7, 9)), rng.normal(size=(3, 3))
        for a, b in ((1, 0), (2, 3), (-4, 5)):
            lhs = S.circular_conv(np.roll(x, (a, b), axis=(0, 1)), k)
            rhs = np.roll(S.circular_conv(x, k), (a, b), axis=(0, 1))
            self.assertLess(np.abs(lhs - rhs).max(), 1e-12)
        r = S.pooling_counterexample()
        self.assertEqual((r["pool"], r["pool_shifted"], r["is_translate"]), ([2.0, 0.0], [1.0, 2.0], False))
        x = rng.normal(size=(4, 8))
        self.assertTrue(np.array_equal(S.max_pool2(np.roll(x, 2, axis=1)), np.roll(S.max_pool2(x), 1, axis=1)))

    def test_n2_receptive_field(self):
        self.assertEqual(S.receptive_span([(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)]), 18)
        self.in_both("$18$")
        from aiguide import cnn as C
        rng = np.random.default_rng(0)
        for _ in range(100):
            layers = [(int(rng.integers(1, 6)), int(rng.integers(1, 4))) for _ in range(int(rng.integers(1, 6)))]
            self.assertEqual(S.receptive_span(layers), C.receptive_field(layers)[-1][0], layers)

    def test_n3_dice(self):
        self.check(2 * 0.434 / 1.434, "0.605")
        rng = np.random.default_rng(0)
        for _ in range(200):
            P, T = rng.random(50) < rng.random(), rng.random(50) < rng.random()
            if not (P | T).any():
                continue
            iou = (P & T).sum() / (P | T).sum()
            dice = 2 * (P & T).sum() / (P.sum() + T.sum())
            self.assertAlmostEqual(dice, 2 * iou / (1 + iou))
            self.assertGreaterEqual(dice + 1e-12, iou)


class TestNSequenceModels(Printed):
    def test_n1_ar1(self):
        r = S.ar1_autocorr()
        for k, sim, th in ((1, "0.799", "0.8"), (2, "0.639", "0.64"), (5, "0.327", "0.328")):
            self.check(r["corr"][k], sim)
            self.check(0.8 ** k, th)
        self.assertAlmostEqual(r["var"], 1 / (1 - 0.64), delta=0.03)

    def test_n2_bound(self):
        worst = S.bptt_bound_check()
        self.assertLessEqual(worst, 1.0)
        self.check(worst, "0.961")
        r = S.bptt_counterexamples()
        self.assertAlmostEqual(r["sigma_max"], 5.0)
        self.assertEqual(r["prod_norm"], 0.0)
        self.assertAlmostEqual(r["factor"], 3.6e-4, delta=0.05e-4)
        self.in_both("\\num{3.6e-4}")
        self.in_both("\\num{2.808}")


class TestNRepresentationLearning(Printed):
    def test_n1_sgns(self):
        from scipy.optimize import minimize_scalar
        for a, b in ((8, 22.5), (1, 3), (5, 0.2)):
            g = lambda x: -a * math.log(1 / (1 + math.exp(-x))) - b * math.log(1 / (1 + math.exp(x)))
            self.assertAlmostEqual(minimize_scalar(g).x, S.sgns_optimum(a, b), places=4)
        self.assertAlmostEqual(S.sgns_optimum(8, 5 * 15 * 0.3), -1.0341, places=4)
        r = S.sgns_lowrank_target()
        self.assertEqual(r["rank"], 5)
        self.assertLess(r["err"], 1e-14)

    def test_n2_linear_ae(self):
        r = S.linear_ae()
        self.assertAlmostEqual(r["pca"], r["dropped"], places=10)
        self.assertAlmostEqual(r["A"], r["dropped"], places=10)
        self.assertGreater(r["perturbed"], r["dropped"])
        s = S.linear_ae(singular=True)
        self.assertAlmostEqual(s["leak"], s["dropped"], places=10)
        self.assertFalse(s["leak_is_form"])

    def test_n3_batch(self):
        r = S.infonce_batch_bound()
        self.check(r["nmin_real"], "244.7")
        self.assertEqual(r["nmin"], 245)
        self.check(5.5, "5.5")
        self.in_both("$N \\ge 245$")
        text = CHAPTER_RL.read_text(encoding="utf-8")
        for N, est, err in ((16, "2.675", "3.325"), (128, "4.294", "1.706"), (1024, "5.316", "0.684")):
            self.assertIn(f"(6,{est})", text)
            self.check(6 - float(est), err)
            self.check(float(est), est)
            self.assertLess(float(est), math.log(N))
        self.assertGreater(6 - 5.316, 0.5)


class TestNGenerativeModels(Printed):
    def test_n1_gan(self):
        r = S.gan_value_at_optimum()
        self.assertAlmostEqual(r["V"], r["formula"], places=8)
        self.check(r["js"], "0.1114")
        self.check(r["V"], "-1.1635")
        self.check(r["V_other"], "-1.1670")
        self.assertLess(r["V_other"], r["V"])

    def test_n2_forward(self):
        r = S.forward_closed_form_check()
        self.assertAlmostEqual(r["resid_var"], 1 - r["ab"], delta=0.01)
        self.assertLess(abs(r["resid_corr"]), 0.01)
        self.assertAlmostEqual(r["ls"], r["coef"], delta=1e-3)
        self.assertAlmostEqual(r["mse"], r["mse_theory"], delta=1e-3)


if __name__ == "__main__":
    unittest.main()
