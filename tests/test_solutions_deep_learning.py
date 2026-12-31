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


# ================================================================ [A] exercises
from aiguide.refplatform import reference_numbers  # noqa: E402

_MEMO = {}


def M(module_name: str = "S"):
    """Memoized stand-ins (aiguide/memo.py) for the expensive experiments."""
    if module_name not in _MEMO:
        import importlib
        from aiguide.memo import memo_module
        mod = S if module_name == "S" else importlib.import_module(f"aiguide.{module_name}")
        _MEMO[module_name] = memo_module(mod)
    return _MEMO[module_name]


class TestANeuralNetworks(Printed):
    @reference_numbers
    def test_a1_backward_bug(self):
        r = M().nn_backward_bug()
        bug, ok = r["bug"], r["ok"]
        self.check(bug["gradcheck"], "1.39")
        self.assertLess(ok["gradcheck"], 1e-6)
        self.check(bug["train_acc"], "0.7775")
        self.check(bug["test_acc"], "0.828")
        self.check(ok["train_acc"], "0.9975")
        self.check(ok["test_acc"], "0.997")
        self.check(bug["loss"][0], "0.6196")
        self.assertEqual(bug["first_rise"], 405)
        self.check(bug["loss_at_rise"], "0.2561")
        self.check(bug["last10"][0], "0.178")
        self.check(bug["last10"][1], "0.45")        # 0.45051: a tie at three decimals, so printed with two
        self.check(ok["loss"][2000], "0.007812")

    @reference_numbers
    def test_a2_width(self):
        r = M().nn_width_sweep()
        for w, mean, lo, hi in ((2, "0.802", "0.780", "0.820"), (3, "0.9534", "0.801", "0.997"), (4, "0.9942", "0.990", "0.998")):
            self.check(float(np.mean(r[w])), mean)
            self.check(min(r[w]), lo)
            self.check(max(r[w]), hi)
        self.check(float(np.mean(r[8])), "0.9954")
        self.check(float(np.mean(r[16])), "0.9962")
        self.assertEqual(int(np.argmin(r[3])), 3)
        self.in_both("\\num{0.8}")

    @reference_numbers
    def test_a3_loss_swap(self):
        r = M().nn_loss_swap()
        self.assertEqual((r["mse"]["first_095"], r["ce"]["first_095"]), (42, 26))
        self.check(r["mse"]["loss"][0], "0.2179")
        self.check(r["mse"]["loss"][2000], "0.003907")
        self.check(r["ce"]["loss"][2000], "0.007812")
        self.check(r["mse"]["grad0"], "0.0606")
        self.check(r["ce"]["grad0"], "0.1294")
        for k in ("ce", "mse"):
            self.check(r[k]["train_acc"], "0.9975")
            self.check(r[k]["test_acc"], "0.997")
        b = M().nn_loss_swap(b2=-5.0)
        self.assertEqual((b["mse"]["first_095"], b["ce"]["first_095"]), (56, 8))
        self.check(b["ce"]["grad0"], "0.7902")
        self.check(b["mse"]["grad0"], "0.03043")
        self.check(b["ce"]["grad0"] / b["mse"]["grad0"], "26.0")
        self.check(0.25, "0.25")


class TestAPyTorch(Printed):
    @reference_numbers
    def test_a1_bugs(self):
        r = M().pytorch_bugs()
        self.check(r["zero_grad"][0], "0.4461")
        self.check(r["zero_grad"][1], "0.0048")
        self.check(r["floor_pos"], "0.3133")
        self.check(r["floor_neg"], "0.6931")
        self.check(100 * r["positive_share"], "55.25")
        self.check(r["floor"], "0.4833")
        self.check(r["double_sigmoid"]["loss"], "0.4888")
        self.check(r["ok"]["loss"], "0.007812")
        self.check(r["double_sigmoid"]["acc_logit_rule"], "0.5525")
        self.assertAlmostEqual(r["double_sigmoid"]["acc_prob_rule"], 0.9975)
        self.check(min(r["dropout"]["train_mode"]), "0.8325")
        self.check(max(r["dropout"]["train_mode"]), "0.865")
        self.check(r["dropout"]["eval"][0], "0.9875")
        self.assertEqual(r["dropout"]["eval"][0], r["dropout"]["eval"][1])
        self.assertEqual(r["load_error"], "UnpicklingError")
        self.assertTrue(r["logits_require_grad"])
        self.assertFalse(r["metric_requires_grad"])
        self.in_both("\\num{0.49}")
        self.in_both("\\num{2.6}")

    def test_a2_split(self):
        r = M().pytorch_split()
        self.assertEqual(r["first_step"], 0)
        self.assertLess(r["relu_maxdiff"], 1e-15)
        self.check(r["diff0"], "0.1120")
        self.check(r["diff0"], "0.11")
        self.check(r["tanh0"], "0.7316")
        self.check(r["numpy0"], "0.6196")
        self.check(r["tanh_last"], "0.01378")
        self.check(r["numpy_last"], "0.007814")

    @reference_numbers
    def test_a3_seeds(self):
        r = M().seed_spread()
        self.assertEqual(len(r["losses"]), 20)
        self.check(r["mean"], "0.6302")
        self.check(r["sd"], "0.0367")
        self.check(r["min"], "0.5532")
        self.check(r["max"], "0.6811")
        self.check(r["z_one_seed"], "0.27")
        self.check(r["max"] - r["min"], "0.13")
        self.check(r["se_diff20"], "0.0116")
        self.assertEqual((math.ceil(r["n_sig"]), math.ceil(r["n_power"])), (104, 212))
        self.in_both("$104$")
        self.in_both("$212$")


class TestATrainingDeepNets(Printed):
    @reference_numbers
    def test_a1_layernorm(self):
        r = {k: M().layernorm_rms(k) for k in ("small", "default", "xavier", "he")}
        self.check(r["small"][50], "0.7141")
        at50 = [r[k][50] for k in ("default", "xavier", "he")]
        self.check(min(at50), "0.7008")
        self.check(max(at50), "0.7144")
        self.check(256 * 1e-4 / 2, "0.0128")
        self.check(math.sqrt(0.5), "0.7071")
        self.check(r["small"][50], "0.71")

    @reference_numbers
    def test_a2_default_init(self):
        t = M().default_init_table()
        for d in (10, 30, 50):
            self.check(t[("sgd", False, d)], "0.6876")
        self.check(t[("adam", False, 30)], "0.6876")
        self.check(t[("adam", False, 50)], "0.6876")
        self.check(t[("adam", False, 10)], "7.7e-5", places=6)
        for d, v in zip((10, 30, 50), ("0.0280", "0.0193", "0.0184")):
            self.check(t[("sgd", True, d)], v)
        for d, v in zip((10, 30, 50), ("0.0038", "0.0015", "0.0017")):
            self.check(t[("adam", True, d)], v)
        s = M().default_init_signal()
        self.check(s["prior_entropy"], "0.6876")
        self.assertAlmostEqual(s["default"]["spread"] / 1e-8, 1.2, places=1)
        self.in_both("\\num{1.2e-8}")
        self.check(s["default"]["rms"], "0.082")
        self.assertAlmostEqual(s["default"]["grad_first"] / 1e-20, 2.2, places=1)
        self.in_both("\\num{2.2e-20}")
        self.check(s["he"]["grad_first"], "0.0166")
        self.check(s["he"]["spread"], "0.036")
        self.check(float(neural_nets_circles_mean()), "0.5525")

    @reference_numbers
    def test_a3_scale_augment(self):
        t = M().augment_table()
        self.check(t["scale"][1], "0.8106")
        self.check(t["none"][1], "0.8049")
        self.check(t["rotate"][1], "0.8874")
        self.check(t["scale"][0], "2.491")
        self.check(t["scale"][2], "0.0393")
        self.check(t["none"][0], "4.985")
        self.check(t["none"][2], "0.0485")
        self.check(t["rotate"][0], "0.306")
        self.check(t["rotate"][2], "0.0108")
        d = M().scale_label_damage()
        self.check(d["band"][0], "0.583")
        self.check(d["band"][1], "0.875")
        self.check(100 * d["crossed"], "5.6")
        self.check(d["boundary"], "0.6815")
        self.check(d["boundary_acc"], "0.8843")
        from aiguide.deep_training import bayes_accuracy
        self.check(bayes_accuracy(), "0.8849")
        self.check(0.75 * 0.8, "0.6")


def neural_nets_circles_mean():
    from aiguide import neural_nets
    return neural_nets.circles()[1].mean()


class TestACNN(Printed):
    @reference_numbers
    def test_a1_shortcut_table(self):
        r = M("cnn").shortcut_experiment()
        self.check(r["stamped"]["biased"], "0.941")
        self.check(r["stamped"]["clean"], "0.447")
        self.check(100 * r["stamped"]["cam_clean"][1], "99.6")
        self.in_both("\\num{0.99}")

    @reference_numbers
    def test_a2_source_gap(self):
        r = M().cnn_source_gap()
        for c, probe, ft in ((2, "0.845", "0.866"), (4, "0.929", "0.914"), (8, "0.981", "0.976")):
            self.check(r[c]["probe"], probe)
            self.check(r[c]["finetune"], ft)
        self.assertGreater(r[2]["finetune"], r[2]["probe"])
        self.assertGreater(r[8]["probe"], r[4]["probe"])

    @reference_numbers
    def test_a3_pooling_radius(self):
        r = M().pooling_by_radius()
        avg = ["0.620", "0.901", "0.943", "0.971", "0.987", "0.994"]
        mx = ["0.784", "0.992", "0.994", "0.996", "0.999", "0.999"]
        for rad, a, m in zip(range(1, 7), avg, mx):
            self.check(r[rad]["avg"], a)
            self.check(r[rad]["max"], m)
        gaps = [r[rad]["max"] - r[rad]["avg"] for rad in range(1, 7)]
        self.assertTrue(all(g > 0 for g in gaps))
        self.check(gaps[0], "0.164")
        self.check(gaps[-1], "0.0056")
        self.check(r[1]["pixels"], "3.8")
        self.check(r[6]["pixels"], "113.3")
        self.check(100 * r[1]["share"], "0.37")
        self.check(100 * r[6]["share"], "11.1")


class TestASequenceModels(Printed):
    @reference_numbers
    def test_a1_lstm_bias(self):
        r = M().lstm_bias_bug()
        self.assertAlmostEqual(r["factor_bug_200"] / 1e-60, 1.2, places=1)
        self.in_both("\\num{1.2e-60}")
        self.assertAlmostEqual(0.5 ** 99 / 1e-30, 1.58, places=2)
        self.in_both("\\num{1.58e-30}")
        self.check(r["input_gate_bug"], "0.9526")
        self.assertAlmostEqual(r["ratio"]["bug"] / 1e-5, 2.9, places=1)
        self.assertAlmostEqual(r["ratio"]["default"] / 1e-6, 1.4, places=1)
        self.in_both("\\num{2.9e-5}")
        self.in_both("\\num{1.4e-6}")
        self.check(r["ratio"]["fixed"], "1.44")
        self.assertGreater(r["ratio"]["fixed"], 1e-2)
        self.assertLess(r["ratio"]["bug"], 1e-2)
        self.check(r["bug_acc"][0], "0.505")
        self.check(r["bug_acc"][1], "0.502")
        self.assertAlmostEqual(r["factor_ok_200"] / 1e-5, 6.3, places=1)
        self.in_both("\\num{6.3e-5}")
        self.assertEqual(r["test_passes"], {"default": False, "bug": False, "fixed": True})

    @reference_numbers
    def test_a2_flipped(self):
        r = M().seq2seq_variant_table("flipped")
        for L, tok, seq in ((5, "0.994", "0.986"), (10, "0.712", "0.209"), (15, "0.477", None), (20, "0.364", None),
                            (30, "0.267", None)):
            self.check(r[L]["token"], tok)
            if seq:
                self.check(r[L]["sequence"], seq)
            else:
                self.assertEqual(r[L]["sequence"], 0.0)
        ch = M("sequences").reverse_table()
        self.check(ch[(False, 10)]["token"], "0.862")
        self.check(ch[(False, 10)]["sequence"], "0.502")
        self.check(ch[(False, 15)]["token"], "0.590")
        self.check(ch[(False, 20)]["token"], "0.409")

    @reference_numbers
    def test_a3_bidirectional(self):
        r = M().seq2seq_variant_table("bidirectional")
        for L, v in zip((5, 10, 15, 20, 30), ("0.970", "0.959", "0.933", "0.906", "0.788")):
            self.check(r[L]["mirror"], v)
        self.check(r[10]["after"], "0.011")
        self.check(max(r[L]["after"] for L in r), "0.017")
        self.check(r[20]["token"], "0.962")
        self.check(r[20]["sequence"], "0.889")
        self.check(r[30]["token"], "0.870")
        ch = M("sequences").reverse_table()
        self.check(ch[(True, 10)]["mirror"], "0.111")
        self.check(ch[(True, 10)]["after"], "0.937")
        self.check(ch[(True, 20)]["token"], "0.893")
        self.check(ch[(True, 20)]["sequence"], "0.765")
        self.check(ch[(True, 30)]["token"], "0.796")


class TestARepresentationLearning(Printed):
    @reference_numbers
    def test_a1_cross_model(self):
        t = M("embeddings").two_runs()
        self.check(t["coordinate"], "-0.055")
        self.check(t["relational"], "0.9939")
        r = M().cross_model_retrieval()
        self.check(r["same_old"], "1.000")
        self.check(r["same_new"], "1.000")
        self.check(r["mixed"], "0.250")
        self.check(r["aligned"], "1.000")
        self.check(r["chance"], "0.174")

    @reference_numbers
    def test_a2_alpha(self):
        r = M().sgns_alpha()
        self.check(r["smoothed"]["mae"], "0.0341")
        self.check(r["smoothed"]["corr"], "0.9956")
        self.check(r["pmi"]["mae"], "0.1835")
        self.check(r["pmi"]["corr"], "0.9441")
        self.check(r["smoothed"]["mae"], "0.034")
        self.check(r["pmi"]["mae"], "0.18")
        self.check(r["p_function"], "0.125")
        self.check(r["p_content"], "0.025")
        self.check(r["pn_function"], "0.1002")
        self.check(r["pn_content"], "0.0300")
        self.check(r["shift_function"], "0.2213")
        self.check(-r["shift_content"], "0.1811")
        self.check(r["resid_function"], "0.2201")
        self.check(-r["resid_content"], "0.1762")
        fid = M("embeddings").sgns_fidelity(20000, alpha=0.75)
        self.assertAlmostEqual(fid["mae"], r["smoothed"]["mae"], places=12)

    @reference_numbers
    def test_a3_leak(self):
        r = M().contrastive_leak()
        self.check(r["chapter"][0], "0.9993")
        self.check(r["leak"][0], "0.0187")
        self.check(r["chapter"][1], "0.971")
        self.check(r["leak"][1], "0.534")


class TestAGenerativeModels(Printed):
    @reference_numbers
    def test_a1_metrics(self):
        r = M().repetition_check()
        self.check(r["repeat"]["quality"], "1.000")
        self.assertEqual(r["repeat"]["modes"], 8)
        self.check(r["repeat"]["nn_self"], "0.0022")
        self.check(r["fresh"]["nn_self"], "0.0143")
        self.check(r["repeat"]["nn_train"], "0.0086")
        self.check(r["fresh"]["nn_train"], "0.0143")
        self.check(r["repeat"]["frechet"], "0.093")
        self.check(r["fresh"]["frechet"], "0.004")
        from aiguide import generative
        p = generative.metric_pitfalls()
        self.check(p["copy"]["quality"], "0.990")
        self.check(p["copy"]["frechet"], "0.001")
        self.check(p["copy"]["nn_train"], "0.000")
        self.check(p["gaussian"]["frechet"], "0.005")
        self.check(p["gaussian"]["quality"], "0.148")
        self.assertEqual(p["gaussian"]["modes"], 2)
        self.check(M().ddpm_steps()[200]["frechet"], "0.046")

    @reference_numbers
    def test_a2_discrete_latent(self):
        r = M().gan_discrete_summary()
        small, big = r[0.1], r[1.0]
        self.assertEqual(small["quality"], [1.0] * 5)
        self.assertEqual(small["distinct"], [8] * 5)
        self.check(min(small["spread"]), "0.034")
        self.check(max(small["spread"]), "0.081")
        self.check(min(small["nn_train"]), "0.0072")
        self.check(max(small["nn_train"]), "0.0088")
        self.check(min(big["quality"]), "0.513")
        self.check(max(big["quality"]), "0.559")
        self.assertEqual((min(big["distinct"]), max(big["distinct"])), (3, 5))
        self.assertTrue(all(m == 8 for m in small["modes"] + big["modes"]))
        self.in_both("\\num{1.000}")
        self.in_both("\\num{0.542}")
        self.in_both("\\num{0.991}")
        self.check(0.15, "0.15")

    @reference_numbers
    def test_a3_ddpm_steps(self):
        r = M().ddpm_steps()
        for T, q, b in ((20, "0.751", "0.428"), (50, "0.871", "0.190"), (200, "0.925", "0.05"), (1000, "0.947", "0.0101")):
            self.check(r[T]["quality"], q)
            self.check(r[T]["beta_max"], b)
            self.assertEqual(r[T]["modes"], 8)
            self.assertAlmostEqual(r[T]["alpha_bar_T"], r["target"], places=12)
        self.check(r["target"], "0.0061")
        self.check(r[1000]["quality"] - r[200]["quality"], "0.023")
        self.check(r[20]["frechet"], "0.018")
        self.check(r[200]["frechet"], "0.046")
