"""Appendix E, part "Mathematics for AI": every number printed in the worked answers to the [C] exercises is
recomputed (with the chapter functions the exercises name) and found in both language versions."""
import math
import unittest
from pathlib import Path

from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    from aiguide import calculus as C, linear_algebra as LA, probability as P, solutions_mathematics as S
    from aiguide import statistics as ST
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["book/appendices/solutions/mathematics/vi.tex", "book/appendices/solutions/mathematics/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}


def r(x, d):
    return f"{round(x, d):.{d}f}"


@unittest.skipUnless(HAVE, "needs numpy")
class TestMathematicsSolutions(unittest.TestCase):
    def printed(self, *strings):
        for p, t in TEXTS.items():
            for s in strings:
                self.assertIn(s, t, f"{s!r} missing in {p}")

    def test_linear_algebra_c1(self):
        o = S.vectors_c1()
        self.assertEqual((o["dot"], o["l1"], o["l2"], o["linf"]), (4, 5, 3, 2))
        self.assertEqual(r(o["norm_v"], 4), "2.2361")
        self.assertEqual(r(o["cos"], 4), "0.5963")
        self.assertAlmostEqual(o["cos"], 4 / (3 * math.sqrt(5)), places=12)
        self.assertEqual(r(math.degrees(math.acos(o["cos"])), 1), "53.4")
        self.printed(r"\num{2.2361}", r"\num{0.5963}", r"\num{53.4}")

    def test_linear_algebra_c2(self):
        o = S.rank_null_c2()
        self.assertEqual(o["rank"], 2)
        self.assertEqual(o["nullity"], 1)
        self.assertEqual(o["residual"], [0, 0, 0])
        self.assertEqual(int(np.linalg.matrix_rank(np.array(S.M_C2))), 2)
        self.printed("(-1, -1, 1)", "2 + 1 = 3")

    def test_calculus_c1(self):
        o = S.stationary_c1()
        self.assertEqual(o["grad11"], (2, 1))
        self.assertEqual(o["hess11"], [[2, 2], [2, 6]])
        self.assertEqual([r(v, 4) for v in o["eig11"]], ["1.1716", "6.8284"])
        self.assertAlmostEqual(o["eig11"][0], 4 - 2 * math.sqrt(2), places=12)
        kinds = [(p["kind"], p["f"]) for p in o["points"]]
        self.assertEqual([k for k, _ in kinds], ["min", "max", "saddle", "saddle"])
        for p in o["points"]:
            self.assertTrue(all(abs(g) < 1e-12 for g in p["grad"]))
        self.assertEqual([round(f, 12) for _, f in kinds], [-2, 2, 0, 0])
        self.assertEqual(r(o["points"][2]["eig"][1], 4), "3.4641")
        self.assertEqual(o["points"][0]["eig"], [2, 6])
        self.assertEqual(o["points"][1]["eig"], [-6, -2])
        self.printed(r"\num{1.1716}", r"\num{6.8284}", r"\num{3.4641}")

    def test_calculus_c2_backprop(self):
        o = S.backprop_c2()
        self.assertEqual((o["z"], o["r"], o["L"]), (7, 2, 4))
        self.assertEqual((o["dL_dr"], o["dL_dz"], o["dL_dw"], o["dL_db"], o["dL_dx"]), (4, 4, 12, 4, 8))
        self.assertEqual(o["value"], {"L": 4, "w": 12, "b": 4, "x": 8})
        self.printed(r"\pd{L}{w} = 12", "= 8")

    def test_probability_c1_bayes(self):
        o = S.bayes_c1()
        self.assertEqual(r(o["posterior"], 4), "0.9608")
        self.assertEqual((r(o["tp"], 3), r(o["fp"], 3)), ("0.196", "0.008"))
        self.assertEqual([round(o[k]) for k in ("sick", "sick_pos", "healthy", "healthy_pos", "flagged")],
                         [2000, 1960, 8000, 80, 2040])
        self.assertAlmostEqual(1960 / 2040, o["posterior"], places=12)
        self.assertAlmostEqual(o["flagged"] / o["healthy_pos"], 25.5, places=9)   # "about 1 in every 25"
        self.printed(r"\num{0.9608}", r"\num{0.196}", r"\num{0.008}", r"\num{10000}", "1960", "2040")

    def test_probability_c2_moments(self):
        o = S.moments_c2()
        mean, var = P.moments([-1, 0, 2], [0.2, 0.5, 0.3])
        self.assertEqual((r(mean, 1), r(var, 2)), ("0.4", "1.24"))
        self.assertAlmostEqual(o["second"], 1.4, places=12)
        self.assertAlmostEqual(o["sum_mean"], 20, places=12)
        self.assertAlmostEqual(o["sum_var"], 62, places=12)
        self.assertEqual(r(o["sum_sd"], 3), "7.874")
        self.printed(r"\num{0.4}", r"\num{1.24}", r"\num{1.4}", r"\num{0.16}", r"\num{7.874}", "= 62")

    def test_statistics_c1_intervals(self):
        o = S.ci_c1()
        self.assertEqual(r(o["p_hat"], 2), "0.06")
        self.assertEqual(r(o["se"], 6), "0.010621")
        self.assertEqual([r(v, 6) for v in o["wald"]], ["0.039184", "0.080816"])
        self.assertEqual([r(v, 6) for v in o["wilson"]], ["0.042348", "0.084361"])
        self.assertEqual(ST.wald_ci(30, 500), o["wald"])
        self.assertGreater(sum(o["wilson"]) / 2, o["p_hat"])          # shifted towards 0.5
        self.printed(r"\num{0.010621}", r"\num{0.039184}", r"\num{0.080816}", r"\num{0.042348}", r"\num{0.084361}")

    def test_statistics_c2_entropy(self):
        o = S.entropy_c2()
        self.assertAlmostEqual(o["entropy_bits"], 1.5, places=12)
        self.assertEqual([r(v, 4) for v in o["losses"]], ["0.1054", "0.6931", "2.3026", "0.0101"])
        self.assertEqual(r(o["total"], 4), "3.1111")
        self.assertEqual(r(o["mean"], 4), "0.7778")
        self.assertAlmostEqual(o["mean_via_cross_entropy"], o["mean"], places=12)
        self.assertEqual(round(100 * o["losses"][2] / o["total"]), 74)
        self.assertEqual(r(o["total"] - o["losses"][2], 2), "0.81")
        self.printed(r"\num{1.5}", r"\num{0.1054}", r"\num{0.6931}", r"\num{2.3026}", r"\num{0.0101}", r"\num{3.1111}",
                     r"\num{0.7778}", r"\num{0.81}", r"$74\%$")


@unittest.skipUnless(HAVE, "needs numpy")
class TestMathematicsAdvancedSolutions(unittest.TestCase):
    """[N] exercises: each proved statement checked numerically; printed numbers recomputed and found in both versions."""
    printed = TestMathematicsSolutions.printed

    def test_linear_algebra_n1_projection(self):
        self.assertLess(S.pythagoras_lstsq(), 1e-12)
        # rank-deficient A: every minimizer differs by a null-space vector and gives the same A x_hat
        rng = np.random.default_rng(1)
        B = rng.normal(size=(7, 2))
        A = np.hstack([B, B[:, :1] + B[:, 1:]])            # third column = sum of the first two
        b = rng.normal(size=7)
        xh = np.linalg.lstsq(A, b, rcond=None)[0]
        self.assertLess(np.abs(A.T @ (b - A @ xh)).max(), 1e-12)
        x2 = xh + np.array([1.0, 1.0, -1.0])              # null-space direction
        self.assertAlmostEqual(np.sum((A @ x2 - b) ** 2), np.sum((A @ xh - b) ** 2), places=12)

    def test_linear_algebra_n2_symmetric(self):
        o = S.symmetric_eigen_check()
        self.assertEqual(o["imag"], 0.0)
        self.assertLess(o["dot"], 1e-10)
        w = np.linalg.eigvals(np.array([[0.0, -1.0], [1.0, 0.0]]))   # right-angle rotation: complex
        self.assertAlmostEqual(abs(w[0].imag), 1.0, places=12)
        self.printed("$20$")

    def test_calculus_n1_descent_lemma(self):
        o = S.descent_example()
        self.assertEqual(o["f0"], 5.5)
        self.assertEqual(o["g2"], 101)
        self.assertAlmostEqual(1 - o["L"] * 0.15 / 2, 0.25, places=12)
        self.assertEqual(r(o["bound"], 4), "1.7125")
        self.assertAlmostEqual(o["f1"], 1.61125, places=12)
        self.assertLessEqual(o["f1"], o["bound"])
        self.assertGreaterEqual(S.descent_lemma_random(), -1e-12)
        self.printed(r"\num{0.15}", r"\num{5.5}", "101", r"\num{0.25}", r"\num{1.7125}", r"\num{1.61125}")

    def test_calculus_n2_newton(self):
        for v in S.newton_ratios():
            self.assertAlmostEqual(v, 1.0, places=6)
        o = S.newton_generic()
        self.assertAlmostEqual(o["ratios"][-1], 0.5, places=3)
        for k in range(len(o["errors"]) - 1):               # quadratic decrease
            self.assertLessEqual(o["errors"][k + 1], o["errors"][k] ** 2 + 1e-15)
        xs = C.newton_1d(lambda x: 4 * x ** 3, lambda x: 12 * x ** 2, 1.0, 5)   # x^4: linear, factor 2/3
        self.assertAlmostEqual(xs[-1] / xs[-2], 2 / 3, places=12)
        self.printed(r"\num{0.5}")

    def test_probability_n1_poisson_mle(self):
        for seed in range(3):
            o = S.poisson_mle_grid(seed=seed)
            self.assertAlmostEqual(o["argmax"], o["mean"], places=3)
            self.assertEqual(len(o["xs"]), 30)
        self.printed("$30$", "Poisson$(3)$")

    def test_probability_n2_log_partition(self):
        for kind, eta in (("bernoulli", -1.0), ("bernoulli", 0.3), ("poisson", 0.0), ("poisson", 1.1)):
            o = S.expfam_moments(kind, eta)
            self.assertAlmostEqual(o["A1"], o["mean"], places=6)
            self.assertAlmostEqual(o["A2"], o["var"], places=4)
        p = 1 / (1 + math.exp(-0.3))
        self.assertAlmostEqual(S.expfam_moments("bernoulli", 0.3)["var"], p * (1 - p), places=12)
        lam = math.exp(1.1)
        self.assertAlmostEqual(S.expfam_moments("poisson", 1.1)["mean"], lam, places=9)

    def test_statistics_n1_kl(self):
        p, q = [0.5, 0.3, 0.2], [0.4, 0.4, 0.2]
        self.assertEqual(r(ST.entropy(p, math.e), 6), "1.029653")
        self.assertEqual(r(ST.cross_entropy(p, q), 6), "1.054920")
        self.assertEqual(r(ST.kl(p, q), 6), "0.025267")
        rng = np.random.default_rng(0)
        for _ in range(200):
            a, b = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
            self.assertAlmostEqual(ST.cross_entropy(a, b), ST.entropy(a, math.e) + ST.kl(a, b), places=12)
            self.assertGreater(ST.kl(a, b), 0)
        self.assertEqual(ST.kl(p, p), 0)
        self.printed(r"\num{1.054920}", r"\num{1.029653}", r"\num{0.025267}")

    def test_statistics_n2_wilson(self):
        z = ST.Z.inv_cdf(0.975)
        for k, n in ((0, 400), (48, 400), (30, 500), (5, 20), (20, 20)):
            lo, hi, disc = S.wilson_by_quadratic(k, n, z)
            wl, wh = ST.wilson_ci(k, n)
            self.assertAlmostEqual(lo, wl, places=12)
            self.assertAlmostEqual(hi, wh, places=12)
            self.assertGreater(disc, 0)
            self.assertGreater(hi - lo, 0)
            ph = k / n
            for p in np.linspace(0, 1, 2001):                # the interval is exactly the set the test accepts
                if min(abs(p - lo), abs(p - hi)) > 1e-6:      # away from the end points, where rounding decides
                    accept = (ph - p) ** 2 <= z * z * p * (1 - p) / n
                    self.assertEqual(accept, lo <= p <= hi)
        lo, hi, _ = S.wilson_by_quadratic(0, 400, z)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, z * z / (400 + z * z), places=12)
        self.assertEqual(r(hi, 6), "0.009512")
        self.assertEqual(ST.wald_ci(0, 400), (0.0, 0.0))
        self.assertEqual([r(v, 6) for v in ST.wilson_ci(48, 400)], ["0.091715", "0.155514"])
        self.printed(r"\num{0.009512}", r"\num{0.091715}", r"\num{0.155514}", r"\num{0.12}", "400")


@unittest.skipUnless(HAVE, "needs numpy")
class TestMathematicsApplied(unittest.TestCase):
    """The [A] solutions: error analyses (collinear columns, a badly scaled feature, a base rate, a flawed experiment) and
    the experiments the other [A] exercises ask for."""

    def printed(self, *strings):
        for p, t in TEXTS.items():
            for s in strings:
                self.assertIn(s, t, f"{s!r} missing in {p}")

    def num(self, value, text, d=None):
        """`value` rounds to `text` (a \\num argument) and \\num{text} is in both files."""
        d = len(text.split(".")[1]) if "." in text else 0
        self.assertEqual(r(value, d), text)
        self.printed(f"\\num{{{text}}}")

    @reference_numbers
    def test_linear_algebra_a1_collinear_ads(self):
        o = S.collinear_ads()
        self.num(o["sv"][0], "1820.8")
        self.num(o["sv"][1], "149.0")
        self.num(o["sv"][2], "0.0144")
        self.assertEqual(round(o["cond"] / 1e5, 2), 1.26)
        self.printed(r"\num{1.26e5}")
        self.assertGreater(o["corr"], 0.99999)
        self.printed(r"\num{0.99999}")
        self.num(o["beta"][1], "-19.1")
        self.num(o["beta"][2], "22.1")
        self.num(o["sum"], "3.004")
        for (a, b), (ta, tb) in zip([(x[1], x[2]) for x in o["boots"]],
                                    (("-1.19", "4.24"), ("11.17", "-8.11"), ("-3.78", "6.82"))):
            self.num(a, ta)
            self.num(b, tb)
            self.assertTrue(3.03 < a + b < 3.06)
        self.assertAlmostEqual(o["null"][0], 50, delta=0.1)
        self.assertAlmostEqual(o["null"][1], 1, places=9)
        self.assertAlmostEqual(o["null"][2], -1, delta=0.01)
        self.num(o["cond_std"], "1063")
        self.num(o["reduced"][1], "3.0005")
        self.assertAlmostEqual(1520 - 1515, 5)

    def test_linear_algebra_a2_svd_compression(self):
        o = S.svd_compression()
        self.assertEqual(o["shape"], (256, 256))
        for k, store, ratio, err in ((5, 2565, "3.9", "0.0822"), (20, 10260, "15.7", "0.0463"), (50, 25650, "39.1", "0.0350")):
            self.assertEqual(o[k]["store"], store)
            self.assertEqual(r(100 * o[k]["ratio"], 1), ratio)
            self.assertAlmostEqual(o[k]["err"], o[k]["eckart_young"], places=12)
            self.num(o[k]["err"], err)
            self.printed(rf"\num{{{store}}}", rf"\num{{{ratio}}}")

    def test_linear_algebra_a3_einsum_attention(self):
        o = S.einsum_attention()
        self.assertEqual(tuple(o["shape"]), (2, 3, 4, 4))
        self.assertLess(o["diff_matmul"], 1e-12)
        self.assertLess(o["diff_chapter"], 1e-12)
        self.printed(r"\num{4.4e-16}", "bhtd,bhsd->bhts")

    @reference_numbers
    def test_calculus_a1_badly_scaled_feature(self):
        o = S.badly_scaled_gd()
        self.num(o["eig"][0], "0.0725")
        self.num(o["eig"][1], "0.954")
        self.num(o["eig"][2], "1.052")
        self.assertEqual(round(o["eig"][3] / 1e16, 2), 1.12)
        self.assertEqual(round(o["kappa"] / 1e17, 2), 1.54)
        self.printed(r"\num{1.12e16}", r"\num{1.54e17}", r"\num{1.5e17}")
        self.assertEqual(round(2 / o["eig"][3] * 1e16, 1), 1.8)
        self.assertAlmostEqual((2.2 - 1) ** 2, 1.44)
        self.assertEqual(o["div_first_nonfinite"], 1922)
        self.printed(r"\num{1922}")
        self.num(o["slow_start"], "6.38")
        self.num(o["slow_end"], "1.14")
        self.num(o["opt"], "0.128")
        self.assertAlmostEqual(o["opt"], o["opt_raw"], places=9)
        self.assertEqual(round(o["eig"][0] / o["eig"][3] * 1e18, 1), 6.5)
        self.printed(r"\num{6.5e-18}")
        self.assertEqual(o["contraction"], 1.0)                        # 1 - 6.5e-18 is 1 in double precision
        self.assertTrue(all(abs(w) < 1e-11 for w in o["slow_w"][2:]))
        self.num(o["kappa_std"], "1.10")
        self.assertEqual(o["std_steps"], 2)

    def test_calculus_a2_value_ops(self):
        o = S.value_ops_check()
        self.assertEqual(len(o["points"]), 3)
        for k in ("tanh", "exp", "log", "composite"):
            self.assertLess(o[k], 1e-10, msg=k)
        self.printed(r"\num{1e-10}")

    def test_calculus_a3_condition_steps(self):
        o = S.condition_steps()
        for k, rho, formula, steps, approx in ((10, "0.818", "68.85", 69, "76.0"), (100, "0.980", "690.75", 691, "697.7"),
                                              (1000, "0.998", "6907.8", 6908, "6914.7")):
            self.assertAlmostEqual(o[k]["eta"], 2 / (1 + k), places=12)
            self.num(o[k]["rho"], rho)
            self.assertEqual(o[k]["steps"], steps)
            self.assertEqual(math.ceil(o[k]["formula"]), steps)
            self.assertEqual(r(o[k]["formula"], len(formula.split(".")[1])), formula)
            self.num(o[k]["approx"], approx)
            self.printed(rf"\num{{{formula}}}")
        self.printed(r"\num{68.8}", r"\num{690.8}", r"\num{6907.8}", "$69$", "$691$", r"\num{6908}")

    def test_probability_a1_defect_ppv(self):
        o = S.defect_ppv()
        self.num(o["ppv"], "0.1656")
        self.assertEqual((o["defects"], o["caught"]), (200, 198))
        self.assertAlmostEqual(o["false_alarms"], 998, places=6)
        self.assertAlmostEqual(o["caught"] + o["false_alarms"], 1196, places=6)
        self.num(o["ppv_balanced"], "0.99")
        self.printed(r"\num{1196}", "$198$", "$998$")

    def test_probability_a2_monte_carlo(self):
        o = S.revenue_mean_tail_mc()
        self.num(o["est"], "0.0267")
        self.num(o["se"], "0.00051")
        self.num(o["exact"], "0.025756")
        self.num(o["normal"], "0.0218")
        self.num(o["z_exact"], "1.85")
        self.num(o["z_normal"], "9.6")
        self.assertTrue(abs(o["z_exact"]) < 2 < abs(o["z_normal"]))
        self.assertTrue(0.15 < (o["exact"] - o["normal"]) / o["exact"] < 0.16)

    def test_probability_a3_map_vs_mle(self):
        o = S.map_vs_mle()
        for n, mp, gap in ((10, "0.6667", "0.0333"), (100, "0.6961", "0.00392"), (1000, "0.6996", "0.000399")):
            self.num(o[n]["map"], mp)
            self.num(o[n]["gap"], gap)
            self.assertAlmostEqual(o[n]["gap"], 0.4 / (n + 2), places=12)
            self.assertAlmostEqual(o[n]["gap"], o[n]["gap_formula"], places=12)
        self.assertAlmostEqual(8 / 12, o[10]["map"], places=12)
        self.assertAlmostEqual(701 / 1002, o[1000]["map"], places=12)

    def test_statistics_a1_report_issues(self):
        o = S.report_issues()
        self.num(o["fwer"], "0.537")
        self.assertAlmostEqual(o["expected_false"], 0.75)
        self.num(o["bonferroni"], "0.0033")
        self.num(100 * o["peeking"][0], "4.25")
        self.num(100 * o["peeking"][1], "18.7")
        self.printed(r"\num{0.75}")

    def test_statistics_a2_sample_sizes(self):
        o = S.sample_size_table()
        for (e, pw), n in {(0.0025, 0.8): 122121, (0.005, 0.8): 31231, (0.01, 0.8): 8155,
                           (0.0025, 0.9): 163485, (0.005, 0.9): 41810, (0.01, 0.9): 10918}.items():
            self.assertEqual(o[(e, pw)], n)
            self.printed(rf"\num{{{n}}}")
        self.assertEqual(r(o[(0.0025, 0.8)] / o[(0.005, 0.8)], 1), "3.9")
        self.assertEqual(r(o[(0.005, 0.8)] / o[(0.01, 0.8)], 1), "3.8")
        self.assertEqual(r(o[(0.005, 0.9)] / o[(0.005, 0.8)], 2), "1.34")
        self.printed(r"\num{3.9}", r"\num{3.8}", r"\num{1.34}")

    @reference_numbers
    def test_statistics_a3_paired_bootstrap(self):
        o = S.paired_bootstrap_auc()
        self.num(o["auc_a"], "0.779")
        self.num(o["auc_b"], "0.731")
        self.num(o["diff"], "0.048")
        self.num(o["paired"][0], "0.014")
        self.num(o["paired"][1], "0.082")
        self.num(o["independent"][0], "-0.019")
        self.num(o["independent"][1], "0.116")
        self.num(o["sd_paired"], "0.0175")
        self.num(o["sd_independent"], "0.0353")
        self.num(o["corr"], "0.75")
        self.assertGreater(o["paired"][0], 0)
        self.assertLess(o["independent"][0], 0)
        self.assertGreater(o["sd_independent"] / o["sd_paired"], 1.9)


if __name__ == "__main__":
    unittest.main()