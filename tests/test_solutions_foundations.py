"""Appendix E, part "Getting Started and Computational Foundations": every number printed in the worked answers to the
[C] exercises is recomputed (chapter functions where the exercise names them) and found in both language versions."""
import math
import unittest
from pathlib import Path

try:
    import numpy as np  # noqa: F401
    from aiguide import cs_foundations as CS, landscape as L, scientific as SC, solutions_foundations as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["book/appendices/solutions/foundations/vi.tex", "book/appendices/solutions/foundations/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}


def r(x, d):
    return f"{round(x, d):.{d}f}"


@unittest.skipUnless(HAVE, "needs numpy")
class TestFoundationsSolutions(unittest.TestCase):
    def printed(self, *strings):
        for p, t in TEXTS.items():
            for s in strings:
                self.assertIn(s, t, f"{s!r} missing in {p}")

    def test_ai_landscape_c2_base_rate(self):
        o = S.base_rate_c2()
        self.assertEqual(r(o[0.001]["tp"], 5), "0.00099")
        self.assertEqual(r(o[0.001]["fp"], 5), "0.04995")
        self.assertEqual(r(o[0.001]["ppv"], 4), "0.0194")
        self.assertEqual(r(o[0.1]["tp"], 3), "0.099")
        self.assertEqual(r(o[0.1]["fp"], 3), "0.045")
        self.assertEqual(r(o[0.1]["ppv"], 4), "0.6875")
        self.assertAlmostEqual(o["spec_needed"], 0.99, places=12)
        self.assertAlmostEqual(L.ppv(0.99, 0.99, 0.01), 0.5, places=12)
        self.assertGreater(L.ppv(0.99, 0.991, 0.01), 0.5)
        self.assertLess(1 / o[0.001]["ppv"], 52)            # "about 1 in 50"
        self.assertGreater(o[0.1]["ppv"], 2 / 3)
        self.printed(r"\num{0.0194}", r"\num{0.6875}", r"\num{0.00099}", r"\num{0.04995}", r"\num{0.099}",
                     r"\num{0.045}", r"\num{0.99}")

    def test_ai_landscape_c3_campaign(self):
        o = S.campaign_c3()
        self.assertEqual(r(o["break_even_precision"], 4), "0.1667")
        self.assertAlmostEqual(o["per_call_model"], 4, places=12)
        self.assertAlmostEqual(o["per_call_random"], -2, places=12)
        self.assertAlmostEqual(o["model"], 4000, places=8)
        self.assertAlmostEqual(o["random"], -2000, places=8)
        self.assertAlmostEqual(L.campaign_profit()["model"], 17500, places=8)
        self.printed(r"\num{0.1667}", r"\num{4000}", r"\num{-2000}", r"\num{17500}")

    def test_python_scientific_c1_strides(self):
        o = S.strides_c1()
        self.assertEqual(o["nbytes"], 786432)
        self.assertEqual(o["nbytes"] // 1024, 768)
        self.assertEqual(o["strides"], (12288, 4096, 128, 4))
        self.assertEqual(o["t_shape"], (64, 32, 32, 3))
        self.assertEqual(o["t_strides"], (12288, 128, 4, 4096))
        self.assertTrue(o["shares"])
        self.assertFalse(o["t_contiguous"])
        self.printed(r"\num{786432}", r"(\num{12288}, 4096, 128, 4)", r"(\num{12288}, 128, 4, 4096)", "(64, 32, 32, 3)")

    def test_python_scientific_c2_logsumexp(self):
        o = S.lse_c2()
        self.assertEqual(r(o["lse"], 6), "-499.592394")
        self.assertEqual([r(v, 6) for v in o["softmax"]], ["0.665241", "0.244728", "0.090031"])
        self.assertEqual([r(v, 6) for v in o["shifted"][1:]], ["0.367879", "0.135335"])
        self.assertEqual(r(o["sum"], 6), "1.503215")
        self.assertEqual(f"{o['exp_m500']:.2e}", "7.12e-218")
        self.assertAlmostEqual(o["direct64_lse"], o["lse"], places=9)      # float64 survives at -500
        self.assertEqual(o["direct32_lse"], -math.inf)
        self.assertTrue(all(math.isnan(v) for v in o["direct32_soft"]))
        self.assertEqual(f"{o['float32_tiny']:.1e}", "1.4e-45")
        self.assertEqual(o["exp_m746"], 0.0)
        self.assertGreater(math.exp(-745), 0.0)
        # same softmax as the chapter's (1000, 1001, 1002), reversed
        self.assertEqual([r(v, 6) for v in SC.softmax([1000, 1001, 1002])][::-1], [r(v, 6) for v in o["softmax"]])
        self.printed(r"\num{-499.592394}", r"\num{0.665241}", r"\num{0.244728}", r"\num{0.090031}", r"\num{0.367879}",
                     r"\num{0.135335}", r"\num{1.503215}", r"\num{7.12e-218}", r"\num{1.4e-45}", "-745")

    def test_cs_foundations_c1_chain(self):
        o = S.chain_c1()
        self.assertEqual(o, {"((AB)C)D": 175000, "(A(BC))D": 69000, "(AB)(CD)": 72000, "A((BC)D)": 32000,
                             "A(B(CD))": 21000})
        self.assertEqual(min(o, key=o.get), "A(B(CD))")
        self.assertEqual(r(175000 / 21000, 2), "8.33")
        for a, b, c in [(50, 10, 40), (50, 40, 30), (50, 30, 5), (40, 30, 5), (10, 40, 5), (50, 10, 5)]:
            self.assertEqual(CS.chain_flops((a, b, c), (0, 1)), 2 * a * b * c)
        self.printed(*[rf"\num{{{v}}}" for v in (175000, 21000, 69000, 72000, 32000, 40000, 120000, 15000, 12000)],
                     r"\num{8.33}")

    def test_cs_foundations_c2_amdahl(self):
        o = S.amdahl_c2()
        sp = o["speedup"]
        self.assertEqual([r(sp[c], 4) for c in (4, 16, 64)], ["3.4783", "9.1429", "15.4217"])
        self.assertEqual([r(sp[c], 2) for c in (4, 16, 64)], ["3.48", "9.14", "15.42"])
        self.assertAlmostEqual(o["limit"], 20, places=9)
        self.assertAlmostEqual(o["serial_max"], 1 / 45, places=12)
        self.assertEqual(r(o["serial_max"], 4), "0.0222")
        self.assertAlmostEqual(o["check"], 12, places=9)
        self.assertLess(sp[64], 16)
        self.printed(r"\num{3.4783}", r"\num{9.1429}", r"\num{15.4217}", r"\num{3.48}", r"\num{9.14}", r"\num{15.42}",
                     r"\num{0.0222}", r"\num{2.22}")

    def test_cs_foundations_c3_intensity(self):
        o = S.intensity_c3()
        self.assertEqual(o["dot"], 0.25)
        self.assertEqual(r(o["matmul"], 2), "682.67")
        self.assertEqual(o["ridge"], 10)
        self.assertEqual(o["dot_rate"], 2.5e11)
        self.assertEqual(o["matmul_rate"], 1e13)
        self.assertAlmostEqual(o["dot_rate"] / 1e13, 0.025, places=12)
        self.printed(r"\num{0.25}", r"\num{682.67}", r"\num{2.5e11}", r"\num{2.5}\%")


@unittest.skipUnless(HAVE, "needs numpy")
class TestFoundationsAdvancedSolutions(unittest.TestCase):
    """[N] exercises: proofs checked numerically, every printed number recomputed and found in both versions."""
    printed = TestFoundationsSolutions.printed

    def test_ai_landscape_n1_reflex_chain(self):
        import numpy as np
        for p in (0.05, 0.1, 0.3, 0.7, 0.95):
            closed = S.reflex_stationary_closed(p)
            num = S.reflex_stationary_numeric(p)
            P = np.array(S.reflex_relative_chain(p))
            np.testing.assert_allclose(P.sum(1), 1.0)
            np.testing.assert_allclose(np.array(closed["pi"]) @ P, closed["pi"], atol=1e-12)
            np.testing.assert_allclose(closed["pi"], num["pi"], atol=1e-12)
            self.assertAlmostEqual(closed["perf"], num["perf"], places=12)
            reflex = {(l, d): {L.reflex_vacuum((l, d)): 1.0} for l in "AB" for d in (False, True)}
            self.assertAlmostEqual(closed["perf"], L.exact_performance(reflex, p), places=10)   # the 8-state chain
            pi = closed["pi"]
            self.assertAlmostEqual(closed["perf"], 2 - (pi[1] + pi[2] + 2 * pi[3]), places=12)
        self.assertAlmostEqual(S.reflex_stationary_closed(1e-12)["perf"], 2, places=9)
        self.assertAlmostEqual(S.reflex_stationary_closed(1 - 1e-12)["perf"], 0, places=9)
        o = S.reflex_stationary_closed(0.1)
        self.assertAlmostEqual(o["D"], 0.919, places=12)
        self.assertEqual([r(v, 6) for v in o["pi"]], ["0.713928", "0.097933", "0.167465", "0.020675"])
        self.assertEqual(r(o["perf"], 6), "1.693254")
        self.assertEqual(r(o["pi"][1] + o["pi"][2] + 2 * o["pi"][3], 6), "0.306746")
        self.printed(r"\num{1.693254}", r"\num{0.919}", r"\num{0.713928}", r"\num{0.097933}", r"\num{0.167465}",
                     r"\num{0.020675}", r"\num{0.306746}", r"\num{1.693}")

    def test_ai_landscape_n2_sample_size(self):
        self.assertEqual(r(1.96 ** 2 / 4, 4), "0.9604")
        self.assertEqual(r(math.erf(1.96 / math.sqrt(2)), 4), "0.9500")
        self.assertEqual(S.sample_size(0.5, 0.02)["n_ceil"], 2401)
        self.assertAlmostEqual(S.sample_size(0.5, 0.02)["n"], 2401, places=8)
        self.assertEqual(r(S.sample_size(0.9, 0.02)["n"], 2), "864.36")
        self.assertEqual(S.sample_size(0.9, 0.02)["n_ceil"], 865)
        self.assertEqual(L.benchmark_interval()["n_for_2pp"], 865)          # the chapter's figure
        ps = [i / 100 for i in range(1, 100)]
        self.assertEqual(max(ps, key=lambda p: S.sample_size(p, 0.02)["n"]), 0.5)
        self.printed(r"\num{0.9604}", r"\num{0.9500}", "2401", r"\num{864.36}", "865")

    def test_cs_foundations_n1_present_key(self):
        from fractions import Fraction
        for n, m in [(1, 3), (2, 2), (3, 2), (4, 3), (5, 2), (3, 4)]:
            self.assertEqual(S.present_key_cost_exact(n, m), 1 + Fraction(n - 1, 2 * m))
        self.assertEqual(S.present_key_cost_exact(3, 2), Fraction(3, 2))
        self.assertEqual(S.present_key_cost_exact(5, 2), 2)
        self.assertAlmostEqual(1 + 19999 / (2 * 5000), 2.9999, places=12)
        self.printed(r"\num{2.9999}", r"\num{1.5}")

    def test_cs_foundations_n2_unlimited_retries(self):
        o = S.charges_limit()
        self.assertAlmostEqual(o["limit"], o["formula"], places=12)
        self.assertEqual(r(o["limit"], 4), "1.1111")
        self.assertEqual(r(o["finite"][5], 4), "1.1110")
        self.assertEqual(r(o["finite"][10], 4), "1.1111")
        for q in (0.0, 0.3, 0.9):                         # independent of q
            self.assertAlmostEqual(S.charges_limit(q=q)["limit"], 1 / 0.9, places=12)
        self.assertEqual(r(S.charges_simulated(0.05, 0.1), 4), "1.1116")
        self.assertEqual(r(S.charges_simulated(0.5, 0.1), 4), "1.1101")
        self.printed(r"\num{1.1111}", r"\num{1.1110}", r"\num{1.1116}", r"\num{1.1101}", r"\num{200000}")

    def test_python_scientific_n1_summation(self):
        o = S.summation_errors()
        self.assertEqual(f"{o['eps']:.2e}", "1.19e-07")
        self.assertEqual(f"{o['seq']:.2e}", "2.51e-06")
        self.assertEqual(f"{o['pair']:.2e}", "4.52e-09")
        self.assertEqual(f"{o['bound_seq']:.2e}", "3.91e-03")
        self.assertEqual(f"{o['bound_pair']:.2e}", "9.54e-07")
        self.assertLess(o["seq"], o["bound_seq"])
        self.assertLess(o["pair"], o["bound_pair"])
        for n in (2, 3, 5, 100, 1000, 65536):             # ceil(log2 n) eps/2 <= eps log2 n
            self.assertLessEqual(math.ceil(math.log2(n)) / 2, math.log2(n))
        for m in range(1, 50):                            # (1+u)^m + (1-u)^m >= 2
            self.assertGreaterEqual((1 + 1e-3) ** m + (1 - 1e-3) ** m, 2)
        self.printed(r"\num{1.19e-7}", r"\num{2.51e-6}", r"\num{4.52e-9}", r"\num{3.91e-3}", r"\num{9.54e-7}",
                     r"\num{65536}")


if __name__ == "__main__":
    unittest.main()
