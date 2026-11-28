"""Appendix B "Mathematical Reference": every identity, derivative and inequality printed in
book/appendices/math-reference/{vi,en}.tex is checked numerically (seeded random matrices, central differences, seeded
samples, exact binomial tails), the printed formulas are found in both editions, and the notation table covers every
macro defined in shared/notation.tex."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np  # noqa: F401
    from aiguide import appendix_math as M
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["book/appendices/math-reference/vi.tex", "book/appendices/math-reference/en.tex", "shared/notation.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS[:2]}
NOTATION = (ROOT / DEPENDS[2]).read_text(encoding="utf-8")

TOL_EXACT = 1e-12   # identities evaluated in float64
TOL_FD = 1e-6       # central differences with step 1e-6


def section(text: str, i: int) -> str:
    start = text.index(rf"\label{{sec:math-reference:{i}}}")
    nxt = text.find(rf"\label{{sec:math-reference:{i + 1}}}")
    return text[start:] if nxt < 0 else text[start:nxt]


@unittest.skipUnless(HAVE, "needs numpy")
class TestAppendixMath(unittest.TestCase):
    def printed(self, *strings, sec=None):
        for p, t in TEXTS.items():
            body = section(t, sec) if sec else t
            for s in strings:
                self.assertIn(s, body, f"{s!r} missing in {p}")

    def assert_small(self, d, tol, skip=()):
        for k, v in d.items():
            if k in skip:
                continue
            with self.subTest(k=k):
                self.assertLess(v, tol, k)

    # ---------------------------------------------------------------- section 1
    def test_notation_table_covers_every_macro(self):
        names = re.findall(r"\\(?:newcommand|DeclareMathOperator\*?)\{\\([A-Za-z]+)\}", NOTATION)
        self.assertGreater(len(names), 40)
        for p, t in TEXTS.items():
            body = section(t, 1)
            for n in names:
                with self.subTest(macro=n, file=p):
                    self.assertRegex(body, rf"\\{n}(?![A-Za-z])")

    # ---------------------------------------------------------------- section 2
    def test_basic_identities(self):
        for seed in range(5):
            self.assert_small(M.identity_residuals(seed), 1e-10)
        self.printed(r"(\mat{A}\mat{B})\T = \mat{B}\T\mat{A}\T", r"(\mat{A}\mat{B})^{-1} = \mat{B}^{-1}\mat{A}^{-1}",
                     r"(\mat{A}\T)^{-1} = (\mat{A}^{-1})\T", r"\x\T\mat{A}\y = \y\T\mat{A}\T\x",
                     r"\x\T\mat{A}\x = \tfrac12\x\T(\mat{A} + \mat{A}\T)\x",
                     r"\tr(\mat{A}\mat{B}) = \tr(\mat{B}\mat{A})", r"\tr(\mat{A}\mat{B}\mat{C}) = \tr(\mat{C}\mat{A}\mat{B})",
                     r"\norm{\mat{A}}_F^2 = \tr(\mat{A}\T\mat{A}) = \sum_i\sigma_i^2",
                     r"\tr\mat{A} = \sum_i\lambda_i", r"\det\mat{A} = \prod_i\lambda_i",
                     r"\det(\mat{A}\mat{B}) = \det\mat{A}\det\mat{B}", r"\det(c\mat{A}) = c^n\det\mat{A}",
                     r"\det(\mat{A}^{-1}) = 1/\det\mat{A}", r"\det\mat{A}\T = \det\mat{A}",
                     r"\E[\mat{A}\x + \vect{b}] = \mat{A}\vect{\mu} + \vect{b}",
                     r"\Cov[\mat{A}\x + \vect{b}] = \mat{A}\mat{\Sigma}\mat{A}\T", sec=2)

    def test_decompositions_and_least_squares(self):
        for seed in range(5):
            d = M.decomposition_residuals(seed)
            self.assert_small(d, 1e-9, skip=("eckart_young_slack", "gram_psd_min_eig", "ridge_min_eig_minus_lambda"))
            self.assertGreaterEqual(d["eckart_young_slack"], 0)
            self.assertGreater(d["gram_psd_min_eig"], 0)
            self.assertGreaterEqual(d["ridge_min_eig_minus_lambda"], -1e-12)
        self.printed(r"\mat{A} = \mat{Q}\mat{\Lambda}\mat{Q}\T = \sum_i\lambda_i\vect{q}_i\vect{q}_i\T",
                     r"\mat{A}^{-1} = \mat{Q}\mat{\Lambda}^{-1}\mat{Q}\T",
                     r"\x\T\mat{A}\x = \sum_i\lambda_i(\vect{q}_i\T\x)^2",
                     r"\mat{A} = \mat{U}\mat{\Sigma}\mat{V}\T", r"\sigma_i^2 = \lambda_i(\mat{A}\T\mat{A})",
                     r"\norm{\mat{A} - \mat{A}_k}_F^2 = \sum_{i > k}\sigma_i^2",
                     r"\mat{A}\T\mat{A}\hat{\x} = \mat{A}\T\vect{b}", r"\hat{\x} = (\mat{A}\T\mat{A})^{-1}\mat{A}\T\vect{b}",
                     r"\mat{P} = \mat{A}(\mat{A}\T\mat{A})^{-1}\mat{A}\T", r"\mat{P}^2 = \mat{P} = \mat{P}\T",
                     r"\kappa(\mat{A}) = \sigma_{\max}/\sigma_{\min}", r"\kappa(\mat{A}\T\mat{A}) = \kappa(\mat{A})^2",
                     r"\lambda_{\min}(\mat{A}\T\mat{A} + \lambda\mat{I}) \ge \lambda",
                     r"\rank\mat{A} + \dim\operatorname{null}(\mat{A}) = n", sec=2)

    # ---------------------------------------------------------------- section 3
    def test_vector_gradients(self):
        for seed in range(3):
            d = M.vector_gradient_errors(seed)
            self.assert_small(d, TOL_FD, skip=("logsumexp_hessian_min_eig",))
            self.assertGreater(d["logsumexp_hessian_min_eig"], -1e-12)  # PSD: log-sum-exp is convex
        self.printed(r"\grad(\vect{a}\T\x) = \vect{a}", r"\grad(\x\T\mat{A}\x) = (\mat{A} + \mat{A}\T)\x",
                     r"\grad^2(\x\T\mat{A}\x) = \mat{A} + \mat{A}\T", r"\grad\norm{\x}^2 = 2\x",
                     r"\grad\norm{\mat{A}\x - \vect{b}}^2 = 2\mat{A}\T(\mat{A}\x - \vect{b})",
                     r"= 2\mat{\Sigma}^{-1}(\x - \vect{\mu})", r"\grad\log\sum_i e^{x_i} = \softmax(\x)",
                     r"\grad^2\log\sum_i e^{x_i} = \diag(\vect{p}) - \vect{p}\vect{p}\T",
                     r"\sigmoid'(z) = \sigmoid(z)(1 - \sigmoid(z))",
                     r"\grad_{\w}\left[\log(1 + e^{z}) - yz\right] = (\sigmoid(z) - y)\x",
                     r"\grad_{\vect{z}}\left(-\log\softmax(\vect{z})_y\right) = \softmax(\vect{z}) - \vect{e}_y",
                     r"\softmax(\vect{z}) - \vect{q}", sec=3)

    def test_jacobians_and_chain_rule(self):
        for seed in range(3):
            self.assert_small(M.jacobian_errors(seed), TOL_FD)
        self.printed(r"\pd{(\mat{A}\x)}{\x} = \mat{A}", r"\pd{\phi(\x)}{\x} = \diag(\phi'(\x))",
                     r"\pd{\softmax(\vect{z})}{\vect{z}} = \diag(\vect{p}) - \vect{p}\vect{p}\T",
                     r"\partial p_i/\partial z_j = p_i(\indicator{i = j} - p_j)",
                     r"\pd{(\vect{g} \circ \vect{h})}{\x} &= \pd{\vect{g}}{\vect{h}}\,\pd{\vect{h}}{\x}",
                     r"\grad_{\x}\, f(\vect{h}(\x)) = \left(\pd{\vect{h}}{\x}\right)\T\grad f(\vect{h}(\x))", sec=3)

    def test_matrix_gradients(self):
        for seed in range(3):
            d = M.matrix_gradient_errors(seed)
            self.assertEqual(d.pop("logdet_positive"), 1.0)
            self.assert_small(d, 1e-5)
        self.printed(r"\pd{}{\W}\tr(\mat{A}\W) = \mat{A}\T", r"\pd{}{\W}(\vect{a}\T\W\vect{b}) = \vect{a}\vect{b}\T",
                     r"\pd{}{\W}\norm{\W}_F^2 = 2\W", r"\pd{}{\W}\norm{\X\W - \mat{Y}}_F^2 = 2\X\T(\X\W - \mat{Y})",
                     r"\pd{}{\W}\tr(\W\T\mat{A}\W) = (\mat{A} + \mat{A}\T)\W", r"\pd{}{\W}\log\det\W = (\W^{-1})\T",
                     r"\pd{}{\W}\det\W = \det(\W)(\W^{-1})\T", r"\pd{L}{\W} = \mat{G}\T\mat{H}",
                     r"\pd{L}{\mat{H}} = \mat{G}\W", r"\pd{L}{\vect{b}} = \mat{G}\T\vect{1}",
                     r"\mat{Z} = \mat{H}\W\T + \vect{1}\vect{b}\T", sec=3)

    def test_layout_matches_calculus_chapter(self):
        """The appendix states the book's layout; the calculus chapter must define the same one."""
        for lang in ("vi", "en"):
            ch = (ROOT / f"book/parts/mathematics/calculus-optimization/{lang}.tex").read_text(encoding="utf-8")
            self.assertIn(r"J_{ij} = \pd{g_i}{x_j}", ch)
            self.assertIn(r"\grad f = \left(\pd{f}{x_1}, \dots, \pd{f}{x_d}\right)\T", ch)
        self.printed(r"\left(\pd{\vect{g}}{\x}\right)_{ij} = \pd{g_i}{x_j}",
                     r"\grad f(\x) &= \left(\pd{f}{x_1}, \dots, \pd{f}{x_d}\right)\T \in \R^d", sec=3)

    # ---------------------------------------------------------------- section 4
    def test_inequalities_hold_on_samples(self):
        for seed in range(3):
            for k, v in M.inequality_slacks(seed).items():
                with self.subTest(seed=seed, k=k):
                    self.assertGreaterEqual(v, -1e-12, k)
        self.printed(r"\abs{\vect{u}\T\vect{v}} \le \norm{\vect{u}}\,\norm{\vect{v}}",
                     r"\abs{\Cov[X, Y]} \le \sqrt{\Var[X]\Var[Y]}",
                     r"\norm{\vect{u} + \vect{v}} \le \norm{\vect{u}} + \norm{\vect{v}}",
                     r"\abs{\norm{\vect{u}} - \norm{\vect{v}}} \le \norm{\vect{u} - \vect{v}}",
                     r"\varphi\left(\E[X]\right) \le \E\left[\varphi(X)\right]", r"\E[\log X] \le \log\E[X]",
                     r"\KL{p}{q} \ge 0", r"H(p, q) \ge H(p)", r"\Prob(X \ge a) \le \frac{\E[X]}{a}",
                     r"\le \frac{\sigma^2}{\varepsilon^2}", r"\le \frac{\sigma^2}{n\varepsilon^2}",
                     r"\le 2\exp\left(-\frac{2n\varepsilon^2}{(b - a)^2}\right)",
                     r"\Prob\left(\bigcup_{i=1}^{k} A_i\right) \le \sum_{i=1}^{k}\Prob(A_i)",
                     r"\lambda_{\min}\norm{\x}^2 \le \x\T\mat{A}\x \le \lambda_{\max}\norm{\x}^2",
                     r"\max_i x_i \le \log\sum_{i=1}^{n} e^{x_i} \le \max_i x_i + \log n",
                     r"\frac{\norm{\Delta\x}}{\norm{\x}} \le \kappa(\mat{A})\frac{\norm{\Delta\vect{b}}}{\norm{\vect{b}}}",
                     sec=4)

    def test_hoeffding_against_exact_binomial(self):
        self.assertGreaterEqual(M.hoeffding_slack(), 0)

    def test_printed_sample_size(self):
        n = M.hoeffding_sample_size(0.05, 0.05)
        self.assertEqual(n, 738)
        self.assertLessEqual(M.hoeffding_bound(n, 0.05), 0.05)
        self.assertGreater(M.hoeffding_bound(n - 1, 0.05), 0.05)
        self.printed(r"n \ge \ln(2/\delta)/(2\varepsilon^2)", r"\varepsilon = \delta = \num{0.05}", "$n = 738$", sec=4)

    def test_printed_tail_comparison(self):
        a, b = M.tail_comparison(0.5, 0.1, (100, 1000))
        self.assertEqual(f"{a['exact']:.4f}", "0.0569")
        self.assertAlmostEqual(a["chebyshev"], 0.25, places=12)
        self.assertEqual(f"{a['hoeffding']:.4f}", "0.2707")
        self.assertAlmostEqual(a["hoeffding"], 2 * math.exp(-2), places=12)
        self.assertEqual(f"{b['exact']:.1e}", "2.7e-10")
        self.assertAlmostEqual(b["chebyshev"], 0.025, places=12)
        self.assertEqual(f"{b['hoeffding']:.1e}", "4.1e-09")
        # claims in the text: Chebyshev tighter at n = 100, Hoeffding tighter at n = 1000; both above the truth
        self.assertLess(a["chebyshev"], a["hoeffding"])
        self.assertLess(b["hoeffding"] * 1e5, b["chebyshev"])
        for row in (a, b):
            self.assertLess(row["exact"], min(row["chebyshev"], row["hoeffding"]))
        self.printed(r"\num{0.0569}", r"\num{0.25}", r"\num{0.2707}", r"\num{2.7e-10}", r"\num{0.025}", r"\num{4.1e-9}",
                     r"p = \num{0.5}", r"\varepsilon = \num{0.1}", "$n = 100$", "$n = 1000$", sec=4)


if __name__ == "__main__":
    unittest.main()
