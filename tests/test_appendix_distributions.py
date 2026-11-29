"""Appendix C (Tables of probability distributions): every formula printed in the tables is checked against scipy.stats
for several parameter values, every pmf/pdf is checked to normalize, every conjugate update is checked against
prior x likelihood, every SciPy/NumPy call printed in the tables is run, and the worked-example numbers are found in both
language versions."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from scipy import integrate, stats
    from aiguide import appendix_distributions as D
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["book/appendices/distributions/vi.tex", "book/appendices/distributions/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}

# Book parameters used for the univariate checks (several values each).
PARAMS = {
    "bernoulli": [dict(p=0.1), dict(p=0.5), dict(p=0.83)],
    "binomial": [dict(n=1, p=0.3), dict(n=10, p=0.5), dict(n=25, p=0.07)],
    "geometric": [dict(p=0.2), dict(p=0.5), dict(p=0.9)],
    "negbinomial": [dict(r=1, p=0.3), dict(r=5, p=1 / 3), dict(r=2.7, p=0.6)],
    "poisson": [dict(lam=0.5), dict(lam=3), dict(lam=12.5)],
    "uniform": [dict(a=0, b=1), dict(a=-2, b=5), dict(a=3, b=3.5)],
    "normal": [dict(mu=0, var=1), dict(mu=30, var=25), dict(mu=-1.5, var=0.2)],
    "exponential": [dict(r=1), dict(r=1 / 30), dict(r=4.2)],
    "gamma": [dict(alpha=1, beta=1), dict(alpha=2, beta=1), dict(alpha=20, beta=8), dict(alpha=0.7, beta=3)],
    "beta": [dict(a=2, b=2), dict(a=9, b=5), dict(a=0.5, b=3), dict(a=1, b=1)],
    "laplace": [dict(mu=0, b=1), dict(mu=2, b=0.4), dict(mu=-3, b=6)],
    "student_t": [dict(nu=1), dict(nu=2.5), dict(nu=3), dict(nu=30)],
    "chi2": [dict(k=1), dict(k=2), dict(k=5), dict(k=17)],
    "lognormal": [dict(mu=5, var=1), dict(mu=0, var=0.25), dict(mu=-1, var=2)],
}
DISCRETE = {"bernoulli", "binomial", "geometric", "negbinomial", "poisson"}


def r(x, d):
    return f"{round(x, d):.{d}f}"


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestTablesAgainstScipy(unittest.TestCase):
    def test_pmf_pdf_mean_var_entropy(self):
        for name, plist in PARAMS.items():
            F = D.FORMULAS[name]
            for q in plist:
                with self.subTest(name=name, q=q):
                    dist = D.to_scipy(name, **q)
                    if name in DISCRETE:
                        hi = int(dist.ppf(1 - 1e-12)) + 2
                        ks = range(0, hi)
                        top = {"bernoulli": 1, "binomial": q.get("n")}.get(name)
                        low = 1 if name == "geometric" else 0
                        mine = [F["pmf"](k, **q) if low <= k and (top is None or k <= top) else 0.0 for k in ks]
                        np.testing.assert_allclose(mine, dist.pmf(list(ks)), rtol=1e-9, atol=1e-15)
                        self.assertAlmostEqual(sum(mine), 1.0, places=9)                     # normalization
                    else:
                        lo, hi = dist.ppf(1e-6), dist.ppf(1 - 1e-6)
                        for x in np.linspace(lo, hi, 13)[1:-1]:
                            self.assertAlmostEqual(F["pdf"](x, **q), float(dist.pdf(x)), delta=1e-9 * (1 + dist.pdf(x)))
                        a, b = dist.support()
                        f = lambda x: F["pdf"](x, **q)
                        pts = [v for v in (q.get("mu"), 0.0) if v is not None and a < v < b]
                        total = integrate.quad(f, a, b, points=pts or None, limit=200)[0] if math.isfinite(a) and \
                            math.isfinite(b) else sum(integrate.quad(f, *iv, limit=200)[0]
                                                      for iv in _split(a, b, float(dist.median())))
                        self.assertAlmostEqual(total, 1.0, places=6)                          # normalization
                    m, v = dist.stats(moments="mv")
                    mean = F["mean"](**q)
                    var = F["var"](**q)
                    if math.isnan(mean):
                        self.assertFalse(math.isfinite(float(m)))
                    else:
                        self.assertAlmostEqual(mean, float(m), delta=1e-9 * (1 + abs(mean)))
                    if math.isinf(var) or math.isnan(var):
                        self.assertFalse(math.isfinite(float(v)))
                    else:
                        self.assertAlmostEqual(var, float(v), delta=1e-9 * (1 + abs(var)))
                    if F["entropy"] is not None:
                        self.assertAlmostEqual(F["entropy"](**q), float(dist.entropy()), places=7)

    def test_categorical_and_multinomial(self):
        for pi in ([0.2, 0.5, 0.3], [0.05, 0.05, 0.6, 0.3]):
            cat = stats.multinomial(1, pi)
            self.assertAlmostEqual(D.categorical_entropy(pi), float(cat.entropy()), places=10)
            for k in range(len(pi)):
                onehot = [int(j == k) for j in range(len(pi))]
                self.assertAlmostEqual(float(cat.pmf(onehot)), pi[k], places=12)
            for n in (1, 6, 20):
                mult = stats.multinomial(n, pi)
                mean, cov = D.multinomial_moments(n, pi)
                np.testing.assert_allclose(mean, mult.mean(), rtol=1e-12)
                np.testing.assert_allclose(cov, mult.cov(), rtol=1e-12, atol=1e-12)
                for x in ([n] + [0] * (len(pi) - 1), [n - 1, 1] + [0] * (len(pi) - 2)):
                    self.assertAlmostEqual(D.multinomial_pmf(x, n, pi), float(mult.pmf(x)), places=12)
            # normalization over every count vector when n = 6
            K, n = len(pi), 6
            tot = sum(D.multinomial_pmf(list(x), n, pi) for x in np.ndindex(*(n + 1,) * K) if sum(x) == n)
            self.assertAlmostEqual(tot, 1.0, places=12)

    def test_multivariate_normal(self):
        rng = np.random.default_rng(1)
        for d in (2, 3):
            A = rng.normal(size=(d, d))
            cov, mu = A @ A.T + 0.5 * np.eye(d), rng.normal(size=d)
            mvn = stats.multivariate_normal(mu, cov)
            for x in rng.normal(size=(5, d)):
                self.assertAlmostEqual(D.mvn_logpdf(x, mu, cov), float(mvn.logpdf(x)), places=10)
            self.assertAlmostEqual(float(D.mvn_entropy(cov)), float(mvn.entropy()), places=10)
        # normalization in 2-D (Sigma with correlation 0.8, as in the probability chapter)
        cov = np.array([[1, 0.8], [0.8, 1]])
        tot = integrate.dblquad(lambda y, x: math.exp(D.mvn_logpdf([x, y], [0, 0], cov)), -9, 9, -9, 9)[0]
        self.assertAlmostEqual(tot, 1.0, places=6)

    def test_dirichlet(self):
        for alpha in ([1, 1, 1], [2, 5, 0.5], [0.3, 0.3, 4, 7]):
            dr = stats.dirichlet(alpha)
            mean, var = D.dirichlet_moments(alpha)
            np.testing.assert_allclose(mean, dr.mean(), rtol=1e-12)
            np.testing.assert_allclose(var, dr.var(), rtol=1e-12)
            self.assertAlmostEqual(float(D.dirichlet_entropy(alpha)), float(dr.entropy()), places=10)
            for x in np.random.default_rng(2).dirichlet(alpha, size=4):
                if min(x) > 1e-12:
                    self.assertAlmostEqual(D.dirichlet_logpdf(x, alpha), float(dr.logpdf(x)), places=8)
        # normalization for K = 3 over the simplex
        alpha = [2, 3, 1.5]
        tot = integrate.dblquad(lambda y, x: math.exp(D.dirichlet_logpdf([x, y, 1 - x - y], alpha)),
                                0, 1, 0, lambda x: 1 - x)[0]
        self.assertAlmostEqual(tot, 1.0, places=6)

    def test_relations_in_text(self):
        x = np.linspace(0.05, 9, 30)
        for r_ in (0.5, 2):                                   # Exponential(r) = Gamma(1, r)
            np.testing.assert_allclose(D.to_scipy("exponential", r=r_).pdf(x),
                                       D.to_scipy("gamma", alpha=1, beta=r_).pdf(x), rtol=1e-12)
        for k in (1, 3, 8):                                   # chi2_k = Gamma(k/2, 1/2)
            np.testing.assert_allclose(stats.chi2(k).pdf(x), D.to_scipy("gamma", alpha=k / 2, beta=0.5).pdf(x),
                                       rtol=1e-10)
        z = np.random.default_rng(3).normal(size=(200000, 4))   # sum of 4 squared N(0, 1) has mean 4, var 8
        s = (z ** 2).sum(axis=1)
        self.assertAlmostEqual(s.mean(), 4, delta=0.05)
        self.assertAlmostEqual(s.var(), 8, delta=0.2)
        u = np.linspace(0.05, 0.95, 10)                       # Beta = Dirichlet with K = 2
        for a, b in ((2, 3), (0.5, 0.7)):
            np.testing.assert_allclose(stats.beta(a, b).logpdf(u),
                                       [D.dirichlet_logpdf([v, 1 - v], [a, b]) for v in u], rtol=1e-10)
        np.testing.assert_allclose(stats.t(1).pdf(x), stats.cauchy().pdf(x), rtol=1e-12)
        self.assertFalse(math.isfinite(float(stats.t(1).mean())))
        # normal has the largest entropy at a given variance (compare with Laplace, t5, uniform of variance 1)
        h_norm = D.FORMULAS["normal"]["entropy"](0, 1)
        self.assertGreater(h_norm, D.FORMULAS["laplace"]["entropy"](0, math.sqrt(0.5)))
        self.assertGreater(h_norm, D.FORMULAS["uniform"]["entropy"](0, math.sqrt(12)))
        self.assertGreater(h_norm, float(stats.t(5, scale=math.sqrt(3 / 5)).entropy()))
        # log-normal median and mean printed in the text
        ln = D.to_scipy("lognormal", mu=5, var=1)
        self.assertEqual(r(float(ln.median()), 2), "148.41")
        self.assertEqual(r(float(ln.mean()), 2), "244.69")
        for t in TEXTS.values():
            self.assertIn(r"\num{148.41}", t)
            self.assertIn(r"\num{244.69}", t)


def _split(a, b, m):
    """Finite pieces for quad on (possibly) infinite supports."""
    return [(a, m), (m, b)]


# Calls printed in the code tables: (book name, book parameters, SciPy call, NumPy call). The SciPy call is evaluated
# with "stats." prepended, the NumPy call with "rng." prepended, using the book parameter names.
CALLS = [
    ("bernoulli", dict(p=0.3), "bernoulli(p)", "binomial(1, p)"),
    ("binomial", dict(n=12, p=0.4), "binom(n, p)", "binomial(n, p)"),
    ("geometric", dict(p=0.25), "geom(p)", "geometric(p)"),
    ("negbinomial", dict(r=5, p=1 / 3), "nbinom(r, p)", "negative_binomial(r, p)"),
    ("poisson", dict(lam=3), "poisson(lam)", "poisson(lam)"),
    ("uniform", dict(a=-2, b=5), "uniform(loc=a, scale=b-a)", "uniform(a, b)"),
    ("normal", dict(mu=30, var=25), "norm(loc=mu, scale=sigma)", "normal(mu, sigma)"),
    ("exponential", dict(r=1 / 30), "expon(scale=1/r)", "exponential(scale=1/r)"),
    ("gamma", dict(alpha=20, beta=8), "gamma(alpha, scale=1/beta)", "gamma(alpha, scale=1/beta)"),
    ("beta", dict(a=9, b=5), "beta(a, b)", "beta(a, b)"),
    ("laplace", dict(mu=2, b=0.5), "laplace(loc=mu, scale=b)", "laplace(mu, b)"),
    ("student_t", dict(nu=5), "t(nu)", "standard_t(nu)"),
    ("chi2", dict(k=4), "chi2(k)", "chisquare(k)"),
    ("lognormal", dict(mu=1, var=0.25), "lognorm(sigma, scale=exp(mu))", "lognormal(mu, sigma)"),
]


def tex(code):
    return code.replace("_", r"\_")


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestPrintedCalls(unittest.TestCase):
    def test_univariate_calls(self):
        for name, q, sc, npc in CALLS:
            with self.subTest(name=name):
                for t in TEXTS.values():
                    self.assertIn(r"\texttt{" + tex(sc) + "}", t)
                    self.assertIn(r"\texttt{" + tex(npc) + "}", t)
                ns = dict(q, stats=stats, exp=math.exp, rng=np.random.default_rng(0))
                if "var" in q:
                    ns["sigma"] = math.sqrt(q["var"])
                frozen = eval("stats." + sc, ns)
                mean, var = D.FORMULAS[name]["mean"](**q), D.FORMULAS[name]["var"](**q)
                self.assertAlmostEqual(float(frozen.mean()), mean, delta=1e-9 * (1 + abs(mean)))
                self.assertAlmostEqual(float(frozen.var()), var, delta=1e-9 * (1 + abs(var)))
                self.assertAlmostEqual(float(frozen.mean()), float(D.to_scipy(name, **q).mean()), places=10)
                sample = np.asarray(eval("rng." + npc[:-1] + ", size=400000)", ns), float)
                se = math.sqrt(var / sample.size)
                self.assertLess(abs(sample.mean() - mean), 5 * se, name)
                self.assertAlmostEqual(sample.var() / var, 1, delta=0.03)

    def test_multivariate_calls(self):
        pi, n = [0.2, 0.5, 0.3], 8
        mu, Sigma, alpha = [0, 1], [[1, 0.8], [0.8, 1]], [2, 3, 1.5]
        for s in (r"\texttt{multinomial(1, pi)}", r"\texttt{choice(K, p=pi)}", r"\texttt{multinomial(n, pi)}",
                  r"\texttt{multivariate\_normal(mu, Sigma)}", r"\texttt{dirichlet(alpha)}"):
            for t in TEXTS.values():
                self.assertIn(s, t)
        rng = np.random.default_rng(0)
        idx = rng.choice(3, p=pi, size=200000)                 # indices 0..K-1
        self.assertEqual(set(idx.tolist()), {0, 1, 2})
        np.testing.assert_allclose(np.bincount(idx) / idx.size, pi, atol=0.005)
        x = rng.multinomial(n, pi, size=100000)
        np.testing.assert_allclose(x.mean(axis=0), stats.multinomial(n, pi).mean(), atol=0.03)
        y = rng.multivariate_normal(mu, Sigma, size=200000)
        np.testing.assert_allclose(np.cov(y.T), Sigma, atol=0.01)
        np.testing.assert_allclose(stats.multivariate_normal(mu, Sigma).cov, Sigma)
        z = rng.dirichlet(alpha, size=200000)
        np.testing.assert_allclose(z.mean(axis=0), stats.dirichlet(alpha).mean(), atol=0.003)

    def test_pitfalls(self):
        p = 0.25
        self.assertEqual(float(stats.geom(p).pmf(0)), 0.0)                 # geom counts trials
        self.assertAlmostEqual(float(stats.geom(p, loc=-1).pmf(0)), p)     # loc=-1 counts failures
        self.assertGreaterEqual(np.random.default_rng(0).geometric(p, size=1000).min(), 1)
        self.assertAlmostEqual(float(stats.geom(p).mean()) - float(stats.geom(p, loc=-1).mean()), 1)
        r_ = 5
        self.assertAlmostEqual(float(stats.nbinom(r_, p).pmf(0)), p ** r_)  # failures; p = success probability
        self.assertAlmostEqual(float(stats.nbinom(r_, p).mean()), r_ * (1 - p) / p)
        self.assertAlmostEqual(float(stats.norm(0, 2).var()), 4)           # scale = sigma
        self.assertAlmostEqual(float(stats.expon(2).mean()), 3)            # 1st positional of expon is loc
        self.assertAlmostEqual(float(stats.gamma(3, 2).mean()), 5)         # 2nd positional of gamma is loc
        self.assertAlmostEqual(float(stats.gamma(3, scale=2).mean()), 6)
        x = np.random.default_rng(0).exponential(4, size=200000)          # numpy's first argument is the scale
        self.assertAlmostEqual(x.mean(), 4, delta=0.05)
        g = np.random.default_rng(0).gamma(3, 2, size=200000)             # rng.gamma(shape, scale)
        self.assertAlmostEqual(g.mean(), 6, delta=0.05)
        ln = np.log(np.random.default_rng(0).lognormal(1, 0.5, size=200000))  # parameters of ln X
        self.assertAlmostEqual(ln.mean(), 1, delta=0.01)
        self.assertAlmostEqual(ln.std(), 0.5, delta=0.01)
        self.assertFalse(hasattr(stats, "categorical"))
        for s in ("stats.geom(p, loc=-1)", "torch.distributions.Exponential(rate)",
                  "torch.distributions.Gamma(concentration, rate)", "stats.lognorm(sigma, scale=exp(mu))"):
            for t in TEXTS.values():
                self.assertIn(s, t.replace("\\allowbreak ", ""))   # \allowbreak only adds line-break points

    def test_torch_takes_rate(self):
        try:
            import torch
        except ImportError:  # pragma: no cover
            self.skipTest("needs torch")
        self.assertAlmostEqual(float(torch.distributions.Exponential(rate=torch.tensor(4.0)).mean), 0.25)
        gm = torch.distributions.Gamma(concentration=torch.tensor(3.0), rate=torch.tensor(2.0))
        self.assertAlmostEqual(float(gm.mean), 1.5)
        self.assertAlmostEqual(float(gm.log_prob(torch.tensor(0.8))), float(D.to_scipy("gamma", alpha=3, beta=2).logpdf(0.8)),
                               places=5)

    def test_listing_lines(self):
        lines = (ROOT / "code/aiguide/appendix_distributions.py").read_text().splitlines()
        self.assertTrue(lines[11].startswith("def to_scipy("))
        self.assertTrue(lines[34].startswith("    return stats.nbinom(k, k / (k + mu))"))
        for t in TEXTS.values():
            self.assertIn(r"\pycode[firstline=12,lastline=35]{aiguide/appendix_distributions.py}", t)


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestConjugacy(unittest.TestCase):
    """posterior(theta) / (prior(theta) * likelihood(theta)) must be constant in theta."""

    def assert_proportional(self, log_post, log_prior, log_lik, thetas):
        diff = [log_post(t) - log_prior(t) - log_lik(t) for t in thetas]
        self.assertLess(max(diff) - min(diff), 1e-8)

    def test_beta_family(self):
        rng = np.random.default_rng(4)
        th = np.linspace(0.05, 0.95, 15)
        a, b = 2, 3
        x = rng.binomial(1, 0.7, size=12).tolist()
        pa, pb = D.beta_bernoulli(a, b, x)
        self.assert_proportional(stats.beta(pa, pb).logpdf, stats.beta(a, b).logpdf,
                                 lambda t: sum(stats.bernoulli(t).logpmf(x)), th)
        x = rng.geometric(0.3, size=9).tolist()
        pa, pb = D.beta_geometric(a, b, x)
        self.assert_proportional(stats.beta(pa, pb).logpdf, stats.beta(a, b).logpdf,
                                 lambda t: sum(stats.geom(t).logpmf(x)), th)
        r_ = 3
        x = rng.negative_binomial(r_, 0.4, size=8).tolist()
        pa, pb = D.beta_negbinomial(a, b, x, r_)
        self.assert_proportional(stats.beta(pa, pb).logpdf, stats.beta(a, b).logpdf,
                                 lambda t: sum(stats.nbinom(r_, t).logpmf(x)), th)

    def test_gamma_family(self):
        rng = np.random.default_rng(5)
        lam = np.linspace(0.2, 8, 15)
        al, be = 2, 1
        x = rng.poisson(3, size=10).tolist()
        pa, pb = D.gamma_poisson(al, be, x)
        g = lambda a_, b_: D.to_scipy("gamma", alpha=a_, beta=b_).logpdf
        self.assert_proportional(g(pa, pb), g(al, be), lambda t: sum(stats.poisson(t).logpmf(x)), lam)
        x = rng.exponential(0.5, size=10).tolist()
        pa, pb = D.gamma_exponential(al, be, x)
        self.assert_proportional(g(pa, pb), g(al, be), lambda t: sum(stats.expon(scale=1 / t).logpdf(x)), lam)
        mu = 1.0
        x = rng.normal(mu, 0.7, size=10).tolist()
        pa, pb = D.gamma_normal_precision(al, be, x, mu)
        self.assert_proportional(g(pa, pb), g(al, be),
                                 lambda tau: sum(stats.norm(mu, 1 / math.sqrt(tau)).logpdf(x)), lam)

    def test_dirichlet_and_normal(self):
        rng = np.random.default_rng(6)
        alpha = [1, 2, 3]
        counts = rng.multinomial(15, [0.2, 0.3, 0.5]).tolist()
        post = D.dirichlet_multinomial(alpha, counts)
        thetas = rng.dirichlet([1, 1, 1], size=10)
        diff = [stats.dirichlet(post).logpdf(t) - stats.dirichlet(alpha).logpdf(t)
                - stats.multinomial(15, t).logpmf(counts) for t in thetas]
        self.assertLess(max(diff) - min(diff), 1e-8)
        mu0, tau2, sigma2 = 0.0, 4.0, 2.0
        x = rng.normal(1.5, math.sqrt(sigma2), size=6).tolist()
        mn, tn2 = D.normal_known_variance(mu0, tau2, sigma2, x)
        self.assert_proportional(stats.norm(mn, math.sqrt(tn2)).logpdf, stats.norm(mu0, math.sqrt(tau2)).logpdf,
                                 lambda m: sum(stats.norm(m, math.sqrt(sigma2)).logpdf(x)), np.linspace(-3, 4, 15))

    def test_negative_binomial_is_gamma_poisson_mixture(self):
        al, be = 2.5, 0.8
        nb = stats.nbinom(al, be / (1 + be))
        gam = D.to_scipy("gamma", alpha=al, beta=be)
        for k in (0, 1, 3, 7):
            mix = integrate.quad(lambda t: stats.poisson(t).pmf(k) * gam.pdf(t), 0, np.inf)[0]
            self.assertAlmostEqual(mix, float(nb.pmf(k)), places=8)


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestWorkedExamples(unittest.TestCase):
    def printed(self, *strings):
        for p, t in TEXTS.items():
            for s in strings:
                self.assertIn(s, t, f"{s!r} missing in {p}")

    def test_negative_binomial_sales(self):
        o = D.nb_vs_poisson(10, 5, 20)
        self.assertEqual((o["r"], o["var"]), (5, 30))
        self.assertAlmostEqual(o["p"], 1 / 3)
        self.assertAlmostEqual(o["nb_var"], 30)
        self.assertAlmostEqual(o["nb_p0"], (1 / 3) ** 5)
        self.assertEqual(r(o["nb_p0"], 6), "0.004115")
        self.assertEqual(f"{o['po_p0']:.2e}", "4.54e-05")
        self.assertAlmostEqual(o["po_p0"], math.exp(-10))
        self.assertEqual(r(o["nb_tail"], 4), "0.0594")
        self.assertEqual(r(o["po_tail"], 4), "0.0035")
        self.assertEqual(round(o["nb_tail"] / o["po_tail"]), 17)     # "about 17 times"
        self.assertEqual(round(1 / o["nb_tail"]), 17)                # "about once every 17 days"
        self.printed(r"\num{0.004115}", r"\num{4.54e-5}", r"\num{0.0594}", r"\num{0.0035}",
                     r"\texttt{stats.nbinom(5, 1/3)}")
        # dispersion k = 5 is the value that generates the P02 retail data of the time-series chapter
        src = (ROOT / "code/aiguide/datasets.py").read_text()
        self.assertIn("k = 5.0\n    sales = rng.negative_binomial(k, k / (k + mean))", src)

    def test_gamma_poisson_update(self):
        o = D.gamma_poisson_example(alpha=2, beta=1, lam=3, n=7, seed=0)
        self.assertEqual(o["x"], [2, 0, 7, 1, 4, 1, 3])
        self.assertEqual((o["sum"], o["a"], o["b"]), (18, 20, 8))
        self.assertEqual(o["mean"], 2.5)
        self.assertEqual((r(o["lo"], 3), r(o["hi"], 3)), ("1.527", "3.709"))
        self.assertAlmostEqual(o["wrong_loc_mean"], 28)
        self.assertAlmostEqual(o["wrong_scale_mean"], 160)
        self.assertEqual(r(18 / 7, 3), "2.571")
        self.assertTrue(2 < o["mean"] < 18 / 7)
        self.printed("$2, 0, 7, 1, 4, 1, 3$", r"\text{Gamma}(20, 8)", r"\num{1.527}", r"\num{3.709}", r"\num{2.571}",
                     r"\texttt{stats.gamma(20, scale=1/8).interval(0.95)}", r"\texttt{rng.poisson(3, size=7)}")

    def test_cross_references_exist(self):
        labels = set()
        for p in (ROOT / "book").rglob("vi.tex"):
            labels |= set(re.findall(r"\\label\{([^}]+)\}", p.read_text(encoding="utf-8")))
            labels |= {"ex:" + k for k in re.findall(r"\\begin\{workedexample\}\{(?:[^{}]|\{[^{}]*\})*\}\{([^}]+)\}",
                                                 p.read_text(encoding="utf-8"))}
            labels |= set(re.findall(r"\}\{(lst:[^}]+)\}", p.read_text(encoding="utf-8")))  # codeblock keys
        for path, t in TEXTS.items():
            for group in re.findall(r"\\[cC]ref\{([^}]+)\}", t):
                for lab in group.split(","):
                    self.assertIn(lab, labels, f"{lab} in {path}")


if __name__ == "__main__":
    unittest.main()
