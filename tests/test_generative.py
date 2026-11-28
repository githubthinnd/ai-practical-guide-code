"""Reproduce every number printed in the chapter "Deep Generative Models" (numpy, scipy, scikit-learn and torch on one CPU
thread, in code/.venv). The ring data set has a known density; the linear VAE is compared with the closed-form pPCA
maximum; estimator variances, the optimal discriminator and the optimal Gaussian denoiser are known in closed form."""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

try:
    import numpy as np
    import torch  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import generative as G_raw
    from aiguide.memo import memo_module
    G = memo_module(G_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF = 0.00051
CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/deep-learning/generative-models"


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [list(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestVAE(unittest.TestCase):
    def test_kl_by_hand(self):
        self.assertAlmostEqual(G_raw.kl_example(), 0.1681, delta=0.00005)
        self.assertAlmostEqual(math.log(0.64), -0.4463, delta=0.00005)
        self.assertAlmostEqual(0.25 + 0.64 - 1 + 0.4463, 0.3363, delta=0.00005)

    def test_gradient_estimators(self):
        g = G_raw.gradient_estimators()
        self.assertEqual((g["sf_var_exact"], g["rp_var_exact"]), (30.0, 4.0))
        self.assertAlmostEqual(g["sf_var"], 30.1, delta=0.051)
        self.assertAlmostEqual(g["rp_var"], 4.01, delta=0.0051)
        self.assertAlmostEqual(g["sf_mean"], 2.005, delta=HALF)
        self.assertAlmostEqual(g["rp_mean"], 2.002, delta=HALF)
        self.assertEqual(30 / 4, 7.5)
        # exact score-function variance: E[(mu + e)^4 e^2] - 4 mu^2 = mu^4 + 18 mu^2 + 15 - 4 mu^2 at mu = 1
        self.assertEqual(1 + 18 + 15 - 4, 30)

    def test_linear_vae_vs_ppca(self):
        r = G.linear_vae()
        self.assertAlmostEqual(r["elbo"], -5.826, delta=HALF)
        self.assertAlmostEqual(r["marginal"], -5.823, delta=HALF)
        self.assertAlmostEqual(r["ppca"], -5.820, delta=HALF)
        self.assertLess(r["elbo"], r["marginal"])
        self.assertLess(r["marginal"], r["ppca"])
        self.assertAlmostEqual(r["s2"], 0.251, delta=HALF)
        self.assertAlmostEqual(r["s2_ppca"], 0.248, delta=HALF)

    @reference_numbers
    def test_vae_ring(self):
        r = G.vae_ring()
        self.assertAlmostEqual(r["elbo"], -2.130, delta=HALF)
        self.assertAlmostEqual(r["iw_loglik"], -1.673, delta=HALF)
        self.assertAlmostEqual(r["sx"], 0.120, delta=HALF)
        self.assertAlmostEqual(r["mean_samples"]["quality"], 0.710, delta=HALF)
        self.assertAlmostEqual(r["full_samples"]["quality"], 0.676, delta=HALF)
        self.assertEqual(r["mean_samples"]["modes"], 8)
        self.assertAlmostEqual(r["mean_samples"]["frechet"], 0.011, delta=HALF)
        self.assertAlmostEqual(r["mean_samples"]["nn_train"], 0.075, delta=HALF)
        self.assertAlmostEqual(G_raw.true_entropy(), 1.120, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestGAN(unittest.TestCase):
    def test_optimal_discriminator(self):
        d = G_raw.optimal_discriminator()
        self.assertAlmostEqual(d["w"], -0.997, delta=HALF)
        self.assertAlmostEqual(d["b"], 0.499, delta=HALF)
        self.assertAlmostEqual(d["js"], 0.1114, delta=0.00005)
        self.assertAlmostEqual(d["value"], -1.1635, delta=0.00005)
        self.assertAlmostEqual(d["minus_log4"], -1.3863, delta=0.00005)
        self.assertAlmostEqual(d["minus_log4"] + 2 * d["js"], d["value"], places=6)

    def test_gan_ring(self):
        r = G.gan_ring()
        final = [r[(s, 6000)] for s in range(5)]
        self.assertEqual([f["modes"] for f in final], [8] * 5)
        self.assertAlmostEqual(final[0]["quality"], 0.548, delta=HALF)          # seed 0, shown in the figure
        self.assertAlmostEqual(np.mean([f["quality"] for f in final]), 0.542, delta=HALF)
        self.assertAlmostEqual(min(f["quality"] for f in final), 0.523, delta=HALF)
        self.assertAlmostEqual(max(f["quality"] for f in final), 0.556, delta=HALF)
        self.assertAlmostEqual(np.mean([f["frechet"] for f in final]), 0.011, delta=HALF)
        self.assertAlmostEqual(np.mean([f["nn_train"] for f in final]), 0.104, delta=HALF)
        early = [r[(s, 500)] for s in range(5)]
        self.assertEqual([f["modes"] for f in early], [5, 8, 8, 8, 7])
        self.assertAlmostEqual(min(f["quality"] for f in early), 0.192, delta=HALF)
        self.assertAlmostEqual(max(f["quality"] for f in early), 0.227, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestDiffusionAndOthers(unittest.TestCase):
    def test_forward_process(self):
        f = G_raw.forward_example()
        want = {1: (0.9999, 2.000, 0.010), 100: (0.8970, 1.894, 0.321), 500: (0.0786, 0.561, 0.960),
                1000: (0.00004, 0.013, 1.000)}
        for t, (ab, m, sd) in want.items():
            self.assertAlmostEqual(f[t][0], ab, delta=0.00005, msg=t)
            self.assertAlmostEqual(f[t][1], m, delta=HALF, msg=t)
            self.assertAlmostEqual(f[t][2], sd, delta=HALF, msg=t)

    def test_ddpm_gaussian(self):
        r = G.ddpm_gaussian()
        self.assertAlmostEqual(r["opt_loss"], 0.558, delta=HALF)
        self.assertAlmostEqual(r["net_loss"], 0.563, delta=HALF)
        self.assertAlmostEqual(r["max_err_t100"], 0.109, delta=HALF)
        self.assertAlmostEqual(r["slope_t100"], 0.465, delta=HALF)

    def test_ddpm_ring(self):
        r = G.ddpm_ring()
        m = r["metrics"]
        self.assertAlmostEqual(m["quality"], 0.925, delta=HALF)
        self.assertEqual(m["modes"], 8)
        self.assertAlmostEqual(m["frechet"], 0.046, delta=HALF)
        self.assertAlmostEqual(m["nn_train"], 0.025, delta=HALF)
        self.assertAlmostEqual(r["alpha_bar_T"], 0.0061, delta=0.00005)

    def test_autoregressive(self):
        a = G.autoregressive_ring()
        self.assertAlmostEqual(a["nll"], 1.296, delta=HALF)
        self.assertAlmostEqual(a["entropy"], 1.120, delta=HALF)
        self.assertAlmostEqual(a["cell"], 0.1875, places=12)
        self.assertAlmostEqual(a["metrics"]["quality"], 0.921, delta=HALF)
        self.assertEqual(a["metrics"]["modes"], 8)
        self.assertAlmostEqual(a["metrics"]["frechet"], 0.002, delta=HALF)
        self.assertAlmostEqual(a["metrics"]["nn_train"], 0.042, delta=HALF)

    def test_metric_pitfalls(self):
        p = G.metric_pitfalls()
        self.assertAlmostEqual(p["gaussian"]["quality"], 0.148, delta=HALF)
        self.assertAlmostEqual(p["gaussian"]["frechet"], 0.005, delta=HALF)
        self.assertAlmostEqual(p["copy"]["quality"], 0.990, delta=HALF)
        self.assertAlmostEqual(p["copy"]["frechet"], 0.001, delta=HALF)
        self.assertEqual(p["copy"]["nn_train"], 0.0)
        self.assertAlmostEqual(p["fresh"]["quality"], 0.991, delta=HALF)
        self.assertAlmostEqual(p["fresh"]["frechet"], 0.004, delta=HALF)
        self.assertAlmostEqual(p["fresh"]["nn_train"], 0.014, delta=HALF)

    @reference_numbers
    def test_figure(self):
        pts = G_raw.figure_points(G.vae_ring(), G.gan_ring(), G.ddpm_ring())
        for k in ("data", "vae", "gan", "ddpm"):
            for got in figure_points(f"gen:{k}").values():
                self.assertEqual(got, pts[k], k)


if __name__ == "__main__":
    unittest.main()
