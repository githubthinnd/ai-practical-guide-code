"""Appendix E, part llm: every number printed in the [C] solutions is recomputed (with the chapters' own functions where
an exercise names them) and must appear in both language versions of the fragment."""
import math
import unittest
from aiguide.refplatform import reference_numbers
import unicodedata
from pathlib import Path

DEPENDS = ["book/appendices/solutions/llm/vi.tex", "book/appendices/solutions/llm/en.tex"]

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
    from aiguide import solutions_llm as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

ROOT = Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]


@unittest.skipUnless(HAVE, "needs numpy and torch (code/.venv)")
class Base(unittest.TestCase):
    def printed(self, value: float, text: str, places: int | None = None):
        """`text` (a \\num argument or a literal) is in both files, and equals value rounded to its own decimals."""
        if places is None:
            mant = text.split("e")[0]
            places = len(mant.split(".")[1]) if "." in mant else 0
        if "e" in text:
            self.assertAlmostEqual(value, float(text), delta=0.5 * 10 ** (int(text.split("e")[1]) - places) * 1.0001,
                                   msg=text)
        else:
            self.assertAlmostEqual(value, float(text), delta=0.5 * 10 ** -places * 1.0001, msg=text)
        self.present(f"\\num{{{text}}}" if not text.isdigit() or len(text) > 4 else text)

    def present(self, s: str):
        for t in TEXTS:
            self.assertIn(s, t, msg=s)


class TestNLP(Base):
    def test_c1_tfidf(self):
        r = S.nlp_c1()
        self.assertAlmostEqual(r["cos"], r["cos_manual"], places=12)
        for k, s in (("idf2", "0.4055"), ("idf1", "1.0986"), ("dot", "2.7427"), ("norm_q", "1.6561"),
                     ("norm_d1", "2.0283"), ("cos", "0.8165")):
            self.printed(r[k], s)

    def test_c2_bpe(self):
        r = S.nlp_c2()
        self.assertEqual(r["merges"], [("n", "g"), ("ng", "_")])
        self.assertEqual((r["first"]["n", "g"], r["first"]["g", "_"]), (11, 5))
        self.assertEqual(r["after1"].most_common(1)[0], (("ng", "_"), 5))
        self.assertEqual(r["after1"]["ng", "â"], 4)
        self.assertEqual(r["hang"], ("h", "a", "ng_"))
        self.present("\\mbox{\\texttt{h a ng\\_}}")

    def test_c3_perplexity(self):
        r = S.nlp_c3()
        self.assertAlmostEqual(r[0.0]["product"], 2 / 9, places=12)
        self.assertAlmostEqual(r[1.0]["product"], 1 / 600, places=12)
        self.assertEqual([round(p, 4) for p in r[1.0]["probs"]], [0.3, 0.3333, 0.2, 0.25, 0.3333])
        self.printed(r[0.0]["ppl"], "1.3510")
        self.printed(r[1.0]["ppl"], "3.5944")


class TestTransformer(Base):
    def test_c1_attention(self):
        r = S.transformer_c1()
        self.printed(r["scores"][0][0], "0.7071")
        self.printed(r["A"][0][0], "0.6698")
        self.printed(r["A"][0][1], "0.3302")
        for (i, j), s in {(0, 0): "1.3395", (0, 1): "1.3210", (1, 0): "0.6605", (1, 1): "2.6790"}.items():
            self.printed(r["AV"][i][j], s)
        self.assertEqual(r["A_causal"][0], [1.0, 0.0])
        self.assertEqual(r["AV_causal"][0], [2.0, 0.0])
        self.assertEqual(r["AV_causal"][1], r["AV"][1])

    def test_c2_params(self):
        r = S.transformer_c2()
        self.assertEqual((r["Vd"], r["pos"], r["block"], r["blocks"], r["total"]),
                         (51463168, 1048576, 12596224, 302309376, 354823168))
        for s in ("51463168", "1048576", "12596224", "302309376", "354823168"):
            self.present(f"\\num{{{s}}}")
        self.assertEqual(round(100 * r["block_share"]), 85)
        self.present("$85\\%$")
        paper = 345_000_000                    # Table 2 of radford2019gpt2: 345M for 24 layers, d_model 1024
        self.assertEqual(r["total"] - paper, 9823168)
        self.assertEqual(round(100 * (r["total"] - paper) / r["total"], 1), 2.8)
        for s in ("\\num{345}", "\\num{9823168}", "\\num{2.8}"):
            self.present(s)


class TestPretraining(Base):
    def test_c1_cross_entropy(self):
        r = S.pretraining_c1()
        self.assertAlmostEqual(r["H_pq"], r["H_p"] + r["KL"], places=12)
        for k, s in (("H_pq", "1.060132"), ("H_p", "1.029653"), ("KL", "0.030479")):
            self.printed(r[k], s)
        self.printed(r["terms_kl"][0], "-0.091161")
        self.printed(r["terms_kl"][1], "0.121640")
        self.printed(-math.log(0.6), "0.510826")
        self.printed(-math.log(0.2), "1.609438")
        self.assertAlmostEqual(round(r["H_p"], 6) + round(r["KL"], 6), round(r["H_pq"], 6), places=9)

    def test_c2_flops(self):
        r = S.pretraining_c2()
        self.printed(r["flops"], "8.4e22")
        self.printed(r["gpu_seconds"], "2.1e8")
        self.printed(r["gpu_hours"], "58333")
        self.printed(r["gpu_hours"] / 1000, "58.3")

    def test_c3_optimal(self):
        r = S.pretraining_c3()
        for C, (n, d, ratio) in {1e21: ("1.82e9", "9.14e10", "50.1"), 1e23: ("1.46e10", "1.14e12", "78.2")}.items():
            self.printed(r[C]["N"], n)
            self.printed(r[C]["D"], d)
            self.printed(r[C]["ratio"], ratio)
        self.printed(r["exponent"], "0.0968")
        self.printed(r["growth"], "1.56")
        self.assertAlmostEqual(r["growth"], 100 ** r["exponent"], places=9)


class TestInference(Base):
    def test_c1_decoding(self):
        r = S.inference_c1()
        for i, s in enumerate(("20.085537", "2.718282")):
            self.printed(r["exp1"][i], s)
        self.printed(r["sum1"], "24.803819")
        for i, s in enumerate(("0.809776", "0.109591", "0.040316")):
            self.printed(r["q1"][i], s)
        for i, s in enumerate(("4.481689", "1.648721")):
            self.printed(r["exp2"][i], s)
        self.printed(r["sum2"], "8.130410")
        for i, s in enumerate(("0.551225", "0.202785", "0.122995")):
            self.printed(r["q2"][i], s)
        self.assertEqual(r[0.8]["kept"], [0])
        self.assertEqual(r[0.95]["kept"], [0, 1, 2])
        self.printed(r["q1"][0] + r["q1"][1], "0.919367")
        self.printed(r[0.95]["mass"], "0.959684")
        for i, s in enumerate(("0.843795", "0.114195", "0.042010")):
            self.printed(r[0.95]["renorm"][i], s)

    def test_c2_kv(self):
        r = S.inference_c2()
        self.assertEqual(r["d_head"], 128)
        self.assertEqual((r[40]["token"], r[40]["seq"], r[40]["fit"]), (819200, 3355443200, 16))
        self.assertEqual((r[8]["token"], r[8]["fit"]), (163840, 80))
        self.present("\\num{819200}")
        self.present("\\num{3355443200}")
        self.present("\\num{163840}")
        self.printed(r[40]["seq_gib"], "3.125")
        self.printed(r[8]["seq_gib"], "0.625")
        self.printed(r[40]["fit_exact"], "16.09")
        self.printed(r[8]["fit_exact"], "80.47")

    def test_c3_speculative(self):
        r = S.inference_c3()
        self.printed(r[1]["tokens"], "1.6")
        self.printed(r[3]["tokens"], "2.176")
        self.printed(r[6]["pow"], "0.0279936")
        self.printed(r[6]["tokens"], "2.430")
        for g, s in ((1, "1.455"), (3, "1.674"), (6, "1.519")):
            self.printed(r[g]["speedup"], s)
        self.assertEqual(max(r, key=lambda g: r[g]["speedup"]), 3)


class TestPostTraining(Base):
    def test_c1_bradley_terry(self):
        r = S.post_c1()
        self.printed(r["exp"], "0.2231")
        self.printed(r["p"], "0.8176")
        self.printed(r["loss_y2"], "1.7014")
        self.assertAlmostEqual(r["p_shift"], r["p"], places=12)

    def test_c2_pass_at_k(self):
        r = S.post_c2()
        self.printed(r[10], "0.0956")
        self.printed(r[100], "0.6340")
        self.printed(r["k_real"], "229.1")
        self.assertEqual(r["k"], 230)
        self.printed(r["at_k_minus"], "0.8999")
        self.printed(r["at_k"], "0.9009")

    def test_c3_lora(self):
        r = S.post_c3()
        self.assertEqual((r["full"], r["lora"]), (45088768, 241664))
        self.present("\\num{45088768}")
        self.present("\\num{241664}")
        self.printed(r["ratio"], "186.6")
        self.printed(100 * r["share"], "0.54")


class TestPrompting(Base):
    def test_c1_calibration(self):
        r = S.prompt_c1()
        self.printed(r["w"][0], "0.8333")
        self.printed(r["sum"], "3.8333")
        for i, s in enumerate(("0.2174", "0.2609", "0.5217")):
            self.printed(r["cal"][i], s)
        self.assertEqual((r["before"], r["after"]), (0, 2))

    def test_c2_budget(self):
        r = S.prompt_c2()
        self.assertEqual((r["history"], r["left"], r["chunks"], r["input"]), (3600, 25620, 73, 30650))
        for s in ("25620", "25550", "30650"):
            self.present(f"\\num{{{s}}}")
        self.printed(r["cost"], "0.092")
        self.assertEqual(round(1000 * r["cost"]), 92)

    def test_c3_majority(self):
        r = S.prompt_c3()
        self.printed(r["m3"], "0.784")
        self.printed(r["m7"], "0.873964")
        self.printed(r["m7_low"], "0.126036")
        self.printed(r["single"], "0.54")
        self.printed(r["major"], "0.5748")
        self.printed(r["major"] - r["single"], "0.0348")
        self.assertAlmostEqual(r["m7"] + r["m7_low"], 1.0, places=12)


class TestMultimodal(Base):
    def test_c1_temperature(self):
        r = S.multimodal_c1()
        for i, s in enumerate(("0.6922", "0.8284", "0.9729")):
            self.printed(r["rows"][i], s)
        for i, s in enumerate(("0.7434", "0.8859", "0.8619")):
            self.printed(r["cols"][i], s)
        self.printed(r["row_mean"], "0.8312")
        self.printed(r["col_mean"], "0.8304")
        self.printed(r["loss"], "0.8308")
        self.printed(r["loss_01"], "0.1121")
        self.printed(r["row_mean_01"], "0.1343")
        self.printed(r["col_mean_01"], "0.0899")
        self.printed(r["row_mean"] - r["row_mean_01"], "0.6969")
        self.printed(r["col_mean"] - r["col_mean_01"], "0.7405")
        # the chapter's torch implementation agrees at tau = 0.1
        from aiguide import multimodal as mm
        self.assertAlmostEqual(mm.clip_loss_example()["loss"], r["loss_01"], places=5)

    def test_c2_tokens(self):
        r = S.multimodal_c2()
        self.assertEqual((r["a"], r["b"], r["c"], r["tiles"]), (576, 20736, 64, 35))
        self.assertEqual(r["kv_b"], 10871635968)
        self.present("\\num{20736}")
        self.present("\\num{10871635968}")
        self.printed(r["kv_b_mb"], "10871.6")
        self.assertEqual(r["b"] // r["a"], 36)

    def test_c3_wer(self):
        self.assertEqual(unicodedata.normalize("NFC", S.WER_REF), S.WER_REF)
        r = S.multimodal_c3()
        self.assertEqual((r["ref_words"], r["ref_chars"], r["word_edits"], r["char_edits"]), (8, 38, 7, 15))
        self.printed(100 * r["wer"], "87.5")
        self.printed(100 * r["cer"], "39.5")
        self.assertEqual((r["wer_norm"], r["cer_norm"]), (0.0, 0.0))
        self.assertEqual(r["ref_norm"], "giao hang truoc ngay 15 thang 3")
        self.present("giao hang truoc ngay 15 thang 3")
        self.printed(100 * r["tones_only_wer"], "37.5")



# ================================================================ [N] exercises
if HAVE:
    from aiguide.memo import memo_module
    SM = memo_module(S)                      # the two-digit addition runs are cached on disk


def _markov(p0, P):
    """p_fn for a first-order Markov chain over tokens 0..V-1 (context = tuple of tokens)."""
    import numpy as np
    return lambda ctx: np.array(P[ctx[-1]] if ctx else p0, dtype=float)


def _naive_edit(a, b):
    """Edit distance by the plain recursion on the last symbols (independent of the chapter's code)."""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def d(i, j):
        if i == 0 or j == 0:
            return i + j
        return min(d(i - 1, j) + 1, d(i, j - 1) + 1, d(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
    return d(len(a), len(b))


class TestAdvancedNLP(Base):
    def test_n1_uniform_and_floor(self):
        r = S.uniform_perplexity_check()
        self.assertEqual(r["V"], 13)
        self.assertAlmostEqual(r["uniform_ppl"], 13.0, places=9)
        self.printed(r["H"], "1.762")
        self.printed(r["floor"], "5.825")
        self.printed(math.log(13), "2.565")
        self.printed(math.log(13) - r["H"], "0.803")
        self.assertTrue(all(g > 0 for g in r["gaps"]))
        self.printed(min(r["gaps"]), "1.21")
        self.printed(max(r["gaps"]), "1.42")

    def test_n2_bpe_counts(self):
        r = S.bpe_merge_check()
        self.assertTrue(all(r.values()), r)
        r = S.bpe_merge_check(trials=200, merges=15, seed=1)
        self.assertTrue(all(r.values()), r)


class TestAdvancedTransformer(Base):
    def test_n1_rope_relative(self):
        import numpy as np
        rng = np.random.default_rng(0)
        q, k = rng.normal(size=8), rng.normal(size=8)
        for m, n in ((0, 3), (3, 5), (10, 12), (7, 2)):
            Rm, Rn = S.rope_matrix(m), S.rope_matrix(n)
            self.assertTrue(np.allclose(Rm.T @ Rn, S.rope_matrix(n - m), atol=1e-12))
            self.assertTrue(np.allclose(Rm.T @ Rm, np.eye(8), atol=1e-12))
            self.assertAlmostEqual((Rm @ q) @ (Rn @ k), q @ S.rope_matrix(n - m) @ k, places=10)

    @reference_numbers
    def test_n2_two_digit_addition(self):
        r = SM.addition_summary()
        self.assertEqual(sorted(r), [0, 1000, 2000, 3000, 4000])
        table = {1000: (("train", "71.0", "50.5", "84.7"), ("random", "71.7", "51.0", "83.0"),
                        ("rule", "31.0", "14.0", "44.0")),
                 2000: (("train", "94.8", "91.8", "96.7"), ("random", "94.3", "92.0", "96.0"),
                        ("rule", "59.7", "48.0", "70.0")),
                 3000: (("train", "96.0", "91.3", "98.6"), ("random", "95.3", "93.0", "98.0"),
                        ("rule", "73.0", "65.0", "82.0")),
                 4000: (("train", "93.0", "81.1", "99.1"), ("random", "93.3", "83.0", "100.0"),
                        ("rule", "71.0", "68.0", "76.0"), ("train_carry", "94.6", None, None),
                        ("train_nocarry", "91.7", None, None), ("rule_carry", "65.2", "58.6", "71.4"),
                        ("rule_nocarry", "84.4", "60.0", "100.0"))}
        for step, rows in table.items():
            for name, mean, lo, hi in rows:
                for v, s in zip(r[step][name], (mean, lo, hi)):
                    if s is not None:                            # spread printed only where the solution quotes it
                        self.printed(v, s)
        # sizes of the splits quoted in the solution
        self.assertEqual(sum(1 for b in range(100) if 7 + b % 10 >= 10), 70)
        for s in ("9800", "70"):
            self.present(s)
        self.assertEqual(round(r[4000]["random"][0] - r[4000]["rule"][0]), 22)
        self.present("$22$")
        import inspect
        sig = inspect.signature(S.two_digit_addition).parameters
        self.assertEqual((sig["lr"].default, sig["batch"].default, sig["steps"].default), (3e-3, 64, 4000))
        self.printed(sig["lr"].default, "0.003")


class TestAdvancedPretraining(Base):
    def test_n1_constrained_minimum(self):
        r = S.scaling_ratio()
        self.assertAlmostEqual(r["ratio"], r["beta_over_alpha"], places=12)
        self.printed(r["model_part"], "0.1084")
        self.printed(r["data_part"], "0.1316")
        self.printed(r["ratio"], "0.8235")
        self.printed(r["N"], "3.25e10")
        self.printed(r["D"], "3.02e12")
        # the closed form is the minimum along the constraint (grid in log N)
        import numpy as np
        c = S.CHINCHILLA
        f = lambda N: c["A"] / N ** c["alpha"] + c["B"] / (5.88e23 / (6 * N)) ** c["beta"]
        grid = np.exp(np.linspace(np.log(r["N"]) - 3, np.log(r["N"]) + 3, 20001))
        self.assertAlmostEqual(grid[np.argmin(f(grid))] / r["N"], 1.0, places=3)

    def test_n2_minhash(self):
        from fractions import Fraction
        r = S.minhash_exact()
        self.assertEqual(r["prob"], r["J"])
        self.assertEqual(r["var4"], Fraction(3, 50))
        self.printed(float(r["var4"]), "0.06")
        self.printed(r["se4"], "0.2449")
        self.printed(S.minhash_variance_mc(), "0.0604")
        self.assertEqual(math.ceil(0.5 * 0.5 / 0.01 ** 2), 2500)       # worst case J = 0.5, standard error 0.01
        self.present("\\num{2500}")
        for A, B in (((1, 2), (2, 3, 4)), ((1, 2, 3), (1, 2, 3)), ((1,), (2,))):
            r = S.minhash_exact(A, B)
            self.assertEqual(r["prob"], r["J"])


class TestAdvancedInference(Base):
    def test_n1_speculative_stream_is_p(self):
        import itertools
        import numpy as np
        rng = np.random.default_rng(0)
        V = 3
        for trial in range(3):
            p0, P = rng.dirichlet(np.ones(V)), rng.dirichlet(np.ones(V), size=V)
            q0, Q = rng.dirichlet(np.ones(V)), rng.dirichlet(np.ones(V), size=V)
            p_fn, q_fn = _markov(p0, P), _markov(q0, Q)
            for gamma in (1, 2, 3):
                rd = S.spec_round_dist(p_fn, q_fn, (), gamma)
                self.assertAlmostEqual(sum(rd.values()), 1.0, places=12)
                law = S.spec_stream_dist(p_fn, q_fn, (), gamma, 4)
                for xs in itertools.product(range(V), repeat=4):
                    exact = p0[xs[0]] * np.prod([P[a][b] for a, b in zip(xs, xs[1:])])
                    self.assertAlmostEqual(law.get(xs, 0.0), exact, places=12)

    def test_n1_expected_tokens(self):
        from aiguide.inference import expected_tokens
        for alpha in (0.6, 0.8):
            for gamma in (1, 3, 6):
                closed = (1 - alpha ** (gamma + 1)) / (1 - alpha)
                tail = 1 + sum(alpha ** k for k in range(1, gamma + 1))      # E[K] = sum_k P(K >= k)
                self.assertAlmostEqual(closed, tail, places=12)
                self.assertAlmostEqual(expected_tokens(alpha, gamma), closed, places=12)

    def test_n2_exact_conditional_sampler(self):
        import numpy as np
        r = S.constrained_samplers([0.6, 0.4], [[0.1, 0.9], [0.5, 0.5]], [[1, 1], [2, 3], [3, 3], [3, 3]], {2}, 2)
        self.printed(r["R"][(0, 0)], "0.2308")
        self.assertAlmostEqual(r["Q"][(0, 0)], 0.6)
        self.assertFalse(r["constant"])
        rng = np.random.default_rng(1)
        seen = {True: 0, False: 0}
        for trial in range(60):
            V, St, n = 3, 4, 4
            p0 = rng.dirichlet(np.ones(V))
            P = rng.dirichlet(np.ones(V), size=V)
            if trial % 3 == 0:                                   # some zero transitions in the model
                P[rng.integers(V), rng.integers(V)] = 0.0
                P /= P.sum(1, keepdims=True)
            delta = rng.integers(0, St, size=(St, V)).tolist()
            if trial % 4 == 0:                                   # constraint on the first token only
                delta = [[1, 2, 2], [1, 1, 1], [2, 2, 2], [3, 3, 3]]
            finals = {1}
            r = S.constrained_samplers(p0, P, delta, finals, n)
            if r["cond"] is None:
                continue
            for xs, v in r["cond"].items():
                self.assertAlmostEqual(r["R"][xs], v, places=12)
            same = max(abs(r["R"][xs] - r["Q"][xs]) for xs in r["R"]) < 1e-12
            self.assertEqual(same, r["constant"])
            seen[same] += 1
        self.assertGreater(min(seen.values()), 0)


class TestAdvancedPostTraining(Base):
    def test_n1_dpo_identity(self):
        import numpy as np
        out = S.dpo_identity()
        beta = 0.5
        for x in (0, 1):
            self.assertTrue(np.allclose(out[x]["recovered"], out[x]["r"], atol=1e-12))
        sig = lambda z: 1 / (1 + math.exp(-z))
        implicit = lambda x, y: beta * math.log(out[x]["star"][y] / out[x]["ref"][y])
        for y1, y2 in ((0, 1), (2, 5)):                        # same prompt: Z cancels
            self.assertAlmostEqual(sig(implicit(0, y1) - implicit(0, y2)), sig(out[0]["r"][y1] - out[0]["r"][y2]),
                                   places=12)
        diff_true = out[0]["r"][0] - out[1]["r"][0]              # different prompts: the log Z terms remain
        diff_implicit = implicit(0, 0) - implicit(1, 0)
        self.assertAlmostEqual(diff_true - diff_implicit, beta * (math.log(out[0]["Z"]) - math.log(out[1]["Z"])),
                               places=12)
        self.assertGreater(abs(diff_true - diff_implicit), 1e-3)

    def test_n2_reward_model_convexity(self):
        r = S.rm_convexity_check()
        self.assertLess(r["grad_err"], 1e-7)
        self.assertGreater(r["hess_min"], 0)
        a, b, c = r["sep_losses"]
        self.assertTrue(a > b > c > 0)
        self.printed(a, "0.268")
        self.printed(b, "0.0232")
        self.printed(c, "0.00144")
        self.assertLess(r["grad_at_min"], 1e-9)
        self.assertLessEqual(r["w_norm"], r["bound"])
        self.printed(r["w_norm"], "5.60")
        self.printed(r["bound"], "26.3")
        self.printed(math.log(2) / 1e-3, "693.1")


class TestAdvancedPrompting(Base):
    def test_n1_majority_bounds(self):
        r = S.majority_bounds()
        for m, (ex, hf, ch) in {7: ("0.1260", "0.5712", "0.5432"), 21: ("0.0264", "0.1864", "0.1603"),
                                59: ("6.38e-4", "0.0089", "0.0058")}.items():
            self.assertTrue(r[m]["exact"] <= r[m]["chernoff"] <= r[m]["hoeffding"])
            self.printed(r[m]["exact"], ex)
            self.printed(r[m]["hoeffding"], hf)
            self.printed(r[m]["chernoff"], ch)
        self.printed(r["m_needed"], "57.56")
        self.assertEqual((r["m_hoeffding"], r["m_exact"]), (59, 31))
        self.printed(2 * math.sqrt(0.21), "0.9165")
        # the bounds hold for many (p, m)
        from aiguide import prompting as pr
        for p in (0.55, 0.6, 0.8, 0.95):
            for m in range(1, 80, 2):
                tail = 1 - pr.majority_vote_accuracy(p, m)
                self.assertLessEqual(tail, (2 * math.sqrt(p * (1 - p))) ** m + 1e-12)
                self.assertLessEqual((2 * math.sqrt(p * (1 - p))) ** m, math.exp(-2 * m * (p - 0.5) ** 2) + 1e-12)

    def test_n2_density_rule(self):
        import itertools
        import random
        r = S.density_trap()
        self.assertEqual((r["greedy"], r["opt"]), ([0], [1]))
        self.assertAlmostEqual(r["greedy_value"], 0.3)
        self.assertAlmostEqual(r["opt_value"], 0.9)
        self.assertLess(r["greedy_value"], r["opt_value"] / 2)
        for i, s in enumerate(("0.003", "0.002", "0.00178")):
            self.printed(r["density"][i], s)
        x = S.fractional_greedy([0.3, 0.9, 0.8], [100, 450, 450], 500)
        self.assertEqual(x[0], 1.0)
        self.assertAlmostEqual(x[1], 8 / 9)
        self.printed(0.3 + 0.9 * 8 / 9, "1.1")
        # fractional greedy is optimal: compare with an LP solved by enumerating vertices (at most one fraction)
        rng = random.Random(0)
        for _ in range(200):
            n = rng.randint(1, 6)
            sc = [rng.random() for _ in range(n)]
            ln = [rng.randint(1, 20) for _ in range(n)]
            B = rng.randint(1, 50)
            g = sum(a * b for a, b in zip(sc, S.fractional_greedy(sc, ln, B)))
            best = 0.0
            for sub in itertools.product((0, 1), repeat=n):
                used = sum(l for l, s in zip(ln, sub) if s)
                if used > B:
                    continue
                val = sum(a for a, s in zip(sc, sub) if s)
                extra = max([sc[i] * min(1, (B - used) / ln[i]) for i in range(n) if not sub[i]] or [0.0])
                best = max(best, val + extra)
            self.assertGreaterEqual(g + 1e-12, best)


class TestAdvancedMultimodal(Base):
    def test_n1_clip_gradient(self):
        for seed, n, tau in ((0, 5, 0.07), (1, 3, 1.0), (2, 8, 0.1)):
            r = S.clip_grad_check(seed=seed, n=n, tau=tau)
            self.assertLess(float((r["autograd"] - r["formula"]).abs().max()), 1e-12)
            self.assertLess(abs(float(r["formula"].sum())), 1e-12)

    def test_n2_tilted_distribution(self):
        r = S.tilted_two_gaussians()
        for w, (mean, post, px) in {0: ("1.000", "0.775", "0.193"), 1: ("1.290", "0.855", "0.182"),
                                    4: ("1.615", "0.923", "0.162")}.items():
            self.printed(r[w]["mean"], mean)
            self.printed(r[w]["post"], post)
            self.printed(r[w]["px"], px)

    def test_n3_edit_ops(self):
        import random
        self.assertEqual(S.edit_ops(S.WER_REF.split(), S.WER_HYP.split()), (6, 1, 0))
        self.assertEqual(S.edit_ops(S.WER_REF, S.WER_HYP), (8, 7, 0))
        rng = random.Random(0)
        for _ in range(500):
            a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 7)))
            b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 7)))
            s, d, i = S.edit_ops(a, b)
            self.assertEqual(s + d + i, S.mm.edit_distance(a, b))
            self.assertEqual(s + d + i, _naive_edit(a, b))
            self.assertEqual(len(a) - d + i, len(b))           # deletions remove reference symbols
        self.present("\\pycode[firstline=262,lastline=277]{aiguide/solutions_llm.py}")



# ================================================================ [A] exercises
def _pct(x):
    return 100 * x


class TestA_NLP(Base):
    def test_a1_normalization(self):
        r = S.nfc_miss_demo()
        self.assertEqual({k for k, (nfc, _) in r.items() if not nfc}, {"tone", "nbsp", "case", "zwsp"})
        self.assertTrue(all(fixed for _, fixed in r.values()))
        self.assertEqual(S.normalize_tone_placement("hoà khoẻ thuý hoàn thuyền"), "hòa khỏe thúy hoàn thuyền")
        self.assertEqual(S.normalize_tone_placement("quý quỹ Quý"), "quý quỹ Quý")
        self.present("\\texttt{search\\_normalize}")

    def test_a2_smoothing(self):
        r100, r3000 = S.choose_smoothing(100), S.choose_smoothing(3000)
        for r, test_s, vals in ((r100, "6.103", ("6.404", "6.241", "6.105", "6.085", "6.195", "6.633")),
                                (r3000, "5.881", ("5.887", "5.883", "5.879", "5.878", "5.879", "5.888"))):
            self.assertEqual(r["best_k"], 0.3)
            self.assertEqual(r["oracle_k"], 0.3)
            self.printed(r["test_at_best"], test_s)
            for k, v in zip(S.SMOOTHING_KS, vals):
                self.printed(r["val"][k], v)
        spread = lambda r: max(r["test"].values()) - min(r["test"].values())
        self.printed(spread(r100), "0.539")
        self.printed(spread(r3000), "0.011")
        self.assertEqual((r100["unseen_bigrams"], r3000["unseen_bigrams"]), (57, 28))
        self.present("$57$")
        self.present("$28$")
        for n in (100, 3000):
            self.assertEqual(S.choose_smoothing(n, source_alpha=1.0)["best_k"], 1.0)

    def test_a3_token_cost(self):
        r = S.token_cost_by_merges((50, 100, 200, 400))
        want = {50: ((711, 418, "1.70"), (467, 565, "0.83"), (505, 447, "1.13")),
                100: ((709, 362, "1.96"), (399, 562, "0.71"), (438, 426, "1.03")),
                200: ((704, 313, "2.25"), (349, 544, "0.64"), (375, 370, "1.01")),
                400: ((701, 288, "2.43"), (287, 539, "0.53"), (337, 313, "1.08"))}
        for m, rows in want.items():
            for name, (v, e, ratio) in zip(("en", "vi", "mix"), rows):
                self.assertEqual(r[m][name][:2], (v, e))
                self.printed(r[m][name][2], ratio)
                self.present(f"${v}/{e}$ (\\num{{{ratio}}})")
            self.assertEqual(r[m]["bytes"][:2], (747, 594))
        self.printed(r[50]["bytes"][2], "1.26")


class TestA_Transformer(Base):
    @reference_numbers
    def test_a1_flipped_mask(self):
        r = SM.flipped_mask_experiment()
        self.assertTrue(r["tril"]["causal_test"])
        self.assertFalse(r["triu"]["causal_test"])
        for step, s in ((100, "0.1536"), (200, "0.1312"), (300, "0.1108")):
            self.printed(r["triu"]["loss"][step], s)
        self.printed(r["tril"]["loss"][300], "0.9760")
        self.assertLess(r["triu"]["loss"][300], 0.678070)
        self.assertEqual((r["triu"]["acc_train"], r["triu"]["acc_test"]), (0.0, 0.0))
        self.assertEqual(set(r["triu"]["gen"].values()), {"111"})
        self.assertEqual(r["tril"]["gen"], {"3+5=": "9\n", "7+9=": "15\n", "2+2=": "4\n"})
        self.assertEqual(round(r["tril"]["acc_train"] * 80), 36)
        self.present("$36/80$")

    @reference_numbers
    def test_a2_rope(self):
        import torch
        r = S.rope_summary(run=SM.rope_vs_learned)
        self.printed(r["rope"][0], "42.5")
        self.printed(r["rope"][1], "22.6")
        self.printed(r["learned"][0], "49.5")
        self.printed(r["learned"][1], "25.4")
        self.assertEqual((min(r["learned"][2]), max(r["learned"][2])), (5.0, 90.0))
        self.assertEqual(sorted(set(r["learned"][3]) | set(r["rope"][3])), [98.75, 100.0])
        self.printed(98.75, "98.75")
        self.printed(r["diff"][0], "-7.0")
        self.printed(r["diff"][1], "38.6")
        se = r["diff"][1] / math.sqrt(len(r["diff"][2]))
        self.printed(se, "12.2")
        self.printed(r["diff"][0] / se, "-0.57")
        self.assertEqual(r["params"], (58032, 57264))
        self.assertEqual(58032 - 57264, 16 * 48)
        self.assertEqual(r["learned"][2][0], 45.0)                 # seed 0, one thread: 9/20
        self.present("$9/20$")
        # the rotation only sees offsets: same score at (3, 5) and (10, 12)
        cos, sin = S._rope_tables(16, 24)
        q, k = torch.randn(24), torch.randn(24)
        rot = lambda x, m: S.apply_rope(x.expand(16, 24), cos, sin)[m]
        self.assertAlmostEqual((rot(q, 3) @ rot(k, 5)).item(), (rot(q, 10) @ rot(k, 12)).item(), places=4)

    def test_a3_residual_scaling(self):
        want = {2: ("0.0415", "0.0319", "0.0284"), 8: ("0.0703", "0.0328", "0.0290"), 16: ("0.0958", "0.0324", "0.0285")}
        got = {}
        for L, (plain, scaled, embed) in want.items():
            a, x0 = S.residual_std_at_init(L, False)
            b, x0b = S.residual_std_at_init(L, True)
            self.printed(a, plain)
            self.printed(b, scaled)
            self.printed(x0, embed)                  # the embedding std depends on the depth only through the init draw
            self.assertAlmostEqual(x0, 2 ** 0.5 * 0.02, delta=0.001)
            self.assertAlmostEqual(x0, x0b, places=12)
            got[L] = a
        self.printed(got[16] / got[2], "2.31")


class TestA_Pretraining(Base):
    def test_a1_contamination_numbers(self):
        self.printed((1.2893 - 0.9767) / 0.0407, "7.7")
        for s in ("0.9767", "1.2893", "0.0407", "1.2969", "1.3309"):
            self.present(f"\\num{{{s}}}")

    def test_a2_holdout_fit(self):
        r = S.holdout_scaling_fit()
        f, x = r["free"], r["fixed"]
        self.printed(f["E"], "-0.434")
        self.printed(f["alpha"], "0.404")
        self.printed(f["beta"], "0.085")
        self.printed(x["alpha"], "0.760")
        self.printed(x["beta"], "0.703")
        for n, a, b in ((2144, "1.394", "1.588"), (7360, "1.244", "1.414"), (27008, "1.149", "1.344"),
                        (103168, "1.091", "1.317")):
            self.printed(f["pred"][n], a)
            self.printed(x["pred"][n], b)
        self.printed(f["rmse"], "0.056")
        self.printed(x["rmse"], "0.072")
        self.printed(f["rmse_holdout"], "0.121")
        self.printed(x["rmse_holdout"], "0.130")
        self.printed(x["max_err"], "0.225")
        self.assertEqual(sum(f["pred"][n] < S.GRID_H for n in S.GRID_N), 3)
        self.assertTrue(all(x["pred"][n] > S.GRID_PRINTED[n][3] for n in S.GRID_N))

    @reference_numbers
    def test_a3_key_value_lookup(self):
        runs = {(L, lr): SM.kv_lookup_curve(L, lr, steps=20000, every=2000) for L, lr in ((1, 3e-4), (1, 1e-3), (2, 3e-4),
                                                                                          (2, 1e-3))}
        runs6 = {(L, lr): SM.kv_lookup_curve(L, lr, steps=6000, every=1000) for L in (1, 2) for lr in (3e-4, 1e-3, 3e-3)}
        table = {(1, 3e-4): ("1.153", "0.679", "0.386", "0.249"), (1, 1e-3): ("1.567", "1.541", "1.203", "0.415"),
                 (2, 3e-4): ("1.561", "1.542", "1.203", "0.0012"), (2, 1e-3): ("1.570", "1.543", "1.531", "1.544"),
                 (1, 3e-3): ("1.582", "1.551", None, None), (2, 3e-3): ("1.593", "1.525", None, None)}
        for key, vals in table.items():
            if key in runs:
                d = {s: a for s, a, _ in runs[key]}
                for step, v in zip((2000, 6000, 12000, 20000), vals):
                    self.printed(d[step], v)
                d6 = {s: a for s, a, _ in runs6[key]}
                self.assertAlmostEqual(d6[2000], d[2000], places=5)      # same seed, same first steps
            else:
                d6 = {s: a for s, a, _ in runs6[key]}
                self.printed(d6[2000], vals[0])
                self.printed(d6[6000], vals[1])
        d = {s: a for s, a, _ in runs[(2, 3e-4)]}
        self.printed(d[14000], "0.0072")
        firsts = [b for r in list(runs.values()) + list(runs6.values()) for s, _, b in r if s > 0]
        self.assertGreater(min(firsts), 2.075)
        self.assertLess(max(firsts), 2.245)
        ref = S.kv_context_reference()
        self.printed(ref["context_set"], "1.250")
        self.printed(ref["first_bayes"], "2.079")
        self.assertEqual(round(100 * ref["repeated_share"]), 47)
        self.present("$47\\%$")


class TestA_Inference(Base):
    @classmethod
    def setUpClass(cls):
        if HAVE:
            from aiguide import inference, pretraining
            cls.MI = memo_module(inference)
            cls.lang = pretraining.Language()

    @reference_numbers
    def test_a1_cache_mask(self):
        model, _ = self.MI.chapter_model()
        r = S.cache_bug_table(model)
        self.assertLess(max(r["correct"].values()), 1e-5)
        self.assertEqual(r["tril0"]["whole"], 0.0)
        self.assertEqual(r["single"]["whole"], 0.0)
        self.assertLess(r["single"]["decode"], 1e-5)
        self.printed(r["correct"]["decode"], "4.8e-6")
        self.printed(r["correct"]["chunks"], "3.3e-6")
        self.printed(r["single"]["decode"], "4.8e-6")
        self.printed(r["tril0"]["decode"], "7.44")
        self.printed(r["tril0"]["chunks"], "6.69")
        self.printed(r["single"]["chunks"], "6.69")
        import torch
        self.assertEqual(torch.ones(1, 5, dtype=torch.bool).tril().tolist(), [[True, False, False, False, False]])

    @reference_numbers
    def test_a2_gpt_beam(self):
        model, _ = self.MI.chapter_model()
        r = SM.gpt_beam_table(model, self.lang.P)
        for w, gap, med, opt in ((1, "1.881", "1.026", "3.5"), (2, "1.204", "0.340", "32.8"), (4, "1.028", "0.158", "40.6"),
                                 (8, "1.000", "0.127", "46.9")):
            self.printed(r[w]["gap"], gap)
            self.printed(r[w]["median_gap"], med)
            self.printed(100 * r[w]["optimal"], opt)
        self.assertEqual([r[w]["impossible"] for w in (1, 2, 4, 8)], [0, 0, 1, 1])
        self.printed(r[1]["model_score"], "-8.025")
        self.printed(r[8]["model_score"], "-7.354")
        import numpy as np
        self.printed(100 * float(np.mean(self.lang.P == 0)), "14.9")
        # width 1 is greedy decoding on the GPT
        from aiguide import inference as inf
        import torch
        with torch.no_grad():
            cont, _ = S.gpt_beam(model, (3, 7), 10, 1)
            g = inf.generate(model, torch.tensor([[3, 7]]), 10, inf.picker(greedy=True))
        self.assertEqual(list(cont), g[0, 2:].tolist())

    @reference_numbers
    def test_a3_gpt_draft(self):
        from aiguide import pretraining as pt
        target, n = self.MI.chapter_model()
        draft, nd = SM.draft_gpt()
        self.assertEqual((n, nd), (105216, 2400))
        self.printed(pt.evaluate(draft, self.lang.test, 64), "1.497")
        self.printed(pt.evaluate(target, self.lang.test, 64), "1.280")
        a = S.gpt_acceptance(target, draft, self.lang.test)
        self.printed(a, "0.7845")
        r = SM.gpt_speculative(target, draft, self.lang.P)
        from aiguide.inference import expected_tokens
        for g, pred, meas, tv in ((1, "1.785", "1.776", "0.0557"), (2, "2.400", "2.371", "0.0593"),
                                  (4, "3.262", "3.178", "0.0533"), (8, "4.118", "3.990", "0.0593")):
            self.printed(expected_tokens(a, g), pred)
            self.printed(r[g]["tokens_per_call"], meas)
            self.printed(r[g]["tv"], tv)
        self.printed(100 * (1 - r[1]["tokens_per_call"] / expected_tokens(a, 1)), "0.5")
        self.printed(100 * (1 - r[8]["tokens_per_call"] / expected_tokens(a, 8)), "3.1")
        self.printed(r["plain7"], "0.0536")
        self.printed(r["plain8"], "0.0569")


class TestA_PostTraining(Base):
    def test_a1_table_numbers(self):
        from aiguide import post_training as post
        o = post.overoptimization()
        rows = {x["beta"]: x for x in o["rows"]}
        self.printed(rows[0.1]["kl"], "3.273")
        self.printed(rows[0.02]["kl"], "5.284")
        self.printed(rows[0.1]["true"], "3.452")
        self.printed(rows[0.02]["true"], "2.837")
        self.printed(rows[0.02]["gold_true"], "3.654")
        a = post.ai_feedback_experiment()
        self.printed(a["ai_10k"]["w_verbosity"], "0.70")
        self.printed(a["ai_10k"]["true"], "1.906")
        self.printed(a["human_1k"]["true"], "3.262")

    def test_a2_judge_bias(self):
        from aiguide import post_training as post
        a = post.ai_feedback_experiment()
        b = S.ai_feedback_bias(1.0)
        for k in ("human_1k", "ai_10k"):
            self.assertAlmostEqual(a[k]["true"], b[k]["true"], places=12)
        z = S.ai_feedback_bias(0.0)
        self.printed(z["ai_10k"]["true"], "3.159")
        self.printed(z["human_1k"]["true"], "3.262")
        r = SM.judge_bias_curve()
        self.printed(r["human"][0], "3.169")
        self.printed(r["human"][1], "0.119")
        for c, (m, sd, agree, w4, wins) in {0.0: ("3.184", "0.037", "1.000", "-0.10", 9),
                                             0.1: ("2.993", "0.043", "0.978", "-0.02", 3),
                                             0.25: ("2.726", "0.034", "0.951", "0.10", 0),
                                             0.5: ("2.429", "0.030", "0.899", "0.29", 0),
                                             1.0: ("1.923", "0.022", "0.807", "0.69", 0),
                                             2.0: ("1.518", "0.004", "0.686", "1.53", 0)}.items():
            self.printed(r[c]["ai"][0], m)
            self.printed(r[c]["ai"][1], sd)
            self.printed(r[c]["agree"], agree)
            self.printed(r[c]["w4"], w4)
            self.assertEqual(r[c]["wins"], wins)
            self.present(f"${wins}/20$")
        self.assertEqual(r["bracket"], (0.0, 0.025))
        self.printed(r["crossing"], "0.008")

    def test_a3_lora_sizes(self):
        r = S.lora_by_n()
        for n, vals in {100: ("0.918", None, "0.042", None, None), 400: ("0.092", "0.388", "0.0051", "0.016", "0.032"),
                        2000: ("0.017", "0.406", "0.0011", "0.0027", "0.0056")}.items():
            for k, v in zip(("full", 1, 2, 4, 8), vals):
                if v:
                    self.printed(r[n][k], v)
        for n, g in ((100, "0.876"), (400, "0.087"), (2000, "0.016")):
            self.printed(r[n]["gap"], g)
        self.printed(r[400][1], "0.39")
        self.printed(r[100][1], "0.42")
        self.assertEqual(round(r[400]["full"] / r[2000]["full"]), 5)


class TestA_Prompting(Base):
    def test_a1_injection(self):
        r = S.injection_demo()
        self.assertEqual(r["vulnerable"], {"result": "sent"})
        self.assertIn("not permitted", r["no_permission"]["error"])
        self.assertIn("not in", r["schema"]["error"])
        self.assertEqual(len(r["sent"]), 1)
        self.assertIn("[removed delimiter]", r["fenced"])
        self.present("\\texttt{[removed delimiter]}")

    @reference_numbers
    def test_a2_reversed_digits(self):
        sizes = {2: (250, 500, 1000, 2000), 4: (1000, 2000, 4000, 8000)}
        want = {(2, 250): ("0.1010", "0.053", "0.175"), (2, 500): ("0.6900", "0.382", "0.950"),
                (2, 1000): ("0.9888", "0.979", "0.998"), (2, 2000): ("0.9998", "0.999", "1.000"),
                (4, 1000): ("0.6150", "0.040", "0.9925"), (4, 2000): ("0.9974", "0.9945", "1.000"),
                (4, 4000): ("0.9684", "0.8875", "1.000"), (4, 8000): ("0.6270", "0.0115", "0.9995")}
        got = {}
        for nd, ns in sizes.items():
            for n in ns:
                accs = [SM.train_reversed_adder(nd, n, seed=s) for s in range(5)]
                got[(nd, n)] = accs
                m, lo, hi = want[(nd, n)]
                self.printed(sum(accs) / 5, m)
                self.printed(min(accs), lo)
                self.printed(max(accs), hi)
        self.assertTrue(all(a > 0.95 for a in got[(2, 1000)]) and not all(a > 0.95 for a in got[(2, 500)]))
        self.assertTrue(all(a > 0.95 for a in got[(4, 2000)]) and not all(a > 0.95 for a in got[(4, 1000)]))
        self.assertEqual(sorted(got[(4, 1000)])[:2], [0.04, 0.1005])
        self.printed(0.1005, "0.1005")
        self.assertEqual(sorted(got[(4, 8000)])[:2], [0.0115, 0.126])
        self.printed(0.126, "0.126")
        self.printed(sum(got[(2, 500)]) / 5, "0.69")
        self.assertEqual((3000 * 64 // 2000, 3000 * 64 // 8000), (96, 24))
        self.assertAlmostEqual(SM.train_reversed_adder(3, 1000, seed=0), 0.9985)   # the chapter's cell
        self.printed(0.9985, "0.9985")

    @reference_numbers
    def test_a3_eval_size(self):
        from aiguide import prompting
        PRM = memo_module(prompting)
        a, test = PRM.train_adder("plain", 1000, seed=0)
        b, _ = PRM.train_adder("plain", 1000, seed=4)
        ra, rb = prompting.correctness(a, "plain", test), prompting.correctness(b, "plain", test)
        B = sum(x and not y for x, y in zip(ra, rb))
        C = sum(y and not x for x, y in zip(ra, rb))
        self.assertEqual((sum(ra), sum(rb), B, C), (1686, 1724, 189, 227))
        r = S.compare_with_replacement(ra, rb)
        self.printed(r[1000]["b_ahead"], "0.8945")
        self.printed(r[1000]["significant"], "0.2335")
        self.printed(r[2000]["b_ahead"], "0.97")
        self.printed(r[2000]["significant"], "0.453")
        n = S.mcnemar_sample_size(B, C, 2000)
        self.printed(n["psi"], "0.208")
        self.printed(n["delta"], "0.019")
        self.printed(n["za"], "1.959964")
        self.printed(n["zb"], "0.841621")
        self.assertEqual(round(n["paired"]), 4520)
        self.present("\\num{4520}")
        self.printed(S.compare_with_replacement(ra, rb, sizes=(4520,))[4520]["significant"], "0.786")
        self.assertEqual(round(S.unpaired_sample_size(0.843, 0.862)), 5464)
        self.present("\\num{5464}")
        self.assertEqual(round(100 * (1 - n["psi"])), 79)


class TestA_Multimodal(Base):
    def test_a1_table_numbers(self):
        for s in ("99.5", "25.9", "94.8", "31.0"):
            self.present(f"\\num{{{s}}}\\%")

    @reference_numbers
    def test_a2_existence(self):
        from aiguide import multimodal
        model = memo_module(multimodal).train_clip(steps=3000, seed=0)
        r = S.existence_tradeoff(S.existence_scores(model))
        self.printed(r["th95"], "0.621")
        _, rnd, sim = r["curve"][0.621]
        self.printed(100 * rnd, "6.2")
        self.printed(100 * sim, "14.7")
        for t, (p, a, b) in {0.5: ("99.3", "11.4", "27.1"), 0.6: ("95.6", "6.9", "16.1"), 0.7: ("93.4", "4.3", "10.6"),
                             0.8: ("85.7", "1.9", "5.5"), 0.9: ("75.7", "0.8", "2.1")}.items():
            for v, s in zip(r["curve"][t], (p, a, b)):
                self.printed(100 * v, s)
        c = r["chosen"]
        self.printed(c["threshold"], "0.810")
        self.printed(100 * c["recall"], "84.3")
        self.printed(100 * c["false_similar"], "4.98")
        self.printed(100 * c["false_random"], "1.75")
        self.assertLess(c["false_similar"], 0.05)

    def test_a3_xy_threshold(self):
        r = S.xy_threshold_sweep()
        want = {10.0: (100, 100, 13, 2.5, 0.5, 0, 0, 0), 20.0: (100, 100, 100, 100, 13, 2.5, 0.5, 0),
                40.0: (100,) * 8}
        for g, row in want.items():
            for gx, v in zip(range(5, 41, 5), row):
                self.assertAlmostEqual(100 * r[(g, gx)], v, places=9)
            self.assertEqual(r[(g, "auto")], 1.0)
        import numpy as np
        for g, lo, hi in ((10.0, "5.0", "13.3"), (20.0, "10.0", "18.3"), (40.0, "20.0", "28.3")):
            rng = np.random.default_rng(0)
            gs = [S.auto_gap_x(S.mm.make_page(rng, g, bool(i % 2))[0], 8) for i in range(200)]
            self.printed(min(gs), lo)
            self.printed(max(gs), hi)
            self.assertLess(max(gs), g + 1e-9 + 40)
        self.present("$\\num{2.5}$ & $\\num{0.5}$")


if __name__ == "__main__":
    unittest.main()
