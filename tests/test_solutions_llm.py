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


if __name__ == "__main__":
    unittest.main()
