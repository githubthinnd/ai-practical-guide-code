"""Reference solution of P04, milestones 0-3 (Appendix F): every number printed in book/appendices/project-solutions/p04,
except wall-clock times (training seconds, generation time), which depend on the machine: for those only relations are
asserted. The corpus is the book's own Vietnamese prose read from git at aiguide.project_p04.COMMIT, so the test needs git
and the repository history. About 4 minutes on one CPU thread without the code/.memo cache."""
import math
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

EXCLUSIVE = True                        # measures wall-clock generation time: run alone

DEPENDS = ["book/appendices/project-solutions/p04/vi.tex", "book/appendices/project-solutions/p04/en.tex"]

try:
    import numpy as np  # noqa: F401
    import torch  # noqa: F401
    from aiguide import project_p04 as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw, skip=("cache_timing",))
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

ROOT = Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]
H1, H2, H3, H4 = 0.051, 0.0051, 0.00051, 0.000051


def printed(test, *strings):
    for s in strings:
        for t in TEXTS:
            test.assertIn(s, t, msg=s)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestMilestone0(unittest.TestCase):
    def test_tone_unification(self):
        self.assertEqual(P_raw.unify_tone("hoà"), "hòa")
        self.assertEqual(P_raw.unify_tone("thuỷ"), "thủy")
        self.assertEqual(P_raw.unify_tone("khoẻ"), "khỏe")
        self.assertEqual(P_raw.unify_tone("quý"), "quý")
        self.assertEqual(P_raw.unify_tone("toàn"), "toàn")

    def test_bpe_round_trip_on_odd_text(self):
        tok = P_raw.Tokenizer(P_raw.train_bpe(["Tiếng Việt có dấu, số 2026 và ký tự_lạ!  hai  dấu cách\n"] * 3, 40))
        s = "Chữ mới chưa gặp: ỹ, ặ, 中文, tab\tvà xuống dòng\n  "
        self.assertEqual(tok.decode(tok.encode(s)), s)

    def test_corpus_and_tokenizers(self):
        r = P.tokenizer_experiment()
        n = r["norm"]
        self.assertEqual((r["n_docs"], r["chars"], n["nfc_changed"], n["tone_changed"], n["old_style_words"],
                          n["new_style_words"]), (2445, 879903, 0, 1, 690, 1))
        self.assertEqual(r["n_split"], {"train": 1957, "val": 244, "test": 244})
        self.assertEqual((r["n_sentences"], r["test_bytes"]), (859, 117320))
        printed(self, r"$\num{2445}$", r"$\num{879903}$", r"$\num{1957}$", "$690$", "$859$", r"$\num{117320}$")
        rows = {512: ("50.7", "2.67", "3.73", "344405", "65536", "13.7"),
                1024: ("35.0", "3.88", "1.09", "236035", "131072", "24.1"),
                2048: ("29.1", "4.68", "0.10", "195197", "262144", "38.8")}
        for V, w in rows.items():
            x = r[V]
            self.assertTrue(x["roundtrip"])
            got = (f"{x['tokens_per_sentence']:.1f}", f"{x['bytes_per_token']:.2f}", f"{100 * x['mid_char']:.2f}",
                   str(x["train_tokens"]), str(x["embedding"]), f"{100 * x['embedding_share']:.1f}")
            self.assertEqual(got, w)
            printed(self, rf"\num{{{w[0]}}} & \num{{{w[1]}}} & $\num{{{w[2]}}}\%$ & \num{{{w[3]}}} & \num{{{w[4]}}} & "
                          rf"$\num{{{w[5]}}}\%$")
        shorter = lambda a, b: 100 * (1 - r[b]["tokens_per_sentence"] / r[a]["tokens_per_sentence"])
        self.assertAlmostEqual(shorter(512, 1024), 30.9, delta=H1)
        self.assertAlmostEqual(shorter(1024, 2048), 16.9, delta=H1)
        printed(self, r"$\num{30.9}\%$", r"$\num{16.9}\%$")
        attention_drop = 100 * (1 - (r[1024]["tokens_per_sentence"] / r[512]["tokens_per_sentence"]) ** 2)
        self.assertAlmostEqual(attention_drop, 52, delta=0.5)                # attention cost is quadratic in length
        printed(self, r"$52\%$")
        # deduplication and contamination (milestone 2)
        self.assertEqual((r["n_dropped"], r["chars_dropped"]), (0, 0))
        self.assertAlmostEqual(r["max_minhash"], 0.234, delta=H3)
        self.assertAlmostEqual(r["max_test_jaccard"], 0.149, delta=H3)
        self.assertLess(r["max_test_jaccard"], 0.8)
        printed(self, r"\num{0.234}", r"\num{0.149}")

    def test_dedup_catches_a_planted_duplicate(self):
        docs = ["một hai ba bốn năm sáu bảy tám chín mười " * 3, "khác hẳn về nội dung và từ ngữ của văn bản này " * 3]
        keep, dropped, _ = P_raw.dedup(docs + [docs[0] + " thêm"])
        self.assertEqual(keep, [0, 1])
        self.assertEqual(dropped[0][:2], (2, 0))


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestMilestone1(unittest.TestCase):
    def test_checks(self):
        r = P.m1_checks()
        self.assertEqual(r["params"], 544256)
        self.assertEqual(r["params"], r["formula"])
        self.assertEqual(r["causal_past_diff"], 0.0)
        self.assertTrue(r["causal_future_changed"])
        self.assertAlmostEqual(r["init_loss"], 6.9546, delta=H4)
        self.assertAlmostEqual(r["logV"], 6.9315, delta=H4)
        self.assertAlmostEqual(r["init_loss"] - r["logV"], 0.023, delta=H3)
        self.assertLess(abs(r["init_loss"] - r["logV"]), 0.1)
        self.assertEqual(r["overfit_first_below_0.1"], 52)
        self.assertAlmostEqual(r["overfit"][100], 0.0117, delta=H4)
        self.assertAlmostEqual(r["overfit"][300], 0.0025, delta=H4)
        self.assertEqual(r["flops_measured"], 3623878656)
        self.assertEqual(r["flops_estimate"], r["flops_measured"])
        printed(self, r"\num{544256}", r"\num{6.9546}", r"\num{6.9315}", r"\num{0.023}",
                r"\num{0.0117}", r"\num{0.0025}", r"\num{3623878656}")

    def test_step_count_in_both_languages(self):
        self.assertIn("bước $52$", TEXTS[0])
        self.assertIn("step $52$", TEXTS[1])


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestMilestone2(unittest.TestCase):
    @reference_numbers
    def test_grid(self):
        g = P.pretraining_grid()
        want = {32: (62336, 4.3349, 4.2173, 4.0985), 64: (173824, 4.1491, 3.9437, 3.7517),
                128: (544256, 4.6031, 4.1851, 3.7341)}
        for d, (N, *losses) in want.items():
            for D, w in zip(P_raw.GRID_BUDGETS, losses):
                self.assertEqual(g[(d, D)]["N"], N)
                self.assertAlmostEqual(g[(d, D)]["loss"], w, delta=H4)
                self.assertGreater(g[(d, D)]["seconds"], 0)
            printed(self, rf"${d}$ & \num{{{N}}} & " + " & ".join(rf"\num{{{w:.4f}}}" for w in losses))
            flops = [g[(d, D)]["flops"] / 1e12 for D in P_raw.GRID_BUDGETS]
            for t in TEXTS:
                for f in flops:
                    self.assertIn(rf"\num{{{f:.2f}}}", t)
        self.assertEqual(g["best"], (128, 2 ** 22))
        best = g[(128, 2 ** 22)]
        self.assertAlmostEqual(best["ppl"], 41.85, delta=H2)
        self.assertAlmostEqual(best["bpc"], 1.821, delta=H3)
        self.assertAlmostEqual(g[(64, 2 ** 21)]["ppl"], 51.61, delta=H2)
        self.assertAlmostEqual(544256 / 62336, 8.7, delta=H1)
        for D, w in zip(P_raw.GRID_BUDGETS, (4.4, 8.9, 17.8)):
            self.assertAlmostEqual(D / 236035, w, delta=H1)
        printed(self, r"\num{41.85}", r"\num{1.821}", r"\num{51.61}", r"$\num{8.7}$", r"\num{4.4}", r"\num{8.9}",
                r"\num{17.8}", r"$\num{30232}$", r"$\num{89427}$")
        self.assertEqual(len(P.tokenized()["test"]) - 1, 30232)

    @reference_numbers
    def test_ngram_and_criterion(self):
        n = P.ngram_baseline()
        self.assertEqual(n["best"], (2, 0.03))
        self.assertAlmostEqual(n["ppl"], 64.80, delta=H2)
        self.assertAlmostEqual(n["bpc"], 2.034, delta=H3)
        self.assertEqual(n["test"][1][0], 1.0)
        self.assertAlmostEqual(n["test"][1][1], 482.94, delta=H2)
        self.assertEqual(n["test"][3][0], 0.01)
        self.assertAlmostEqual(n["test"][3][1], 103.01, delta=H2)
        g = P.pretraining_grid()
        gain = 100 * (1 - g[(128, 2 ** 22)]["ppl"] / n["ppl"])
        self.assertAlmostEqual(gain, 35.4, delta=H1)
        self.assertGreaterEqual(gain, 20)
        self.assertAlmostEqual(100 * (1 - g[(64, 2 ** 21)]["ppl"] / n["ppl"]), 20.4, delta=H1)
        printed(self, r"\num{64.80}", r"\num{2.034}", r"\num{482.94}", r"\num{103.01}", r"\num{35.4}\%", r"$\num{20.4}\%$",
                r"k = \num{0.03}", r"k = \num{0.01}")


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestMilestone3(unittest.TestCase):
    @reference_numbers
    def test_cache(self):
        r = P.cache_logit_check()
        self.assertTrue(r["same_tokens"])
        self.assertLess(r["max_logit_diff"], 1e-4)
        self.assertAlmostEqual(r["max_logit_diff"] * 1e6, 8.6, delta=H1)
        printed(self, r"$\num{8.6e-6}$")

    @reference_numbers
    def test_cache_timing_relation(self):
        r = P_raw.cache_timing()
        self.assertGreaterEqual(r["speedup"], 5.0)

    @reference_numbers
    def test_decoding(self):
        r = P.decoding_experiment()
        want = {"test text": (1.36, 9360, 13697, 64.1), "greedy": (23.66, 1589, 2678, 13.8),
                "T=0.7": (0.26, 8964, 16474, 34.7), "T=1.0": (0.05, 12257, 19529, 74.5),
                "T=1.3": (0.01, 14866, 20929, 169.5), "top-k=40": (0.08, 9821, 18230, 43.9),
                "top-p=0.8": (0.10, 10050, 17970, 43.1), "top-p=0.95": (0.06, 11585, 19100, 61.0)}
        for k, (rep, d2, d3, ppl) in want.items():
            x = r[k]
            self.assertAlmostEqual(100 * x["repeat4"], rep, delta=0.0051, msg=k)
            self.assertEqual((x["distinct2"], x["distinct3"]), (d2, d3), msg=k)
            self.assertAlmostEqual(x["ngram_ppl"], ppl, delta=H1, msg=k)
            printed(self, rf"$\num{{{rep:.2f}}}\%$ & \num{{{d2}}} & \num{{{d3}}} & \num{{{ppl:.1f}}}")
        gap = 100 * abs(r["top-p=0.95"]["repeat4"] - r["test text"]["repeat4"])
        self.assertAlmostEqual(gap, 1.31, delta=0.0051)
        self.assertLessEqual(gap, 3.0)
        self.assertGreater(r["greedy"]["repeat4"] / r["test text"]["repeat4"], 17)
        self.assertTrue(all(100 * abs(r[k]["repeat4"] - r["test text"]["repeat4"]) <= 3 for k in want if k != "greedy"))
        self.assertEqual(sum("()" in s for s in r["top-p=0.95"]["samples"][:20]), 8)
        self.assertEqual(sum("()" in s for s in r["test text"]["samples"][:20]), 6)
        self.assertIn("Bengio và cộng sự chỉ ra rằng", " ".join(r["top-p=0.95"]["samples"][:20]))
        printed(self, r"$\num{1.31}$", r"$8$", r"$6$ ", r"Bengio và cộng sự", r"$\num{22400}$")
        self.assertEqual(200 * 112, 22400)


if __name__ == "__main__":
    unittest.main()
