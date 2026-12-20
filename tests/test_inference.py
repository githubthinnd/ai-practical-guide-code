"""Reproduce every number printed in the chapter "Inference and Decoding with LLMs" (torch 2.15.0, CPU, one thread).

Wall-clock timings depend on the machine; for those only the direction and a conservative lower bound are asserted.
"""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

# Measures wall-clock time: tools/run_tests.py runs this module alone, never next to other tests.
EXCLUSIVE = True

try:
    import numpy as np
    import torch
    from aiguide import inference as INF
    from aiguide import pretraining as PT
    from aiguide.memo import memo_module
    INF = memo_module(INF, skip=("cache_timing", "matmul_throughput", "phase_timing"))   # see aiguide/memo.py
    PT = memo_module(PT)
except ImportError:                                  # pragma: no cover
    INF = None

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/llm/llm-inference"
_CACHE = {}


def _needs_libs():
    if INF is None:
        raise unittest.SkipTest("numpy/scipy/torch not installed; run `make venv`")


def _lang_model():
    if "model" not in _CACHE:
        lang = PT.Language()
        _CACHE["lang"] = lang
        _CACHE["model"] = INF.chapter_model(lang)
    return _CACHE["lang"], *_CACHE["model"]


def _figure_points(name: str) -> dict:
    """Coordinates of the curve marked `% name` in both language versions."""
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"%% %s\n.*?coordinates \{(.*?)\};" % re.escape(name), text, re.S)
        assert block is not None, f"{lang}: curve {name} not found"
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


class TestLoop(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_positions_worked_example(self):
        self.assertEqual(INF.positions_processed(8, 56, use_cache=False), 2052)
        self.assertEqual(INF.positions_processed(8, 56, use_cache=True), 64)
        self.assertEqual(57 * 8, 456)
        self.assertEqual(56 * 57 // 2, 1596)
        self.assertEqual(456 + 1596, 2052)
        self.assertAlmostEqual(2052 / 64, 32.1, places=1)

    def test_chapter_model(self):
        lang, model, n = _lang_model()
        self.assertEqual(n, 105216)
        self.assertAlmostEqual(PT.evaluate(model, lang.test, T=INF.T_CTX), 1.2804, places=4)
        self.assertAlmostEqual(lang.H, 1.2782, places=4)

    @reference_numbers
    def test_cache_matches_recomputation(self):
        _, model, _ = _lang_model()
        r = INF.cache_check(model)
        self.assertTrue(r["same_tokens"])
        self.assertLess(r["max_logit_diff"], 1e-5)
        self.assertAlmostEqual(r["max_logit_diff"], 4.8e-6, delta=0.05e-6)

    def test_cache_timing(self):
        r = INF.cache_timing()
        self.assertEqual(r["n_new"], 447)
        self.assertEqual(r["positions_naive"], 128800)
        self.assertEqual(r["positions_cached"], 511)
        self.assertAlmostEqual(128800 / 511, 252, delta=0.5)
        self.assertGreater(r["naive"] / r["cached"], 5)        # about 20x on the author's machine


class TestDecodingStrategies(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        z = [2.0, 1.0, 0.5, 0.0, -1.0]
        e1 = [math.exp(v) for v in z]
        for got, want in zip(e1, (7.389056, 2.718282, 1.648721, 1.0, 0.367879)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(sum(e1), 13.123939, places=6)
        q1 = [v / sum(e1) for v in e1]
        for got, want in zip(q1, (0.563021, 0.207124, 0.125627, 0.076197, 0.028031)):
            self.assertAlmostEqual(got, want, places=6)
        e2 = [math.exp(v / 0.5) for v in z]
        for got, want in zip(e2, (54.598150, 7.389056, 2.718282, 1.0, 0.135335)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(sum(e2), 65.840823, places=6)
        for got, want in zip([v / sum(e2) for v in e2], (0.829245, 0.112226, 0.041286, 0.015188, 0.002055)):
            self.assertAlmostEqual(got, want, places=6)
        logits = torch.tensor([z], dtype=torch.float64)
        k2 = INF.filter_logits(logits, top_k=2).softmax(-1)[0].tolist()
        self.assertAlmostEqual(k2[0], 0.731059, places=6)
        self.assertAlmostEqual(k2[1], 0.268941, places=6)
        self.assertEqual(k2[2:], [0.0, 0.0, 0.0])
        p9 = INF.filter_logits(logits, top_p=0.9).softmax(-1)[0].tolist()
        self.assertEqual(p9[4], 0.0)
        self.assertTrue(all(v > 0 for v in p9[:4]))
        self.assertAlmostEqual(p9[0], 0.57926, places=5)
        # printed steps, recomputed from the rounded numbers in the book
        self.assertAlmostEqual(0.563021 + 0.207124, 0.770145, places=6)
        self.assertAlmostEqual(0.563021 / 0.770145, 0.731059, places=5)
        self.assertAlmostEqual(0.207124 / 0.770145, 0.268941, places=5)
        self.assertAlmostEqual(0.563021 + 0.207124 + 0.125627, 0.895772, places=6)
        self.assertAlmostEqual(0.895772 + 0.076197, 0.971969, places=6)
        self.assertAlmostEqual(0.563021 / 0.971969, 0.57926, places=5)

    def test_beam_worked_example(self):
        self.assertAlmostEqual(0.5 * 0.4, 0.20)
        self.assertAlmostEqual(0.4 * 0.9, 0.36)

    @reference_numbers
    def test_greedy_cycles(self):
        lang, model, _ = _lang_model()
        self.assertEqual(INF.greedy_cycles(lang.P), [(11, 241, 6), (2, 14, 3), (1, 1, 0)])
        cyc, nxt, s = [], lang.P.argmax(-1), (10, 8)
        for _ in range(11):
            cyc.append(s[0])
            s = (s[1], int(nxt[s]))
        self.assertEqual(cyc, [10, 8, 9, 5, 12, 7, 6, 12, 9, 7, 7])
        self.assertEqual(s, (10, 8))
        prompts = INF.chapter_prompts(lang)
        with PT.one_thread():
            g = INF.generate(model, torch.from_numpy(prompts), 62, INF.picker(greedy=True)).numpy()
        self.assertAlmostEqual(INF.periodic_fraction(g), 0.405, delta=0.0005)
        self.assertEqual(INF.periodic_fraction(INF.source_continuations(lang.P, prompts, 62, 0)), 0.0)
        tail = " ".join(map(str, g[0][-22:]))
        self.assertIn("10 8 9 5 12 7 6 12 9 7 7", tail)

    def test_beam_table(self):
        lang, _, _ = _lang_model()
        t = INF.beam_table(lang.P)
        want = {1: (0.4160, 13.3), 2: (0.0845, 67.2), 4: (0.0267, 81.2), 8: (0.0018, 98.4)}
        for w, (gap, opt) in want.items():
            self.assertAlmostEqual(t[w]["gap"], gap, places=4)
            self.assertAlmostEqual(100 * t[w]["optimal"], opt, places=1)
        self.assertAlmostEqual(t["exact_mean"], -7.1291, places=4)
        self.assertAlmostEqual(-t["exact_mean"] / 10, 0.7129, places=4)

    @reference_numbers
    def test_decoding_table(self):
        lang, model, _ = _lang_model()
        t = INF.decoding_table(model, lang)
        self.assertEqual(1024 * 62, 63488)
        want = {"source": (0.47, 1.2754, 11.3, 574), "greedy": (0.00, 0.7628, 76.3, 31),
                "T=0.5": (0.00, 0.9621, 28.8, 334), "T=1": (2.33, 1.2765, 11.5, 678),
                "T=1.5": (20.96, 1.5445, 5.6, 1319), "top-k=2": (0.00, 0.9565, 29.9, 107),
                "top-k=4": (0.02, 1.1783, 14.4, 332), "top-p=0.9": (0.00, 1.1610, 14.8, 323),
                "top-p=0.95": (0.00, 1.2115, 13.3, 389)}
        for name, (err, nll, rep, dist) in want.items():
            m = t[name]
            self.assertAlmostEqual(1000 * m["error"], err, places=2, msg=name)
            self.assertAlmostEqual(m["nll"], nll, places=4, msg=name)
            self.assertAlmostEqual(100 * m["repeat"], rep, places=1, msg=name)
            self.assertEqual(m["distinct"], dist, msg=name)
        self.assertEqual(round(t["top-p=0.95"]["error"] * 63488), 0)
        self.assertAlmostEqual(1000 * INF.natural_error_rate(lang.P), 0.41, places=2)
        self.assertAlmostEqual(1000 * INF.model_tail_mass(model, lang), 2.41, places=2)
        self.assertAlmostEqual(2.33 / 0.41, 5.7, places=1)

    @reference_numbers
    def test_tradeoff_figure(self):
        lang, model, _ = _lang_model()
        c = INF.tradeoff_curves(model, lang)
        fig_t = [(r, e) for _, r, e in c["temperature"]]
        fig_p = [(r, e) for _, r, e in c["top_p"]]
        self.assertEqual([v for v, _, _ in c["temperature"]], [0.5, 0.75, 1.0, 1.25, 1.5])
        self.assertEqual([v for v, _, _ in c["top_p"]], [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0])
        t = INF.decoding_table(model, lang)
        src = (round(100 * t["source"]["repeat"], 2), round(1000 * t["source"]["error"], 2))
        for lang_code in ("vi", "en"):
            self.assertEqual(_figure_points("tradeoff:temperature")[lang_code], fig_t)
            self.assertEqual(_figure_points("tradeoff:top_p")[lang_code], fig_p)
            self.assertEqual(_figure_points("tradeoff:source")[lang_code], [src])


class TestKVCache(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertEqual(4096 // 32, 128)
        self.assertEqual(INF.kv_cache_bytes(32, 32, 128, 1), 524288)
        self.assertEqual(524288, 0.5 * 2 ** 20)
        self.assertEqual(INF.kv_cache_bytes(32, 32, 128, 2048), 1073741824)
        self.assertEqual(1073741824, 2 ** 30)
        self.assertEqual(INF.kv_cache_bytes(32, 8, 128, 2048), 2 ** 28)        # 0.25 GiB with GQA
        self.assertAlmostEqual(6.7e9 * 2, 1.34e10)
        self.assertGreater(32 * 2 ** 30, 2 * 1.34e10)

    def test_exercise_c2(self):
        per_tok = INF.kv_cache_bytes(40, 40, 128, 1)
        self.assertEqual(5120 // 40, 128)
        self.assertEqual(per_tok, 819200)
        self.assertEqual(INF.kv_cache_bytes(40, 40, 128, 4096), 3355443200)


class TestPhases(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_roofline_worked_example(self):
        N, G = INF.LLAMA7B["n_params"], INF.GPU
        F, B = 2 * N, 2 * N + 2 ** 30
        self.assertAlmostEqual(F, 1.34e10)
        self.assertAlmostEqual(F / G["peak_flops"] * 1e3, 0.0447, places=4)
        self.assertAlmostEqual(B, 1.4474e10, delta=1e6)
        self.assertAlmostEqual(B / G["bandwidth"] * 1e3, 7.237, places=3)
        self.assertAlmostEqual(F / B, 0.93, places=2)
        self.assertAlmostEqual(G["peak_flops"] / G["bandwidth"], 150)
        self.assertAlmostEqual(150 / (F / B), 160, delta=5)
        self.assertAlmostEqual(2 * N * 2048, 2.744e13, delta=1e10)
        self.assertAlmostEqual(2 * N * 2048 / G["peak_flops"] * 1e3, 91.48, places=2)
        self.assertAlmostEqual(2 * N / G["bandwidth"] * 1e3, 6.7, places=6)
        self.assertAlmostEqual(91.48 / 2048, 0.045, places=3)
        self.assertAlmostEqual(INF.decode_step_seconds(N, 1, 2 ** 30, G["peak_flops"], G["bandwidth"]) * 1e3,
                               7.237, places=3)

    @reference_numbers
    def test_cpu_trends(self):
        r = INF.matmul_throughput()
        self.assertLess(r[1], r[64])
        self.assertGreater(r[256] / r[1], 4)          # well over an order of magnitude on the author's machine
        p = INF.phase_timing()
        self.assertGreater(p["decode_per_token"] / p["prefill_per_token"], 3)


class TestSpeculative(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertAlmostEqual(0.8 ** 5, 0.32768)
        self.assertAlmostEqual(INF.expected_tokens(0.8, 4), 3.3616)
        self.assertAlmostEqual(0.67232 / 0.2, 3.3616)
        self.assertAlmostEqual(3.3616 / 1.2, 2.80, places=2)
        self.assertAlmostEqual(1 / (1 - 0.8), 5)

    def test_distribution_is_preserved_exactly(self):
        p, q = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.2, 0.6])
        alpha = np.minimum(p, q).sum()
        r = np.maximum(p - q, 0) / np.maximum(p - q, 0).sum()
        out = q * np.minimum(1, p / q) + (1 - alpha) * r
        np.testing.assert_allclose(out, p, atol=1e-12)

    def test_table(self):
        lang, _, _ = _lang_model()
        t = INF.speculative_table(lang.P)
        self.assertAlmostEqual(t["plain_tv"], 0.0494, places=4)
        want = {"unigram": (0.5047, [(1.505, 1.500, 0.0446), (1.760, 1.729, 0.0446), (1.953, 1.942, 0.0403),
                                     (2.015, 1.997, 0.0459)]),
                "bigram": (0.7196, [(1.720, 1.730, 0.0427), (2.238, 2.228, 0.0470), (2.878, 2.867, 0.0431),
                                    (3.382, 3.388, 0.0432)])}
        for draft, (alpha, rows) in want.items():
            self.assertAlmostEqual(t[draft]["alpha"], alpha, places=4)
            for (g, pred, sim), (wp, ws, wt) in zip(t[draft]["rows"], rows):
                self.assertAlmostEqual(pred, wp, places=3)
                self.assertAlmostEqual(sim["tokens_per_call"], ws, places=3)
                self.assertAlmostEqual(sim["tv"], wt, places=4)
                self.assertLess(abs(pred - sim["tokens_per_call"]) / sim["tokens_per_call"], 0.018)
        self.assertAlmostEqual(1 / (1 - 0.5047), 2.02, places=2)
        self.assertAlmostEqual((1.760 - 1.729) / 1.729, 0.018, places=3)

    def test_exercise_c3(self):
        self.assertAlmostEqual(INF.expected_tokens(0.6, 1), 1.6)
        self.assertAlmostEqual(INF.expected_tokens(0.6, 3), 2.176)


class TestBatching(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        r = INF.batching_sim([10, 2, 3, 5], 2)
        self.assertEqual(r["static"]["steps"], 15)
        self.assertAlmostEqual(100 * r["static"]["util"], 66.7, places=1)
        self.assertEqual(r["continuous"]["steps"], 10)
        self.assertEqual(r["continuous"]["util"], 1.0)
        self.assertEqual(r["continuous"]["mean_done"], 6.75)
        self.assertEqual(r["static"]["mean_done"], 10.0)
        self.assertEqual((10 + 2 + 5 + 10) / 4, 6.75)
        self.assertEqual(15 / 10, 1.5)

    def test_simulation(self):
        L = INF.request_lengths()
        self.assertAlmostEqual(float(L.mean()), 71.9, places=1)
        self.assertEqual(int(np.median(L)), 50)
        self.assertEqual(int(L.max()), 440)
        r = INF.batching_sim(L, 8)
        self.assertEqual(r["static"]["steps"], 5981)
        self.assertEqual(r["continuous"]["steps"], 2604)
        self.assertAlmostEqual(100 * r["static"]["util"], 38.5, places=1)
        self.assertAlmostEqual(100 * r["continuous"]["util"], 88.3, places=1)
        self.assertEqual(round(r["static"]["mean_done"]), 2920)
        self.assertEqual(round(r["continuous"]["mean_done"]), 1158)
        self.assertAlmostEqual(5981 / 2604, 2.3, places=1)


class TestConstrained(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertAlmostEqual(0.6 * 0.1, 0.06)
        self.assertAlmostEqual(0.4 * 0.5, 0.20)
        self.assertAlmostEqual(0.06 + 0.20, 0.26)
        self.assertAlmostEqual(0.06 / 0.26, 0.2308, places=4)
        # the same toy problem through the chapter's functions
        p1 = np.array([0.6, 0.4])
        p2 = {0: np.array([0.1, 0.9]), 1: np.array([0.5, 0.5])}
        allowed = np.array([True, False])
        self.assertAlmostEqual(p1[0] * INF.masked_step(p2[0], allowed)[0], 0.6)

    def test_table(self):
        lang, _, _ = _lang_model()
        want = {"local": (0.2260, 4.42, 0.4338, 1.3008, 1.2175), "final": (0.1245, 8.03, 3.3698, 5.4534, 1.4740)}
        for kind, (pv, att, kl, lm, le) in want.items():
            r = INF.constrained_kl(lang.P, kind)
            self.assertAlmostEqual(r["p_valid"], pv, places=4)
            self.assertAlmostEqual(1 / r["p_valid"], att, places=2)
            self.assertAlmostEqual(r["kl"], kl, places=4)
            self.assertAlmostEqual(r["last_nll_masked"], lm, places=4)
            self.assertAlmostEqual(r["last_nll_exact"], le, places=4)
            self.assertEqual(INF.masked_samples_valid(lang.P, kind), 1.0)
        self.assertAlmostEqual(math.exp(-5.4534), 0.004, places=3)

    def test_kl_matches_enumeration(self):
        # independent check of the backward recursion: enumerate all 16^3 continuations of one prompt
        lang, _, _ = _lang_model()
        P, L, prompt = lang.P, 3, (9, 5)
        start = np.zeros((16, 16))
        start[prompt] = 1.0
        seqs = [(a, b, c) for a in range(16) for b in range(16) for c in range(16)]
        for kind in ("local", "final"):
            A = INF.allowed_matrix(kind, L).astype(bool)
            logp, logq, ok = [], [], []
            with np.errstate(divide="ignore", invalid="ignore"):
                for s in seqs:
                    x = prompt + s
                    logp.append(sum(math.log(P[x[t], x[t + 1], x[t + 2]]) if P[x[t], x[t + 1], x[t + 2]] > 0
                                    else -math.inf for t in range(L)))
                    q = [INF.masked_step(P[x[t], x[t + 1]], A[t])[x[t + 2]] for t in range(L)]
                    logq.append(sum(math.log(v) if v > 0 else -math.inf for v in q))
                    ok.append(all(A[t, s[t]] for t in range(L)))
            logp, logq, ok = np.array(logp), np.array(logq), np.array(ok)
            lv = np.where(ok, logp, -np.inf)
            log_z = np.logaddexp.reduce(lv)
            log_exact = lv - log_z
            m = np.isfinite(logq)
            masked = np.exp(logq)
            kl = float((masked[m] * (logq[m] - log_exact[m])).sum())
            r = INF.constrained_kl(P, kind, L, start=start)
            self.assertAlmostEqual(r["p_valid"], math.exp(log_z), places=12)
            self.assertAlmostEqual(float(masked.sum()), 1.0, places=9)
            self.assertAlmostEqual(r["kl"], kl, places=9)


class TestServing(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertEqual(INF.max_batch(), 62)
        self.assertAlmostEqual((8e10 - 1.34e10) / 2 ** 30, 62.03, places=2)
        rows = dict((b, (ms, tp)) for b, ms, tp in INF.serving_curve())
        self.assertAlmostEqual(rows[1][0], 7.237, places=3)
        self.assertAlmostEqual(rows[32][0], 23.880, places=3)
        self.assertAlmostEqual(rows[1][1], 138.2, places=1)
        self.assertAlmostEqual(rows[32][1], 1340.0, places=1)
        self.assertAlmostEqual(91.48 + 255 * 7.237, 1937, delta=0.5)
        self.assertAlmostEqual(91.48 + 255 * 23.880, 6181, delta=0.5)
        self.assertAlmostEqual(2 / (3600 * 138.2) * 1e6, 4.02, places=2)
        self.assertAlmostEqual(2 / (3600 * 1340.0) * 1e6, 0.41, places=2)
        self.assertAlmostEqual(4.02 / 0.41, 10, delta=0.2)
        self.assertAlmostEqual(6181 / 1937, 3.2, places=1)
        self.assertAlmostEqual(0.5 + 299 * 0.020, 6.48, places=2)            # plainwords example: about 6.5 s

    def test_figure(self):
        mha = [(b, round(tp, 1)) for b, _, tp in INF.serving_curve()]
        gqa = [(b, round(tp, 1)) for b, _, tp in INF.serving_curve(n_kv_head=8)]
        self.assertEqual(INF.max_batch(n_kv_head=8), 248)
        for lang_code in ("vi", "en"):
            self.assertEqual(_figure_points("serving:mha")[lang_code], [(float(b), t) for b, t in mha])
            self.assertEqual(_figure_points("serving:gqa")[lang_code], [(float(b), t) for b, t in gqa])
        last = {k: INF.serving_curve(n_kv_head=h)[-1] for k, h in (("mha", 32), ("gqa", 8))}
        self.assertAlmostEqual(last["mha"][1], 39.99, places=2)
        self.assertAlmostEqual(last["gqa"][1], 39.99, places=2)
        self.assertAlmostEqual(last["gqa"][2] / last["mha"][2], 4.0, places=1)
        self.assertAlmostEqual(1.34e10 / 2 ** 30, 12.5, places=1)
        cache = {h: INF.kv_cache_bytes(32, h, 128, 2048) for h in (32, 8)}   # bytes per sequence
        self.assertAlmostEqual(2 * INF.LLAMA7B["n_params"] / cache[32], 12.5, places=1)
        self.assertAlmostEqual(2 * INF.LLAMA7B["n_params"] / cache[8], 50, delta=0.5)


if __name__ == "__main__":
    unittest.main()
