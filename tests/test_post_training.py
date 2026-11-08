"""Reproduce every number printed in the chapter "Post-Training, Alignment and Fine-Tuning" (numpy in code/.venv). The
preference world, the verifiable-reward problems and the LoRA model are synthetic with known answers; seeds are fixed."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import post_training as T_raw
    from aiguide.memo import memo_module
    T = memo_module(T_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/llm/post-training"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy")
class TestSFTAndRewardModels(unittest.TestCase):
    def test_sft(self):
        r = T.sft_experiment()
        want = [(10, 0.636), (100, 0.989), (1000, 1.653), (10000, 1.834)]
        for (n, v), (n2, v2) in zip(r["rows"], want):
            self.assertEqual(n, n2)
            self.assertAlmostEqual(v, v2, delta=HALF)
        self.assertAlmostEqual(r["ref"], 0.576, delta=HALF)
        self.assertAlmostEqual(r["expert"], 1.858, delta=HALF)
        self.assertAlmostEqual(r["best"], 3.666, delta=HALF)

    def test_bradley_terry_example(self):
        self.assertAlmostEqual(T_raw.bt_example(), 0.8176, delta=0.00005)
        self.assertAlmostEqual(1 / (1 + math.exp(-1.5)), 0.8176, delta=0.00005)
        self.assertAlmostEqual(math.log(1 + math.exp(-1.5)), 0.2014, delta=0.00005)    # loss of that pair
        self.assertAlmostEqual(math.exp(-1.5), 0.2231, delta=0.00005)
        self.assertAlmostEqual(-math.log(0.8176), 0.2014, delta=0.00005)                 # from the rounded probability

    def test_reward_models(self):
        r = T.reward_model_experiment()
        want = {100: (0.703, 0.766), 1000: (0.711, 0.787), 10000: (0.712, 0.791)}
        for row in r["rows"]:
            acc, corr = want[row["n"]]
            self.assertAlmostEqual(row["acc"], acc, delta=HALF)
            self.assertAlmostEqual(row["corr"], corr, delta=HALF)
        self.assertAlmostEqual(r["ceiling"], 0.768, delta=HALF)
        w = r["rows"][-1]["w"]
        self.assertAlmostEqual(w[0], 0.00, delta=0.0051)
        self.assertAlmostEqual(w[1], 0.91, delta=0.0051)
        self.assertAlmostEqual(1 - 1.2 * 0.8, 0.04, places=12)          # effective weight of feature 0 given only visible ones


@unittest.skipUnless(HAVE, "needs numpy")
class TestKLAndDPO(unittest.TestCase):
    def test_overoptimization(self):
        o = T.overoptimization()
        want = {4.0: (0.024, 0.826, 1.053), 1.0: (0.384, 1.603, 2.344), 0.3: (2.284, 3.096, 3.559),
                0.1: (3.273, 3.452, 3.642), 0.02: (5.284, 2.837, 3.654)}
        rows = {x["beta"]: x for x in o["rows"]}
        for b, (k, t, g) in want.items():
            self.assertAlmostEqual(rows[b]["kl"], k, delta=HALF, msg=b)
            self.assertAlmostEqual(rows[b]["true"], t, delta=HALF, msg=b)
            self.assertAlmostEqual(rows[b]["gold_true"], g, delta=HALF, msg=b)
        trues = [x["true"] for x in o["rows"]]
        self.assertEqual(int(np.argmax(trues)), list(T_raw.BETAS).index(0.1))     # peak of the proxy-optimized policy
        self.assertAlmostEqual(o["ref_true"], 0.576, delta=HALF)
        self.assertAlmostEqual(o["argmax_proxy_true"], 2.666, delta=HALF)
        self.assertAlmostEqual(o["best_true"], 3.666, delta=HALF)

    def test_figure(self):
        pts = T_raw.overopt_points()
        for k in ("proxy", "gold"):
            for got in figure_points(f"overopt:{k}").values():
                self.assertEqual(got, pts[k])

    def test_dpo_equivalence(self):
        r = T.dpo_experiment()
        self.assertLess(r["max_diff"], 1e-10)
        self.assertLess(r["ratio_err"], 1e-10)
        self.assertAlmostEqual(r["true_dpo"], 2.491, delta=HALF)
        self.assertAlmostEqual(r["kl"], 1.303, delta=HALF)

    def test_ai_feedback(self):
        r = T.ai_feedback_experiment()
        self.assertAlmostEqual(r["judge_agreement"], 0.808, delta=HALF)
        want = {"human_1k": (0.709, 3.262, -0.11), "ai_10k": (0.643, 1.906, 0.70), "both": (0.652, 2.009, 0.62)}
        for k, (acc, true, wv) in want.items():
            self.assertAlmostEqual(r[k]["acc"], acc, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["true"], true, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["w_verbosity"], wv, delta=0.0051, msg=k)


@unittest.skipUnless(HAVE, "needs numpy")
class TestRLVRLoRAAndEvaluation(unittest.TestCase):
    def test_rlvr(self):
        r = T.rlvr_experiment()
        want_b = {1: 0.026, 16: 0.213, 1024: 0.818}
        want_a = {1: 0.469, 16: 0.526, 1024: 0.845}
        for k in (1, 16, 1024):
            self.assertAlmostEqual(r["before"][k], want_b[k], delta=HALF, msg=k)
            self.assertAlmostEqual(r["after"][k], want_a[k], delta=HALF, msg=k)
        self.assertEqual(r["rare"], 9)
        self.assertEqual(r["rare_moved"], 0)
        self.assertAlmostEqual(r["solved_after"], 0.468, delta=HALF)
        self.assertEqual(r["solved_before"], 0.0)

    def test_pass_at_k_by_hand(self):
        self.assertAlmostEqual(T_raw.pass_at_k(0.05, 16), 0.5599, delta=0.00005)
        self.assertAlmostEqual(1 - 0.95 ** 16, 0.5599, delta=0.00005)
        self.assertAlmostEqual(T_raw.pass_at_k(1e-4, 1024), 0.0973, delta=0.00005)
        self.assertAlmostEqual(0.95 ** 16, 0.4401, delta=0.00005)
        self.assertAlmostEqual((1 - 1e-4) ** 1024, 0.9027, delta=0.00005)
        divisors = [k for k in range(1, 361) if 360 % k == 0]                          # the plain-words example
        self.assertEqual(sum(divisors), 1170)

    def test_lora_count(self):
        self.assertEqual(T_raw.lora_params(4096, 4096, 8), (16_777_216, 65_536))
        self.assertEqual(16_777_216 // 65_536, 256)
        self.assertAlmostEqual(65_536 / 16_777_216 * 100, 0.39, delta=0.0051)
        self.assertEqual(32 * 4 * 65_536, 8_388_608)                      # 32 layers x 4 projections
        self.assertAlmostEqual(8_388_608 / 1e6, 8.4, delta=0.051)
        self.assertAlmostEqual(7e9 * 2 / 2 ** 30, 13.04, delta=0.0051)    # 16-bit weights of a 7B model, GiB
        self.assertAlmostEqual(7e9 * 0.5 / 2 ** 30, 3.26, delta=0.0051)   # 4-bit

    def test_lora_experiment(self):
        r = T.lora_experiment()
        self.assertAlmostEqual(r["full"], 0.918, delta=HALF)
        want = {1: (0.418, 128), 2: (0.042, 256), 4: (0.116, 512), 8: (0.305, 1024)}
        for k, (e, p) in want.items():
            self.assertAlmostEqual(r[k]["rel_err"], e, delta=HALF, msg=k)
            self.assertEqual(r[k]["params"], p)
        self.assertEqual(r["full_params"], 4096)
        self.assertAlmostEqual((1 - r["full"]) * 100, 8, delta=0.51)        # full fine-tuning cuts the error by 8%

    def test_break_even_and_selection(self):
        b = T_raw.break_even()
        self.assertAlmostEqual(b["per_call"], 0.0045, places=12)
        self.assertAlmostEqual(b["calls"], 444444, delta=1)
        s = T.selection_bias()
        self.assertAlmostEqual(s["reported"], 0.842, delta=HALF)
        self.assertAlmostEqual(s["fresh"], 0.800, delta=HALF)
        self.assertAlmostEqual(s["se"], 0.0283, delta=0.00005)
        self.assertAlmostEqual((0.842 - 0.800) / 0.0283, 1.5, delta=0.05)
        self.assertAlmostEqual(math.sqrt(0.8 * 0.2 / 200), 0.0283, delta=0.00005)


if __name__ == "__main__":
    unittest.main()
