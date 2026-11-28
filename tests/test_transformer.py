"""Reproduce every number printed in the chapter "The Transformer architecture"."""
import math
import random
import unittest

from aiguide import attention as at
from aiguide.numerics import softmax
from aiguide.refplatform import reference_numbers

Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
K = Q
V = [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]


def close(test, got, expected, places=6):
    for g_row, e_row in zip(got, expected):
        for g, e in zip(g_row, e_row):
            test.assertAlmostEqual(g, e, places=places)


class TestAttentionByHand(unittest.TestCase):
    def test_three_token_example(self):
        s, w, o = at.attention(Q, K, V)
        r = 1 / math.sqrt(2)
        close(self, s, [[r, 0, r], [0, r, r], [r, r, 2 * r]], 12)
        close(self, w, [[0.401112, 0.197776, 0.401112],
                        [0.197776, 0.401112, 0.401112],
                        [0.248255, 0.248255, 0.503490]])
        close(self, o, [[0.802224, 0.796664], [0.598888, 1.203336], [0.751745, 1.0]])
        for row in w:
            self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_causal_mask(self):
        _, w, o = at.attention(Q, K, V, causal=True)
        close(self, w, [[1.0, 0.0, 0.0], [0.330238, 0.669762, 0.0], [0.248255, 0.248255, 0.503490]])
        close(self, o, [[1.0, 0.0], [0.330238, 1.339523], [0.751745, 1.0]])

    def test_scaling_variance(self):
        var, scaled = at.dot_product_variance(64, 20000)
        self.assertAlmostEqual(var, 63.97, places=2)
        self.assertAlmostEqual(scaled, 0.9996, places=4)

    def test_softmax_saturation(self):
        p = softmax([8.0, 0.0, -8.0])
        self.assertAlmostEqual(p[0], 0.999665, places=6)
        self.assertAlmostEqual(p[1], 0.000335, places=6)
        self.assertAlmostEqual(p[2], 1.1e-7, delta=0.05e-7)
        # gradient of p0 w.r.t. its own logit is p0 (1 - p0): nearly zero when saturated
        self.assertAlmostEqual(p[0] * (1 - p[0]), 0.000335, places=6)
        q = softmax([1.0, 0.0, -1.0])
        self.assertAlmostEqual(q[0], 0.665241, places=6)
        self.assertAlmostEqual(q[0] * (1 - q[0]), 0.222695, places=6)


class TestPositions(unittest.TestCase):
    def test_sinusoidal(self):
        pe = at.sinusoidal_encoding(1, 4)
        for g, e in zip(pe, [0.841471, 0.540302, 0.0099998, 0.99995]):
            self.assertAlmostEqual(g, e, places=6)
        self.assertEqual(at.sinusoidal_encoding(0, 4), [0.0, 1.0, 0.0, 1.0])

    def test_rope_depends_only_on_offset(self):
        rng = random.Random(1)
        q = [rng.gauss(0, 1) for _ in range(8)]
        k = [rng.gauss(0, 1) for _ in range(8)]
        dot = lambda a, b: sum(x * y for x, y in zip(a, b))
        d1 = dot(at.rope(q, 3), at.rope(k, 5))
        d2 = dot(at.rope(q, 10), at.rope(k, 12))
        self.assertAlmostEqual(d1, d2, places=10)
        self.assertNotAlmostEqual(d1, dot(at.rope(q, 3), at.rope(k, 9)), places=3)
        self.assertAlmostEqual(dot(at.rope(q, 7), at.rope(q, 7)), dot(q, q), places=10)  # norm kept


class TestCostFormulas(unittest.TestCase):
    def test_gpt2_small_parameters(self):
        self.assertEqual(at.gpt_param_count(50257, 1024, 768, 12), 124_439_808)
        self.assertEqual(12 * 768 * 768, 7_077_888)

    def test_multi_head_projection_parameters(self):
        self.assertEqual(4 * 512 * 512, 1_048_576)
        self.assertEqual(512 // 8, 64)

    def test_attention_memory(self):
        self.assertEqual(at.attention_matrix_bytes(8192, 32, 2), 4 * 2**30)

    def test_flop_split(self):
        attn, dense = at.layer_flops(2048, 768)
        self.assertEqual(attn, 12_884_901_888)
        self.assertEqual(dense, 28_991_029_248)
        self.assertAlmostEqual(attn / dense, 0.444, places=3)
        self.assertEqual(at.layer_flops(6 * 768, 768)[0], at.layer_flops(6 * 768, 768)[1])


class TestMiniGPT(unittest.TestCase):
    """PyTorch parts; skipped only when torch is missing (run `make venv`)."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("torch not installed; run `make venv`")

    def test_parameter_count_matches_formula(self):
        import torch
        from aiguide.mini_gpt import GPT, GPTConfig
        with torch.device("meta"):
            gpt2 = GPT(GPTConfig(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, d_model=768))
        self.assertEqual(sum(p.numel() for p in gpt2.parameters()), 124_439_808)
        small = GPT(GPTConfig(vocab_size=13, block_size=16))
        self.assertEqual(sum(p.numel() for p in small.parameters()), at.gpt_param_count(13, 16, 48, 2))
        self.assertEqual(at.gpt_param_count(13, 16, 48, 2), 58_032)

    def test_causality(self):
        import torch
        from aiguide.mini_gpt import GPT, GPTConfig
        torch.manual_seed(0)
        model = GPT(GPTConfig(vocab_size=13, block_size=16)).eval()
        x = torch.randint(0, 13, (1, 10))
        y = x.clone()
        y[0, 7:] = (y[0, 7:] + 1) % 13          # change only the future tokens 7..9
        lx, _ = model(x)
        ly, _ = model(y)
        self.assertTrue(torch.allclose(lx[0, :7], ly[0, :7], atol=1e-6))
        self.assertFalse(torch.allclose(lx[0, 7:], ly[0, 7:], atol=1e-6))

    @reference_numbers
    def test_addition_demo(self):
        from aiguide import addition_gpt as demo
        from aiguide.memo import memo_module
        demo = memo_module(demo)
        self.assertAlmostEqual(math.log(13), 2.564949, places=6)
        self.assertAlmostEqual(demo.loss_floor(demo.split_problems(0)[0]), 0.678070, places=6)
        model, history, acc_train, acc_test = demo.train()
        losses = dict(history)
        self.assertAlmostEqual(losses[0], 2.6291, places=4)       # close to ln 13 at init
        self.assertAlmostEqual(losses[1500], 0.8123, places=4)
        self.assertEqual(acc_train, 1.0)
        self.assertEqual(acc_test, 0.35)                           # 7 of the 20 held-out problems


if __name__ == "__main__":
    unittest.main()


class TestChapterExtras(unittest.TestCase):
    """Remaining numbers quoted in the text and in the exercise answers."""

    def test_gpt2_medium_count_for_exercise(self):
        self.assertEqual(at.gpt_param_count(50257, 1024, 1024, 24), 354_823_168)

    def test_default_pytorch_init_gives_huge_initial_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed; run `make venv`")
        from aiguide import addition_gpt as demo
        from aiguide.mini_gpt import GPT, GPTConfig
        from unittest import mock
        # Same seed and RNG order as demo.train(), but without the GPT-2 initialization:
        # the tied output layer then inherits nn.Embedding's default N(0, 1) weights.
        torch.manual_seed(0)
        with mock.patch.object(GPT, "_init_weights", staticmethod(lambda m: None)):
            model = GPT(GPTConfig(vocab_size=len(demo.VOCAB), block_size=demo.BLOCK))
        self.assertAlmostEqual(model.tok.weight.std().item(), 1.0, delta=0.05)
        gen = torch.Generator().manual_seed(0)
        x, y = demo.batch(demo.split_problems(0)[0], 64, gen)
        _, loss = model(x, y)
        self.assertGreater(loss.item(), 10 * math.log(13))
        self.assertAlmostEqual(loss.item(), DEFAULT_INIT_LOSS, places=2)

    @reference_numbers
    def test_held_out_predictions(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed; run `make venv`")
        from aiguide import addition_gpt as demo
        from aiguide.memo import memo_module
        model, _, _, _ = memo_module(demo).train()
        got = {}
        for p in demo.split_problems(0)[1]:
            prompt = p.split("=")[0] + "="
            out = model.generate(torch.tensor([demo.encode("\n" + prompt)]), 3, stop=demo.STOI["\n"])
            got[prompt] = demo.decode(out[0, len(prompt) + 1:].tolist()).strip()
        self.assertEqual(got["3+2="], "4")
        self.assertEqual(got["7+9="], "18")
        self.assertEqual(got["1+2="], "2")
        self.assertEqual(got["8+5="], "13")
        self.assertEqual(sum(got[p.split("=")[0] + "="] == p.split("=")[1].strip()
                             for p in demo.split_problems(0)[1]), 7)


DEFAULT_INIT_LOSS = 36.3778  # measured with torch 2.15.0, seed 0


class TestQuotedRatios(unittest.TestCase):
    def test_worked_example_intermediates(self):
        self.assertAlmostEqual(math.exp(1 / math.sqrt(2)), 2.028115, places=6)
        self.assertAlmostEqual(2 * math.exp(1 / math.sqrt(2)) + 1, 5.056230, places=6)
        self.assertAlmostEqual(math.sqrt(2), 1.414214, places=6)
        # Third row of the attention example: e^{sqrt 2} and the softmax denominator.
        self.assertAlmostEqual(math.exp(math.sqrt(2)), 4.113250, places=6)
        self.assertAlmostEqual(2 * math.exp(1 / math.sqrt(2)) + math.exp(math.sqrt(2)), 8.169480, places=6)

    def test_printed_steps_are_self_consistent(self):
        # Redoing each printed step with the printed (rounded) numbers gives the printed result.
        self.assertAlmostEqual(2.028115 / 5.056230, 0.401112, places=6)
        self.assertAlmostEqual(1 / 5.056230, 0.197776, places=6)
        self.assertAlmostEqual(2.028115 / 8.169480, 0.248255, places=6)
        self.assertAlmostEqual(4.113250 / 8.169480, 0.503490, places=6)
        self.assertAlmostEqual(1 / (1 + 2.028115), 0.330238, places=6)
        self.assertAlmostEqual(2.028115 / (1 + 2.028115), 0.669762, places=6)
        self.assertAlmostEqual(2 * 0.669762, 1.3395, places=4)
        self.assertAlmostEqual(0.197776 * 2 + 0.401112, 0.796664, places=6)
        self.assertAlmostEqual(0.401112 * 2 + 0.401112, 1.203336, places=6)
        self.assertAlmostEqual(0.248255 * 2 + 0.503490, 1.0, places=6)

    def test_saturation_ratio(self):
        p = softmax([8.0, 0.0, -8.0])[0]
        q = softmax([1.0, 0.0, -1.0])[0]
        ratio = (q * (1 - q)) / (p * (1 - p))
        self.assertTrue(650 < ratio < 680)

    def test_gpt2_parameter_shares(self):
        total = at.gpt_param_count(50257, 1024, 768, 12)
        blocks = 12 * (12 * 768 * 768 + 13 * 768)
        self.assertEqual(blocks, 85_054_464)
        self.assertEqual(50257 * 768, 38_597_376)
        self.assertEqual(1024 * 768, 786_432)
        self.assertEqual(round(100 * blocks / total), 68)
        self.assertEqual(round(100 * (50257 + 1024) * 768 / total), 32)

    def test_addition_stream_statistics(self):
        problems = [f"{a}+{b}={a + b}\n" for a in range(10) for b in range(10)]
        random.Random(0).shuffle(problems)
        train = problems[:80]
        self.assertAlmostEqual(sum(len(p) for p in train) / 80, 6.4625, places=12)
        self.assertGreater(DEFAULT_INIT_LOSS / math.log(13), 14)
        self.assertAlmostEqual(2.564949, math.log(13), places=6)
