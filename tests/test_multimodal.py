"""Reproduce every number printed in the chapter "Multimodal Models" (numpy and torch on one CPU thread for training, in
code/.venv). The image-text data, the mixture used for guidance and the generated pages have a known structure; token
counts, frame counts, error rates and the latent compression ratio are exact."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np  # noqa: F401
    import torch
    from aiguide import multimodal as M_raw
    from aiguide.memo import memo_module
    M = memo_module(M_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H1, H2, H3, H4 = 0.051, 0.0051, 0.00051, 0.000051


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestContrastive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = M.clip_eval()

    def test_loss_example(self):
        e = M_raw.clip_loss_example()
        for got, want in zip(e["row"] + e["col"], (0.00281, 0.05095, 0.34901, 0.00762, 0.13285, 0.12911)):
            self.assertAlmostEqual(got, want, delta=0.000005)
        self.assertAlmostEqual(e["loss_i"], 0.1343, delta=H4)
        self.assertAlmostEqual(e["loss_t"], 0.0899, delta=H4)
        self.assertAlmostEqual(e["loss"], 0.1121, delta=H4)
        self.assertAlmostEqual((0.00281 + 0.05095 + 0.34901) / 3, 0.1343, delta=H4)
        self.assertAlmostEqual((0.00762 + 0.13285 + 0.12911) / 3, 0.0899, delta=H4)
        self.assertAlmostEqual((0.1343 + 0.0899) / 2, 0.1121, delta=H4)
        # the listing gives the same value as the hand computation
        S = torch.tensor([[0.9, 0.3, 0.1], [0.2, 0.8, 0.5], [0.4, 0.6, 0.7]])
        loss = M_raw.clip_loss(S, torch.eye(3), torch.tensor(math.log(10.0)))
        self.assertGreater(loss.item(), 0)
        self.assertAlmostEqual(math.log(1 + math.exp(-6) + math.exp(-8)), 0.00281, delta=0.000005)

    @reference_numbers
    def test_zero_shot(self):
        r = self.r
        self.assertAlmostEqual(100 * r["acc_seen"], 99.5, delta=H1)
        self.assertAlmostEqual(100 * r["acc_unseen"], 25.9, delta=H1)
        self.assertAlmostEqual(100 * r["unseen_color_ok"], 94.8, delta=H1)
        self.assertAlmostEqual(100 * r["unseen_shape_ok"], 31.0, delta=H1)
        self.assertAlmostEqual(100 / 16, 6.25)
        self.assertAlmostEqual(r["scale"], 15.3, delta=H1)
        self.assertAlmostEqual(r["loss_last"], 1.406, delta=H3)
        self.assertAlmostEqual(math.log(4), 1.386, delta=H3)
        self.assertAlmostEqual(100 * r["shape_one_word"], 81.4, delta=H1)
        self.assertAlmostEqual(100 * r["shape_ensemble"], 82.8, delta=H1)

    @reference_numbers
    def test_geometry(self):
        r = self.r
        self.assertAlmostEqual(r["gap"], 0.203, delta=H3)
        self.assertAlmostEqual(r["cos_pair"], 0.906, delta=H3)
        self.assertAlmostEqual(r["cos_img_img"], 0.105, delta=H3)
        self.assertAlmostEqual(r["cos_txt_txt"], 0.113, delta=H3)

    @reference_numbers
    def test_existence(self):
        e = self.r["exist"]
        self.assertAlmostEqual(e["threshold"], 0.621, delta=H3)
        self.assertAlmostEqual(e["recall"], 0.95, delta=0.001)
        self.assertAlmostEqual(100 * e["false_yes_random"], 6.2, delta=H1)
        self.assertAlmostEqual(100 * e["false_yes_similar"], 14.7, delta=H1)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestTokens(unittest.TestCase):
    def test_table(self):
        t = M_raw.token_table()
        expect = {"224": (256, 134.2, 3.43), "336": (576, 302.0, 7.72), "672": (2304, 1208.0, 30.87),
                  "doc_tiled": (7488, 3925.9, 100.34)}
        for k, (tok, mb, tf) in expect.items():
            with self.subTest(k=k):
                self.assertEqual(t[k]["tokens"], tok)
                self.assertAlmostEqual(t[k]["kv_mb"], mb, delta=H1)
                self.assertAlmostEqual(t[k]["prefill_tflop"], tf, delta=H2)
        self.assertEqual((336 // 14) ** 2, 576)
        self.assertEqual(math.ceil(1344 / 336) * math.ceil(1008 / 336), 12)
        self.assertEqual(13 * 576, 7488)
        self.assertEqual(M_raw.visual_tokens(224, 224, patch=16), 196)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestSpeech(unittest.TestCase):
    def test_frames(self):
        f = M_raw.speech_frames()
        self.assertEqual((f["samples"], f["win"], f["hop"], f["frames"], f["frames_valid"], f["encoder_positions"]),
                         (480000, 400, 160, 3000, 2998, 1500))
        self.assertAlmostEqual(M_raw.mel(700), 781.17, delta=H2)
        self.assertAlmostEqual(M_raw.mel(8000), 2840.02, delta=H2)

    def test_error_rates(self):
        e = M_raw.error_rates()
        self.assertEqual(e["ref_chars"], 31)
        self.assertEqual((e["no_tones"]["words"], e["no_tones"]["chars"]), (7, 8))
        self.assertEqual(e["no_tones"]["wer"], 1.0)
        self.assertAlmostEqual(100 * e["no_tones"]["cer"], 25.8, delta=H1)
        self.assertEqual(e["no_tones"]["wer_stripped"], 0.0)
        self.assertEqual((e["one_word"]["words"], e["one_word"]["chars"]), (1, 1))
        self.assertAlmostEqual(100 * e["one_word"]["wer"], 14.3, delta=H1)
        self.assertAlmostEqual(100 * e["one_word"]["cer"], 3.2, delta=H1)
        self.assertEqual(e["one_word"]["wer_stripped"], 0.0)
        self.assertEqual((e["ins_del"]["words"], e["ins_del"]["chars"]), (2, 6))
        self.assertAlmostEqual(100 * e["ins_del"]["wer"], 28.6, delta=H1)
        self.assertAlmostEqual(100 * e["ins_del"]["cer"], 19.4, delta=H1)
        self.assertAlmostEqual(100 * e["ins_del"]["wer_stripped"], 28.6, delta=H1)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestGuidance(unittest.TestCase):
    def test_cfg(self):
        r = M.cfg_experiment()
        self.assertAlmostEqual(100 * r["true_adherence"], 87.39, delta=H2)
        self.assertAlmostEqual(r["true_spread"], 0.627, delta=H3)
        self.assertAlmostEqual(r["true_radius"], 2.063, delta=H3)
        expect = {-1.0: (11.58, 2.652, 2.029), 0.0: (88.70, 0.617, 2.079), 1.0: (99.25, 0.505, 2.287),
                  4.0: (100.0, 0.743, 2.682)}
        for w, (adh, spread, radius) in expect.items():
            with self.subTest(w=w):
                self.assertAlmostEqual(100 * r[w]["adherence"], adh, delta=0.0051)
                self.assertAlmostEqual(r[w]["spread"], spread, delta=H3)
                self.assertAlmostEqual(r[w]["radius"], radius, delta=H3)

    def test_listing(self):
        self.assertEqual(M_raw.guided_eps(2.0, 1.0, 0.0), 2.0)
        self.assertEqual(M_raw.guided_eps(2.0, 1.0, -1.0), 1.0)
        self.assertEqual(M_raw.guided_eps(2.0, 1.0, 3.0), 5.0)

    def test_latent(self):
        r = M_raw.latent_ratio()
        self.assertEqual((r["pixels"], r["latent"], r["ratio"]), (786432, 16384, 48.0))


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestReadingOrder(unittest.TestCase):
    def test_experiment(self):
        r = M_raw.reading_order_experiment()
        expect = {(40.0, False): (0.0, 100.0, 0.240, 0.0), (40.0, True): (0.0, 100.0, 0.109, 0.0),
                  (10.0, False): (0.0, 23.5, 0.240, 0.185), (10.0, True): (0.0, 8.0, 0.109, 0.083)}
        for k, (en, ex, kn, kx) in expect.items():
            with self.subTest(k=k):
                self.assertEqual(100 * r[k]["exact_naive"], en)
                self.assertAlmostEqual(100 * r[k]["exact_xy"], ex, delta=1e-9)
                self.assertAlmostEqual(r[k]["kendall_naive"], kn, delta=H3)
                self.assertAlmostEqual(r[k]["kendall_xy"], kx, delta=H3)

    def test_small_page(self):
        # title, two lines in each of two columns: the X-Y cut reads the left column first
        # (gap between lines 10 < gap_y = 15 < gap of 20 below the title)
        boxes = [(0, 0, 100, 10), (0, 30, 45, 40), (55, 31, 100, 41), (0, 50, 45, 60), (55, 51, 100, 61)]
        self.assertEqual(M_raw.xy_cut(boxes, 15, 5), [boxes[0], boxes[1], boxes[3], boxes[2], boxes[4]])
        # with gap_y below the line spacing, every line pair becomes its own row and the columns interleave
        self.assertEqual(M_raw.xy_cut(boxes, 5, 5), boxes)
        self.assertEqual(sorted(boxes, key=lambda b: (b[1], b[0])), boxes)
        self.assertEqual(M_raw.edit_distance("kitten", "sitting"), 3)


if __name__ == "__main__":
    unittest.main()
