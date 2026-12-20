"""Reproduce every number printed in the chapter "Convolutional Networks and Computer Vision" (torch 2.15.0,
scikit-learn 1.7.2 in code/.venv; CPU, fixed seeds). The transfer experiment takes about 75 seconds."""
import hashlib
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    import torch
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/deep-learning/cnn-vision"
HALF = 0.00051
_CACHE = {}


def cached(name):
    from aiguide import cnn as C
    from aiguide.memo import memo_module
    C = memo_module(C)                      # expensive experiments cached on disk, see aiguide/memo.py
    if name not in _CACHE:
        _CACHE[name] = getattr(C, name)()
    return _CACHE[name]


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestConvolution(unittest.TestCase):
    def test_edge_worked_example(self):
        from aiguide import cnn as C
        x, k, y, y2 = C.edge_example()
        self.assertEqual(y.tolist(), [[0, -3, -3]] * 3)
        self.assertEqual(y2.tolist(), [[0, -2, 2], [0, -3, 3], [0, -2, 2]])
        self.assertEqual(C.out_size(5, 3), 3)
        self.assertEqual(C.out_size(5, 3, 2, 1), 3)
        # agrees with torch (which also computes cross-correlation)
        t = torch.nn.functional.conv2d(torch.tensor(x).view(1, 1, 5, 5), torch.tensor(k).view(1, 1, 3, 3), stride=2,
                                       padding=1)
        self.assertEqual(t.view(3, 3).tolist(), y2.tolist())

    def test_output_sizes(self):
        from aiguide import cnn as C
        self.assertEqual(C.out_size(32, 3, 1, 1), 32)
        self.assertEqual(C.out_size(32, 3, 2, 1), 16)
        self.assertEqual(C.out_size(224, 7, 2, 3), 112)
        self.assertEqual((224 + 6 - 7) // 2, 111)

    @reference_numbers
    def test_parameters_and_equivariance(self):
        from aiguide import cnn as C
        self.assertEqual(C.count_params(torch.nn.Conv2d(1, 32, 3)), 320)
        self.assertEqual(784 * 128 + 128, 100480)
        self.assertEqual(C.count_params(C.SmallCNN()), 5954)
        self.assertEqual([8 * 9 + 8, 16 * 8 * 9 + 16, 32 * 16 * 9 + 32, 32 * 2 + 2], [80, 1168, 4640, 66])
        self.assertEqual(80 + 1168 + 4640 + 66, 5954)
        self.assertLess(C.equivariance_check()["max_diff"], 1e-5)
        self.assertAlmostEqual(C.equivariance_check()["max_diff"], 2.4e-7, delta=0.05e-7)  # printed as 2.4e-7

    def test_receptive_field(self):
        from aiguide import cnn as C
        rf = C.receptive_field([(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)])
        self.assertEqual(rf, [(3, 1), (4, 2), (8, 2), (10, 4), (18, 4)])
        self.assertEqual(C.empirical_receptive_field(), 18)
        self.assertEqual(C.receptive_field([(3, 1)] * 3)[1][0], 5)
        self.assertEqual(C.receptive_field([(3, 1)] * 3)[2][0], 7)
        self.assertEqual((2 * 9, 25, 3 * 9, 49), (18, 25, 27, 49))

    @reference_numbers
    def test_shift_experiment(self):
        from aiguide import cnn as C
        r = C.shift_experiment()
        self.assertEqual(r["mlp"]["params"], 74114)
        self.assertEqual(r["cnn"]["params"], 5954)
        self.assertAlmostEqual(r["mlp"]["left"], 0.637)
        self.assertAlmostEqual(r["mlp"]["right"], 0.488)
        self.assertAlmostEqual(r["cnn"]["left"], 0.985)
        self.assertAlmostEqual(r["cnn"]["right"], 0.987)
        self.assertAlmostEqual(74114 / 5954, 12.4, delta=0.05)


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestStructure(unittest.TestCase):
    def test_layer_table(self):
        from aiguide import cnn as C
        rows = [(n, s, p) for n, s, p in C.layer_shapes() if n != "ReLU"]
        self.assertEqual(rows, [("Conv2d", (8, 32, 32), 80), ("MaxPool2d", (8, 16, 16), 0), ("Conv2d", (16, 16, 16), 1168),
                                ("MaxPool2d", (16, 8, 8), 0), ("Conv2d", (32, 8, 8), 4640), ("GlobalPool", (32,), 0),
                                ("Linear", (2,), 66)])

    @reference_numbers
    def test_pooling(self):
        r = cached("pooling_experiment")
        self.assertAlmostEqual(r["avg"][0], 0.930, delta=HALF)
        self.assertAlmostEqual(r["avg"][1], 0.872, delta=HALF)
        self.assertAlmostEqual(r["avg"][2], 0.973, delta=HALF)
        self.assertAlmostEqual(r["max"][0], 0.986, delta=HALF)
        self.assertAlmostEqual(r["max"][1], 0.981, delta=HALF)
        self.assertAlmostEqual(r["max"][2], 0.991, delta=HALF)
        self.assertAlmostEqual(1 / 64, 0.0156, places=4)

    def test_exercise_c1_c2(self):
        from aiguide import cnn as C
        x = np.array([[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 0], [1, 0, 1, 2]], float)
        k = np.array([[1, 0], [0, -1]], float)
        self.assertEqual(C.conv2d(x, k).tolist(), [[0, -1, -1], [-1, 1, 3], [2, 0, -2]])
        self.assertEqual(C.conv2d(x, k, stride=2).tolist(), [[0, -1], [2, -2]])
        self.assertEqual(C.out_size(64, 5, 2, 2), 32)
        self.assertEqual(C.count_params(torch.nn.Conv2d(3, 16, 5)), 1216)
        self.assertEqual(C.receptive_field([(3, 1), (3, 1), (2, 2), (3, 1), (3, 1)])[-1][0], 14)

    def test_exercise_c3(self):
        from aiguide import cnn as C
        B = [(10, 10, 50, 50), (12, 12, 52, 52), (60, 60, 90, 90), (30, 30, 70, 70)]
        self.assertEqual(C.nms(B, [0.9, 0.8, 0.7, 0.6], threshold=0.1), [0, 2])
        self.assertAlmostEqual(2 * 0.5 / 1.5, 0.667, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestArchitectures(unittest.TestCase):
    def test_vgg16(self):
        from aiguide import cnn as C
        r = C.vgg_params()
        self.assertEqual(r["flat"], 512 * 7 * 7)
        self.assertEqual(r["conv"], 14_714_688)
        self.assertEqual(r["dense"], [102_764_544, 16_781_312, 4_097_000])
        self.assertEqual(sum(r["dense"]), 123_642_856)
        self.assertEqual(r["total"], 138_357_544)
        self.assertAlmostEqual(100 * sum(r["dense"]) / r["total"], 89.4, delta=0.05)
        self.assertAlmostEqual(100 * r["dense"][0] / r["total"], 74.3, delta=0.05)

    def test_resnet18(self):
        from aiguide import cnn as C
        m = C.resnet18()
        self.assertEqual(C.count_params(m), 11_689_512)
        with torch.no_grad():
            self.assertEqual(tuple(m(torch.zeros(1, 3, 224, 224)).shape), (1, 1000))


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestP03AndTransfer(unittest.TestCase):
    def test_p03_generator(self):
        from aiguide.datasets import p03_surfaces
        X, y, M, k = p03_surfaces()
        self.assertEqual(hashlib.sha256(X.tobytes()).hexdigest()[:16], "a44ae463808d578d")
        self.assertEqual(X.shape, (4000, 32, 32))
        self.assertEqual(np.bincount(k).tolist(), [2034, 1029, 937])
        self.assertAlmostEqual(float(M[y == 1].mean()) * 100, 1.5, delta=0.05)

    @reference_numbers
    def test_table_and_figure(self):
        r = cached("transfer_experiment")
        want = {20: {"scratch": (0.549, 2.5), "probe": (0.950, 53.3), "finetune": (0.854, 28.4), "unrelated": (0.535, 1.9)},
                50: {"scratch": (0.596, 3.8), "probe": (0.929, 47.6), "finetune": (0.914, 45.6), "unrelated": (0.546, 2.2)},
                200: {"scratch": (0.785, 26.5), "probe": (0.925, 48.3), "finetune": (0.926, 59.1),
                      "unrelated": (0.549, 2.6)},
                1000: {"scratch": (0.975, 75.3), "probe": (0.949, 51.7), "finetune": (0.978, 79.6),
                       "unrelated": (0.707, 12.3)}}
        for n, row in want.items():
            for k, (auc, rec) in row.items():
                self.assertAlmostEqual(r[n][k][0], auc, delta=HALF, msg=(n, k))
                self.assertAlmostEqual(100 * r[n][k][1], rec, delta=0.051, msg=(n, k))
        curves = {k: [(n, round(r[n][k][0], 3)) for n in sorted(r)] for k in ("scratch", "probe", "finetune", "unrelated")}
        for k, pts in curves.items():
            for got in figure_points(f"transfer:{k}").values():
                self.assertEqual(got, [(float(n), v) for n, v in pts])


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestDetectionSegmentation(unittest.TestCase):
    def test_iou_and_nms_worked_example(self):
        from aiguide import cnn as C
        self.assertAlmostEqual(C.iou((0, 0, 4, 4), (2, 2, 6, 6)), 1 / 7)
        self.assertAlmostEqual(1 / 7, 0.1429, places=4)
        B = [(10, 10, 50, 50), (12, 12, 52, 52), (60, 60, 90, 90), (30, 30, 70, 70)]
        self.assertAlmostEqual(C.iou(B[0], B[1]), 1444 / 1756)
        self.assertAlmostEqual(1444 / 1756, 0.8223, places=4)
        self.assertEqual(C.iou(B[0], B[2]), 0)
        self.assertAlmostEqual(C.iou(B[0], B[3]), 400 / 2800)
        self.assertAlmostEqual(C.iou(B[3], B[2]), 100 / 2400)
        self.assertAlmostEqual(100 / 2400, 0.0417, places=4)
        self.assertEqual(C.nms(B, [0.9, 0.8, 0.7, 0.6]), [0, 2, 3])

    @reference_numbers
    def test_segmentation(self):
        r = cached("segmentation_experiment")
        self.assertEqual(r["params"], 23073)
        self.assertAlmostEqual(100 * r["defect_pixel_share"], 1.5, delta=0.05)
        self.assertAlmostEqual(100 * r["background"]["accuracy"], 98.5, delta=0.05)
        self.assertEqual(r["background"]["iou"], 0.0)
        self.assertAlmostEqual(100 * r["model"]["accuracy"], 98.1, delta=0.05)
        self.assertAlmostEqual(r["model"]["iou"], 0.434, delta=HALF)
        self.assertAlmostEqual(r["model"]["dice"], 0.605, delta=HALF)
        # Dice = 2 IoU / (1 + IoU)
        iou = r["model"]["iou"]
        self.assertAlmostEqual(2 * iou / (1 + iou), r["model"]["dice"])


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestViT(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual((224 // 16) ** 2, 196)
        self.assertEqual(16 * 16 * 3, 768)
        # ViT prepends a [class] token: 196 patches + 1 = 197 elements in the sequence
        self.assertEqual(196 + 1, 197)
        self.assertEqual(197 ** 2, 38809)
        self.assertEqual((24 // 4) ** 2, 36)

    @reference_numbers
    def test_vit_vs_cnn(self):
        r = cached("vit_experiment")
        want = {("cnn", 500): (0.983, 0.980), ("vit", 500): (0.894, 0.912), ("cnn", 4000): (0.985, 0.986),
                ("vit", 4000): (0.985, 0.989)}
        for key, (left, right) in want.items():
            self.assertAlmostEqual(r[key]["left"], left)
            self.assertAlmostEqual(r[key]["right"], right)
        self.assertEqual(r[("vit", 500)]["params"], 40562)
        self.assertAlmostEqual(98.3 - 89.4, 8.9)
        self.assertAlmostEqual(98.0 - 91.2, 6.8)


@unittest.skipUnless(HAVE, "needs numpy, torch and scikit-learn")
class TestShortcut(unittest.TestCase):
    @reference_numbers
    def test_table(self):
        r = cached("shortcut_experiment")
        self.assertAlmostEqual(r["clean"]["biased"], 0.970, delta=HALF)
        self.assertAlmostEqual(r["clean"]["clean"], 0.986, delta=HALF)
        self.assertAlmostEqual(r["clean"]["independent"], 0.616, delta=HALF)
        self.assertAlmostEqual(r["stamped"]["biased"], 0.941, delta=HALF)
        self.assertAlmostEqual(r["stamped"]["clean"], 0.447, delta=HALF)
        self.assertAlmostEqual(r["stamped"]["independent"], 0.493, delta=HALF)
        self.assertAlmostEqual(100 * r["clean"]["cam_clean"][0], 81.1, delta=0.051)
        self.assertAlmostEqual(100 * r["clean"]["cam_clean"][1], 0.5, delta=0.051)
        self.assertAlmostEqual(100 * r["stamped"]["cam_clean"][0], 0.0)
        self.assertAlmostEqual(100 * r["stamped"]["cam_clean"][1], 99.6, delta=0.051)
        self.assertAlmostEqual(100 * r["clean"]["cam_independent"][1], 53.2, delta=0.051)


if __name__ == "__main__":
    unittest.main()
