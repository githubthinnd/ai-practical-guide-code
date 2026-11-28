"""Reference solution of P03, milestones 0 and 1 (Appendix F): every number printed in book/appendices/project-solutions/p03,
except the latency figures, which depend on the machine (only their relations are asserted). Reuses aiguide.cnn and
aiguide.vision; about 2 minutes without the code/.memo cache."""
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

EXCLUSIVE = True                        # measures wall-clock latency: run alone

DEPENDS = ["book/appendices/project-solutions/p03/vi.tex", "book/appendices/project-solutions/p03/en.tex"]

try:
    import numpy as np
    import sklearn  # noqa: F401
    import torch  # noqa: F401
    from aiguide import cnn as C_raw
    from aiguide import project_p03 as P_raw
    from aiguide import vision as V_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw, skip=("latency_table", "latency_percentiles"))
    C = memo_module(C_raw)
    V = memo_module(V_raw, skip=("cpu_latency",))
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

ROOT = Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]
H1, H3 = 0.051, 0.00051


def printed(test, *strings):
    for s in strings:
        for t in TEXTS:
            test.assertIn(s, t, msg=s)


def cell(values, scale, fmt):
    a = scale * np.asarray(values)
    f = lambda v: rf"\num{{{v:{fmt}}}}"
    return f"{f(a.mean())} ({f(a.min())}--{f(a.max())})"


@unittest.skipUnless(HAVE, "needs numpy, scikit-learn and torch")
class TestMilestone0(unittest.TestCase):
    @reference_numbers
    def test_transfer_table(self):
        r = P.transfer_by_seed()
        want = {20: ("0.549", "28.4"), 50: ("0.596", "45.6"), 200: ("0.785", "59.1"), 1000: ("0.975", "79.6")}
        chapter = C.transfer_experiment()
        for n, res in r.items():
            row = " & ".join(cell([v[i] for v in res[k]], s, f)
                             for k in ("scratch", "finetune") for i, s, f in ((0, 1, ".3f"), (1, 100, ".1f")))
            printed(self, row)
            self.assertIn(want[n][0], row)
            self.assertIn(want[n][1], row)
            for k in ("scratch", "finetune"):                      # means agree with the chapter's table
                self.assertAlmostEqual(np.mean([v[0] for v in res[k]]), chapter[n][k][0], places=6)
        rec = {k: 100 * np.array([v[1] for v in r[1000][k]]) for k in ("scratch", "finetune")}
        self.assertGreaterEqual(rec["scratch"].mean(), 75)
        self.assertGreaterEqual(rec["finetune"].mean(), 75)
        self.assertLess(rec["finetune"].min(), 75)
        self.assertTrue(all(100 * np.mean([v[1] for v in r[n]["finetune"]]) < 75 for n in (20, 50, 200)))

    @reference_numbers
    def test_segmentation(self):
        r = P.segmentation_run()
        self.assertEqual((r["n_defective"], r["missed"], r["missed_spot"], r["n_spot"], r["missed_scratch"], r["n_scratch"]),
                         (1022, 3, 3, 507, 0, 515))
        self.assertAlmostEqual(r["iou"], 0.233, delta=H3)
        self.assertAlmostEqual(r["dice"], 0.378, delta=H3)
        printed(self, r"\num{0.233}", r"\num{0.378}", r"$\num{1022}$", "$507$", "$515$")

    @reference_numbers
    def test_shortcut(self):
        r = C.shortcut_experiment()
        self.assertAlmostEqual(100 * r["clean"]["cam_clean"][0], 81.1, delta=H1)
        self.assertAlmostEqual(100 * r["clean"]["cam_clean"][1], 0.5, delta=H1)
        self.assertAlmostEqual(100 * r["stamped"]["cam_clean"][0], 0.0, delta=H1)
        self.assertAlmostEqual(100 * r["stamped"]["cam_clean"][1], 99.6, delta=H1)
        self.assertAlmostEqual(r["clean"]["clean"], 0.986, delta=H3)
        self.assertAlmostEqual(r["clean"]["independent"], 0.616, delta=H3)
        self.assertAlmostEqual(100 * r["clean"]["cam_independent"][0], 42.0, delta=H1)
        self.assertAlmostEqual(100 * r["clean"]["cam_independent"][1], 53.2, delta=H1)
        self.assertGreaterEqual(r["clean"]["cam_clean"][0], 0.70)
        printed(self, r"$\num{81.1}\%$", r"$\num{0.5}\%$", r"$\num{0.0}\%$", r"$\num{99.6}\%$", r"\num{0.986}",
                r"\num{0.616}", r"$\num{53.2}\%$", r"$\num{42.0}\%$")


@unittest.skipUnless(HAVE, "needs numpy, scikit-learn and torch")
class TestMilestone1(unittest.TestCase):
    @reference_numbers
    def test_operating_point(self):
        r = V.operating_points()
        b = r["best"]
        self.assertAlmostEqual(r["auc"], 0.979, delta=H3)
        self.assertAlmostEqual(b["target"], 0.023)
        self.assertAlmostEqual(100 * b["recall"], 87.8, delta=H1)
        self.assertAlmostEqual(100 * b["ppv"], 16.4, delta=H1)
        self.assertEqual(round(b["escapes_ppm"]), 612)
        self.assertEqual(round(b["false_rejects_ppm"]), 22382)
        self.assertAlmostEqual(b["cost_per_1000"], 52.96, delta=0.0051)
        self.assertEqual(r["no_inspection_cost"], 250.0)
        printed(self, r"$\num{2.3}\%$", r"$\num{87.8}\%$", r"$\num{16.4}\%$", "$612$", r"$\num{22382}$", r"\num{52.96}",
                "$250$", r"AUC \num{0.979}")

    def test_anomaly(self):
        r = V.anomaly_experiment()["patch5"]
        self.assertAlmostEqual(r["known"], 0.983, delta=H3)
        self.assertAlmostEqual(r["ring"], 1.000, delta=H3)
        self.assertAlmostEqual(r["stain"], 0.539, delta=H3)
        printed(self, r"\num{0.983}", r"\num{1.000}", r"\num{0.539}")

    @reference_numbers
    def test_export_and_quantization(self):
        r = P.edge_check()
        self.assertEqual(r["max_diff"], 0.0)
        self.assertLessEqual(r["max_prob_diff_all"], 1.8e-7 + 5e-9)
        self.assertGreater(r["max_prob_diff_all"], 1.75e-7)
        self.assertEqual(r["n_good"], 978)
        for k in ("fp32", "exported", "int8"):
            self.assertAlmostEqual(100 * r[k]["recall"], 87.8, delta=H1)
        self.assertEqual([round(r[k]["fpr"] * 978) for k in ("fp32", "exported", "int8")], [22, 23, 24])
        for k, w in (("fp32", 2.25), ("exported", 2.35), ("int8", 2.45)):
            self.assertAlmostEqual(100 * r[k]["fpr"], w, delta=0.0051)
        drop = 100 * (r["fp32"]["recall"] - min(r["exported"]["recall"], r["int8"]["recall"]))
        self.assertLessEqual(drop, 1.0)
        self.assertEqual(drop, 0.0)
        printed(self, r"\num{1.8e-7}", "$978$", r"$\num{2.25}\%$, $\num{2.35}\%$, $\num{2.45}\%$")

    def test_latency_relations(self):
        r = P_raw.latency_table()
        for b in (1, 64):
            self.assertGreaterEqual(r[b][1], r[b][0])
        self.assertLess(r[1][0], 5.0)

    @reference_numbers
    def test_lighting_and_blur(self):
        r = V.lighting_experiment()
        rows = {"fixed": (0.524, 0.911, 0.979, 0.973, 0.958), "augmented": (0.964, 0.984, 0.986, 0.983, 0.974)}
        for k, want in rows.items():
            got = [r[k][g] for g in (0.6, 0.8, 1.0, 1.2, 1.4)]
            for a, w in zip(got, want):
                self.assertAlmostEqual(a, w, delta=H3, msg=k)
            printed(self, " & ".join(rf"\num{{{w:.3f}}}" for w in want) + r"\\")
        self.assertLess(min(r["fixed"].values()), 0.95)
        self.assertGreaterEqual(min(r["augmented"].values()), 0.95)
        b = V.blur_experiment()
        for L, w in ((1, 0.979), (2, 0.757), (4, 0.551)):
            self.assertAlmostEqual(b[L]["all"], w, delta=H3)
        printed(self, r"\num{0.757}", r"\num{0.551}")


if __name__ == "__main__":
    unittest.main()
