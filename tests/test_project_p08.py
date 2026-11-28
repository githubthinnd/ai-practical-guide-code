"""Reference solution of project P08 (Appendix F). Every number of the simulated server and of the CPU quality experiment is
recomputed and must match the printed value in both languages. The CPU wall-clock measurements (profile, batch knee) were
made on the author's machine; their tests only assert the relations the argument needs, with wide margins."""
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

EXCLUSIVE = True                        # measures wall-clock time: run alone
ROOT = Path(__file__).resolve().parents[2]
DEPENDS = ["book/appendices/project-solutions/p08/vi.tex", "book/appendices/project-solutions/p08/en.tex"]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p08/{lang}.tex").read_text(encoding="utf-8") for lang in ("vi", "en")}

try:
    import numpy as np  # noqa: F401
    import torch  # noqa: F401
    from aiguide import project_p08 as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw, skip=("cpu_knee", "cpu_profile"))
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


class Printed:
    def check(self, value, text, scale=1.0):
        """value * scale rounds to the printed decimal `text`, and `text` appears in both files."""
        dec = len(text.split(".")[1]) if "." in text else 0
        self.assertLessEqual(abs(value * scale - float(text)), 0.5 * 10 ** -dec + 1e-12, msg=text)
        for lang, src in TEX.items():
            self.assertRegex(src, r"(?<![\d.])" + re.escape(text) + r"(?![\d])", msg=f"{text} missing in {lang}.tex")


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM0(unittest.TestCase, Printed):
    @classmethod
    def setUpClass(cls):
        cls.r = P.m0()

    def test_lengths(self):
        L = self.r["lengths"]
        for v, s in ((L["in_mean"], "287.7"), (L["in_p95"], "491"), (L["out_mean"], "253.8"), (L["out_p50"], "176"),
                     (L["out_p95"], "760"), (L["naive_context"], "414.6"), (L["ratio"], "1.134"),
                     (L["biased_context"], "539.9")):
            self.check(v, s)

    def test_sweep_and_slo_batch(self):
        want = {1: ("6.81", "144.5"), 8: ("8.54", "916.7"), 32: ("14.42", "2155"), 64: ("22.21", "2788"),
                128: ("37.43", "3270")}
        for c, (tp, th) in want.items():
            self.check(self.r["sweep"][c]["tpot"], tp, 1e3)
            self.check(self.r["sweep"][c]["tok_s"], th)
        self.assertEqual(self.r["b"], 96)
        at = self.r["at"]
        self.check(at["tpot"], "29.88", 1e3)
        self.check(at["tok_s"], "3090")
        self.check(at["context"], "565.6")
        self.check(at["prefill_share"], "0.300")

    def test_roofline_and_cost(self):
        self.assertEqual(self.r["roof_batch"], {"slo": 214, "memory": 306, "batch": 214})
        self.check(self.r["roof"]["tpot_naive"], "16.68", 1e3)
        self.check(self.r["roof"]["tpot_measured_ctx"], "20.32", 1e3)
        self.check(self.r["roof"]["ttft"], "25.7", 1e3)
        self.check(self.r["full"], "0.180")
        self.assertEqual(self.r["gpus"], 7)
        self.check(self.r["actual"], "0.486")
        from aiguide.serving import selfhost
        s = selfhost()
        self.assertEqual(s["b"], 43)
        self.check(s["full"], "0.385")
        self.check(s["actual"], "0.972")

    def test_open_loop(self):
        self.check(self.r["cap_rps"], "12.18")
        o5, o9 = self.r["open"][0.5], self.r["open"][0.9]
        for v, s in ((o5["ttft_p50"], "44.4"), (o5["ttft_p95"], "84.4"), (o5["tpot"], "11.40"), (o9["ttft_p50"], "63.0"),
                     (o9["ttft_p95"], "136.6"), (o9["tpot"], "23.34")):
            self.check(v, s, 1e3)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM1(unittest.TestCase, Printed):
    @classmethod
    def setUpClass(cls):
        cls.r = P.m1()
        cls.q = P.quality()

    def test_table(self):
        want = {"float16": ("13.4", "6.7", "6.81", 96, "3090", "0.180", "45.2"),
                "int8": ("6.7", "3.35", "3.46", 110, "3579", "0.155", "42.7"),
                "int4-g128": ("3.455", "1.727", "1.84", 117, "3826", "0.145", "42.1")}
        for k, (gb, roof, tp, b, th, cost, mem) in want.items():
            row = self.r[k]
            self.check(row["bytes"], gb, 1e-9)
            self.check(row["roof_ms"], roof)
            self.check(row["tpot1"], tp, 1e3)
            self.check(row["ttft1"], "26.7", 1e3)
            self.assertEqual(row["b"], b)
            self.check(row["tok_s"], th)
            self.check(row["cost"], cost)
            self.check(row["peak_mem"], mem, 1e-9)
            self.assertAlmostEqual(row["tpot1"] * 1e3 - row["roof_ms"], 0.11, delta=0.005)
        self.check(self.r["int4-g128"]["tok_s"] / self.r["float16"]["tok_s"] - 1, "24", 100)
        self.check(self.r["reduction"], "73.0", 100)
        self.check(self.r["needed_eff"], "45.0", 100)

    def test_prefix_cache(self):
        p0, p1 = self.r["prefix"][False], self.r["prefix"][True]
        for v, s in ((p0["ttft1"], "118.2"), (p1["ttft1"], "26.7"), (p0["ttft_b"], "135.0"), (p1["ttft_b"], "43.2"),
                     (p0["tpot_b"], "28.85"), (p1["tpot_b"], "17.98")):
            self.check(v, s, 1e3)
        self.check(p0["tok_s"], "1089")
        self.check(p1["tok_s"], "1756")

    @reference_numbers
    def test_quality(self):
        q = self.q
        self.assertEqual(q["windows"], 1000)
        self.check(q["base"], "1.2804")
        self.check(q["base_half"], "0.0068")
        self.check(q["H"], "1.2782")
        self.check(q["int8"]["diff"] * 1e6, "7.4")
        self.check(q["int8"]["diff_half"] * 1e5, "1.9")
        self.assertLess(abs(q["int8"]["diff"]), q["int8"]["diff_half"])          # interval contains 0
        self.check(q["int4-g32"]["diff"], "0.00078")
        self.check(q["int4-g32"]["diff_half"], "0.00028")
        self.check(q["int4-g32"]["diff"] / q["base_half"], "0.115")


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM2(unittest.TestCase, Printed):
    def test_kernel_tables(self):
        d = P.kernel_table("decode")
        self.check(d["total"], "7.15", 1e3)
        names = list(d["rows"])
        self.assertEqual(names[:3], ["gate_up", "qkv", "down"])
        self.assertEqual(set(names[3:5]), {"o_proj", "attention"})
        for k, s in (("gate_up", "40.4"), ("qkv", "22.5"), ("down", "20.2"), ("o_proj", "7.5"), ("attention", "7.5")):
            self.check(d["rows"][k]["share"], s, 100)
            self.assertAlmostEqual(d["rows"][k]["intensity"], 1.0, delta=0.01)
        p = P.kernel_table("prefill")
        self.check(p["total"], "22.8", 1e3)
        self.assertEqual(list(p["rows"])[:5], ["gate_up", "qkv", "down", "o_proj", "lm_head"])
        for k, s, i in (("gate_up", "43.2", "446"), ("qkv", "24.1", "439"), ("down", "21.6", "437"),
                        ("o_proj", "8.0", "410"), ("lm_head", "2.0", None)):
            self.check(p["rows"][k]["share"], s, 100)
            if i:
                self.check(p["rows"][k]["intensity"], i)

    def test_knee_formula(self):
        self.check(P.knee_prediction(4096, 300e12, 2e12, 2), "161.85")
        self.assertAlmostEqual(P.knee_prediction(8192, 2085e9, 104.2e9, 4), 40.4, delta=0.05)   # the printed CPU run
        times = {16: 6.29e-3, 128: 11.84e-3, 256: 19.58e-3}
        self.assertAlmostEqual(P.knee_from_times(times), 36.1, delta=0.15)      # from the rounded times
        self.check(36.1 / 40.4, "0.89")

    @reference_numbers
    def test_cpu_knee_within_factor_two(self):
        r = P.cpu_knee()
        self.assertGreater(r["peak"] / r["bw"], 5)                    # 20 FLOP/byte on the author's machine
        self.assertLess(r["times"][16], r["times"][256])
        self.assertTrue(0.5 < r["measured"] / r["predicted"] < 2.0)   # 0.66 to 0.90 on the author's machine

    def test_cpu_profile(self):
        r = P.cpu_profile()
        self.assertLess(r["decode"]["median"], r["prefill"]["median"] / 5)   # 0.65 against 16.7 ms
        for ph in ("prefill", "decode"):
            top = [k for k, _ in r[ph]["top"]]
            self.assertIn("aten::addmm", top)
            self.assertIn("aten::bmm", top)
        self.assertIn("aten::cat", [k for k, _ in r["decode"]["top"][:3]])


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestM3(unittest.TestCase, Printed):
    @classmethod
    def setUpClass(cls):
        cls.r = P.m3()

    def test_prices(self):
        pr = self.r["prices"]
        m, s = pr["model"], pr["measured"]
        self.assertEqual((m["batch"], m["binding"]), (260, "slo"))
        self.check(m["in"], "0.0496")
        self.check(m["out"], "0.0641")
        self.assertEqual(s["b"], 117)
        self.check(s["in"], "0.0496")
        self.check(s["out"], "0.0918")
        self.assertLess(abs(pr["dev_in"]), 0.001)
        self.check(pr["dev_out"], "43.2", 100)
        self.assertEqual(pr["biased_batch"]["batch"], 199)
        self.check(pr["bias_out"], "0.0835")
        self.check(s["out"] / pr["bias_out"] - 1, "10.0", 100)
        self.assertAlmostEqual(s["batch"], 113, delta=0.5)
        self.check(pr["same_out"], "0.0910")
        self.check(s["out"] / pr["same_out"] - 1, "0.8", 100)

    def test_kv(self):
        kv = self.r["kv"]
        self.assertEqual(kv["contiguous"]["batch"], 62)
        self.check(kv["contiguous"]["tokens_per_s"], "4016")
        self.check(kv["paged"]["batch"], "236.2")
        self.assertEqual(kv["paged"]["preemptions"], 4773)
        self.check(kv["paged"]["tokens_per_s"], "4703")
        self.check(kv["paged_wm"]["batch"], "212.0")
        self.assertEqual(kv["paged_wm"]["preemptions"], 0)
        self.check(kv["paged_wm"]["tokens_per_s"], "5854")

    def test_plan(self):
        pl = self.r["plan"]
        self.check(pl["per_gpu"], "3826")
        self.assertEqual((pl["need"], pl["n"], pl["spare"]), (16, 19, 3))
        self.check(pl["p_need"], "0.7238")
        self.check(pl["p_n"], "0.9995")

    def test_load(self):
        want = {"unlimited": ["3.02"] + ["0"] * 7,
                "none": ["86.22", "88.44", "88.02", "86.18", "87.80", "89.34", "77.96", "80.46"],
                "shed": ["98.80", "99.48", "99.54", "99.20", "100.22", "99.94", "80.86", "79.22"]}
        for pol, ws in want.items():
            got = self.r["load"][pol]["windows"]
            for v, s in zip(got, ws):
                self.check(v, s)
        self.check(self.r["load"]["none"]["overload_mean"], "87.96")
        self.check(self.r["load"]["shed"]["overload_mean"], "99.68")
        self.assertGreaterEqual(self.r["load"]["shed"]["overload_mean"], 90)


if __name__ == "__main__":
    unittest.main()
