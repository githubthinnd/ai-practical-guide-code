"""Appendix E, part hpc: every number printed in the [C] solutions is recomputed with the chapters' functions
(aiguide.gpu, aiguide.distributed, aiguide.infra) and must appear in both language versions of the fragment."""
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/solutions/hpc/vi.tex", "book/appendices/solutions/hpc/en.tex"]

try:
    import numpy  # noqa: F401
    from aiguide import solutions_hpc as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

ROOT = Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]


@unittest.skipUnless(HAVE, "needs numpy (code/.venv)")
class Base(unittest.TestCase):
    def printed(self, value: float, text: str):
        """\\num{text} is in both files and equals value rounded to the decimals (or significant digits) shown."""
        mant, _, exp = text.partition("e")
        places = len(mant.split(".")[1]) if "." in mant else 0
        scale = 10 ** int(exp) if exp else 1
        self.assertAlmostEqual(value, float(text), delta=0.5 * 10 ** -places * scale * 1.0001, msg=text)
        self.present(f"\\num{{{text}}}")

    def present(self, s: str):
        for t in TEXTS:
            self.assertIn(s, t, msg=s)


class TestGPU(Base):
    def test_c1_grid(self):
        r = S.gpu_c1()
        self.assertTrue(r["all_done"])
        self.assertEqual((r["grid"], r["threads"], r["idle"]), (782, 100096, 96))
        self.assertEqual((r["grid2"], r["blocks2"], r["threads2"], r["idle2"]), (63, 3969, 1016064, 16064))
        for s in ("100096", "3969", "1016064", "16064"):
            self.present(f"\\num{{{s}}}")

    def test_c2_intensity(self):
        r = S.gpu_c2()
        self.printed(r["I1"], "0.9998")
        self.printed(r["I512"], "455.11")
        self.printed(r["b_star"], "155.7")
        self.assertEqual((r["bound1"], r["bound512"]), ("memory", "compute"))

    def test_c3_formats(self):
        r = S.gpu_c3()
        e = r["e5m2"]
        self.assertEqual((r["bias"], e["eps"], e["max"]), (15, 0.25, 57344.0))
        self.printed(e["eps"], "0.25")
        self.present("\\num{57344}")
        self.printed(e["min_normal"], "6.10e-5")
        self.assertEqual((r["e4m3_general"], r["e4m3"]), (240.0, 448.0))
        self.present("= 240")
        self.present("= 448")


class TestDistributed(Base):
    def test_c1_ring(self):
        r = S.dist_c1()
        self.printed(r["sent"] / 1e9, "26.25")
        self.printed(r["latency"], "0.00015")
        self.printed(r["bw_time"], "0.2625")
        self.printed(r["time"], "0.263")
        self.assertEqual((r["root_in"], r["root_total"]), (210e9, 420e9))
        self.printed(r["root_in_time"], "2.1")
        self.assertEqual(r["ratio_bytes"], 16.0)
        self.assertEqual(round(r["ratio_time"]), 8)

    def test_c2_zero(self):
        r = S.dist_c2()
        m, a = r["mem"], r["with_act"]
        self.assertEqual((m["baseline"], m["os_g_p"], a["baseline"], a["os_g_p"]), (208e9, 13e9, 238e9, 43e9))
        self.printed(m["os"] / 1e9, "61.75")
        self.printed(m["os_g"] / 1e9, "37.375")
        self.printed(a["os"] / 1e9, "91.75")
        self.printed(a["os_g"] / 1e9, "67.375")
        self.printed(13e9 * 12 / 16 / 1e9, "9.75")
        self.printed(13e9 * 14 / 16 / 1e9, "11.375")
        self.assertEqual(r["fits"], {"baseline": False, "os": False, "os_g": True, "os_g_p": True})

    def test_c3_bubble(self):
        r = S.dist_c3()
        self.assertEqual(r["m"], 134)
        self.assertAlmostEqual(r["bubble_prev"], 0.05, places=12)
        self.printed(r["bubble"], "0.0496")
        self.assertAlmostEqual(float(r["sim_idle"]), r["bubble"], places=12)
        self.assertEqual((r["gpipe"], r["onef1b"]), (134, 8))


class TestInferenceAtScale(Base):
    def test_c1_paged(self):
        r = S.scale_c1()
        self.assertEqual(r["capacity"], 127029)
        self.assertEqual([(r[B]["waste"], r[B]["fit"]) for B in (16, 64, 256)], [(8, 126), (24, 124), (24, 124)])
        self.assertEqual((r[16]["blocks"], r[64]["blocks"], r[256]["blocks"]), (63, 16, 4))
        self.assertEqual((r["contig"]["waste"], r["contig"]["fit"]), (3096, 31))
        self.present("\\num{3096}")
        self.present("\\num{7939}")
        self.assertEqual(round(100 * 3096 / 4096), 76)

    def test_c2_cost(self):
        r = S.scale_c2()
        c = r["r4096"]
        self.assertEqual((r["lim"]["slo"], r["lim"]["memory"], c["binding"]), (40, 31, "memory"))
        self.printed(c["tpot_ms"], "39.99")
        self.printed(c["out_tok_s"], "775.3")
        self.printed(c["out_cost"], "0.717")
        self.printed(c["in_cost"], "0.0496")
        self.printed(c["ratio"], "14.4")
        self.printed(r["r1024"]["out_cost"], "0.179")
        self.printed(r["r1024"]["ratio"], "3.61")
        self.assertEqual(31 * 4096, 124 * 1024)

    def test_c3_redundancy(self):
        r = S.scale_c3()
        self.assertEqual((r["n"], r["spare"], r["ref_n"]), (43, 3, 17))
        self.printed(100 * r["overhead"], "7.5")
        for n, s in ((40, "0.6690"), (41, "0.9366"), (42, "0.9914"), (43, "0.9991")):
            self.printed(r["avail"][n], s)
        self.assertEqual(round(100 * r["ref_overhead"]), 21)


# ==================================================================== [N] exercises
CHAPTER_DT = ROOT / "book/parts/hpc/distributed-training/vi.tex"


class TestNGPU(Base):
    def test_n1_tiling(self):
        import math as m
        r = S.gpu_n1()
        for T, loads in r["loads"].items():
            self.assertEqual(loads, 2 * 64 ** 3 // T)
            self.present(f"\\num{{{loads}}}")
        self.assertAlmostEqual(r["intensity"][32], 6.4)
        self.assertEqual((r["T_need"], r["numbers"], r["bytes"]), (300, 270000, 540000))
        self.present("\\num{270000}")
        self.present("\\num{540000}")
        self.assertAlmostEqual(300 / 2, 150)
        self.assertAlmostEqual(m.sqrt(2) * 1, m.sqrt(2))

    def test_n2_online_invariant(self):
        import numpy as np
        rng = np.random.default_rng(1)
        s, v = rng.normal(0, 3, 23), rng.normal(size=(23, 3))
        for block in (1, 5, 7, 23):
            rows = S.online_softmax_trace(s, v, block)
            for m, l, o, m_true, l_true, o_true in rows:
                self.assertEqual(m, m_true)
                self.assertAlmostEqual(l, l_true, places=12)
                self.assertLess(np.abs(o - o_true).max(), 1e-12)
                self.assertGreaterEqual(l, 1.0)
            m, l, o = rows[-1][:3]
            p = np.exp(s - s.max())
            self.assertLess(np.abs(o / l - p @ v / p.sum()).max(), 1e-12)

    def test_n3_tiled_attention(self):
        r = S.gpu_n3()
        self.assertEqual(r["mem"], {64: 20608, 128: 33024, 256: 57856})
        self.assertEqual(r["traffic"], {64: 34078720, 128: 17301504, 256: 8912896})
        self.assertEqual((r["bq_star"], r["mem_star"], r["traffic_star"]), (126, 32636, 17825792))
        self.assertGreater(S.tiled_attention_memory(127, 64, 64), 32768)
        self.assertEqual((r["dao"], r["standard"]), (8388608, 68157440))
        for x in (20608, 33024, 57856, 34078720, 17301504, 8912896, 32636, 17825792, 8388608, 68157440, 32768):
            self.present(f"\\num{{{x}}}")
        # Theta(N^2 d^2 / M): traffic between 4 N^2 d^2 / M and a constant times it, for B_k <= d and M >= 4 B_k d
        for N, d, Bk, M in ((4096, 64, 64, 2 ** 15), (8192, 128, 32, 2 ** 16), (16384, 64, 16, 2 ** 17)):
            bq = (M - 2 * Bk * d) // (2 * d + Bk + 2)
            tr = S.tiled_attention_traffic(N, d, bq)
            self.assertGreaterEqual(tr, 4 * N * N * d * d / M)
            self.assertLessEqual(tr, 16 * N * N * d * d / M)


class TestNDistributed(Base):
    def test_n2_bubble(self):
        self.assertEqual(S.gpipe_makespan(4, 4)["makespan"], 14)
        self.assertEqual(S.gpipe_makespan(4, 4, 1, 2)["makespan"], 21)
        for p, m in ((4, 4), (4, 8), (4, 16), (4, 32), (8, 8), (8, 32), (3, 5)):
            for tb in (1, 2, 3):
                r = S.gpipe_makespan(p, m, 1, tb)
                self.assertEqual(r["makespan"], (1 + tb) * (m + p - 1))
                self.assertAlmostEqual(r["idle"], (p - 1) / (m + p - 1))

    def test_n3_checkpoint(self):
        import math as m
        tau = m.sqrt(2 * 0.1 * 10)
        self.printed(tau, "1.414")
        f = 0.1 / tau + tau / 20
        self.printed(f, "0.1414")
        self.assertAlmostEqual(f, m.sqrt(0.02))
        self.printed(f / (1 + f), "0.124")
        exact = ["0.298", "0.191", "0.140", "0.135", "0.144", "0.211"]
        sim = ["0.298", "0.192", "0.140", "0.135", "0.144", "0.210"]
        chapter = CHAPTER_DT.read_text(encoding="utf-8")
        row = chapter.split("Mô phỏng & ")[1].split("\\\\")[0]
        self.assertEqual(row, " & ".join(f"\\num{{{s}}}" for s in sim))
        for t, e, s in zip((0.25, 0.5, 1.0, tau, 2.0, 4.0), exact, sim):
            self.printed(S.checkpoint_exact_waste(t), e)
            self.present(f"\\num{{{s}}}")
            self.assertLess(abs(S.checkpoint_exact_waste(t) - float(s)), 0.0015)
        first4 = (0.1 / 4 + 4 / 20) / (1 + 0.1 / 4 + 4 / 20)
        self.printed(S.checkpoint_exact_waste(4.0) - first4, "0.027")
        self.printed(S.checkpoint_exact_optimum(), "1.35")
        # the expected time to an uninterrupted window of length L is M (e^{L/M} - 1)
        import numpy as np
        rng = np.random.default_rng(0)
        L, M = 2.0, 10.0
        times = []
        for _ in range(20000):
            t = 0.0
            while True:
                x = rng.exponential(M)
                if x >= L:
                    t += L
                    break
                t += x
            times.append(t)
        self.assertAlmostEqual(np.mean(times), M * m.expm1(L / M), delta=0.02)


class TestNInference(Base):
    def test_n1_block_waste(self):
        import itertools
        for B in (1, 4, 16):
            self.assertAlmostEqual(sum((-l) % B for l in range(B)) / B, (B - 1) / 2)
        for q in (1 / 256, 1 / 16, 0.25, 0.5):
            self.assertAlmostEqual(S.geometric_block_waste(q, 16), S.geometric_block_waste_sum(q, 16, 20000), places=8)
            self.assertGreater(S.geometric_block_waste(q, 16), 7.5)
        for q, s in ((1 / 256, "7.58"), (1 / 16, "8.85"), (0.25, "12.16")):
            self.printed(S.geometric_block_waste(q, 16), s)
        self.assertAlmostEqual(S.geometric_block_waste(0.999999, 16), 15, places=3)
        self.printed(7.5, "7.5")

    def test_n2_tp(self):
        r = S.tp_optimum()
        self.printed(r["t_star"], "6.61")
        self.printed(r["lat_star"], "19.57")
        self.assertAlmostEqual((r["read_ms_1"], r["comm_unit_ms"]), (70.0, 1.6))
        self.printed(r["comm_unit_ms"], "1.6")
        for t, s in ((2, "36.6"), (4, "22.3"), (8, "19.95"), (7, "19.60")):
            self.printed(r["lat"][t], s)
        self.assertEqual(min(r["lat"], key=r["lat"].get), 7)
        self.assertEqual(min((2, 4, 8), key=lambda t: r["table"][t]["total_ms"]), 8)
        self.printed(r["table"][8]["total_ms"] - r["lat"][8], "0.015")
        self.printed(r["table"][8]["total_ms"], "19.97")
        self.printed(r["table"][4]["total_ms"] - r["table"][8]["total_ms"], "2.3")
        self.assertNotEqual(8192 % 7, 0)
        self.assertEqual(8192, 2 ** 13)

    def test_n3_retry(self):
        from aiguide import infra
        for lam in (50, 100, 110, 200):
            for r_ in (0, 1, 3):
                self.assertAlmostEqual(infra.retry_equilibrium(lam, 100, r_, 0.0)["goodput"], min(lam, 100), places=6)
                if lam > 100:
                    f = (1 - 100 / lam) ** (1 / (r_ + 1))
                    self.assertAlmostEqual(S.retry_fixed_point_map(f, lam, 100, r_, 0.0), f, places=12)
        for lam in (40, 60, 110, 300):
            for r_ in (0, 1, 3):
                for w in (0.1, 0.5, 0.9):
                    collapsed = S.retry_fixed_point_map(1.0, lam, 100, r_, w) == 1.0
                    self.assertEqual(collapsed, w * (r_ + 1) * lam >= 100, (lam, r_, w))
                self.assertLess(S.retry_fixed_point_map(1.0, lam, 100, r_, 0.0), 1.0)
        self.assertAlmostEqual(110 * (1 - S.retry_fixed_point_map(0.0, 110, 100, 0, 0.5)), 90)
        self.assertEqual(S.retry_fixed_point_map(0.0, 60, 100, 3, 0.5), 0.0)


if __name__ == "__main__":
    unittest.main()
