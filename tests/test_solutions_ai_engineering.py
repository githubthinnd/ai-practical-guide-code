"""Appendix E, part "AI Engineering and MLOps": every number printed in the worked answers is recomputed (with the
chapters' own functions where the exercise names them) and must appear in both language versions."""
import math
import pathlib
import unittest
from aiguide.refplatform import reference_numbers

DEPENDS = ["book/appendices/solutions/ai-engineering/vi.tex", "book/appendices/solutions/ai-engineering/en.tex"]
ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    import torch  # noqa: F401
    from aiguide import solutions_ai_engineering as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


class Printed(unittest.TestCase):
    def shown(self, text):
        for t, path in zip(TEXTS, DEPENDS):
            self.assertIn(text, t, msg=f"{text!r} missing from {path}")

    def num(self, value, printed, places=None):
        """value rounds to the printed decimal string, and \\num{printed} appears in both files."""
        if places is None:
            places = len(printed.split(".")[1]) if "." in printed else 0
        self.assertAlmostEqual(value, float(printed), delta=0.5 * 10 ** -places + 1e-12, msg=printed)
        self.shown(f"\\num{{{printed}}}")

    def plain(self, value, printed):
        """value rounds to an integer printed as $printed$ (or inside a formula)."""
        self.assertAlmostEqual(value, float(printed), delta=0.5 + 1e-12, msg=printed)
        self.shown(printed)


@unittest.skipUnless(HAVE, "needs numpy, scipy and torch")
class TestAIEngineering(Printed):
    def test_problem_framing(self):
        r = S.problem_framing_c1()
        self.num(r["p_star"], "0.3333")
        self.assertAlmostEqual(r["per_contact"], 30)
        self.shown("200 \\cdot 30")
        self.num(r["profit"], "6000")
        r = S.problem_framing_c2()
        self.num(r["break_even"], "2000000")
        (v1, a1, s1), (v5, a5, s5) = r["rows"]
        for v, p in ((a1, "5000"), (s1, "9000"), (a5, "25000"), (s5, "13000"), (a5 - s5, "12000")):
            self.assertEqual(round(v), int(p))
        for p in ("5000", "9000", "25000", "13000", "12000"):
            self.shown(f"\\num{{{p}}}")
        r = S.problem_framing_c3()
        self.assertEqual((r["e3"], r["e2"], r["e1"], r["base"]), (1200, 400, 230, 125))
        self.assertAlmostEqual(r["upfront_max"], 105)
        self.assertAlmostEqual(r["reach3"], 0.35)
        self.assertAlmostEqual(r["in_stage_max"], 300)
        self.shown("105/\\num{0.35} = 300")

    def test_data_engineering(self):
        r = S.data_engineering_c1()
        self.assertEqual(r["row"], 1.2e9)
        self.assertEqual(r["col"], 1.6e8)
        self.num(r["part"], "2307692")
        self.num(r["part"] / 1e6, "2.31")
        self.assertAlmostEqual(r["row_over_part"], 520)
        self.num(r["col_over_part"], "69.3")
        r = S.data_engineering_c2()
        self.assertEqual((r["emitted"], r["dropped"], r["watermark"]), ({}, 0, 30))
        self.assertEqual(r["open"], {0: 4, 1: 2, 2: 1})
        self.assertEqual(r["first_close_event_time"], 160)
        r = S.data_engineering_c3()
        self.num(r["equal"], "0.972")
        self.num(r["mixed"], "0.792")
        self.num(r["mixed_pairs"], "1.44")
        self.num(r["mixed_triple"] / 2, "0.324")

    def test_ml_system_design(self):
        r = S.ml_system_design_c1()
        self.num(r["chain"], "0.9969023")
        self.num(r["chain"], "0.9969")
        self.num(r["down"], "133.8")
        self.num(r["store2"], "0.999996")
        self.num(r["chain2"], "0.9988961")
        self.num(r["chain2"], "0.9989")
        self.num(r["down2"], "47.7")
        r = S.ml_system_design_c2()
        self.num(r["late"], "0.979382")
        self.num(r["wait"], "0.940025")
        self.num(r["six_hourly"], "0.9206")
        self.num(100 * r["six_hourly"], "92.1")
        self.num(100 * r["nightly"], "75.5")
        self.num(100 * (r["six_hourly"] - r["nightly"]), "16.6")
        self.num(100 * r["streaming"], "97.9")
        r = S.ml_system_design_c3()
        self.assertAlmostEqual(r[20.0]["mean_ms"], 50)
        self.assertAlmostEqual(r[36.0]["mean_ms"], 250)
        for lam, p in ((20.0, "149.8"), (36.0, "748.9")):
            self.assertAlmostEqual(r[lam]["p95_ms"], r[lam]["p95_chapter_ms"], places=6)
            self.num(r[lam]["p95_ms"], p)
        self.assertAlmostEqual(r[36.0]["p95_ms"] / r[20.0]["p95_ms"], 5)
        self.num(math.log(20), "2.996")
        self.num(r["rate_gap"], "14.98")
        self.num(r["lam_max"], "25.02")
        self.num(r["lam_max"], "25.0")
        self.assertAlmostEqual(r["p95_at_max_ms"], 200, places=6)
        self.assertEqual(round(100 * r["lam_max"] / 40), 63)

    def test_mlops(self):
        r = S.mlops_c1()
        self.assertEqual(r["parts"], {"data": 5, "model": 2, "infra": 3, "monitoring": 0})
        self.assertEqual((r["total"], r["score"]), (10, 0))
        r = S.mlops_c2()
        self.num(r["step"], "117.6")
        self.num(r["restart"], "151.4")
        self.num(r["weighted"], "79.04")
        self.num(r["all_pass"], "0.522006")
        self.num(100 * r["all_pass"], "52.2")
        r = S.mlops_c3()
        self.assertEqual((r["serial"], r["critical"], r["old_critical"], len(r["rerun"])), (151, 121, 136, 10))

    def test_deployment_serving(self):
        r = S.deployment_serving_c1()
        self.assertEqual((r["capacity"], r["backlog"], r["wait"], r["clear"]), (150, 3000, 20, 60))
        r = S.deployment_serving_c2()
        self.num(r["n"], "5100")
        self.assertAlmostEqual(r["seconds"], 510)
        self.num(r["minutes"], "8.5")
        p0, p1 = 0.005, 0.01
        pb = (p0 + p1) / 2
        a, b = math.sqrt(2 * pb * (1 - pb)), math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
        self.num(a, "0.122014")
        self.num(b, "0.121963")
        self.num((1.645 * a + 1.282 * b) / (p1 - p0), "71.414")
        r = S.deployment_serving_c3()
        self.num(r["minutes"], "20.16")
        self.num(r["burn"], "5.6")
        self.assertAlmostEqual(0.05 * 30 * 24 / 6, 6)

    def test_monitoring(self):
        r = S.monitoring_c1()
        for v, p in zip(r["terms"], ("0.1374", "0.0112", "0.0091", "0.0705")):
            self.num(v, p)
        self.num(r["psi"], "0.2282")
        self.num(r["null"], "0.03")
        self.num(r["ratio"], "7.6")
        self.num(r["psi_95"], "0.0781")
        r = S.monitoring_c2()
        self.num(r["error_rate"], "0.024")
        self.num(r["burn"], "4.8")
        self.num(r["spent"], "0.04")
        self.assertEqual(round(30 / r["burn"]), 6)
        r = S.monitoring_c3()
        self.num(r["coef"], "0.068")
        self.num(r["quality"], "0.8824")
        self.num(r["quality"], "0.882")
        self.assertAlmostEqual(r["check"], 0.60)

    def test_genai_evaluation(self):
        r = S.genai_evaluation_c1()
        self.num(r["within"], "0.1475")
        self.num(r["300x1"], "0.0250")
        self.num(r["300x3"], "0.0172")
        self.num(r["900x1"], "0.0144")
        r = S.genai_evaluation_c2()
        self.num(r["p_o"], "0.80")
        self.num(r["r1"], "0.725")
        self.num(r["r2"], "0.675")
        self.num(r["p_e"], "0.57875")
        self.num(r["p_e"], "0.579")
        self.num(r["kappa"], "0.525")
        self.assertAlmostEqual(r["kappa"], r["kappa_chapter"])
        r = S.genai_evaluation_c3()
        self.num(r["corrected"], "0.667")
        self.num(r["gain"], "1.33")
        self.assertAlmostEqual(r["weak_gain"], 10)
        self.num(r["weak_at"], "0.5")
        self.num(r["weak_minus"], "0.3")
        self.num(r["weak_plus"], "0.7")

    def test_model_optimization(self):
        r = S.model_optimization_c1()
        q8, q4 = r[8], r[4]
        self.assertEqual(q8["q"], [85, -28, 7, -127])
        self.assertEqual(q4["q"], [5, -2, 0, -7])
        self.num(q8["scale"], "0.0070866")
        self.num(q4["scale"], "0.128571")
        for v, p in zip(q8["ratio"][:3], ("84.667", "-28.222", "7.056")):
            self.num(v, p)
        for v, p in zip(q4["ratio"][:3], ("4.667", "-1.556", "0.389")):
            self.num(v, p)
        for v, p in zip(q8["hat"][:3], ("0.602362", "-0.198425", "0.049606")):
            self.num(v, p)
        for v, p in zip(q4["hat"][:2], ("0.642857", "-0.257143")):
            self.num(v, p)
        for v, p in zip(q8["err"][:3], ("0.002362", "0.001575", "0.000394")):
            self.num(v, p)
        for v, p in zip(q4["err"][:3], ("0.042857", "0.057143", "0.05")):
            self.num(v, p)
        self.num(q8["max_err"], "0.002362")
        self.num(q8["half"], "0.003543")
        self.num(q4["max_err"], "0.057143")
        self.num(q4["half"], "0.064286")
        self.assertLess(q8["max_err"], q8["half"])
        self.assertLess(q4["max_err"], q4["half"])
        r = S.model_optimization_c2()
        self.assertAlmostEqual(r["float16"]["gb"], 26)
        self.assertAlmostEqual(r["float16"]["ms"], 13)
        self.num(r["int8"]["bytes_per"], "1.03125")
        self.num(r["int4"]["bytes_per"], "0.53125")
        self.num(r["int8"]["gb"], "13.41")
        self.num(r["int4"]["gb"], "6.91")
        self.num(r["int8"]["ms"], "6.70")
        self.num(r["int4"]["ms"], "3.45")
        self.num(2 / 64, "0.03125")
        self.assertTrue(all(v["fits"] for v in r.values()))
        self.assertAlmostEqual(80 - r["float16"]["gb"], 54)
        r = S.model_optimization_c3()
        for v, p in zip(r["t1"], ("0.9094", "0.0453", "0.0453")):
            self.num(v, p)
        for v, p in zip(r["t4"], ("0.5142", "0.2429", "0.2429")):
            self.num(v, p)
        self.num(r["den1"], "22.0855")
        self.num(r["den4"], "4.1170")
        self.num(r["h1"], "0.367")
        self.num(r["h4"], "1.029")
        self.num(r["h_max"], "1.099")


@unittest.skipUnless(HAVE, "needs numpy, scipy and torch")
class TestAIEngineeringAdvanced(Printed):
    """[N] exercises: numbers printed in the proofs, and numerical checks of the propositions proved."""

    def test_problem_framing_n(self):
        r = S.problem_framing_n2()
        self.num(r["index"][0], "166.7")
        self.assertAlmostEqual(r["index"][1], 400)
        self.assertAlmostEqual(r["index"][2], 1500)
        self.assertEqual(r["index"], sorted(r["index"]))
        expect = {(0, 1, 2): 125, (1, 0, 2): 90, (0, 2, 1): 48, (1, 2, 0): 50, (2, 0, 1): -32, (2, 1, 0): -60}
        for perm, v in expect.items():
            self.assertAlmostEqual(r["orders"][perm], v)
        self.assertEqual(max(r["orders"], key=r["orders"].get), (0, 1, 2))
        self.assertAlmostEqual(125 - 90, 35)
        self.assertAlmostEqual(125 - 48, 77)
        for p in ("(1, 2, 3)&: 125", "(2, 1, 3)&: 90", "(1, 3, 2)&: 48", "(2, 3, 1)&: 50", "(3, 1, 2)&: -32", "(3, 2, 1)&: -60"):
            self.shown(p)
        # pairwise criterion against brute force on random pairs
        import random
        rng = random.Random(0)
        for _ in range(500):
            (c1, p1), (c2, p2) = [(rng.uniform(1, 100), rng.uniform(0, 0.95)) for _ in range(2)]
            e12 = -c1 + p1 * (-c2 + p2 * 1000)
            e21 = -c2 + p2 * (-c1 + p1 * 1000)
            self.assertEqual(e12 > e21, c1 / (1 - p1) < c2 / (1 - p2))
        r = S.problem_framing_n3()
        self.num(r["exponent"], "1.282")
        self.num(r["factor"], "2.43")
        self.num(r["n_half"], "1469")
        a, b = 3.0, 0.78
        n = (a / 0.01) ** (1 / b)
        self.assertAlmostEqual(a * n ** (-b), 0.01)

    def test_data_engineering_n(self):
        r = S.data_engineering_n1()
        self.num(r["majority"], "0.898")
        self.assertAlmostEqual(r["o1"], 19)
        self.assertAlmostEqual(r["o23"], 6)
        self.shown("o_2 o_3 = 4 \\cdot \\num{1.5} = 6")
        import random
        rng = random.Random(0)
        for _ in range(2000):
            p = rng.uniform(0.5001, 0.9999)
            self.assertGreater(S.majority3(p, p, p), p)
            self.assertAlmostEqual(S.majority3(p, p, p) - p, p * (1 - p) * (2 * p - 1))
            t = sorted((rng.uniform(0.5001, 0.9999) for _ in range(3)), reverse=True)
            o = [x / (1 - x) for x in t]
            self.assertEqual(S.majority3(*t) < t[0], o[1] * o[2] < o[0])
        r = S.data_engineering_n2()
        self.num(r["p_chunk"], "0.0952")
        self.num(r["expected"], "376103")
        self.assertEqual(round(376600 - r["expected"], -2), 500)
        r = S.data_engineering_n3()
        self.num(r["bound"], "4.3e-54", places=55)
        self.assertLess(r["pairs_bound"], r["bound"])
        self.assertAlmostEqual(r["two257"] / 1e77, 2.32, places=2)
        self.shown("\\num{2.32e77}")

    def test_ml_system_design_n(self):
        r = S.ml_system_design_n1()
        six, night = r[(6, 1)], r[(24, 2)]
        self.num(six["exact"], "0.9206")
        self.num(six["approx"], "0.9200")
        self.num(six["ratio"], "1.00065")
        self.num(night["exact"], "0.7548")
        self.num(night["approx"], "0.7470")
        self.num(night["ratio"], "1.0104")
        for v in r.values():
            self.assertAlmostEqual(v["ratio"], v["series"], places=4)
            self.assertGreater(v["ratio"], 1)
        from aiguide.system_design import in_time
        vals = [in_time(T, 1, 48) for T in (0.5, 1, 2, 6, 12, 24, 48)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))
        r = S.ml_system_design_n2()
        t, mc, closed = r["rows"][1]
        self.assertEqual(t, 0.05)
        self.num(closed, "0.6004")
        self.num(mc, "0.5995")
        for _, mc, closed in r["rows"]:
            self.assertAlmostEqual(mc, closed, delta=0.003)
        for got, want in r["c1"]:
            self.assertAlmostEqual(got, want)
        self.shown("\\num{400000}")

    def test_mlops_n(self):
        r = S.mlops_n1()
        self.assertGreater(r["min_gap"], -1e-9)
        from aiguide.mlops import expected_time
        self.num(expected_time([20, 30, 60], 0.1, True), "122.2")
        self.num(expected_time([20, 30, 60], 0.1, False), "131.1")
        r = S.mlops_n2()
        rows = {k: (e, a) for k, e, a in r["rows"]}
        means = [e for _, e, _ in r["rows"]]
        self.assertTrue(all(a < b for a, b in zip(means, means[1:])))
        self.assertTrue(all(e < a for e, a in rows.values()))
        self.num(rows[10][0], "1.539")
        self.num(rows[50][0], "2.249")
        self.num(rows[10][1], "2.146")
        self.num(rows[50][1], "2.797")
        self.assertEqual(r["n1"], 92)
        self.num(r["se"], "0.033")
        self.num(r["iid_inflation_50"], "0.073")
        self.assertAlmostEqual(0.698 - 0.694, 0.004)
        r = S.mlops_n3()
        self.assertEqual(r["auc"], r["auc_cubed"])
        self.assertAlmostEqual(r["auc"], r["auc_bal"], places=4)
        self.num(r["shift"], "1.177")
        self.num(r["log_ratio"], "1.176")
        self.assertLess(r["slope_gap"], 0.004)
        self.shown("\\num{0.004}")
        self.num(r["chapter_odds"], "4.49")
        self.num(r["chapter_shift"], "1.50")
        self.shown("\\num{20000}")

    def test_deployment_serving_n(self):
        r = S.deployment_serving_n1()
        self.num(r[100]["fixed"], "0.889")
        self.num(r[300]["fixed"], "3.43")
        self.assertAlmostEqual(r[600]["fixed"], 12)
        self.assertEqual([r[l]["smallest"] for l in (100, 300, 600)], [1, 4, 13])
        a, beta = 0.008, 0.001
        for lam in (100, 300, 600):
            b = r[lam]["smallest"]
            self.assertGreater(b / (a + beta * b), lam)
            self.assertLessEqual((b - 1) / (a + beta * (b - 1)), lam + 1e-9)
        self.assertAlmostEqual(12 / (a + beta * 12), 600)
        r = S.deployment_serving_n2()
        for f, looks, share in ((0.01, 43, "30.3"), (0.05, 9, "17.3"), (0.20, 3, "8.9")):
            self.assertEqual(r[f]["looks"], looks)
            self.num(100 * r[f]["false_rollback"], share)
        self.assertAlmostEqual(0.5 * 100 * 60, 3000)
        self.assertAlmostEqual(2530 * 0.01, 25.3)
        r = S.deployment_serving_n3()
        self.assertAlmostEqual(r["ideal"], 0.9)
        self.assertAlmostEqual(r["refined"], 0.96)
        self.assertAlmostEqual(r["closed_requests"], 500)
        self.num(100 * r["closed_share"], "0.2")
        self.shown("= 1 + \\num{0.01} - \\num{0.05} = \\num{0.96}")

    @reference_numbers
    def test_monitoring_n(self):
        r = S.monitoring_n1()
        self.num(r["mean"], "0.0107")
        self.num(r["formula"], "0.0108")
        self.num(r["above95"], "0.0515")
        self.num(r["chi2_95"], "16.92")
        r = S.monitoring_n2()
        self.num(r["tau2"], "1.2025")
        self.num(r["zq"], "1.2816")
        self.num(r["m_raw"], "1298.6")
        self.assertEqual(r["m"], 1299)
        self.shown("\\num{1299}")
        self.assertGreaterEqual(r["power_m"], 0.9)
        self.assertLess(r["power_m_minus"], 0.9)
        self.num(r["exact_m"], "0.9004")
        self.assertEqual(r["m_simple"], 1240)
        self.shown("\\num{1240}")
        self.num(r["exact_simple"], "0.877")

    def test_genai_evaluation_n(self):
        r = S.genai_evaluation_n1()
        self.num(r["p"], "0.80425")
        self.num(r["D"], "0.55")
        self.assertAlmostEqual(r["t1"] * 1e4, 1.574, delta=0.0005)
        self.assertAlmostEqual(r["t2"] * 1e4, 1.746, delta=0.0005)
        self.assertAlmostEqual(r["t3"] * 1e4, 3.180, delta=0.0005)
        for p in ("1.574e-4", "1.746e-4", "3.180e-4"):
            self.shown(f"\\num{{{p}}}")
        self.num(r["se_total"], "0.0464")
        self.num(r["se_eval"], "0.0228")
        self.num(100 * r["coverage"], "66.5")
        self.assertEqual(round(100 * (r["t2"] + r["t3"]) / (r["t1"] + r["t2"] + r["t3"])), 76)
        self.shown("$76\\%$")
        r = S.genai_evaluation_n2()
        self.num(r["conflict"], "0.300")
        self.num(r["redrawn"], "0.545")
        self.assertAlmostEqual(r["corrected"], 0.5, delta=0.01)

    def test_model_optimization_n(self):
        r = S.model_optimization_n1()
        for s, p in ((1.0, "1.000"), (2.0, "0.991"), (4.0, "0.648"), (8.0, "0.187")):
            self.num(r[s]["ratio"], p)
            self.assertLessEqual(r[s]["mse"], 1.0)
        self.num(math.sqrt(12), "3.46")
        r = S.model_optimization_n2()
        printed = {1.0: ("-0.283", "0.163", "0.120"), 2.0: ("-0.326", "0.104", "0.221"), 10.0: ("-0.337", "0.022", "0.315")}
        for T, ps in printed.items():
            for a, c, p in zip(r[T]["autograd"], r[T]["closed"], ps):
                self.assertAlmostEqual(a, c, places=12)
                self.num(a, p)
        for v, p in zip(r["limit"], ("-0.333", "0", "0.333")):
            self.assertAlmostEqual(v, float(p), delta=0.0005)
        r = S.model_optimization_n3()
        for h, s_ in zip(r["hard"], r["soft"]):
            self.assertAlmostEqual(h, s_, delta=0.003)
        self.num(r["noise"], "0.54")
        self.assertEqual(r["tokens"], 1024000)
        self.shown("2000 \\cdot 8 \\cdot 64 = \\num{1024000}")


# ---------------------------------------------- [A] exercises: reference solutions
try:
    from aiguide.memo import memo_module
    M = memo_module(S) if HAVE else None          # the experiments are cached on disk, see aiguide/memo.py
except ImportError:  # pragma: no cover
    M = None


@reference_numbers
@unittest.skipUnless(HAVE, "needs numpy, scipy and torch")
class TestAIEngineeringApplied(Printed):
    def nums(self, pairs):
        for v, p in pairs:
            self.num(v, p)

    def test_problem_framing_a(self):
        r = M.problem_framing_a1()
        h, ps = r["half"], r["p_star"]
        self.nums([(r["auc"], "0.690"), (r["break_even"], "0.139"), (h["share"] * 100, "1.7"), (h["precision"], "0.601"),
                   (h["profit"], "8311"), (ps["share"] * 100, "57.9"), (ps["profit"], "74191"),
                   (h["churn_drop"] * 100, "0.3"), (r["base_rate"] * 100, "18.5"), (ps["churn_drop"] * 100, "4.5")])
        self.assertEqual(h["count"], 25)
        self.assertAlmostEqual(ps["profit"] / h["profit"], 8.9, delta=0.1)       # "almost nine times"
        r = M.problem_framing_a2()
        printed = {(0.1, 100.0): ("0.417", "-83386", "-1573", "1726", "1810"),
                   (0.1, 300.0): ("1.25", "-383386", "-26573", "0", "0"),
                   (0.3, 100.0): ("0.139", "49842", "20282", "74191", "74694"),
                   (0.3, 300.0): ("0.417", "-250158", "-4718", "5179", "5429"),
                   (0.5, 100.0): ("0.0833", "183069", "42136", "193876", "194142"),
                   (0.5, 300.0): ("0.25", "-116931", "17136", "44062", "45471")}
        for k, (be, *vals) in printed.items():
            row = r[k]["rows"]
            self.num(r[k]["break_even"], be)
            for pol, v in zip(("everyone", "rule", "model", "oracle"), vals):
                if v == "0":
                    self.assertEqual(row[pol]["profit"], 0.0)
                else:
                    self.num(row[pol]["profit"], v)
            self.assertEqual(r[k]["best"], "nothing" if k == (0.1, 300.0) else "model")
        self.assertEqual(round(r[(0.3, 300.0)]["rows"]["model"]["profit"] / r[(0.1, 100.0)]["rows"]["model"]["profit"]), 3)
        self.shown("\\num{5179}/\\num{1726} = 3")
        add3 = r[(0.3, 100.0)]["rows"]["model"]["profit"] - r[(0.3, 100.0)]["rows"]["everyone"]["profit"]
        add5 = r[(0.5, 100.0)]["rows"]["model"]["profit"] - r[(0.5, 100.0)]["rows"]["everyone"]["profit"]
        self.nums([(add3, "24349"), (add5, "10806")])
        r = M.problem_framing_a3()
        self.nums([(r["ceiling"], "0.693"), (r["exact"]["groups"], "1283"), (r["exact"]["singletons"], "1116"),
                   (r["exact"]["auc"], "0.996"), (r[(2, 2)]["upper"], "0.747"), (r[(2, 2)]["lower"], "0.664"),
                   (r[(5, 5)]["upper"], "0.867"), (r[(5, 5)]["lower"], "0.617")])
        self.assertEqual((r[(2, 2)]["groups"], r[(5, 5)]["groups"]), (94, 489))
        for g in ((2, 2), (5, 5)):
            self.assertLess(r[g]["lower"], r["ceiling"])
            self.assertGreater(r[g]["upper"], r["ceiling"])

    def test_data_engineering_a(self):
        r = M.data_engineering_a1()
        self.nums([(r["auc_naive"], "0.958"), (r["auc_pit"], "0.636"), (r["online_naive_model"], "0.637"),
                   (r["after_churn"] * 100, "97.1"), (r["after_stay"] * 100, "24.7"), (r["naive_churn"], "3.10"),
                   (r["pit_churn"], "0.68"), (r["naive_stay"], "0.29"), (r["pit_stay"], "0.25"),
                   (r["online_naive_mean_p"], "0.048"), (r["churn_rate"], "0.112"), (r["online_pit_mean_p"], "0.119")])
        r = M.data_engineering_a2()
        self.assertEqual(r["clean"], [])
        self.assertEqual(r["unit_change"], ["range:sales", "stockout:3-7"])
        self.assertEqual(r["null_spike"], ["nulls:sales"])
        self.assertEqual(r["duplicates"], ["unique:date,store,item"])
        self.assertEqual(r["new_store"], ["values:store"])
        self.assertEqual(r["renamed_column"][0], "schema")
        self.assertEqual(r["stale"], ["freshness"])
        self.assertEqual(r["stockout"], ["stockout:0-0"])
        self.assertEqual((r["rows"], r["max_sales"]), (896, 221))
        self.nums([(r["slow_zero_share"] * 100, "55.4"), (r["target_median"], "25.5")])
        self.shown("$896$")
        r = M.data_engineering_a3()
        self.num(r["holdout_dcr"], "0.221")
        rows = {0.01: ("0.688", "0.020", "99.6"), 0.1: ("0.687", "0.189", "71.2"), 0.3: ("0.686", "0.453", "25.2"),
                1.0: ("0.675", "1.031", "2.4")}
        for sg, (a, d, l) in rows.items():
            self.nums([(r["rows"][sg]["auc"], a), (r["rows"][sg]["dcr"], d), (r["rows"][sg]["linked"] * 100, l)])
        self.assertLess(r["rows"][0.1]["dcr"], r["holdout_dcr"])
        self.assertGreater(r["rows"][0.3]["dcr"], r["holdout_dcr"])
        self.assertEqual(r["first_above"], 0.13)
        self.shown("\\sigma = \\num{0.13}")

    def test_ml_system_design_a(self):
        r = M.ml_system_design_a1()
        printed = {0.05: (147, "0.281", "0.115", "11355", "4.6"), 0.1: (308, "0.303", "0.083", "24300", "9.9"),
                   0.2: (607, "0.309", "0.065", "49256", "20.1")}
        for h, (n, m, sd, c, sh) in printed.items():
            self.assertEqual(r[h]["holdout_n"], n)
            self.nums([(r[h]["mean"], m), (r[h]["sd"], sd), (r[h]["cost"], c), (r[h]["cost_share"] * 100, sh)])
        self.num(r[0.1]["naive"], "-0.588")
        self.num(1.96 * r[0.1]["sd"], "0.16")
        r = M.ml_system_design_a2()
        self.assertAlmostEqual(r["hard_small"], 13)
        self.assertAlmostEqual(r["hard_large"], 13)
        self.assertAlmostEqual(r["hard_breakeven"], 20)
        self.nums([(r["small"], "5.30"), (r["large"], "11.32")])
        for sep in (2.0, 1.0):
            self.num(r[sep]["total"], "5.40")
            self.assertLess(r[sep]["large"], 1e-4)          # nothing is routed
        r = M.ml_system_design_a2(loss=50.0)
        self.assertAlmostEqual(r["hard_small"], 31)
        self.assertAlmostEqual(r["hard_large"], 17.5)
        self.nums([(r[2.0]["tau"], "1.16"), (r[2.0]["total"], "9.30"), (r[2.0]["large"] * 100, "32.6"), (r[2.0]["acc"], "0.895"),
                   (r[1.0]["tau"], "0.82"), (r[1.0]["total"], "10.69"), (r[1.0]["acc"], "0.865"), (r["small"], "11.75"),
                   (r[2.0]["saving"], "2.45"), (r[1.0]["saving"], "1.06")])
        r = M.ml_system_design_a3()
        self.assertEqual(r["fewest"], 7)
        self.nums([(r["service_p95"], "77.6"), (r["exp_floor"], "149.8"), (r["sim"][6], "124.5"), (r["sim"][7], "89.5"),
                   (r["sim"][8], "81.5"), (r["sim"][9], "79.0"), (r["mmc"][6], "212.4"), (r["mmc"][7], "163.4"),
                   (r["mmc"][8], "153.8"), (r["mmc"][9], "151.1"), (r["mmc"][20], "149.8"), (r["mmc"][50], "149.8")])
        self.assertEqual(round(r["sim"][6]), 125)

    def test_mlops_a(self):
        r = M.mlops_a1()
        self.assertEqual(r["highlands"], 152)
        self.assertTrue(r["ref"]["directional"] and r["ref"]["shift_pass"])
        self.assertFalse(r["region"]["directional"] or r["region"]["shift_pass"])
        self.assertEqual((r["ref"]["raised"], r["region"]["raised"]), (1.0, 0.0))
        self.nums([(r["ref"]["shift"], "-0.006"), (r["region"]["shift"], "-0.050"), (r["region"]["se_shift"], "0.0017")])
        self.assertLess(r["ref"]["se_shift"], r["region"]["se_shift"])
        r = M.mlops_a2()
        a, b = r[1.0], r[2.0]
        self.nums([(a["gated"]["short"], "8606"), (a["triggered"]["short"], "16055"), (a["triggered"]["fits"], "3.5")])
        self.assertEqual(a["gated"]["fits"], 24)
        self.assertEqual(round(a["triggered"]["short"]) - round(a["gated"]["short"]), 7449)
        self.num(7449 / 20.5, "363")
        self.num(a["c_star"], "363")
        self.nums([(b["oracle"], "2507080"), (b["gated"]["short"], "24687"), (b["triggered"]["short"], "35644"),
                   (b["triggered"]["fits"], "6.45"), (b["gated"]["fits"], "23.5"), (b["c_star"], "643")])
        self.assertEqual((a["gated"]["empty"], b["gated"]["empty"]), (0.0, 0.5))
        self.assertEqual(35644 - 24687, 10957)
        from aiguide.mlops import gate_passes
        rates = {t: float(S._drift_month(t, seed=0, broken=(14,), speed=2.0)[1].mean()) for t in range(-6, 24)}
        self.assertEqual({t for t in gate_passes(rates) if t >= 7}, {14})      # only the faulty month passes once stuck
        self.nums([(b["stuck_short"], "279404"), (b["rest_short"], "11281"), (b["rest_c_star"], "641")])
        r = M.mlops_a3()
        self.nums([(r["gap"], "0.07"), (r["tol"], "0.02"), (r["ratio"], "3.5"), (r["logit_shift"], "0.42")])

    def test_deployment_serving_a(self):
        r = M.deployment_serving_a1()
        for c, p in zip(range(1, 11), ("0.251", "0.536", "0.664", "0.735", "0.781", "0.813", "0.837", "0.855", "0.870", "0.881")):
            self.num(r["rho"][c], p)
        self.assertAlmostEqual(r["rho"][1], 1 - math.log(20) / 4, places=6)
        self.nums([(r[3]["hours"], "111.7"), (r[3]["bad_share"] * 100, "2.1"), (r[1]["hours"], "112.0"),
                   (r[1]["bad_share"] * 100, "1.1")])
        self.assertEqual((r[3]["bad"], r[3]["bad_spike"], r[3]["max"]), (24, 4, 10))
        self.assertEqual((r[1]["bad"], r[1]["bad_spike"]), (12, 2))
        r = M.deployment_serving_a2()
        self.nums([(r["breakeven_share"] * 100, "64.8"), (r["breakeven_share"], "0.648"), (r["per_gpu"], "1443.7"),
                   (r["hourly_per_m"], "0.417"), (r["actual"], "0.97"), (r["tokens_m"], "691.2"), (r["full"], "0.38")])
        self.assertAlmostEqual(r["profile_mean"], 0.4, places=12)
        self.assertEqual((r["gpus"], r["day_cost"], r["gpu_hours"], r["hourly_cost"], r["min_gpus"], r["saving"]),
                         (14, 672.0, 144, 288.0, 1, 384.0))
        self.assertAlmostEqual(20000 * 86400e-6 * 0.6, 1036.8)
        self.shown("\\num{1036.8}")
        r = M.deployment_serving_a3()
        one, eight = r[1]["closed"], r[8]["closed"]
        self.assertEqual([round(one[q], 1) for q in (0.5, 0.99, 0.999)], [round(r["chapter_closed"][q], 1) for q in (0.5, 0.99, 0.999)])
        self.nums([(eight[0.5], "10.0"), (eight[0.95], "80.0"), (eight[0.99], "960.1"), (eight[0.999], "1010.0"),
                   (r["true"][0.99], "967.5"), (r[8]["slow_closed"] * 100, "1.6"), (r["slow_true"] * 100, "19.5"),
                   (r[8]["slow_corrected"] * 100, "18.3"), (r["true_p95"], "787.2")])

    def test_monitoring_a(self):
        r = M.monitoring_a1()
        printed = {"lr": ("0.16", "0.17", "0.20", "0.36", "0.22"), 3: ("11.1", "9.6", "9.2", "11.7", "15.5"),
                   4: ("9.2", "10.2", "11.3", "15.7", "20.8")}
        for m, ps in printed.items():
            for t, p in zip((0, 6, 12, 24, 36), ps):
                self.num(r[m][t] * 100, p)
        self.assertEqual(r[("features", 3)], [1, 2, 4])
        self.assertEqual(r[("login", 4)], [10.5, 21.5])
        self.nums([(r["beyond"][0] * 100, "8.8"), (r["logit_shift_last"], "1.08")])
        self.assertEqual(r["beyond"][36], 1.0)
        r = M.monitoring_a2()
        for v, p in zip(r[0.1]["regret"][1:], ("3.62", "1.57", "1.11", "0.94", "0.81", "0.70", "0.58")):
            self.num(v * 100, p)
        self.nums([(r[0.1]["mean_regret"] * 100, "1.33"), (r["aware"] * 100, "1.33"), (r["single10"] * 100, "3.82")])
        table = {0.01: ("13.0", "0.9", "13.9"), 0.02: ("7.0", "1.9", "8.9"), 0.05: ("2.7", "4.9", "7.6"), 0.1: ("1.3", "9.9", "11.2")}
        for h, (a, c, t) in table.items():
            self.nums([(r[h]["mean_regret"] * 100, a), (r[h]["cost"] * 100, c), (r[h]["total"] * 100, t)])
            self.assertGreater(r[h]["total"], r["aware"])
        self.num(r["aware"] / (r[0.1]["cost"] / 0.1) * 100, "1.3")
        self.assertGreater(r[0.01]["mean_regret"], 0.10)
        r = M.monitoring_a3()
        self.nums([(r["one"], "0.0455"), (r["checks"], "2600"), (r["expected"], "118.3"), (r["per_week"], "2.3"),
                   (r["z_needed"], "3.55")])
        self.assertEqual(round(r["expected"] * 3 / 12), 30)

    def test_genai_evaluation_a(self):
        r = M.genai_evaluation_a1()
        self.nums([(r["upper"], "0.071"), (r["ppv_low"], "0.929"), (r["pi_low"], "0.901")])
        self.assertEqual(r["pi_high"], 1.0)
        self.shown("\\num{0.97} \\cdot \\num{0.929} = \\num{0.901}")
        r = M.genai_evaluation_a2()
        self.nums([(r["accuracy"], "0.805"), (r["mean_size"], "1.90"), (r["se_naive"], "0.0162"), (r["se_cluster"], "0.0199"),
                   (r["deff"], "1.51"), ((0.0199 / 0.0162) ** 2, "1.51"), (r["rho"], "0.338"), (r["m"], "2.45"),
                   (r["deff_formula"], "1.49"), (1 + (r["mean_size"] - 1) * r["rho"], "1.31")])
        self.assertEqual((r["clusters"], r["max_size"]), (315, 6))
        self.assertEqual(round(600 / r["deff"]), 398)
        r = M.genai_evaluation_a3()
        self.nums([(r["mean"], "0.715"), (r["var_p"], "0.127"), (r["disc"] * 100, "15.4"), (r["observed_disc"] * 100, "15.4"),
                   (r["own"]["n"], "1400"), (r["own"]["power"], "0.801"), (r["own"]["false"], "0.0405"),
                   (r["chapter"]["n"], "1700"), (r["chapter"]["power"], "0.802"), (r["chapter"]["false"], "0.0415")])
        self.assertAlmostEqual(r["chapter_disc"], 0.22)
        self.assertAlmostEqual(r["disc"], r["observed_disc"], places=12)
        for k in ("own", "chapter"):
            self.assertLessEqual(r[k]["false"], 0.05)

    def test_model_optimization_a(self):
        r = M.model_optimization_a1()
        self.nums([(r["loss_rise"], "0.0050"), (r["fp32"], "0.0023"), (r["int4_tensor"], "0.0102"),
                   (r["int4_tensor"] / r["fp32"], "4.5"), (r["ppl_rise"] * 100, "0.80"), (r["outlier_tensor"], "1.894"),
                   (r["outlier_row"], "0.0421"), (r["decode16"], "6.7"), (r["decode4"], "1.675"), (r["prefill"], "0.0893")])
        r = M.model_optimization_a2()
        it = r["iterative"]
        self.nums([(r["dense"], "0.0023"), (r["oneshot_before"], "0.0338"), (r["oneshot"], "0.0065"),
                   (it[0]["after"], "0.0018"), (it[1]["after"], "0.0024"), (it[2]["after"], "0.0057"),
                   (it[2]["before"], "0.0230"), (r["ticket"], "0.0135"), (r["random"], "0.0045")])
        self.assertEqual((r["tune_steps"], 3 * r["tune_steps"], r["train_steps"], 2 * r["train_steps"]), (512, 1536, 4096, 8192))
        self.assertEqual(round(r["train_steps"] / r["tune_steps"]), 8)
        self.num(round(r["oneshot"], 4) - round(it[2]["after"], 4), "0.0008")
        r = M.model_optimization_a3()
        ch, hd = r["chapter"], r["hard"]
        self.assertEqual((ch["best"], hd["best"]), (0.85, 0.9))
        self.assertEqual(ch["both"], [0.875, 0.85])
        self.assertEqual(hd["both"], [])
        self.nums([(ch["cos"]["paired"], "0.803"), (hd["cos"]["paired"], "0.848"), (hd["cos"]["same_intent"], "0.892"),
                   (hd["cos"]["paired_max"], "0.935"), (hd["cos"]["same_min"], "0.788"), (ch["rows"][0.85]["cost"], "0.0385")])
        printed = {0.95: ("0.7923", None, "0.2077"), 0.925: ("0.8162", "0.00008", "0.1855"), 0.9: ("0.9065", "0.00292", "0.1519"),
                   0.875: ("0.9609", "0.01605", "0.3601"), 0.85: ("0.9779", "0.02993", "0.6208"), 0.8: ("0.9860", "0.08413", "1.6966")}
        for th, (h, w, c) in printed.items():
            row = hd["rows"][th]
            self.nums([(row["hit"], h), (row["cost"], c)])
            if w is None:
                self.assertEqual(row["wrong"], 0.0)
            else:
                self.num(row["wrong"], w)
        self.nums([(hd["rows"][0.875]["wrong"], "0.016"), (hd["rows"][0.925]["hit"], "0.816")])


if __name__ == "__main__":
    unittest.main()
