"""Reproduce every number printed in the chapter "Probabilistic Reasoning and Decision Making" (numpy in code/.venv).
Probabilities and costs are illustrative assumptions stated in the chapter; every exact value is computed by
enumeration, variable elimination or dynamic programming, and every simulated value uses a fixed seed."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import prob_reasoning as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/classical-ai/probabilistic-reasoning"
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
class TestNetwork(unittest.TestCase):
    def test_factorization_worked_example(self):
        x = {"U": 0, "D": 0, "F": 1, "A": 1, "L": 0}
        self.assertAlmostEqual(P_raw.joint_prob(P_raw.NET, x), 0.0368676, places=9)
        self.assertAlmostEqual(0.95 * 0.98, 0.931, places=9)
        self.assertAlmostEqual(0.931 * 0.05, 0.04655, places=9)
        self.assertAlmostEqual(0.04655 * 0.8, 0.03724, places=9)
        self.assertAlmostEqual(0.03724 * 0.99, 0.0368676, places=9)
        self.assertEqual(P_raw.parameter_counts(), {"joint": 31, "network": 10})

    def test_queries(self):
        r = P.incident_queries()
        want = {"D|A": 0.1135, "D|A,L": 0.8996, "U|A": 0.3250, "U|A,L": 0.1026, "U": 0.05}
        for k, v in want.items():
            self.assertAlmostEqual(r[k]["enum"], v, delta=0.00005, msg=k)
            self.assertAlmostEqual(r[k]["ve"], r[k]["enum"], places=12, msg=k)
        self.assertAlmostEqual(r["p_A"], 0.1119035, places=9)
        self.assertAlmostEqual(r["p_AL"], 0.009884, delta=0.0000005)
        self.assertAlmostEqual(r["p_F"], 0.0925, places=12)

    def test_independence(self):
        r = P.independence_checks()
        e, s = r["exact"], r["sim"]
        self.assertAlmostEqual(e["U"], 0.05, places=12)
        self.assertAlmostEqual(e["U|D"], 0.05, places=12)        # causes are marginally independent
        self.assertAlmostEqual(e["U|A"], 0.3250, delta=0.00005)
        self.assertAlmostEqual(e["U|A,D"], 0.0742, delta=0.00005)   # explaining away
        want = {"U": 0.0496, "U|D": 0.0489, "U|A": 0.3212, "U|A,D": 0.0717}
        for k, v in want.items():
            self.assertAlmostEqual(s[k], v, delta=0.00005, msg=k)

    def test_learning(self):
        r = P.learning_experiment()
        want = {100: (0.117, 0.0344, 0.0565), 1000: (0.0125, 0.00506, 0.0286), 10000: (0.00126, 0.000448, 0.0250)}
        for row in r["rows"]:
            j, n, w = want[row["N"]]
            for got, exp in ((row["joint"], j), (row["network"], n), (row["wrong"], w)):
                self.assertAlmostEqual(got / exp, 1, delta=0.006, msg=row["N"])
            self.assertAlmostEqual(row["network_asym"], 10 / (2 * row["N"]))
            self.assertAlmostEqual(row["joint_asym"], 31 / (2 * row["N"]))
        self.assertAlmostEqual(r["wrong_floor"], 0.0247, delta=0.00005)
        ratios = [row["joint"] / row["network"] for row in r["rows"]]
        self.assertAlmostEqual(min(ratios), 2.5, delta=0.051)              # "2.5 to 3.4 times"
        self.assertAlmostEqual(max(ratios), 3.4, delta=0.051)


@unittest.skipUnless(HAVE, "needs numpy")
class TestInference(unittest.TestCase):
    def test_elimination_worked_example(self):
        self.assertAlmostEqual(0.02 * 0.98 + 0.98 * 0.8, 0.8036, places=12)
        self.assertAlmostEqual(0.02 * 0.6 + 0.98 * 0.03, 0.0414, places=12)
        self.assertAlmostEqual(0.9 * 0.8036 + 0.1 * 0.0414, 0.72738, places=12)
        self.assertAlmostEqual(0.05 * 0.72738, 0.036369, places=12)
        self.assertAlmostEqual(0.0925 * 0.8036 + 0.9075 * 0.0414, 0.1119035, places=12)
        self.assertAlmostEqual(0.036369 / 0.1119035, 0.3250, delta=0.00005)

    def test_cost(self):
        want = {5: (80, 14), 10: (5120, 34), 15: (245760, 54), 20: (10485760, 74)}
        for row in P.elimination_cost():
            self.assertEqual((row["enum"], row["ve"]), want[row["n"]])
            self.assertAlmostEqual(row["p_ve"], row["closed"], places=12)
            self.assertAlmostEqual(row["p_enum"], row["closed"], places=9)
            self.assertEqual(row["enum"], 2 ** (row["n"] - 2) * 2 * row["n"])
            self.assertEqual(row["ve"], 4 * row["n"] - 6)

    def test_sampling(self):
        r = P.sampling_experiment()
        self.assertAlmostEqual(r["exact"], 0.1026, delta=0.00005)
        want = {1000: (0.110, 9.76, 0.0707, 0.0965), 10000: (0.0299, 98.6, 0.0195, 0.0305)}
        for row in r["rows"]:
            rej, kept, lw, pred = want[row["n"]]
            self.assertEqual(row["rej_failed"], 0)
            self.assertAlmostEqual(row["rej_rmse"] / rej, 1, delta=0.006)
            self.assertAlmostEqual(row["kept"], kept, delta=0.051 if kept > 50 else 0.0051)
            self.assertAlmostEqual(row["lw_rmse"] / lw, 1, delta=0.006)
            self.assertAlmostEqual(row["rej_predicted"] / pred, 1, delta=0.006)
        self.assertAlmostEqual(10000 * 0.009884, 98.8, delta=0.051)
        rows = {row["n"]: row for row in r["rows"]}
        for n in (1000, 10000):
            self.assertAlmostEqual(rows[n]["rej_rmse"] / rows[n]["lw_rmse"], 1.5, delta=0.1)   # "about 1.5 times"
        # samples needed for an error of 0.01 ("tens of thousands"), scaling the n = 10000 errors by 1/sqrt(n)
        for e in (rows[10000]["rej_rmse"], rows[10000]["lw_rmse"]):
            self.assertTrue(10_000 < 10000 * (e / 0.01) ** 2 < 100_000)


@unittest.skipUnless(HAVE, "needs numpy")
class TestHMM(unittest.TestCase):
    def test_forward_worked_example(self):
        r = P_raw.forward_example()
        np.testing.assert_allclose(r["a1"], [0.045, 0.02, 0.0], atol=1e-12)
        np.testing.assert_allclose(r["p1"], [0.692308, 0.307692, 0.0], atol=5e-7)
        np.testing.assert_allclose(r["pred"], [0.657692, 0.311538, 0.030769], atol=5e-7)
        np.testing.assert_allclose(r["a2"], [0.032885, 0.062308, 0.021538], atol=5e-7)
        np.testing.assert_allclose(r["p2"], [0.2817, 0.5338, 0.1845], atol=5e-5)
        self.assertAlmostEqual(0.692308 * 0.05 + 0.307692 * 0.9, 0.311538, delta=5e-7)
        self.assertAlmostEqual(0.032885 + 0.062308 + 0.021538, 0.116731, places=9)
        for a, p in zip((0.032885, 0.062308, 0.021538), (0.2817, 0.5338, 0.1845)):
            self.assertAlmostEqual(a / 0.116731, p, delta=5e-5)

    def test_viterbi_worked_example(self):
        r = P_raw.forward_example()
        np.testing.assert_allclose(r["deltas"][1], [0.0021375, 0.0036, 0.0014], atol=1e-12)
        np.testing.assert_allclose(r["deltas"][2], [0.000101531, 0.000648, 0.00049], atol=5e-10)
        self.assertEqual(r["backs"], [[0, 1, 1], [0, 1, 2]])
        self.assertEqual(r["viterbi"], [1, 1, 1])
        np.testing.assert_allclose(r["p3"], [0.0822, 0.4519, 0.4658], atol=5e-5)
        self.assertAlmostEqual(0.0021375 * 0.95 * 0.05, 0.000101531, delta=5e-10)
        self.assertAlmostEqual(0.0036 * 0.9 * 0.2, 0.000648, places=12)
        self.assertAlmostEqual(0.0014 * 0.5 * 0.7, 0.00049, places=12)
        self.assertGreater(0.0014 * 0.5, 0.0036 * 0.1)              # failed at step 3 comes from failed, not worn

    def test_long_run(self):
        r = P.hmm_experiment()
        np.testing.assert_allclose(r["stationary"], [0.625, 0.3125, 0.0625], atol=1e-12)
        np.testing.assert_allclose(r["freq"], [0.6242, 0.3135, 0.0623], atol=5e-5)
        want = {"emission": 0.734, "filter": 0.825, "smooth": 0.903, "viterbi": 0.897}
        for k, v in want.items():
            self.assertAlmostEqual(r["acc"][k], v, delta=HALF, msg=k)
        self.assertEqual(r["impossible"], {"emission": 20689, "smooth": 343, "viterbi": 0})
        self.assertLess(r["ece"], 0.001)
        self.assertEqual(r["underflow_step"], 843)
        self.assertAlmostEqual(r["acc"]["filter"] - r["acc"]["emission"], 0.09, delta=0.0051)
        self.assertAlmostEqual(r["acc"]["smooth"] - r["acc"]["viterbi"], 0.006, delta=0.00051)
        T = P_raw.T_RUN
        self.assertAlmostEqual(0.625 * 0.95 + 0.0625 * 0.5, 0.625)    # stationarity, checked by hand
        self.assertAlmostEqual(0.625 * 0.05 + 0.3125 * 0.9, 0.3125)
        self.assertAlmostEqual(0.3125 * 0.1 + 0.0625 * 0.5, 0.0625)
        self.assertEqual(T[0, 2], 0.0)


@unittest.skipUnless(HAVE, "needs numpy")
class TestDecisions(unittest.TestCase):
    def test_worked_example(self):
        r = P.decision_example()
        self.assertAlmostEqual(r["eu"]["maintain"], -10)
        self.assertAlmostEqual(r["eu"]["run"], -12)
        self.assertAlmostEqual(r["p_pos"], 0.41)
        self.assertAlmostEqual(r["post_pos"], 0.6585, delta=0.00005)
        self.assertAlmostEqual(r["post_neg"], 0.0508, delta=0.00005)
        self.assertAlmostEqual(r["evpi"], 7.0, places=9)
        self.assertAlmostEqual(r["evsi"], 4.7, places=9)
        self.assertAlmostEqual(0.27 / 0.41, 0.6585, delta=0.00005)
        self.assertAlmostEqual(0.03 / 0.59, 0.0508, delta=0.00005)
        self.assertAlmostEqual(-40 * 0.6585, -26.34, delta=0.0051)
        self.assertAlmostEqual(-40 * 0.03 / 0.59, -2.034, delta=HALF)
        self.assertAlmostEqual(0.41 * -10 + 0.59 * -40 * 0.03 / 0.59, -5.3, places=9)
        self.assertAlmostEqual(-10 / -40, 0.25)                      # break-even prior
        # the range of priors where the test can change the decision
        self.assertAlmostEqual(0.05 / 0.725, 0.069, delta=HALF)
        self.assertAlmostEqual(0.2 / 0.275, 0.727, delta=HALF)
        lo, hi = 0.05 / 0.725, 0.2 / 0.275
        self.assertAlmostEqual(P_raw.value_of_information(lo - 1e-6, P_raw.UTIL, 0.9, 0.8)[1], 0, places=4)
        self.assertGreater(P_raw.value_of_information(lo + 1e-3, P_raw.UTIL, 0.9, 0.8)[1], 0)
        self.assertGreater(P_raw.value_of_information(hi - 1e-3, P_raw.UTIL, 0.9, 0.8)[1], 0)
        self.assertAlmostEqual(P_raw.value_of_information(hi + 1e-6, P_raw.UTIL, 0.9, 0.8)[1], 0, places=4)
        self.assertAlmostEqual(0.9 * 0.05 / (0.9 * 0.05 + 0.2 * 0.95), 0.19, delta=0.0051)

    def test_simulation(self):
        r = P.decision_sim()
        want = {"maintain": -10.0, "run": -12.00, "test": -5.29, "perfect": -3.00}
        for k, v in want.items():
            self.assertAlmostEqual(r[k], v, delta=0.0051, msg=k)

    def test_voi_figure(self):
        r = P_raw.voi_curve()
        for name in ("evpi", "evsi"):
            for got in figure_points(f"voi:{name}").values():
                self.assertEqual(got, [(p, v if v != 0 else 0.0) for p, v in r[name]])
        self.assertEqual(max(r["evsi"], key=lambda t: t[1])[0], 0.25)

    def test_risk(self):
        r = P_raw.certainty_equivalent()
        self.assertAlmostEqual(r["e100"], 7.389, delta=HALF)
        self.assertAlmostEqual(r["eu_lottery"], -1.639, delta=HALF)
        self.assertAlmostEqual(0.9 + 0.1 * 7.389, 1.6389, places=9)
        self.assertAlmostEqual(-50 * math.log(1.6389), -24.70, delta=0.0051)
        self.assertAlmostEqual(r["ce"], -24.70, delta=0.0051)
        self.assertAlmostEqual(r["eu_sure"], -1.221, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy")
class TestSequential(unittest.TestCase):
    def test_policies(self):
        r = P.sequential_experiment()
        self.assertEqual(r["optimal_first"], [0, 1, 2])
        self.assertEqual(r["optimal_last"], [0, 0, 2])
        self.assertEqual(r["switch"], [23])
        want = {"myopic": (107.48, 107.42), "maintain_worn": (31.49, 31.49), "optimal": (30.58, 30.58)}
        for k, (e, s) in want.items():
            self.assertAlmostEqual(r[k]["exact"], e, delta=0.0051, msg=k)
            self.assertAlmostEqual(r[k]["sim"], s, delta=0.0051, msg=k)
        self.assertAlmostEqual(107.48 / 30.58, 3.5, delta=0.051)

    def test_last_step_by_hand(self):
        # one period left, worn machine: run costs 5 now, maintain costs 15; nothing after the horizon
        V, pol = P_raw.backward_induction(P_raw.P_ACT, P_raw.C_ACT, 1)
        self.assertEqual(pol[0].tolist(), [0, 0, 2])
        np.testing.assert_allclose(V, [0, 5, 60])
        # two periods left, worn: run = 5 + 0.8 * 5 + 0.2 * 60 = 21; maintain = 15 + 0 = 15
        V2, pol2 = P_raw.backward_induction(P_raw.P_ACT, P_raw.C_ACT, 2)
        self.assertAlmostEqual(5 + 0.8 * 5 + 0.2 * 60, 21)
        self.assertEqual(int(pol2[0][1]), 1)
        self.assertAlmostEqual(V2[1], 15)


if __name__ == "__main__":
    unittest.main()
