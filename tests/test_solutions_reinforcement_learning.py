"""Appendix E, Reinforcement Learning part: every number printed in the worked answers of the [C] exercises."""
import math
import pathlib
import unittest

from aiguide import solutions_reinforcement_learning as S

DEPENDS = ["book/appendices/solutions/reinforcement-learning/vi.tex",
           "book/appendices/solutions/reinforcement-learning/en.tex"]
ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXTS = [(ROOT / p).read_text(encoding="utf-8") for p in DEPENDS]


class Printed(unittest.TestCase):
    def check(self, value, printed: str):
        """value rounds to `printed` and \\num{printed} is in both files."""
        places = len(printed.split(".")[1]) if "." in printed else 0
        self.assertAlmostEqual(value, float(printed), places=places, msg=printed)
        for text in TEXTS:
            self.assertIn(f"\\num{{{printed}}}", text, msg=printed)


class TestMDP(Printed):
    def test_returns(self):
        r = S.returns()
        self.check(r[0.9][0], "9.29")
        self.check(r[0.9][1], "5.7")
        self.check(r[0.5][0], "3.25")
        self.check(r[0.5][1], "4.5")
        self.check(10 * 0.9 ** 3, "7.29")
        self.check(10 * 0.5 ** 3, "1.25")
        self.check(r["tie"], "0.6702")
        self.assertGreater(*r[0.9])
        self.assertLess(*r[0.5])

    def test_bellman(self):
        r = S.bellman_at_11()
        self.check(r["slip"], "4.6484")
        for a, printed in (("N", "6.2760"), ("S", "3.2193"), ("E", "-7.8703"), ("W", "3.2193")):
            self.check(r["table"][a], printed)
            self.check(r["exact"][a], printed)
        self.assertEqual(max(r["exact"], key=r["exact"].get), "N")

    def test_ucb(self):
        r = S.ucb_example()
        self.check(r["ln"], "3.9512")
        for got, printed in zip(r["bonus"], ["0.4445", "0.8890", "1.9878"]):
            self.check(got, printed)
        for got, printed in zip(r["index"], ["0.6445", "1.1890", "1.9878"]):
            self.check(got, printed)
        self.assertEqual(r["choice"], 2)
        self.assertEqual(r["beta"], [(9, 33), (4, 8), (1, 3)])


class TestModelFree(Printed):
    def test_mc(self):
        r = S.mc_episode()
        for got, printed in zip(r["G"], ["5.39", "7.1", "9"]):
            self.assertAlmostEqual(got, float(printed), places=12)
        self.check(r["V11"], "5.39")
        self.check(r["V01"], "8.05")
        self.assertEqual(r["N01"], 2)

    def test_sarsa(self):
        r = S.sarsa_two_episodes()
        self.assertEqual(r["after1"], (-0.5, 4.5))
        self.check(r["q00"], "-0.75")
        self.check(r["q01S"], "-0.5")
        self.check(r["q11N"], "1.525")
        self.check(r["q01E"], "6.75")
        self.check(r["qlearning"], "1.275")

    def test_td_fixed_point(self):
        for seed in range(3):
            r = S.td_fixed_point_constant_feature(seed=seed)
            self.assertAlmostEqual(r["w_td"], r["formula"], places=10)
            self.assertAlmostEqual(r["w_proj"], r["formula"], places=10)


class TestDeepRL(Printed):
    def test_dqn(self):
        r = S.dqn_targets()
        self.check(r["y"][0], "4.4")
        self.assertEqual(r["y"][1], 9)
        self.check(r["sq"][0], "0.16")
        self.check(r["mse"], "2.08")
        self.check(r["huber"], "0.79")
        self.check(0.5 * 0.4 ** 2, "0.08")

    def test_ppo(self):
        r = S.ppo_cases()
        for got, printed in zip(r["L"], ["3.3", "3.6", "-0.8", "-0.9"]):
            self.check(got, printed)
        self.check(r["unclipped"][1], "3.9")
        self.check(r["unclipped"][2], "-0.7")
        flat = [L == c and u != c for L, u, c in zip(r["L"], r["unclipped"], r["clipped"])]
        self.assertEqual(flat, [False, True, True, False])

    def test_kl(self):
        r = S.kl_beta2()
        for got, printed in zip(r["weights"], ["0.82436", "0.81548", "0.2"]):
            self.check(got, printed)
        self.check(r["total"], "1.83985")
        for got, printed in zip(r[2.0]["pi"], ["0.4481", "0.4432", "0.1087"]):
            self.check(got, printed)
        self.check(r[2.0]["reward"], "1.335")
        self.check(r[2.0]["kl"], "0.0576")
        self.check(r[1.0]["reward"], "1.534")
        self.check(r[1.0]["kl"], "0.2055")
        self.check(r[10.0]["reward"], "1.149")
        self.check(r[10.0]["kl"], "0.0024")
        self.assertLess(r[10.0]["reward"], r[2.0]["reward"])
        self.assertLess(r[2.0]["reward"], r[1.0]["reward"])
        self.assertLess(r[10.0]["kl"], r[2.0]["kl"])
        self.assertLess(r[2.0]["kl"], r[1.0]["kl"])
        self.assertTrue(math.isclose(sum(r[2.0]["pi"]), 1.0))



# ================================================================ [N] exercises
class TestAdvancedMDP(Printed):
    def test_n1_stopping_rule(self):
        r = S.stopping_rule(1.0, 0.99, "inventory")
        self.assertEqual(r["sweeps"], 812)
        self.assertIn("\\num{812}", TEXTS[0])
        self.assertIn("\\num{812}", TEXTS[1])
        self.check(r["err_value"], "0.4991")
        self.check(0.5, "0.5")
        self.assertLess(r["err_value"], 0.5)
        self.assertEqual(r["err_greedy_new"], 0.0)
        self.assertEqual(r["err_greedy_old"], 0.0)
        cases = [(eps, g, prob, None, None) for prob in ("inventory", "grid")
                 for g in (0.9, 0.99) for eps in (100.0, 10.0, 1.0, 1e-3)]
        cases += [(eps, 0.95, None, *S.random_mdp(seed)) for seed in range(5) for eps in (5.0, 0.5)]
        for eps, g, prob, P, R in cases:
            r = S.stopping_rule(eps, g, prob or "inventory", P, R)
            self.assertLess(r["err_value"], eps / 2)
            self.assertLess(r["err_greedy_new"], eps)
            self.assertLess(r["err_greedy_old"], eps)

    def test_n2_policy_improvement(self):
        r = S.policy_iteration_trace(0.99)
        self.assertEqual(r["iterations"], 6)
        self.assertEqual(r["feasible"], math.factorial(21))
        self.assertAlmostEqual(r["feasible"] / 1e19, 5.1, places=1)
        for text in TEXTS:
            self.assertIn("21! \\approx \\num{5.1e19}", text)
        vals = r["values"]
        for a, b in zip(vals, vals[1:]):
            self.assertGreaterEqual(float((b - a).min()), -1e-9)
            self.assertGreater(float((b - a).max()), 0.0)
        self.assertAlmostEqual(float(vals[0][0]), 0.0, places=9)
        for v, printed in zip(vals[1:], ["699.92", "1369.58", "1637.97", "1735.24", "1739.24"]):
            self.check(float(v[0]), printed)
        self.assertLess(float(abs(vals[-1] - r["V_vi"]).max()), 1e-6)
        policies = [tuple(p) for p in r["policies"]]
        self.assertEqual(len(policies), len(set(policies)))
        for seed in range(50):
            self.assertGreaterEqual(S.improvement_theorem(seed), -1e-10)
        for seed in range(5):
            P, R = S.random_mdp(seed)
            t = S.policy_iteration_trace(0.9, P, R)
            self.assertLess(float(abs(t["values"][-1] - t["V_vi"]).max()), 1e-6)
            for a, b in zip(t["values"], t["values"][1:]):
                self.assertGreaterEqual(float((b - a).min()), -1e-9)


class TestAdvancedModelFree(Printed):
    def test_n1_td_bound(self):
        r = S.td_bound_check(0.9)
        self.assertLessEqual(r["ratio"], 1 + 1e-12)
        self.assertLess(r["fixed"], 1e-9)
        self.assertLess(r["stationary"], 1e-12)
        self.assertEqual(r["zero_weight"], 8)
        self.check(r["err_proj"], "1.389")
        self.check(r["mid"], "0.150")
        self.check(r["err_td"], "1.397")
        self.check(math.sqrt(1.389 ** 2 + 0.150 ** 2), "1.397")
        self.check(r["factor"], "2.294")
        self.check(r["bound"], "3.186")
        self.check(2.294 * 1.389, "3.186")
        self.check(r["min_curvature"], "0.1")
        self.assertAlmostEqual(r["err_td"] ** 2, r["err_proj"] ** 2 + r["mid"] ** 2, places=10)
        self.assertLessEqual(r["err_td"], r["bound"])
        for seed in range(5):
            chain, Phi = S.random_chain(seed)
            for g in (0.5, 0.9, 0.99):
                q = S.td_bound_check(g, seed, chain, Phi)
                self.assertLessEqual(q["ratio"], 1 + 1e-12)
                self.assertLess(q["fixed"], 1e-8)
                self.assertAlmostEqual(q["err_td"] ** 2, q["err_proj"] ** 2 + q["mid"] ** 2, places=8)
                self.assertLessEqual(q["mid"], g * q["err_td"] + 1e-12)
                self.assertLessEqual(q["err_td"], q["bound"] + 1e-12)
                self.assertGreaterEqual(q["min_curvature"], 1 - g - 1e-12)

    def test_n2_on_policy_two_state(self):
        r = S.two_state_on_policy(0.5, 0.9)
        self.assertAlmostEqual(r["d"][0], 1 / 3, places=12)
        self.check(r["abar"], "-1.2")
        self.check(r["threshold"], "1.5")
        self.check(1 + 0.1 * r["abar"], "0.88")
        self.check(1 + 0.1 * (2 * 0.9 - 1), "1.08")
        self.assertAlmostEqual(r["A"], -r["abar"], places=12)
        self.assertTrue(all(v <= 1e-15 for v in r["visits"]))
        for p in (0.0, 0.3, 0.5, 0.9, 0.99, 1.0):
            for g in (0.0, 0.5, 0.9, 0.99):
                q = S.two_state_on_policy(p, g)
                self.assertAlmostEqual(q["abar"], q["closed"], places=12)
                self.assertLess(q["abar"], 0)
                self.assertGreaterEqual(q["threshold"], 1.0 - 1e-12)
                self.assertAlmostEqual(q["A"], -q["abar"], places=12)
                Phi2 = (q["d"][0] * 1 + q["d"][1] * 4)
                self.assertGreaterEqual(-q["abar"], (1 - g) * Phi2 - 1e-12)
            if p < 1:
                self.assertLess(S.two_state_on_policy(p, 1.0)["abar"], 0)
        self.assertAlmostEqual(S.two_state_on_policy(1.0, 1.0)["abar"], 0.0, places=12)
        for seed in range(3):
            self.assertLess(abs(S.two_state_simulation(seed=seed)), 1e-40)
        for text in TEXTS:
            self.assertIn("$10^{-40}$", text)
            self.assertIn("$200$", text)


class TestAdvancedDeepRL(Printed):
    def test_n1_kl_optimum(self):
        r = S.kl_optimal_value()
        self.check(r["Z"], "3.7759")
        self.check(r["value"], "1.3286")
        self.check(r["reward"], "1.5341")
        self.check(r["kl"], "0.2055")
        self.check(1.5341 - 0.2055, "1.3286")
        self.assertAlmostEqual(r["J_star"], r["value"], places=12)
        self.assertLess(r["identity_gap"], 1e-10)
        self.assertLessEqual(r["best_random"], r["value"])
        for text in TEXTS:
            self.assertIn("$500$", text)
        for seed in range(10):
            q = S.kl_random_case(seed)
            self.assertAlmostEqual(q["J_star"], q["value"], places=10)
            self.assertLess(q["identity_gap"], 1e-9)
            self.assertLessEqual(q["best_random"], q["value"] + 1e-12)

    def test_n2_potential_shaping(self):
        for seed in range(3):
            r = S.shaping_q_shift(seed=seed)
            self.assertLess(r["worst"], 1e-10)
            self.assertTrue(r["same_policy"])
            self.assertLess(r["value_shift"], 1e-10)
        b = S.bonus_not_potential()
        self.check(b["phi01"], "-20")
        self.assertEqual(b["phi00"], 0.0)
        self.check(b["required"], "-18")
        self.assertGreater(b["residual"], 1.0)
        self.assertAlmostEqual(2 / (1 - 0.9), 20.0, places=12)


if __name__ == "__main__":
    unittest.main()
