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



# ================================================================ [A] exercises
from aiguide.memo import memo_module  # noqa: E402
from aiguide.refplatform import reference_numbers  # noqa: E402

SM = memo_module(S)                    # the learning experiments are cached on disk
CHAPTERS = {c: (ROOT / f"book/parts/reinforcement-learning/{c}/vi.tex").read_text(encoding="utf-8")
            for c in ("mdp-dp", "model-free-rl", "deep-rl")}


class TestApplication(Printed):
    def ints(self, *values):
        for v in values:
            for text in TEXTS:
                self.assertIn(f"${v}$", text, msg=str(v))

    def quoted(self, chapter, token):
        self.assertIn(token, CHAPTERS[chapter], msg=f"{token} no longer in chapter {chapter}")

    def test_mdp_a1_demand_revenue_bug(self):
        r = S.mdp_dp_a1()
        self.check(r["exact"], "1739.24")
        self.check(r["bug_opt"], "1978.20")
        self.check(r["bug_best"], "5000")
        self.assertEqual(set(r["bug_policy"]), {0})
        self.assertAlmostEqual(r["bug_policy_true"], 0.0, places=9)
        self.assertAlmostEqual(r["never_order"], r["bug_best"], places=6)
        self.check(r["sim"], "1739.15")
        self.check(r["se"], "1.29")
        self.check(r["z_ok"], "0.07")
        self.check(r["z_bug"], "186")
        self.quoted("mdp-dp", "\\num{2600}")
        for text in TEXTS:
            self.assertIn("\\num{2600}", text)
        # the test proposed in the solution passes on the correct model and fails on the faulty one
        P, R, Rb = S.demand_revenue_rewards()
        ok, bad = S.inventory_model_check(R), S.inventory_model_check(Rb)
        self.assertTrue(abs(ok["optimal"]) < 4 and abs(ok["mean_up"]) < 4 and abs(ok["never"]) < 1e-9)
        self.assertTrue(abs(bad["optimal"]) > 4 and abs(bad["mean_up"]) > 4 and abs(bad["never"]) > 1)

    def test_mdp_a2_lead_time(self):
        r = S.mdp_dp_a2()
        self.assertEqual(r["states"], 231)
        self.assertEqual(r["iterations"], 5)
        self.assertTrue(r["agree"] and r["consistent"])
        self.assertEqual(r["s"], 8)
        self.assertEqual(r["orders"], {**{p: 15 for p in range(4)}, 4: 14, 5: 14, 6: 13, 7: 12, 8: 12,
                                       **{p: 0 for p in range(9, 21)}})
        self.check(r["V0"], "1619.09")
        self.check(r["no_lead"] - r["V0"], "120.15")
        self.check(100 * (r["no_lead"] - r["V0"]) / r["no_lead"], "6.9")
        self.ints(231, 5, 8)

    def test_model_free_a3_features(self):
        r = S.model_free_a3()
        for k, p, t, ratio in (("deg1", "1.389", "1.397", "1.0055"), ("deg2", "1.389", "1.397", "1.0058"),
                               ("deg3", "0.738", "0.739", "1.0017"), ("groups", "7.353", "7.360", "1.0008")):
            self.check(r[k]["proj"], p)
            self.check(r[k]["td"], t)
            self.check(r[k]["ratio"], ratio)
            self.assertLess(r[k]["ratio"], 1.01)
        self.check(r["bound"], "2.294")
        self.check(r["V_scale"], "174.9")
        self.assertEqual(r["mass_20"], 0.0)
        self.assertGreater(r["groups"]["proj"] / r["deg2"]["proj"], 5)
        self.quoted("model-free-rl", "\\num{1.389}")


if __name__ == "__main__":
    unittest.main()


class TestApplicationExperiments(Printed):
    """The learning experiments of the [A] solutions: bandits that change, Q-learning against SARSA while learning,
    TD with a fixed start, DQN diagnosis, a learned baseline and early stopping on the KL."""

    def ints(self, *values):
        for v in values:
            for text in TEXTS:
                self.assertIn(f"${v}$", text, msg=str(v))

    @reference_numbers
    def test_mdp_a3_drifting_bandits(self):
        r = SM.drifting_bandits()
        for k, total, second in (("eps_greedy", "1301", "1091"), ("ucb1", "1136", "622"), ("thompson", "1104", "1026"),
                                 ("thompson_decay", "997", "469")):
            self.check(r[k]["regret"], total)
            self.check(r[k]["second"], second)
        self.check(r["thompson"]["first"], "78")
        self.check(r["thompson_decay"]["first"], "528")
        self.check(r["effective_memory"], "1000")
        self.check(0.20 - 0.16, "0.04")
        # plain Thompson put at least 92% of the first 25000 plays on the old best arm (regret / smallest gap bounds the rest)
        self.assertLessEqual(r["thompson"]["first"] / 0.04, 0.08 * 25000)
        self.assertEqual(min(r, key=lambda k: r[k]["regret"] if isinstance(r[k], dict) else 1e9), "thompson_decay")
        self.assertGreater(r["thompson_decay"]["first"], r["thompson"]["first"])
        for text in TEXTS:
            self.assertIn("$92\\%$", text)

    @reference_numbers
    def test_model_free_a1_exploration_cost(self):
        r = SM.model_free_a1()
        self.check(r["v_greedy"], "2.548")
        self.check(r["v_eps_qstar"], "0.771")
        self.check(r["v_eps_best"], "1.274")
        self.check(r["v_greedy"] - r["v_eps_qstar"], "1.778")
        q, s = r["q_learning"], r["sarsa"]
        self.check(q["err_star"], "0.015")
        self.check(100 * q["trap_share"], "4.1")
        self.check(q["mean_return"], "0.850")
        self.check(s["err_star"], "2.00")
        self.check(s["err_eps"], "0.174")
        self.check(100 * s["trap_share"], "0.9")
        self.check(s["mean_return"], "1.277")
        self.assertGreater(s["mean_return"], q["mean_return"])
        self.assertLess(r["v_eps_qstar"], r["v_eps_best"])

    @reference_numbers
    def test_model_free_a2_fixed_start(self):
        r = SM.model_free_a2()
        live = [s for s in range(9) if s not in (2, 5)]
        self.assertEqual(min(live, key=lambda s: r["visits"][s]), 1)
        self.assertEqual(r["rare"], 1)
        self.check(r["visits"][1], "1.47")
        self.check(r["visits"][6], "5.75")
        for key, printed in (("mc", "0.31"), ("td0.02", "0.65"), ("td0.1", "1.87"), ("td1/n", "1.21")):
            self.check(r["final"][key][1], printed)
        self.check(r["curve"]["mc"][-1], "0.18")
        self.assertEqual(min(r["curve"], key=lambda k: r["curve"][k][-1]), "mc")
        self.assertEqual(min(r["final"], key=lambda k: r["final"][k][1]), "mc")

    @reference_numbers
    def test_deep_rl_a1_loss_is_not_quality(self):
        from scipy.stats import spearmanr
        import numpy as np
        r = SM.deep_rl_a1()
        self.check(r["optimal"], "2.548")
        d, n = r["dqn"], r["no_replay"]
        self.check(d["loss"][0], "0.23")
        self.check(max(d["loss"]), "0.52")
        self.assertEqual(int(np.argmax(d["loss"])), 6)                  # 14000 steps
        self.check(d["loss"][-1], "0.44")
        self.check(d["value"][0], "-3.77")
        self.check(d["value"][6], "2.28")
        self.check(d["value"][-1], "2.53")
        self.assertEqual(sum(abs(v - r["optimal"]) < 1e-3 for v in d["final_values"]), 4)
        self.check(max(n["loss"]), "1.42")
        self.assertEqual(int(np.argmax(n["loss"])), 3)                  # 8000 steps
        self.check(n["loss"][-1], "0.85")
        self.check(n["value"][-1], "1.28")
        for v, printed in zip(n["final_values"], ("1.04", "1.82", "-0.08", "1.82", "1.82")):
            self.check(v, printed)
        rho = spearmanr(np.array(n["loss_by_seed"]).ravel(), np.array(n["value_by_seed"]).ravel())[0]
        self.check(rho, "-0.06")
        for name, want in (("dqn", 0), ("no_replay", 8)):
            l, val = np.array(r[name]["loss_by_seed"]), np.array(r[name]["value_by_seed"])
            self.assertEqual(int(((np.diff(l, axis=1) < 0) & (np.diff(val, axis=1) < 0)).sum()), want, msg=name)
        self.assertEqual(np.array(d["loss_by_seed"]).size, 50)
        self.ints(8, 45, 4, 5)

    @reference_numbers
    def test_deep_rl_a2_learned_baseline(self):
        r = SM.reinforce_learned_baseline()
        for k, var, err, pred in (("plain", "309.2", "0.322", "0.298"), ("exact", "28.9", "0.082", "0.091"),
                                  ("before", "30.9", "0.090", "0.094"), ("after", "29.9", "0.076", "0.093")):
            self.check(r[k]["variance"], var)
            self.check(r[k]["rel_err_mean"], err)
            self.check(r[k]["rel_err_predicted"], pred)
        self.assertLess(r["before"]["variance"], r["plain"]["variance"] / 9)
        self.assertLess(abs(r["before"]["rel_err_mean"] - r["before"]["rel_err_predicted"]), 0.02)

    @reference_numbers
    def test_deep_rl_a3_kl_stop(self):
        r = SM.deep_rl_a3()
        for lr, kl_w, ppo_w, pg_w in ((1.0, "2.7", "2.7", "5.7"), (2.0, "5.0", "6.3", "17.0"), (4.0, "7.0", "6.7", "32.7")):
            self.check(100 * r[lr]["kl_stop"]["wrong"], kl_w)
            self.check(100 * r[lr]["ppo"]["wrong"], ppo_w)
            self.check(100 * r[lr]["pg_epochs"]["wrong"], pg_w)
        for lr, kl_k, ppo_k, steps in ((1.0, "0.053", "0.054", "8.8"), (2.0, "0.101", "0.090", "7.6"),
                                       (4.0, "3.65", "0.169", "6.2")):
            self.check(r[lr]["kl_stop"]["kl_max"], kl_k)
            self.check(r[lr]["ppo"]["kl_max"], ppo_k)
            self.check(r[lr]["kl_stop"]["steps"], steps)
        self.assertGreater(r[4.0]["kl_stop"]["kl_max"], 10 * r[4.0]["ppo"]["kl_max"])      # one big step overshoots the threshold
