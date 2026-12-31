"""Reproduce every number printed in the chapter "AI Agents" (pure Python, fixed seeds)."""
import math
import random
import re
import unittest
from pathlib import Path

from aiguide import agents as AG

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/retrieval-agents/agents"
P, ED, ES = 0.9, 0.07, 0.03
HALF = 0.00051


class TestLoop(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(AG.loop_success(2, 3, P, ED, ES), 0.9234)
        self.assertAlmostEqual(AG.loop_success(2, 3, P, ED, ES, closed=False), 0.81)
        self.assertAlmostEqual(0.81 + 2 * 0.07 * 0.81, 0.9234)
        self.assertAlmostEqual(2 * 0.07 * 0.81, 0.1134)
        self.assertAlmostEqual(0.9 / 0.93, 0.967742, places=6)
        self.assertAlmostEqual(AG.loop_limit(5, P, ES), 0.8488, places=4)
        self.assertAlmostEqual(0.9 ** 5, 0.5905, places=4)
        self.assertAlmostEqual(AG.expected_actions(5, P, ED, ES), 5 / 0.93)

    def test_dp_matches_enumeration(self):
        # independent check: enumerate all outcome sequences of length B for small cases
        import itertools
        for k, B in ((2, 3), (3, 5), (2, 6)):
            total = 0.0
            for seq in itertools.product("pds", repeat=B):
                done = 0
                for o in seq:
                    if done == k:
                        break
                    if o == "s":
                        done = -1
                        break
                    done += o == "p"
                if done == k:
                    total += math.prod({"p": P, "d": ED, "s": ES}[o] for o in seq)
            self.assertAlmostEqual(AG.loop_success(k, B, P, ED, ES), total, places=12)

    def test_simulation_and_figure(self):
        self.assertAlmostEqual(AG.simulate_loop(5, 10, P, ED, ES), 0.8504, places=4)
        curve = AG.loop_curve()
        self.assertEqual(curve[0], (5, 0.5905))
        self.assertEqual(dict(curve)[10], 0.8488)
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            block = re.search(r"% loop:closed\n.*?coordinates \{(.*?)\};", text, re.S)
            self.assertIsNotNone(block, lang)
            pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
            self.assertEqual(pts, [(float(b), v) for b, v in curve])


class TestTools(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(0.1 ** 3, 0.001)
        self.assertAlmostEqual(1 + 0.1 + 0.01, 1.11)

    def test_table(self):
        r = AG.tool_design_experiment()
        self.assertAlmostEqual(100 * r["loose"]["wrong_payment"], 11.04, delta=0.0051)
        self.assertAlmostEqual(100 * r["strict"]["wrong_payment"], 0.06, delta=0.0051)
        self.assertAlmostEqual(r["loose"]["calls"], 1.000)
        self.assertEqual((r["loose"]["tickets"], r["strict"]["tickets"]), (1612, 1612))
        self.assertAlmostEqual(r["strict"]["calls"], 1.117, delta=HALF)

    def test_refund_contract_and_idempotency(self):
        db = {"X": {"status": "delivered", "amount": 50, "refunded": 0},
              "Y": {"status": "shipped", "amount": 30, "refunded": 0}}
        done = {}
        self.assertIn("error", AG.refund_tool(db, "Y", 30, "k0", done))
        self.assertIn("error", AG.refund_tool(db, "X", 60, "k1", done))
        self.assertEqual(AG.refund_tool(db, "X", 50, "k2", done), {"ok": True, "refunded": 50})
        self.assertEqual(AG.refund_tool(db, "X", 50, "k2", done), {"ok": True, "refunded": 50})   # retry, same key
        self.assertIn("error", AG.refund_tool(db, "X", 50, "k3", done))                           # new key: balance is 0
        self.assertEqual(db["X"]["refunded"], 50)


class TestPlanningMemoryReflection(unittest.TestCase):
    def test_plan(self):
        plan = AG.plan({"start"}, frozenset({"customer_informed"}), AG.HELP_DESK_ACTIONS)
        self.assertEqual(plan, ["lookup_order", "check_delivered", "request_approval", "refund", "reply"])
        no_approval = {k: v for k, v in AG.HELP_DESK_ACTIONS.items() if k != "request_approval"}
        self.assertIsNone(AG.plan({"start"}, frozenset({"customer_informed"}), no_approval))

    def test_memory_table(self):
        want = {10: 0.7204, 40: 0.2694, 60: 0.1398, 100: 0.0377, 150: 0.0073}
        for age, v in want.items():
            self.assertAlmostEqual(AG.summary_survival(age, 30), v, places=4)
        m = AG.memory_experiment()
        self.assertEqual(m["window"][(1, 20)], 1.0)
        self.assertEqual(m["window"][(21, 50)], 0.0)
        self.assertTrue(all(v == 1.0 for v in m["retrieval"].values()))
        # the simulated random-eviction summary agrees with the formula, averaged over each age bucket
        for (lo, hi), v in m["summary"].items():
            exact = sum(AG.summary_survival(a, 30) for a in range(lo, hi + 1)) / (hi - lo + 1)
            self.assertAlmostEqual(v, exact, delta=0.05)

    def test_verifier(self):
        r = AG.verified_retry(0.6, 0.9, 0.1, 2)
        self.assertAlmostEqual(r["correct"], 0.792)
        self.assertAlmostEqual(r["attempts"], 1.42)
        self.assertAlmostEqual(0.6 * 0.9, 0.54)
        self.assertAlmostEqual(0.4 * 0.1, 0.04)
        self.assertAlmostEqual(0.54 + 0.42 * 0.6, 0.792)
        want = {0.1: (0.600, 0.792, 0.873, 0.921), 0.3: (0.600, 0.744, 0.793, 0.815)}
        for f, vals in want.items():
            for R, v in zip((1, 2, 3, 5), vals):
                self.assertAlmostEqual(AG.verified_retry(0.6, 0.9, f, R)["correct"], v, delta=HALF)
        # simulation check of the closed form
        rng, ok = random.Random(0), 0
        n = 200000
        for _ in range(n):
            for t in range(3):
                right = rng.random() < 0.6
                accept = rng.random() < (0.9 if right else 0.3)
                if accept or t == 2:
                    ok += right
                    break
        self.assertAlmostEqual(ok / n, AG.verified_retry(0.6, 0.9, 0.3, 3)["correct"], delta=0.004)


class TestWorkflowVotingApproval(unittest.TestCase):
    def test_workflow_table(self):
        r = AG.workflow_vs_agent()
        self.assertAlmostEqual(0.95 * 0.98, 0.931)
        want = {"status": (0.906, 3.23), "cancel": (0.877, 4.30), "refund": (0.821, 6.45)}
        for t, (ag, calls) in want.items():
            self.assertAlmostEqual(r[t]["workflow"], 0.931)
            self.assertAlmostEqual(r[t]["agent"], ag, delta=HALF)
            self.assertAlmostEqual(r[t]["agent_calls"], calls, delta=0.0051)

    def test_voting(self):
        self.assertAlmostEqual(AG.majority(0.7, 5), 0.83692)
        self.assertAlmostEqual(10 * 0.343 * 0.09, 0.3087)
        self.assertAlmostEqual(5 * 0.2401 * 0.3, 0.36015)
        self.assertAlmostEqual(AG.correlated_majority(0.7, 5, 0.5), 0.76846)
        for rho, sim in ((0, 0.8361), (0.2, 0.8083), (0.5, 0.7680)):
            self.assertAlmostEqual(AG.simulate_votes(0.7, 5, rho), sim, places=4)

    def test_approval(self):
        r = AG.approval_experiment()
        self.assertEqual(r["tau_star"], 100.0)
        want = [(0, 2.000, 100.0), (25, 1.456, 68.1), (50, 1.109, 40.9), (100, 0.975, 18.0), (200, 1.069, 5.3),
                (400, 1.214, 1.1), (1e9, 1.325, 0.0)]
        for (tau, cost, share), (t2, c2, s2) in zip(r["rows"], want):
            self.assertEqual(tau, t2)
            self.assertAlmostEqual(cost, c2, delta=HALF)
            self.assertAlmostEqual(100 * share, s2, delta=0.051)
        self.assertEqual(min(r["rows"], key=lambda x: x[1])[0], 100)
        self.assertTrue(AG.needs_approval(150, 2, 0.02))
        self.assertFalse(AG.needs_approval(50, 2, 0.02))
        self.assertAlmostEqual(1.325 / 0.975, 1.36, places=2)


class TestPassK(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(AG.pass_hat_k(6, 8, 4), 15 / 70)
        self.assertAlmostEqual(15 / 70, 0.2143, places=4)
        self.assertAlmostEqual(0.75 ** 4, 0.3164, places=4)

    def test_table_and_estimator(self):
        r = AG.two_agents()
        self.assertAlmostEqual(r["lo"], 0.117, places=3)
        want = {"A": (0.700, 0.490, 0.240, 0.058), "B": (0.700, 0.636, 0.570, 0.464)}
        for name, vals in want.items():
            for k, v in zip((1, 2, 4, 8), vals):
                self.assertAlmostEqual(r[name][k], v, delta=HALF)
        e = AG.estimator_check()
        self.assertAlmostEqual(e["exact"], 0.5702, places=4)
        self.assertAlmostEqual(e["unbiased"], 0.5707, places=4)
        self.assertAlmostEqual(e["naive"], 0.2408, places=4)
        self.assertAlmostEqual(r["B"][8] / r["A"][8], 8.0, delta=0.1)

    def test_exercise_c3(self):
        self.assertAlmostEqual(AG.pass_hat_k(7, 10, 2), 21 / 45)
        self.assertAlmostEqual(AG.pass_hat_k(7, 10, 5), 21 / 252)


if __name__ == "__main__":
    unittest.main()
