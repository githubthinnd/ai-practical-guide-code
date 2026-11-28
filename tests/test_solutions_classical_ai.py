"""Appendix E, part "Classical AI": every number printed in the worked answers to the [C] exercises is recomputed
(with the chapter functions the exercises name) and found in both language versions."""
import unittest
from pathlib import Path

try:
    import numpy as np  # noqa: F401
    from aiguide import logic, prob_reasoning as PR, search, solutions_classical_ai as S
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["book/appendices/solutions/classical-ai/vi.tex", "book/appendices/solutions/classical-ai/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS}


def r(x, d):
    return f"{round(x, d):.{d}f}"


@unittest.skipUnless(HAVE, "needs numpy")
class TestClassicalAISolutions(unittest.TestCase):
    def printed(self, *strings):
        for p, t in TEXTS.items():
            for s in strings:
                self.assertIn(s, t, f"{s!r} missing in {p}")

    def test_search_c1_parity(self):
        states = [(2, 1, 3, 4, 5, 6, 7, 8, 0), (1, 2, 3, 4, 0, 6, 7, 5, 8), (0, 1, 2, 3, 4, 5, 6, 7, 8)]
        self.assertEqual([S.inversions(s) for s in states], [1, 2, 0])
        layers = search.puzzle_layers()
        self.assertEqual(len(layers), 181440)
        self.assertEqual([layers.get(s) for s in states], [None, 2, 22])
        self.printed(r"\num{181440}", "$22$")

    def test_search_c2_astar(self):
        t = S.astar_trace()
        self.assertEqual(t["order"], [((0, 0), 0, 3, 3), ((0, 1), 1, 4, 5), ((1, 1), 2, 3, 5), ((2, 1), 3, 2, 5),
                                      ((2, 0), 4, 1, 5), ((3, 0), 5, 0, 5)])
        self.assertEqual(t["cost"], 5)
        self.assertEqual(t["path"], [(0, 0), (0, 1), (1, 1), (2, 1), (2, 0), (3, 0)])
        self.assertEqual(t["frontier"], [((0, 2), 7), ((1, 2), 7), ((2, 2), 7)])
        old = search.example_trace()                       # the chapter's grid, with the shelf
        self.assertEqual((len(old["order"]), old["cost"]), (9, 7))
        self.assertEqual(S.astar_trace(search.EXAMPLE_GRID)["order"], old["order"])
        for (cell, g, h, f) in t["order"]:
            self.printed(f"({cell[0]}, {cell[1]}),\\ g = {g},\\ h = {h},\\ f = {f}")

    def test_search_c3_alphabeta(self):
        o = S.alphabeta_leaves([[4, 6, 2], [7, 3, 9], [8, 9, 5]])
        self.assertEqual(o["value"], 5)
        self.assertEqual(o["minimax"], 5)
        self.assertEqual(o["evaluated"], [4, 6, 2, 7, 3, 9, 8, 9, 5])
        rev = S.alphabeta_leaves([[8, 9, 5], [7, 3, 9], [4, 6, 2]])
        self.assertEqual(rev["evaluated"], [8, 9, 5, 7, 3, 4])
        ref = search.worked_tree()                          # same procedure as the chapter's worked example
        self.assertEqual(S.alphabeta_leaves([[5, 9, 7], [3, 8, 1], [6, 2, 11]]), ref)
        self.printed("$4, 6, 2, 7, 3, 9, 8, 9, 5$", "$6$ l")

    def test_knowledge_c1_truth_table(self):
        o = S.truth_table_c1()
        self.assertEqual(o["models"], [(False, True, True), (True, False, True), (True, True, True)])
        self.assertTrue(o["entails_R"])
        self.assertFalse(o["entails_P"])

    def test_knowledge_c2_unification(self):
        o = S.unification_c2()
        self.assertEqual(o["a"], {"?x": "Bình", "?y": "An"})
        self.assertIsNone(o["b"])
        self.assertEqual(o["c"], {"?x": ("g", "?z"), "?y": ("g", "?z")})
        self.printed(r"\{x/g(z),\ y/g(z)\}", r"\{x/\textit{Bình},\ y/\textit{An}\}")

    def test_knowledge_c3_forward_chaining(self):
        o = S.forward_chain_trace()
        self.assertEqual(o["initial"], (2, 1, 2, 1))
        self.assertEqual(o["steps"], [("B", (1, 1, 1, 1), "new"), ("A", (0, 1, 1, 1), "new"), ("C", (0, 0, 1, 1), "new"),
                                      ("D", (0, 0, 0, 1), "new"), ("E", (0, 0, 0, 0), "new"),
                                      ("A", (0, 0, 0, 0), "skip")])
        self.assertEqual(o["decrements"], 6)
        entailed, inferred, checks = logic.forward_chain(S.RULES_C3, ["A", "B"], "E")
        self.assertTrue(entailed)
        self.assertEqual(checks, 6)
        self.assertEqual(inferred, {"A", "B", "C", "D", "E"})
        queue = S.forward_chain_trace(facts=("B", "A"))     # A first
        self.assertEqual(queue["decrements"], 6)
        for s, c, _ in o["steps"]:
            self.printed(f"{s}:\\ & ({c[0]}, {c[1]}, {c[2]}, {c[3]})")

    def test_probabilistic_c1_latency_alert(self):
        o = S.latency_alert()
        self.assertEqual(r(o["p_l"], 4), "0.0238")
        self.assertEqual(r(o["p_dl_joint"], 3), "0.014")
        self.assertEqual(r(o["d_given_l"], 4), "0.5882")
        self.assertAlmostEqual(o["d_given_l_enum"], o["d_given_l"], places=12)
        self.assertEqual(r(o["d_given_a"], 4), "0.1135")
        self.assertEqual(r(o["p_f"], 4), "0.0925")
        self.assertEqual(r(o["p_a_d"], 5), "0.63515")
        self.assertEqual(r(o["p_a_nd"], 6), "0.101225")
        self.assertAlmostEqual(o["lr_l"], 70, places=9)
        self.assertEqual(r(o["lr_a"], 2), "6.27")
        self.printed(r"\num{0.0238}", r"\num{0.0098}", r"\num{0.5882}", r"\num{0.1135}", r"\num{0.0925}",
                     r"\num{0.63515}", r"\num{0.101225}", r"\num{6.27}", "= 70")

    def test_probabilistic_c2_forward(self):
        o = S.forward_low_medium()
        self.assertEqual([r(v, 2) for v in o["a1u"]], ["0.72", "0.02", "0.00"])
        self.assertEqual([r(v, 6) for v in o["a1"][:2]], ["0.972973", "0.027027"])
        self.assertEqual([r(v, 6) for v in o["pred"]], ["0.924324", "0.072973", "0.002703"])
        self.assertEqual([r(v, 6) for v in o["a2u"]], ["0.138649", "0.043784", "0.000676"])
        self.assertEqual(r(o["sum2"], 6), "0.183108")
        self.assertEqual([r(v, 4) for v in o["a2"]], ["0.7572", "0.2391", "0.0037"])
        self.assertEqual([r(v, 12) for v in o["forward"][1]], [r(v, 12) for v in o["a2"]])
        self.assertEqual(r(o["a1"][0], 3), "0.973")
        self.assertEqual(r(100 * o["a2"][2], 2), "0.37")
        self.printed(*[rf"\num{{{s}}}" for s in ("0.972973", "0.027027", "0.924324", "0.072973", "0.002703", "0.138649",
                                                   "0.043784", "0.000676", "0.183108", "0.7572", "0.2391", "0.0037",
                                                   "0.72", "0.973", "0.37")])

    def test_probabilistic_c3_voi(self):
        o = S.voi_at(0.5)
        self.assertEqual(o["eu"], {"maintain": -10, "run": -20})
        self.assertAlmostEqual(o["perfect"], -5, places=12)
        self.assertEqual(r(o["p_pos"], 2), "0.55")
        self.assertEqual(r(o["post_pos"], 4), "0.8182")
        self.assertEqual(r(o["post_neg"], 4), "0.1111")
        self.assertEqual(r(o["run_pos"], 2), "-32.73")
        self.assertEqual(r(o["run_neg"], 3), "-4.444")
        self.assertAlmostEqual(o["eu_test"], -7.5, places=12)
        self.assertAlmostEqual(o["evpi"], 5, places=12)
        self.assertAlmostEqual(o["evsi"], 2.5, places=12)
        curve = PR.voi_curve()                              # the chapter's figure
        self.assertIn((0.5, 5.0), curve["evpi"])
        self.assertIn((0.5, 2.5), curve["evsi"])
        self.printed(r"\num{0.55}", r"\num{0.8182}", r"\num{0.1111}", r"\num{-32.73}", r"\num{-4.444}", r"\num{-7.5}",
                     r"\num{2.5}", r"(\num{0.5}, 5)", r"(\num{0.5}, \num{2.5})")


@unittest.skipUnless(HAVE, "needs numpy")
class TestClassicalAIAdvancedSolutions(unittest.TestCase):
    """[N] exercises: proved statements checked on examples; printed numbers recomputed and found in both versions."""
    printed = TestClassicalAISolutions.printed

    def test_search_n1_consistency_and_astar(self):
        # the counterexample: admissible, inconsistent, suboptimal with the done set
        hstar = {"S": 7, "A": 6, "B": 5, "G": 0}
        self.assertTrue(all(S.INCONSISTENT_H[s] <= hstar[s] for s in hstar))
        self.assertGreater(S.INCONSISTENT_H["A"], 1 + S.INCONSISTENT_H["B"])
        o = S.inconsistent_astar()
        self.assertEqual(o["cost"], 9)
        self.assertEqual(o["optimal"], 7)
        self.assertEqual(o["path"], ["S", "B", "G"])
        # consistent heuristics on random graphs: always optimal, f nondecreasing along the path
        g = S.random_graph_astar()
        self.assertEqual(g["optimal"], g["trials"])
        self.assertEqual(g["monotone"], g["trials"])
        self.printed("$9$", "$7$", "$h(A) = 5$", "$h^{*}(A) = 6$")

    def test_search_n2_bouton(self):
        o = S.bouton_check()
        self.assertEqual(o["total"], 384)
        self.assertEqual(o["lemma1"], o["nonzero"])
        self.assertEqual(o["lemma2"], o["total"] - o["nonzero"])
        self.assertEqual(o["theorem"], o["total"])
        self.assertEqual(len(search.nim_positions()), 122)
        self.printed("$384$")

    def test_knowledge_n1_forward_chaining_model(self):
        o = S.forward_chaining_model()
        self.assertEqual(o["model"], o["kbs"])
        self.assertEqual(o["equal"], o["kbs"])
        self.assertEqual(o["kbs"], 50)
        self.printed("$50$")

    def test_knowledge_n2_ancestor_pairs(self):
        for h in range(0, 12):
            o = S.ancestor_pairs(h)
            self.assertEqual(o["sum"], o["closed"])
        for h in (2, 3, 4, 5):
            self.assertEqual(logic.datalog_ancestor(h)["ancestor"], S.ancestor_pairs(h)["closed"])
            self.assertEqual(logic.datalog_ancestor(h)["ancestor_semi"], S.ancestor_pairs(h)["closed"])
        self.assertEqual(S.ancestor_pairs(4)["closed"], 98)
        self.assertEqual(3 * 32 + 2, 98)
        self.printed("$98$", "3 \\cdot 32 + 2")

    def test_probabilistic_n1_kl_asymptotics(self):
        o = S.kl_asymptotics()
        self.assertEqual(o["K"], 32)
        self.assertEqual(f"{o['min_p']:.2e}", "1.47e-06")
        rows = o["rows"]
        self.assertEqual([r(rows[N]["2N_kl"], 1) for N in sorted(rows)], ["23.4", "25.3", "26.4", "29.0", "31.1"])
        self.assertEqual(rows[10000]["small_cells"], 12)
        self.assertEqual(rows[1000000]["small_cells"], 0)
        self.assertTrue(all(rows[N]["small_cells"] > 0 for N in (100, 1000, 10000, 100000)))
        self.assertEqual(PR.parameter_counts(), {"joint": 31, "network": 10})
        self.printed(r"\num{1.47e-6}", "$12$", r"\num{23.4}", r"\num{25.3}", r"\num{26.4}", r"\num{29.0}", r"\num{31.1}",
                     "$2000$", r"\num{0.5}")

    def test_probabilistic_n2_discounted_maintenance(self):
        d = S.discounted_maintenance()
        self.assertEqual([r(v, 4) for v in d["V"]], ["26.0274", "39.7260", "84.7260"])
        for a, b in zip(d["V"], d["closed"]):
            self.assertAlmostEqual(a, b, places=9)
        self.assertEqual(d["policies"][0], [0, 0, 2])
        self.assertTrue(all(p == [0, 1, 2] for p in d["policies"][1:]))
        self.assertEqual(d["last_policy"], [0, 1, 2])
        for H, gap in enumerate(d["gaps"], start=1):          # ||V_H - V*|| <= gamma^H ||V*||
            self.assertLessEqual(gap, 0.95 ** H * max(d["V"]) + 1e-9)
        t = S.maintenance_threshold()
        self.assertAlmostEqual(t["k"], 380 / 219, places=12)
        self.assertEqual(r(t["k"], 4), "1.7352")
        self.assertEqual(r(t["coef"], 5), "0.32242")
        self.assertAlmostEqual(t["rhs"], 16.4, places=12)
        self.assertEqual(r(t["m_star"], 2), "50.87")
        self.assertEqual(r((1 - 0.95) * t["k"], 3), "0.087")
        self.assertEqual(r(t["m_star"] / 15, 1), "3.4")
        VG, VW, VB = d["V"]
        self.assertEqual(r(15 + 0.95 * VG, 2), "39.73")
        self.assertEqual(r(5 + 0.95 * (0.8 * VW + 0.2 * VB), 2), "51.29")
        self.assertEqual(S.discounted_maintenance(maintain=t["m_star"] - 0.05)["last_policy"], [0, 1, 2])
        self.assertEqual(S.discounted_maintenance(maintain=t["m_star"] + 0.05)["last_policy"], [0, 0, 2])
        self.printed(r"\num{26.0274}", r"\num{39.7260}", r"\num{84.7260}", r"\num{1.7352}", r"\num{0.32242}", r"\num{16.4}",
                     r"\num{50.87}", r"\num{0.087}", r"\num{39.73}", r"\num{51.29}", r"\num{3.4}", r"\frac{380}{219}",
                     r"\num{0.95}")


if __name__ == "__main__":
    unittest.main()
