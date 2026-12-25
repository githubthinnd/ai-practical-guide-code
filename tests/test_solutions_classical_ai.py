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
        self.printed(r"\{x/g(z),\ y/g(z)\}")
        # tên riêng được viết không dấu ở bản Anh
        for p, t in TEXTS.items():
            name = "Binh" if p.endswith("en.tex") else "Bình"
            self.assertIn(rf"\{{x/\textit{{{name}}},\ y/\textit{{An}}\}}", t, p)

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



# ================================================================ [A] exercises
import re  # noqa: E402

from aiguide.memo import memo_module  # noqa: E402
from aiguide.refplatform import on_reference, reference_numbers  # noqa: E402

SM = memo_module(S) if HAVE else None                  # the experiments are cached on disk
CHECKED: set = set()                                   # every \num{...} string verified by a test of this class
BLOCK = re.compile(r"\\begin\{solution\}\{([a-z0-9-]+:a\d+)\}(.*?)\\end\{solution\}", re.S)

# \num{...} strings of the [A] blocks that no experiment of this module produces: copied from the exercise statements, from
# the chapters (their own tests assert them), or rounded restatements of numbers asserted below.
EXEMPT = {
    "0", "0.5", "0.003",
    # knowledge-reasoning:a2: asserted by test_solutions_classical_ai_sat.py (slow, its own module)
    "4.1", "4.2", "4.3", "4.4", "4.32", "4.26", "0.06", "0.1", "0.75", "0.70", "0.55", "0.30", "0.85", "0.35", "0.25",
    "948", "1289", "1879", "3923", "8669", "7621", "14146", "14791",
}


@unittest.skipUnless(HAVE, "needs numpy")
class TestApplied(unittest.TestCase):
    def num(self, value: float, printed: str):
        """value rounds to the printed decimal string, and \\num{printed} is in vi.tex and en.tex."""
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        self.assertLessEqual(abs(value - float(printed)), 0.5 * 10 ** -decimals + 1e-12, msg=printed)
        for path, text in TEXTS.items():
            self.assertIn(r"\num{%s}" % printed, text, msg=f"{printed} missing in {path}")
        CHECKED.add(printed)

    def whole(self, value: int, printed: str):
        self.assertEqual(value, int(printed))
        for path, text in TEXTS.items():
            self.assertIn(r"\num{%s}" % printed, text, msg=f"{printed} missing in {path}")
        CHECKED.add(printed)

    def percent(self, value: float, printed: str):
        """A share printed as $\\num{p}\\%$ (value in [0, 1])."""
        self.num(100 * value, printed)

    def plain(self, value: int, *spellings):
        """An integer printed as $v$ (not \\num): it appears in both files."""
        for t in TEXTS.values():
            for sp in spellings or (f"${value}$",):
                self.assertIn(sp, t, msg=sp)

    # ------------------------------------------------------------ search
    def test_search_a1_early_goal(self):
        r = SM.early_goal_a1()
        self.assertEqual((r["graph_correct"], r["graph_buggy"]), (6, 11))
        self.assertEqual((r["graph_path_correct"], r["graph_path_buggy"]), (["S", "B", "G"], ["S", "A", "G"]))
        self.whole(r["graph_correct"], "6")
        self.whole(r["graph_buggy"], "11")
        c, lv, row = r["corner"], r["leave"], r["row"]
        self.whole(c["solvable"], "173")
        self.assertEqual(lv["solvable"], 173)
        self.assertEqual((c["diff_ucs"], c["diff_astar"]), (0, 0))               # invisible on the chapter's problem
        self.whole(c["diff_ucs"], "0")
        self.whole(lv["diff_ucs"], "19")
        self.assertEqual(lv["diff_astar"], 19)
        self.percent(lv["diff_ucs"] / lv["solvable"], "11.0")
        self.percent(lv["mean_excess"], "0.5")
        self.percent(lv["max_excess"], "5.9")
        self.whole(row["solvable"], "186")
        self.whole(row["diff_ucs"], "49")
        self.assertEqual(row["diff_astar"], 46)
        self.percent(row["diff_ucs"] / row["solvable"], "26.3")
        self.percent(row["mean_excess"], "1.3")
        self.percent(row["max_excess"], "8.2")
        self.whole(row["diff_astar"], "46")

    def test_search_a1_independent_optimum(self):
        """The buggy search differs from Dijkstra run backwards from the goal exactly where the exercise says."""
        diff = 0
        for seed in range(60):
            grid = search.terrain_grid(30, seed=seed)
            succ = S.leave_cost_successors(grid)
            end = (29, 29)
            path, cost, _ = search.astar((0, 0), lambda p: p == end, succ)
            if path is None:
                continue
            _, bad, _ = S.astar_early_goal((0, 0), lambda p: p == end, succ)
            self.assertGreaterEqual(bad, cost)                                   # never better than the optimum
            diff += bad != cost
        self.assertGreater(diff, 0)

    def test_search_a2_heuristics(self):
        r = SM.heuristic_a2()
        ch = r["chapter"]
        for k, printed in (("ucs", "704"), ("manhattan", "543"), ("unit", "507"), ("landmark", "378"), ("coarse", "688")):
            self.whole(ch[k], printed)
        self.assertTrue(all(ch[k + "_cost"] == 84 for k in ("ucs", "manhattan", "unit", "landmark", "coarse")))
        self.whole(84, "84")
        saving = lambda k: round(100 * (1 - ch[k] / ch["ucs"]))
        self.assertEqual([saving(k) for k in ("manhattan", "unit", "landmark", "coarse")], [23, 28, 46, 2])
        self.whole(r["solvable"], "44")
        for k, printed in (("ucs", "709"), ("manhattan", "487"), ("unit", "454"), ("landmark", "354"), ("coarse", "688")):
            self.assertEqual(round(r["mean_" + k]), int(printed))
            for t in TEXTS.values():
                self.assertIn(r"\num{%s}" % printed, t)
            CHECKED.add(printed)
        msave = lambda k: round(100 * (1 - r["mean_" + k] / r["mean_ucs"]))
        self.assertEqual([msave(k) for k in ("manhattan", "unit", "landmark", "coarse")], [31, 36, 50, 3])
        self.assertTrue(r["all_admissible"] and r["same_cost"] and ch["admissible"])
        self.assertLess(ch["landmark"], ch["unit"])
        self.assertLess(ch["unit"], ch["manhattan"])
        for t in TEXTS.values():
            for k in ("$23\\%$", "$28\\%$", "$46\\%$", "$2\\%$", "$31\\%$", "$36\\%$", "$50\\%$", "$3\\%$"):
                self.assertIn(k, t)

    def test_search_a3_meetings(self):
        rows = SM.meeting_a3()["rows"]
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(r["ok"] for r in rows))                              # every solution passes the independent check
        solvable = [r for r in rows if r["solved"]]
        unsolvable = [r for r in rows if r["solved"] is False]
        self.whole(len(solvable), "8")
        self.whole(len(unsolvable), "6")
        self.assertEqual(sorted(r["seed"] for r in unsolvable), [2, 4, 8, 11, 12, 13])       # seed 1: both pass the budget
        self.assertEqual(len(unsolvable) + 1 + len(solvable), 15)
        fc = [r["fc"] for r in solvable]
        self.whole(min(fc), "469")
        self.whole(max(fc), "722")
        plain = sorted(r["plain"] for r in solvable)
        self.whole(plain[0], "80")
        self.whole(plain[-2], "303")
        self.whole(plain[-1], "111125")
        self.assertEqual(sum(1 for r in solvable if r["plain"] < r["fc"]), 7)            # "$7$ of the $8$" in the criteria            # forward checking is not always cheaper
        self.assertEqual([r["plain"] for r in rows if r["seed"] == 6], [111125])
        done = [r for r in unsolvable if r["fc"] is not None]
        self.whole(min(r["fc"] for r in done), "26000")
        self.whole(max(r["fc"] for r in done), "1789780")
        self.assertEqual(sum(1 for r in done if r["plain"] is None), 5)                  # plain backtracking passes 3 million
        self.assertEqual(sum(1 for r in done if r["plain"] is not None and r["plain"] > r["fc"]), 1)
        self.assertEqual(len(done), 6)
        self.assertTrue(all(r["fc"] is None for r in rows if r["seed"] == 1))
        self.assertEqual(len(S.make_meetings(seed=0)), 12)
        self.assertEqual((S.ROOM_CAP, S.N_SLOTS), ((3, 4, 6), 5))

    # ------------------------------------------------------------ knowledge-reasoning
    def test_knowledge_reasoning_a1_decision_table(self):
        d = SM.dmn_a1()
        self.assertEqual((d["coarse"]["gaps"], d["coarse"]["overlaps"], d["coarse"]["inputs"]), (12, 4, 1176))
        self.whole(d["coarse"]["inputs"], "1176")
        self.whole(d["fine"]["inputs"], "55651")
        self.whole(d["fine"]["gaps"], "555")
        self.whole(d["fine"]["overlaps"], "200")
        self.assertEqual((round(555 / 12), round(200 / 4)), (46, 50))
        self.whole(d["order_dependent"], "200")
        self.assertEqual((d["first_run"], d["second_run"]), ("R3 lãi suất cao", "R6 lãi suất chuẩn"))
        self.whole(d["strict_gaps"], "833")
        self.assertEqual(d["strict_gaps"] - d["fine"]["gaps"], 278)
        self.whole(d["strict_overlaps"], "180")
        self.assertEqual((d["fixed_gaps"], d["fixed_overlaps"], d["inputs_full"]), (0, 0, 55651))
        self.assertEqual(logic.decision_table_check(logic.LOAN_RULES)["first_gap"], (740, 20))
        # no input of the repaired table has two different decisions, whatever the order of the rules
        fixed = logic.LOAN_RULES[:5] + [("R6 lãi suất chuẩn", 740, 850, 0, 24)]
        for s in (580, 669, 670, 739, 740, 850):
            for i in (0, 24, 25, 29, 30, 100):
                self.assertEqual(S.first_hit(fixed, s, i) is None, s < 300 or False)
                self.assertEqual(S.first_hit(fixed, s, i), S.first_hit(fixed[::-1], s, i))
        self.assertIsNone(S.first_hit(logic.LOAN_RULES, 750, 22))                 # the gap of the example
        self.assertEqual(S.first_hit(logic.LOAN_RULES, 735, 10), "R3 lãi suất cao")

    def test_knowledge_reasoning_a3_catalog(self):
        c = S.catalog_a3()
        self.assertEqual((c["asserted"], c["closed"], c["inferred"], c["rounds"], c["products"]), (301, 730, 429, 3, 50))
        for v, printed in ((c["asserted"], "301"), (c["closed"], "730"), (c["inferred"], "429"), (len(c["answer"]), "4"),
                           (c["rounds"], "3")):
            self.whole(v, printed)
        self.assertEqual(c["answer"], c["on_demand"])
        self.assertEqual(c["answer"], c["direct"])
        self.assertEqual(c["raw"], [])                                           # no inference: nothing is of type Phụ kiện
        self.assertEqual(len(c["answer"]), 4)

    # ------------------------------------------------------------ probabilistic-reasoning
    @reference_numbers
    def test_probabilistic_reasoning_a1_explaining_away(self):
        e = SM.explaining_away_a1()
        ex, sim = e["exact"], e["sim"]
        self.num(ex["U"], "0.05")
        self.num(ex["U|D"], "0.05")
        self.num(ex["U|A"], "0.3250")
        self.num(ex["U|A,D"], "0.0742")
        self.num(e["abs_error"], "0.2508")
        self.num(e["ratio"], "4.38")
        self.num(sim["U"], "0.0500")
        self.num(sim["U|D"], "0.0501")
        self.num(sim["U|A"], "0.3244")
        self.num(sim["U|A,D"], "0.0752")
        self.num(e["lift_given_a"], "0.232")
        self.whole(e["alarms"], "223950")
        import inspect
        self.assertEqual(inspect.signature(S.explaining_away_a1).parameters["n"].default, 2_000_000)
        CHECKED.add("2000000")
        self.assertLess(e["marginal_gap"], 1e-12)

    def test_probabilistic_reasoning_a2_star(self):
        rows = S.star_elimination()
        for row, (n, cf, lf, tab) in zip(rows, ((5, "124", "20", 32), (10, "4092", "40", 1024), (15, "131068", "60", 32768))):
            self.assertEqual(row["n"], n)
            self.whole(row["c_first"], cf)
            self.whole(row["leaves_first"], lf)
            self.assertEqual((row["table_c_first"], row["table_leaves_first"]), (tab, 2))
            self.assertEqual((row["c_first"], row["leaves_first"]), (2 ** (n + 2) - 4, 4 * n))
            self.assertAlmostEqual(row["p_c_first"], 0.38)
            self.assertAlmostEqual(row["p_leaves_first"], 0.38)
            if row["p_enum"] is not None:
                self.assertAlmostEqual(row["p_enum"], 0.38)
        self.num(0.38, "0.38")

    @reference_numbers
    def test_probabilistic_reasoning_a3_hmm_estimate(self):
        r = SM.hmm_estimation_a3()
        self.num(r["true_acc"], "0.897")
        self.assertAlmostEqual(r["true_acc"], PR.hmm_experiment()["acc"]["viterbi"])      # the chapter's table
        acc = [x[0.0]["acc"] for x in r["rows"]]
        self.num(min(acc), "0.889")
        self.num(max(acc), "0.899")
        self.num(sum(acc) / len(acc), "0.895")
        fail = [x["visits"][2] for x in r["rows"]]
        self.whole(min(fail), "30")
        self.whole(max(fail), "89")
        self.num(min(x[0.0]["T_err"] for x in r["rows"]), "0.008")
        self.num(max(x[0.0]["T_err"] for x in r["rows"]), "0.133")
        self.num(min(x[0.0]["E_err"] for x in r["rows"]), "0.019")
        self.num(max(x[0.0]["E_err"] for x in r["rows"]), "0.106")
        self.assertLess(max(abs(x[0.0]["acc"] - x[0.5]["acc"]) for x in r["rows"]), 0.002)
        self.assertLess(max(acc) - r["true_acc"], 0.003)                          # no estimate is clearly better than the truth
        self.assertLess(r["true_acc"] - min(acc), 0.01 + 1e-9)                    # the loss is about one point at most
        self.whole(1000, "1000")
        self.whole(100000, "100000")

    # ------------------------------------------------------------ every printed number is accounted for
    def test_zz_every_printed_number_is_accounted_for(self):
        if not on_reference():
            self.skipTest("REFPLATFORM: the platform-bound tests above did not run")
        printed = set()
        for text in TEXTS.values():
            for key, body in BLOCK.findall(text):
                printed |= set(re.findall(r"\\num\{([^}]*)\}", body))
        missing = sorted(printed - CHECKED - EXEMPT)
        self.assertEqual(missing, [], msg="numbers printed in [A] blocks that no test checks")


if __name__ == "__main__":
    unittest.main()
