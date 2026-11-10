"""Reproduce every number printed in the chapter "Knowledge Representation and Logical Reasoning" (pure Python; numpy for
the neuro-symbolic simulation). Truth-table enumeration is the reference for DPLL and chaining; the family-tree closure
and the class-tree closure have closed forms; the decision table is checked against every input; seeds are fixed."""
import re
import unittest
from pathlib import Path

from aiguide import logic as L_raw
from aiguide.memo import memo_module

L = memo_module(L_raw)                       # experiments cached on disk, see aiguide/memo.py
HALF = 0.00051
CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/classical-ai/knowledge-reasoning"


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


class TestPropositional(unittest.TestCase):
    def test_rain_by_hand(self):
        r = L_raw.rain_example()
        self.assertEqual(r["rows"], 8)
        self.assertEqual(r["kb_models"], [(True, True, True)])
        self.assertTrue(r["entails_tron"])
        self.assertFalse(r["entails_not_uot"])

    def test_dpll_against_enumeration(self):
        r = L_raw.dpll_vs_bruteforce()
        self.assertEqual((r["agree"], r["instances"], r["assignments"]), (200, 200, 4096))

    def test_sat_phase(self):
        r = L.sat_phase()
        want = {20: [(1.0, 10), (1.0, 9), (0.84, 16), (0.70, 20), (0.20, 23), (0.02, 19), (0.0, 15)],
                40: [(1.0, 16), (1.0, 17), (0.88, 64), (0.58, 128), (0.06, 107), (0.02, 65), (0.0, 37)],
                60: [(1.0, 24), (1.0, 23), (0.88, 310), (0.60, 559), (0.04, 401), (0.0, 211), (0.0, 91)]}
        for n, rows in want.items():
            for x, (p, c) in zip((2.0, 3.0, 4.0, 4.3, 5.0, 6.0, 8.0), rows):
                self.assertAlmostEqual(r[(n, x)]["p_sat"], p, places=12, msg=(n, x))
                self.assertEqual(r[(n, x)]["median_calls"], c, msg=(n, x))
        self.assertEqual(2 ** 60, 1152921504606846976)

    def test_figure(self):
        pts = L_raw.sat_points()
        for n in (20, 40, 60):
            for got in figure_points(f"sat:{n}").values():
                self.assertEqual(got, [tuple(map(float, p)) for p in pts[n]])


class TestChaining(unittest.TestCase):
    def test_correctness(self):
        r = L.chaining_correctness()
        self.assertEqual((r["checked"], r["agree_forward"], r["agree_backward"]), (360, 360, 360))

    def test_cost(self):
        r = L.chaining_cost()
        self.assertEqual((r["rules"], r["facts"], r["forward_inferred"], r["forward_checks"]), (500, 50, 550, 1000))
        self.assertEqual((r["backward_goals"], r["backward_memo_calls"], r["distinct_needed"]), (2047, 222, 222))
        self.assertTrue(r["both"])
        self.assertEqual(r["forward_inferred"] - r["distinct_needed"], 328)     # derived but not needed

    def test_naive_vs_agenda(self):
        r = L_raw.naive_vs_agenda()
        self.assertEqual((r["naive_checks"], r["cycles"], r["agenda_checks"], r["derived"]), (10100, 101, 100, 101))
        self.assertEqual(101 * 100, 10100)


class TestFirstOrderAndGraphs(unittest.TestCase):
    def test_unification(self):
        u = L_raw.unification_examples()
        self.assertEqual(L_raw.resolve(u["a"], "?y"), "John")
        self.assertEqual(L_raw.resolve(u["a"], "?x"), ("Mother", "John"))
        self.assertIsNone(u["b"])
        self.assertIsNone(u["c"])

    def test_datalog(self):
        r = L_raw.datalog_ancestor()
        self.assertEqual((r["people"], r["parent_facts"], r["ancestor"], r["ancestor_semi"], r["closed_form"]), (31, 30, 98, 98, 98))
        self.assertEqual((r["rounds_naive"], r["deriv_naive"], r["rounds_semi"], r["deriv_semi"]), (5, 366, 5, 98))
        self.assertEqual(0 * 1 + 1 * 2 + 2 * 4 + 3 * 8 + 4 * 16, 98)

    def test_decision_table(self):
        r = L_raw.decision_table_check(L_raw.LOAN_RULES)
        self.assertEqual((r["inputs"], r["gaps"], r["overlaps"]), (1176, 12, 4))
        self.assertEqual(r["first_gap"], (740, 20))
        self.assertEqual(r["first_overlap"][:2], (730, 0))
        self.assertEqual(56 * 21, 1176)

    def test_knowledge_graph(self):
        r = L_raw.kg_example()
        self.assertEqual((r["triples"], r["closed"], r["inferred"], r["rounds"]), (17, 25, 8, 3))
        self.assertEqual(r["before"], [])
        self.assertEqual(r["after"], [("Laptop X1", 25), ("Điện thoại Z", 12)])
        t = L_raw.taxonomy_closure_size()
        self.assertEqual((t["classes"], t["asserted"], t["closed_subclass"], t["closed_form"]), (121, 120, 426, 426))
        self.assertEqual(3 * 1 + 9 * 2 + 27 * 3 + 81 * 4, 426)
        self.assertAlmostEqual(426 / 120, 3.6, delta=0.051)
        h = 4                                                         # exercise N2 closed form
        self.assertEqual(sum(d * 2 ** d for d in range(h + 1)), (h - 1) * 2 ** (h + 1) + 2)
        self.assertGreater(2 ** 60, 10 ** 18)

    def test_hierarchy_constraint(self):
        r = L.hierarchy_constraint()
        self.assertAlmostEqual(r["cat_acc"], 0.700, delta=HALF)
        self.assertAlmostEqual(r["sub_acc"], 0.307, delta=HALF)
        self.assertAlmostEqual(r["inconsistent"], 0.641, delta=HALF)
        self.assertAlmostEqual(r["joint_sub_acc"], 0.471, delta=HALF)
        self.assertAlmostEqual(r["joint_cat_acc"], 0.720, delta=HALF)


if __name__ == "__main__":
    unittest.main()
