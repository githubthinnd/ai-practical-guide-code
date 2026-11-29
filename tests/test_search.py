"""Reproduce every number printed in the chapter "Solving Problems by Searching" (pure Python, fixed seeds)."""
import itertools
import math
import random
import re
import unittest
from collections import Counter
from functools import lru_cache
from pathlib import Path

from aiguide import search as S
from aiguide.memo import memo_module
S = memo_module(S)   # expensive experiments cached on disk, see aiguide/memo.py

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/classical-ai/search"
_LAYERS = {}


def layers():
    if "d" not in _LAYERS:
        _LAYERS["d"] = S.puzzle_layers()
    return _LAYERS["d"]


def inversions(s):
    t = [v for v in s if v]
    return sum(1 for i in range(len(t)) for j in range(i + 1, len(t)) if t[i] > t[j])


class TestFormulation(unittest.TestCase):
    def test_parity_worked_example(self):
        self.assertEqual(math.factorial(9), 362880)
        self.assertEqual(inversions((1, 2, 3, 4, 5, 6, 8, 7, 0)), 1)
        hard = (8, 6, 7, 2, 5, 4, 3, 0, 1)
        self.assertEqual(inversions(hard), 24)
        self.assertEqual(7 + 5 + 5 + 1 + 3 + 2 + 1 + 0, 24)
        self.assertNotIn((1, 2, 3, 4, 5, 6, 8, 7, 0), layers())

    def test_state_space(self):
        d = layers()
        self.assertEqual(len(d), 181440)
        self.assertEqual(len(d), math.factorial(9) // 2)
        c = Counter(d.values())
        self.assertEqual(max(c), 31)
        self.assertEqual(c[31], 2)
        self.assertEqual(d[(8, 6, 7, 2, 5, 4, 3, 0, 1)], 31)
        self.assertEqual(c.most_common(1)[0], (24, 24047))
        self.assertTrue(all(inversions(s) % 2 == 0 for s in d))


class TestUninformed(unittest.TestCase):
    GRAPH = {"S": [("A", 1), ("B", 5)], "A": [("G", 10)], "B": [("G", 1)], "G": []}

    def test_worked_example(self):
        succ = lambda x: self.GRAPH[x]
        path, _ = S.bfs("S", lambda x: x == "G", succ)
        self.assertEqual(path, ["S", "A", "G"])
        self.assertEqual(1 + 10, 11)
        path, cost, _ = S.astar("S", lambda x: x == "G", succ)
        self.assertEqual(path, ["S", "B", "G"])
        self.assertEqual(cost, 6)

    def test_puzzle_table(self):
        r = S.uninformed_puzzle(layers=layers())
        want = {8: (367.58, 40423.64), 12: (2532.42, 50631.8), 16: (15139.54, 40773.6)}
        for d, (gen, dfs) in want.items():
            self.assertAlmostEqual(r[d]["bfs_generated"], gen, places=2)
            self.assertAlmostEqual(r[d]["dfs_length"], dfs, places=2)

    def test_terrain(self):
        r = S.terrain_experiment()
        self.assertEqual((r["bfs_steps"], r["bfs_cost"]), (58, 138))
        self.assertEqual((r["ucs_steps"], r["ucs_cost"]), (60, 84))
        self.assertEqual(r["astar_cost"], 84)
        self.assertEqual((r["ucs_expanded"], r["astar_expanded"]), (704, 543))
        self.assertAlmostEqual(138 / 84 - 1, 0.64, places=2)
        self.assertAlmostEqual(1 - 543 / 704, 0.23, places=2)


class TestAStar(unittest.TestCase):
    def test_heuristics_worked_example(self):
        hard = (8, 6, 7, 2, 5, 4, 3, 0, 1)
        self.assertEqual(S.misplaced(hard), 7)
        self.assertEqual(S.manhattan(hard, S.GOAL_POS), 21)
        per_tile = []
        for i, v in enumerate(hard):
            if v:
                g = S.GOAL_POS[v]
                per_tile.append(abs(i // 3 - g // 3) + abs(i % 3 - g % 3))
        self.assertEqual(per_tile, [3, 2, 4, 2, 0, 2, 4, 4])

    def test_admissible_and_consistent_on_whole_space(self):
        d = layers()
        for s, dist in d.items():
            h = S.manhattan(s, S.GOAL_POS)
            self.assertLessEqual(S.misplaced(s), h)
            self.assertLessEqual(h, dist)
        sample = list(d)[::97]
        for s in sample:
            h = S.manhattan(s, S.GOAL_POS)
            for t, c in S.puzzle_moves(s):
                self.assertLessEqual(h, c + S.manhattan(t, S.GOAL_POS))

    def test_table(self):
        r = S.astar_experiment(layers=layers())
        want = {"ucs": (47522.33, 20.0, 1.0, 1.634), "misplaced": (3348.37, 20.0, 1.0, 1.411),
                "manhattan": (428.07, 20.0, 1.0, 1.250), "weighted": (294.34, 21.74, 0.5, 1.221)}
        for k, (e, c, o, b) in want.items():
            self.assertAlmostEqual(r[k]["expanded"], e, places=2)
            self.assertAlmostEqual(r[k]["cost"], c, places=2)
            self.assertAlmostEqual(r[k]["optimal_share"], o)
            self.assertAlmostEqual(r[k]["bstar"], b, places=3)
        self.assertAlmostEqual(47522.33 / 428.07, 111, delta=0.5)
        self.assertAlmostEqual(sum(1.249890 ** k for k in range(1, 21)), 428.07, delta=0.05)

    def test_grid_trace(self):
        t = S.example_trace()
        want = [((0, 0), 0, 3, 3), ((0, 1), 1, 4, 5), ((0, 2), 2, 5, 7), ((1, 2), 3, 4, 7), ((2, 2), 4, 3, 7),
                ((3, 2), 5, 2, 7), ((2, 1), 5, 2, 7), ((2, 0), 6, 1, 7), ((3, 0), 7, 0, 7)]
        self.assertEqual(t["order"], want)
        self.assertEqual(t["cost"], 7)
        self.assertEqual(3 + (3 + 3), 9)


class TestLocalSearch(unittest.TestCase):
    def test_worked_example(self):
        A, B, C, D = (0, 0), (2, 0), (2, 1), (0, 1)
        pts = [A, B, C, D]
        dist = [[math.dist(p, q) for q in pts] for p in pts]
        tour = [0, 2, 1, 3]
        self.assertAlmostEqual(S.tour_length(tour, dist), 2 * math.sqrt(5) + 2)
        self.assertAlmostEqual(2 * math.sqrt(5) + 2, 6.472136, places=6)
        self.assertAlmostEqual(2 * math.sqrt(5), 4.472136, places=6)
        self.assertAlmostEqual(S.tour_length(S.two_opt(tour[:], dist), dist), 6.0)
        self.assertAlmostEqual(math.exp(-0.1 / 0.5), 0.8187, places=4)
        self.assertAlmostEqual(math.exp(-0.1 / 0.01), 4.54e-5, delta=0.005e-5)

    def test_effort_genetic_does_not_use_fewer_evaluations(self):
        # the book explains the genetic algorithm's loss by its missing local step, not by a smaller budget
        r = S.search_effort()
        self.assertAlmostEqual(r["two_opt_tried"], 647.7, delta=0.05)
        self.assertEqual(r["genetic_offspring"], 3800)
        self.assertGreater(r["genetic_offspring"], 5 * r["two_opt_tried"])
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            self.assertIn(r"\num{3800}", text)
            self.assertIn(r"\num{648}", text)
            self.assertNotIn("ít đánh giá hơn" if lang == "vi" else "uses fewer evaluations", text)

    def test_held_karp_matches_brute_force(self):
        for n in (5, 7, 9):
            _, d = S.cities(n, 1)
            bf = min(S.tour_length((0,) + p, d) for p in itertools.permutations(range(1, n)))
            self.assertAlmostEqual(S.held_karp(d), bf, places=12)

    def test_table(self):
        r = S.local_search_experiment()
        self.assertAlmostEqual(r["optimum"], 2.9728, places=4)
        want = {"random": (218.0, 0.0), "two_opt": (1.31, 0.84), "anneal": (0.00, 1.0), "genetic": (2.60, 0.53)}
        for k, (gap, opt) in want.items():
            self.assertAlmostEqual(100 * r[k]["gap"], gap, delta=0.0051 if k != "random" else 0.051)
            self.assertAlmostEqual(r[k]["optimal"], opt)
        self.assertAlmostEqual(math.factorial(19) / 2, 6.1e16, delta=0.05e16)


class TestCSP(unittest.TestCase):
    def test_ac3_worked_example(self):
        dom, log = S.scheduling_example()
        self.assertEqual(dom, {"A": [1], "B": [2], "C": [3]})
        self.assertEqual(log, [("A", "B", [3]), ("B", "A", [1]), ("B", "C", [3]), ("C", "B", [1, 2]), ("A", "B", [2])])

    def test_queens(self):
        self.assertEqual([S.count_queens(n) for n in (4, 6, 8, 10, 12)], [2, 4, 92, 724, 14200])
        for n, plain, fc in ((8, 113, 67), (16, 10052, 43), (24, 411608, 44)):
            self.assertEqual(S.queens_nodes(n, forward=False, mrv=False)["nodes"], plain)
            self.assertEqual(S.queens_nodes(n, forward=True)["nodes"], fc)
        r = S.queens_nodes(32, forward=True)
        self.assertEqual(r["nodes"], 89)
        sol = r["solution"]
        self.assertTrue(all(S.queens_consistent(k, v, {j: w for j, w in sol.items() if j != k}) for k, v in sol.items()))

    def test_shift_schedule(self):
        r = S.shift_schedule()
        sol = r["solution"]
        self.assertEqual(sol, {0: (1, 2), 1: (1, 2), 2: (0, 3), 3: (0, 1), 4: (2, 3), 5: (4, 5), 6: (4, 5)})
        self.assertEqual(r["checks"], 208)
        days = {p: [d for d, v in sol.items() if p in v] for p in range(6)}
        self.assertEqual({p: len(v) for p, v in days.items()}, {0: 2, 1: 3, 2: 3, 3: 2, 4: 2, 5: 2})
        for p, ds in days.items():
            self.assertFalse(any(d + 1 in ds and d + 2 in ds for d in ds))
        busy = {(0, 0), (0, 1), (1, 5), (1, 6), (2, 2), (3, 3), (4, 4), (5, 0)}
        self.assertFalse(any((p, d) in busy for d, v in sol.items() for p in v))
        self.assertEqual(math.comb(6, 2), 15)
        # the printed table matches the solution
        text = (CHAPTER / "vi.tex").read_text(encoding="utf-8")
        rows = re.search(r"label\{tab:search:shifts\}.*?\\midrule\n(.*?)\\bottomrule", text, re.S).group(1)
        for p, line in enumerate(rows.strip().splitlines()):
            cells = [c.strip() for c in line.rstrip("\\").split("&")][1:]
            self.assertEqual([d for d, c in enumerate(cells) if "times" in c], days[p])


class TestAdversarial(unittest.TestCase):
    def test_worked_tree(self):
        r = S.worked_tree()
        self.assertEqual(r["value"], 5)
        self.assertEqual(r["minimax"], 5)
        self.assertEqual(r["evaluated"], [5, 9, 7, 3, 6, 2])

    def test_tictactoe(self):
        r = S.tictactoe_experiment()
        self.assertEqual((r["value"], r["value_ab"], r["value_ordered"]), (0, 0, 0))
        self.assertEqual(r["minimax_nodes"], 549946)
        self.assertEqual(r["alphabeta_nodes"], 18297)
        self.assertEqual(r["ordered_nodes"], 7275)
        self.assertEqual(round(549946 / 18297), 30)
        self.assertEqual(round(549946 / 7275), 76)

    def test_ucb_worked_example(self):
        self.assertAlmostEqual(math.log(13), 2.564949, places=6)
        self.assertAlmostEqual(math.sqrt(math.log(13) / 10), 0.506453, places=6)
        self.assertAlmostEqual(math.sqrt(math.log(13) / 3), 0.924653, places=6)
        self.assertAlmostEqual(S.ucb1(6, 10, 13), 1.3162, places=4)
        self.assertAlmostEqual(S.ucb1(1, 3, 13), 1.6410, places=4)
        self.assertAlmostEqual(1.414214 * 0.506453, 0.7162, places=4)
        self.assertAlmostEqual(1.414214 * 0.924653, 1.3077, places=4)
        self.assertAlmostEqual(0.3333 + 1.3077, 1.6410, places=4)

    def test_bouton_matches_minimax(self):
        @lru_cache(None)
        def win(s):
            return any(not win(t) for t in S.nim_moves(s))
        pos = {tuple(sorted(h)) for h in itertools.product(range(2), range(4), range(6), range(8))}
        self.assertTrue(all(win(s) == S.nim_winning(s) for s in pos))
        self.assertEqual(len(S.nim_positions()), 122)
        self.assertAlmostEqual(S.random_move_rate(), 0.163, places=3)

    def test_mcts_figure(self):
        edge, state = S.mcts_experiment(), S.mcts_experiment(per_edge=False)
        self.assertEqual(edge, [(10, 0.252), (30, 0.369), (100, 0.508), (300, 0.708), (1000, 0.884), (3000, 0.98)])
        self.assertEqual(state, [(10, 0.252), (30, 0.37), (100, 0.739), (300, 0.925), (1000, 0.938), (3000, 0.938)])
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            for name, pts in (("mcts:edge", edge), ("mcts:state", state)):
                block = re.search(r"%% %s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name}")
                got = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual(got, [(float(a), b) for a, b in pts])

    def test_transposition_bug_example(self):
        # from (1, 6), losing move "take the whole 6-heap" gives (1); the winning move gives (1, 1)
        s = (0, 0, 1, 6)
        self.assertIn((0, 0, 0, 1), S.nim_moves(s))
        self.assertTrue(S.nim_winning((0, 0, 0, 1)))
        self.assertFalse(S.nim_winning((0, 0, 1, 1)))
        self.assertEqual([t for t in S.nim_moves(s) if not S.nim_winning(t)], [(0, 0, 1, 1)])
        self.assertIn((0, 0, 0, 1), S.nim_moves((0, 0, 1, 1)))
        wrong = sum(S.nim_winning(S.mcts_move(s, 3000, random.Random(k), per_edge=False)) for k in range(5))
        right = sum(S.nim_winning(S.mcts_move(s, 3000, random.Random(k))) for k in range(5))
        self.assertGreater(wrong, right)


if __name__ == "__main__":
    unittest.main()
