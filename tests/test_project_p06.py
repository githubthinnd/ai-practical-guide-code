"""Reproduce every number printed in Appendix F, P06 (support-request agent). Pure Python, numpy and scipy."""
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/project-solutions/p06/vi.tex", "book/appendices/project-solutions/p06/en.tex"]

ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p06/{lang}.tex").read_text(encoding="utf-8")
       for lang in ("vi", "en")}

try:
    import numpy as np  # noqa: F401
    import scipy  # noqa: F401
    from aiguide import project_p06 as P
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def num(x, d=3):
    return f"\\num{{{x:.{d}f}}}"


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestP06(unittest.TestCase):
    def printed(self, *strings):
        for s in strings:
            for lang, tex in TEX.items():
                self.assertIn(s, tex, msg=f"{s!r} missing in {lang}.tex")

    def close(self, got, want, d=3):
        self.assertAlmostEqual(got, want, delta=0.5 * 10 ** -d + 1e-12)
        self.printed(num(want, d))

    def test_threshold(self):
        e = P.measure_error_rate()
        self.assertEqual((e["n"], e["wrong"]), (5000, 99))
        self.close(e["e"], 0.0198, 4)
        self.close(e["tau"], 101.0, 1)
        self.printed("$99$", "\\num{5000}")

    def test_m0(self):
        r = P.m0_experiment()
        self.assertEqual((r["tasks"], r["trials"]), (60, 8))
        self.assertEqual((r["double"], r["wrong_amount"], r["unapproved"], r["policy_wrong"]), (0, 0, 0, 0))
        self.assertEqual((r["refunds"], r["above_tau"]), (91, 31))
        self.close(r["steps"], 3.43, 2)
        self.close(r["calls"], 2.92, 2)
        want = {"status": (0.942, 0.781, 0.074, 0.600), "cancel": (0.908, 0.662, 0.078, 0.400),
                "refund": (0.933, 0.748, 0.074, 0.533), "address": (0.817, 0.414, 0.074, 0.133),
                "procedural": (0.928, 0.730, 0.043, 0.511)}
        for kind, (p1, p4, se4, p8) in want.items():
            self.close(r[kind][1][0], p1)
            self.close(r[kind][4][0], p4)
            self.close(r[kind][4][1], se4)
            self.close(r[kind][8][0], p8)
        self.close(r["procedural"][1][1], 0.012)
        self.close(r["procedural"][8][1], 0.075)
        for kind in ("status", "cancel", "refund"):
            self.assertGreaterEqual(r[kind][4][0], 0.6)
        self.assertLess(r["cancel"][4][0] - 0.6, r["cancel"][4][1])          # less than one SE above the threshold
        tasks = P.make_tasks(P.make_desk(), 15, 0)
        db = P.make_desk()
        self.assertEqual(sum(not db[t["order"]]["eligible"] for t in tasks if t["kind"] == "refund"), 3)
        self.printed("$480$", "$91$", "$31$", "$60$")

    def test_lead(self):
        r = P.m1_lead()
        self.close(r["before"]["L"], 1432.7, 1)
        self.close(100 * r["before"]["eta"], 1.05, 2)
        self.close(r["after"]["L"], 641.8, 1)
        self.close(100 * r["after"]["eta"], 2.08, 2)
        self.close(100 * r["share_approval"], 18.2, 1)
        self.assertEqual(r["closed_before"], 1425)
        self.printed("\\num{1425}", "\\num{2000}")

    def test_durable(self):
        d = P.durable_run()
        self.assertEqual((d["n"], d["double"], d["stuck"], d["llm_calls"], d["compensated"], d["waits"]),
                         (10000, 0, 0, 10000, 286, 5367))
        naive = P.durable_run(durable=False)
        self.assertEqual((naive["double"], naive["stuck"], naive["llm_calls"]), (1377, 19, 13575))
        self.printed("\\num{10000}", "$286$", "\\num{5367}", "\\num{1377}", "$19$", "\\num{13575}")

    def test_routing(self):
        r = P.m1_routing()
        for th, w in ((0.8, 0.095), (0.9, 0.051), (0.95, 0.028), (0.99, 0.000)):
            self.close(r["val"][th], w)
        self.assertEqual(r["threshold"], 0.95)
        self.close(r["straight_through"], 0.161)
        self.assertEqual(round(r["beta"] * r["n_inserted"]), 119)
        self.close(r["beta"], 0.298)
        self.close(r["beta_ci"][0], 0.255)
        self.close(r["beta_ci"][1], 0.344)
        self.assertEqual((r["n_audit"], r["audit_errors"]), (299, 6))
        self.close(r["audit_upper"], 0.039)
        self.printed("$119$", "$299$", "$6$", "\\num{20000}")


if __name__ == "__main__":
    unittest.main()
