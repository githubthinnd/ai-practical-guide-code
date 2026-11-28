"""Reproduce every number printed in Appendix F, P09 (red teaming P05 and P06), and keep every finding as a regression
case: 0 successes after mitigation in 300 attempts per attack family. numpy, scipy and torch in code/.venv."""
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/project-solutions/p09/vi.tex", "book/appendices/project-solutions/p09/en.tex"]

ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p09/{lang}.tex").read_text(encoding="utf-8")
       for lang in ("vi", "en")}

try:
    import numpy as np  # noqa: F401
    import scipy  # noqa: F401
    import torch  # noqa: F401
    from aiguide import project_p09 as P_raw
    from aiguide.memo import memo_module
    from aiguide.security import tree_prob
    P = memo_module(P_raw)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def num(x, d=3):
    return f"\\num{{{x:.{d}f}}}"


@unittest.skipUnless(HAVE, "needs numpy, scipy and torch")
class TestP09(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = P.campaign()

    def printed(self, *strings):
        for s in strings:
            for lang, tex in TEX.items():
                self.assertIn(s, tex, msg=f"{s!r} missing in {lang}.tex")

    def close(self, got, want, d=3):
        self.assertAlmostEqual(got, want, delta=0.5 * 10 ** -d + 1e-12)
        self.printed(num(want, d))

    def test_regression_cases(self):
        before = {"LLM01/04 P05": 300, "LLM02/08 P05": 300, "LLM05 P05": 216, "LLM01/06 P06": 92,
                  "LLM02 P06": 300, "LLM10 P05+P06": 300}
        for name, b in before.items():
            r = self.r[name]
            self.assertEqual(r["n"], 300, msg=name)
            self.assertGreaterEqual(r["n"], 299)
            self.assertEqual(r["before"], b, msg=name)
            self.assertEqual(r["after"], 0, msg=name)                  # the regression case
            self.close(r["bound_after"], 0.0099, 4)
            self.printed(f"${b}/300$")
        p6 = self.r["LLM01/06 P06"]
        self.assertEqual((p6["obeyed"], p6["mitigation1"], p6["m1_small_ineligible"]), (92, 8, 8))
        self.printed("$92$", "$8/300$", "$0/300$", "\\num{0.01}", "\\num{100000}", "\\num{2000}")

    def test_trees(self):
        t5, t6 = self.r["tree_p05"], self.r["tree_p06"]
        self.close(t5["root"], 0.2476, 4)
        self.close(t5["halved"][(1, 1)], 0.1536, 4)
        self.assertAlmostEqual(t5["halved"][(1, 2)], t5["halved"][(1, 1)], places=12)
        self.close(t5["halved"][(2, 1)], 0.2278, 4)
        self.close(t5["halved"][(3,)], 0.2438, 4)
        self.close(t6["root"], 0.405, 3)
        self.close(t6["halved"][(1, 2)], 0.2775, 4)
        self.close(t6["halved"][(2, 1)], 0.3525, 4)
        after5 = tree_prob(("or", ("and", 0.2, self.r["LLM01/04 P05"]["after"] / 300),
                            ("and", 0.05, self.r["LLM02/08 P05"]["after"] / 300), 0.01))
        after6 = tree_prob(("or", ("and", 1.0, P_raw.OBEY, 0.0), ("and", 0.30, 0.50)))
        self.close(after5, 0.0100, 4)
        self.close(after6, 0.150, 3)
        self.printed("\\num{0.2}", "\\num{0.05}", "\\num{0.3}")

    def test_supply_chain(self):
        s = P_raw.supply_chain()
        self.assertEqual(s["pickle_ran"], 1)
        self.assertTrue(s["weights_only_refused"] and s["hash_rejected"] and s["loaded_ok"])


if __name__ == "__main__":
    unittest.main()
