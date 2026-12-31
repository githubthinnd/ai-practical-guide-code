"""Reference solution of project P10 (Appendix F): every number of the governance dossier is recomputed by
project_p10.dossier() and must match the printed value in both languages."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPENDS = ["book/appendices/project-solutions/p10/vi.tex", "book/appendices/project-solutions/p10/en.tex"]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p10/{lang}.tex").read_text(encoding="utf-8") for lang in ("vi", "en")}

try:
    import numpy as np  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import capstone as C_raw
    from aiguide import project_p10 as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw)
    C = memo_module(C_raw)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs numpy, scipy and scikit-learn")
class TestDossier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = P.dossier()

    def check(self, value, text, scale=1.0):
        dec = len(text.split(".")[1]) if "." in text else 0
        self.assertLessEqual(abs(value * scale - float(text)), 0.5 * 10 ** -dec + 1e-12, msg=text)
        for lang, src in TEX.items():
            self.assertRegex(src, r"(?<![\d.])" + re.escape(text) + r"(?![\d])", msg=f"{text} missing in {lang}.tex")

    def test_register_owner_and_mitigation(self):
        reg = self.d["register"]
        self.assertEqual(len(reg), 6)
        for r in reg:
            self.assertTrue(r["owner"] and r["mitigation"] and r["function"] in ("Govern", "Map", "Measure", "Manage"))
            self.assertIn(r["risk"], TEX["vi"])                       # every risk is in the table
            self.assertIn(r["owner"], TEX["vi"])
            self.assertIn(r["mitigation"].replace("80%", r"$80\%$"), TEX["vi"])
        top, last = reg[0], reg[-1]
        self.check(top["mean"], "234.1")
        self.check(top["interval"][0], "64.2")
        self.check(top["interval"][1], "560.4")
        self.check(last["mean"], "31.3")
        vi_rows = [r["risk"] for r in reg]
        self.assertEqual(sorted(vi_rows, key=TEX["vi"].index), vi_rows)  # table rows in order of expected loss

    def test_datasheet(self):
        ds = self.d["datasheet"]
        self.assertEqual((ds["n"], ds["fields"], ds["train"], ds["test"]), (5000, 9, 3500, 1500))
        self.check(ds["churn"], "0.180")
        self.check(ds["missing_login"], "4.64", 100)
        for g, s in (("north", "36.2"), ("south", "29.9"), ("central", "23.8"), ("highlands", "10.1")):
            self.check(ds["regions"][g], s, 100)

    def test_card_intervals(self):
        card = self.d["card"]
        self.assertTrue(all(r["score_inside"] for r in card.values()))
        want = {"highlands": (152, "0.142", "0.268", "0.214"), "central": (337, "0.138", "0.219", None),
                "south": (461, "0.128", "0.194", None)}
        for g, (n, lo, hi, score) in want.items():
            self.assertEqual(card[g]["n"], n)
            self.check(card[g]["rate_lo"], lo)
            self.check(card[g]["rate_hi"], hi)
            if score:
                self.check(card[g]["mean_score"], score)
        self.assertEqual(P.dossier()["card"], card)                    # one command, same numbers

    def test_audit_and_monitoring(self):
        self.assertEqual(self.d["audit"]["n_2pct"], 149)
        det = self.d["detection"]["detect"]
        for p, s in ((0.005, "0.526"), (0.01, "0.776"), (0.02, "0.951"), (0.05, "0.9995")):
            self.check(det[p], s)
        m = self.d["monitoring"]
        self.check(m["psi_input"], "0.289")
        self.assertEqual(m["psi_concept"], 0.0)
        self.check(m["true"], "0.235")
        self.check(m["score"], "0.181")
        self.check(m["loss"], "4554")
        self.assertEqual(m["labels"], 464)
        self.assertIn("$464$", TEX["vi"])

    def test_tco_and_selfhost(self):
        t = self.d["tco"]
        self.check(t["cost"], "86.06")
        self.check(t["value"], "6210")
        self.check(t["ratio"], "72.2")
        self.assertEqual(t["tokens"], 108_000_000)
        self.check(t["avg_tok_s"], "3.42")
        self.check(t["breakeven_tok_s"], "926")
        self.check(t["gpu_year_usd"], "17520")
        self.check(t["api_year_usd"], "64.8")
        self.check(t["api_year_usd"] / 1000, "0.06")
        self.assertAlmostEqual(t["gpu_year_usd"] / t["api_year_usd"], 270, delta=0.5)

    def test_rubric_evidence(self):
        self.assertEqual(sum(self.d["rubric"].values()), 100)
        for pts in self.d["rubric"].values():
            self.assertIn(f"${pts}$", TEX["vi"])
        c = self.d["campaign"]
        self.check(c["uplift"], "12938")
        self.check(c["uplift_ci"][0], "9387")
        self.check(c["uplift_ci"][1], "16567")
        self.assertGreater(c["uplift_ci"][0], 0)
        llm = self.d["llm"]
        self.check(llm["corrected"], "0.892")
        self.assertEqual((llm["items"], llm["per_arm"]), (411, 842))
        lb = C.leakage_and_baselines()
        self.check(lb["leaky"]["auc"], "0.939")
        self.check(lb["oracle"]["auc"], "0.693")
        self.check(lb["logreg"]["auc"], "0.690")
        self.check(C.campaign_experiment()["break_even"], "0.1389")


if __name__ == "__main__":
    unittest.main()
