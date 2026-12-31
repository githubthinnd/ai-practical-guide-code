"""Reproduce every number of the P07 reference solution (Appendix F) and check that it is printed in both languages.
The infrastructure is simulated in process (see aiguide/project_p07.py); the experiments of the MLOps chapters that the
solution reruns are cached on disk by aiguide/memo.py."""
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/project-solutions/p07/vi.tex", "book/appendices/project-solutions/p07/en.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEX = {lang: (ROOT / f"book/appendices/project-solutions/p07/{lang}.tex").read_text(encoding="utf-8") for lang in ("vi", "en")}

try:
    import numpy as np  # noqa: F401
    import sklearn  # noqa: F401
    from aiguide import mlops, monitoring, serving
    from aiguide import project_p07 as P_raw
    from aiguide.memo import memo_module
    P = memo_module(P_raw)
    M, Mo, S = memo_module(mlops), memo_module(monitoring), memo_module(serving)
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def fmt(x, d=3):
    return f"\\num{{{x:.{d}f}}}"


class Printed(unittest.TestCase):
    def printed(self, *items):
        for s in items:
            for lang, text in TEX.items():
                self.assertIn(s, text, f"{lang}: {s}")

    def near(self, got, want, d=3, printed=True):
        self.assertEqual(f"{got:.{d}f}", f"{want:.{d}f}")
        if printed:
            self.printed(fmt(want, d))

    def whole(self, got, want):
        self.assertEqual(round(got), want)
        self.printed(f"\\num{{{want}}}" if want >= 1000 else f"${want}$")


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestMilestones07(Printed):
    def test_m0(self):
        r = P.m0_pipeline()
        self.assertEqual(r["source_violations"], {"billing": [], "logins": [], "calls": []})
        d = r["defects"]
        self.assertEqual(d["clean"], [])
        self.assertEqual({k: v for k, v in d.items() if k != "clean"},
                         {"unit_change": ["range:tenure_months"], "null_spike": ["nulls:days_since_login"],
                          "duplicates": ["unique:customer_id"], "new_category": ["values:plan"],
                          "renamed_column": ["schema"]})
        self.assertEqual((r["pit_equal_p01"], r["n"]), (5000, 5000))
        self.assertEqual(r["fp1"], r["fp2"])
        self.assertEqual(r["fp1"], "f587e8fc20b1df03")
        self.assertEqual(r["run_id"], "be16664c97bb")
        self.printed("f587e8fc20b1df03", "be16664c97bb", "\\num{5000}/\\num{5000}")
        self.assertEqual(r["pit"]["gap"], 0.0)
        self.near(r["pit"]["offline"], 0.690)
        self.near(r["naive"]["offline"], 0.994)
        self.near(r["naive"]["scoring"], 0.673)
        self.near(r["naive"]["gap"], 0.321)
        self.assertGreater(r["naive"]["gap"], 0.02)

    def test_m1(self):
        r = P.m1_design()
        self.whole(r["base_profit"], 74191)
        m = r["modes"]
        self.near(m["daily"]["in_time"] * 100, 75.5, 1)
        self.near(m["hourly"]["in_time"] * 100, 98.5, 1)
        self.assertGreater(m["stream"]["in_time"], 0.999)
        for k, v in (("daily", 56001), ("hourly", 73042), ("stream", 74165)):
            self.whole(m[k]["profit"], v)
        self.whole(m["hourly"]["profit"] - m["daily"]["profit"], 17041)
        self.whole(m["stream"]["profit"] - m["hourly"]["profit"], 1123)
        h = r["holdout"]
        self.near(h[0.05]["sd"], 0.115)
        self.near(h[0.1]["sd"], 0.083)
        self.near(h[0.2]["sd"], 0.065)
        self.assertEqual(h[0.1]["coverage"], 0.92)
        self.assertEqual(min(k for k, v in h.items() if v["sd"] < 0.1), 0.1)
        for k, v in ((0.05, 11355), (0.1, 24300), (0.2, 49256)):
            self.whole(h[k]["cost"], v)
        self.assertEqual(r["replicas"], 7)
        self.near(r["p95_formula"], 163, 0, printed=False)
        self.near(r["p95_sim"], 163, 0, printed=False)
        self.near(r["p95_minus_one"], 212, 0, printed=False)
        self.printed("\\num{163}", "\\num{212}")
        self.assertLessEqual(r["p95_formula"], 200)
        self.assertGreater(r["p95_minus_one"], 200)
        self.near(r["observed_rate"], 0.182)
        c = r["contract"]
        self.assertEqual([c[k]["passes"] for k in ("v1", "v2", "v3")], [True, False, True])
        self.near(c["v1"]["gap"], -0.003)
        self.near(c["v2"]["gap"], 0.274)
        self.near(c["v3"]["gap"], -0.001)

    def test_m2(self):
        r = P.m2_tracking()
        self.assertEqual(r["best_id"], r["best_id_again"])
        self.assertEqual(r["best_id"], "96b73a491351")
        self.printed("96b73a491351", "($20$)")
        self.assertEqual(r["val_auc"], r["val_auc_again"])
        self.near(r["val_auc"], 0.657)
        self.near(r["test_auc"], 0.690)
        blocked = {v: sorted(f) for v, (ok, f) in r["promoted"].items()}
        self.assertEqual(blocked, {"ref": [], "calib": ["calib", "slice"], "clip": ["auc", "directional"], "region": [],
                                   "swap": ["consistency"], "fill": ["consistency"]})
        self.assertTrue(r["promoted"]["region"][0])
        self.assertTrue(all(not r["promoted"][v][0] for v in ("calib", "clip", "swap", "fill")))
        d = P_raw.m2_dag()
        self.assertEqual(d["first"], ["extract", "validate", "features", "train", "evaluate"])
        self.assertEqual(d["second"], ["train", "evaluate"])
        self.assertEqual(d["flaky_failures"], 1)
        self.assertEqual(d["flaky_runs"], d["first"])
        self.assertEqual(d["gated_executed"], ["extract"])
        self.assertIsNotNone(d["gate_message"])
        ct = M.ct_summary()
        self.whole(ct["oracle_total"], 1722593)
        self.whole(ct["gated"]["short"], 8606)
        self.whole(ct["static"]["short"], 51457)
        self.near(ct["gated"]["short"] / ct["oracle_total"] * 100, 0.50, 2)

    def test_m3(self):
        r = P.m3_service()
        self.assertEqual(r["max_diff"], 0.0)
        self.assertEqual((r["rejected_clean"], r["rejected_planted"]), (0, 9))
        self.assertTrue(r["fallback_flag"])
        self.assertFalse(r["ok_flag"])
        self.assertTrue(r["live"] and r["ready"])
        from aiguide.framing import p01_arrays, split
        X, y, _ = p01_arrays()
        _, te = split(len(y), 0)
        self.assertEqual(int((X[te][:10, 1] * 30 <= 72).sum()), 1)      # the one planted row still in range
        self.assertEqual(X[te][:10, 1][X[te][:10, 1] * 30 <= 72].tolist(), [2.0])
        self.assertEqual((r["shadow_differ"], r["missing"], r["first_differ"]), (60, 60, 9))
        self.printed("$60$", "$9$")
        self.assertEqual(r["per_arm"], 2530)
        self.printed("\\num{2530}")
        c1, c5 = r["canary"][0.01], r["canary"][0.05]
        self.near(c1["minutes"], 42.2, 1)
        self.near(c5["minutes"], 8.4, 1)
        self.assertEqual((c1["loud_failed"], c5["loud_failed"]), (120.0, 600.0))
        self.near(c1["loud_share"] * 100, 0.047)
        self.near(c5["loud_share"] * 100, 1.19, 2)
        self.assertLess(c1["loud_share"], 0.01)
        self.assertGreater(c5["loud_share"], 0.01)
        self.assertEqual(r["replicas"], 7)
        sims = {100.0: 163, 110.0: 177, 120.0: 214, 130.0: 366}
        for lam, v in sims.items():
            self.assertEqual(round(r["load"][lam]["sim"]), v)
            self.printed(f"\\num{{{v}}}")
        self.assertLessEqual(r["load"][100.0]["sim"], 200)
        self.assertGreater(r["load"][120.0]["sim"], 200)
        a = S.autoscale_experiment()
        self.near(a["scheduled"]["hours"], 137.55, 2)
        self.assertEqual(a["scheduled"]["bad_minutes"], 7)
        self.near(a["scheduled"]["bad_share"] * 100, 0.9, 1)
        b = S.abuse_experiment()
        self.assertEqual(round(b["bucket"]["p95_normal"]), 186)
        self.near(b["bucket"]["rejected_abuser"] * 100, 89.8, 1)

    def test_m4(self):
        r = P.m4_monitoring()
        self.assertEqual(r["covariate"]["psi_alarm_month"], 1)
        self.near(r["covariate"]["max_regret"] * 100, 0.26, 2)
        c = r["concept"]
        self.assertEqual((c["regret_2_month"], c["z_alarm_month"], c["known_at"]), (7, 5, 7))
        self.near(c["regret_at"] * 100, 2.82, 2)
        self.near(c["psi_score_12"], 0.004)
        # The chosen slice threshold z* = 4 fires in the same month as |z| > 3.
        self.near(c["z"][5], -4.15, 2)
        self.assertEqual(next(t for t in sorted(c["z"]) if abs(c["z"][t]) > 4), 5)
        self.assertLessEqual(c["known_at"], c["regret_2_month"] + 2 + 1)   # within a month of the labels arriving
        f = r["fill_bug"]
        self.near(f["false_day"] * 100, 0.036)
        self.near(f["false_year"] * 100, 12.3, 1)
        self.assertEqual(round(r["budget"]["minutes"]), 216)
        self.near(r["budget"]["burn_2pct_1h"], 14.4, 1)
        self.near(r["burn_example"], 14.4, 1, printed=False)
        self.printed("$144$", "$216$")
        t = Mo.slice_table()
        self.near(t[4.0]["false_year"], 0.020)
        self.near(t[4.0]["false_year"] * 100, 2.0, 1)
        self.assertEqual(t[4.0]["median_month"], 3.0)
        self.assertLess(t[4.0]["false_year"], 0.05)


if __name__ == "__main__":
    unittest.main()
