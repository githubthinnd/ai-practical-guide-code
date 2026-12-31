"""Reproduce every number printed in the chapter "Business Process Automation with AI" (numpy 2.3.4, scipy in code/.venv)."""
import math
import unittest

try:
    import numpy as np  # noqa: F401
    import scipy  # noqa: F401
    from aiguide import workflows as W
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H1 = 0.051
H2 = 0.0051
H3 = 0.00051
H4 = 0.000051


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestLeadTime(unittest.TestCase):
    def test_baseline(self):
        r = W.lead_time()
        self.assertEqual(r["closed"], 1425.0)
        self.assertEqual(r["touch"], 15)
        self.assertAlmostEqual(100 * r["touch_share"], 1.05, delta=H2)
        self.assertAlmostEqual(r["mean"], 1419.4, delta=H1)
        self.assertAlmostEqual(r["median"], 1152.8, delta=H1)
        self.assertAlmostEqual(r["p90"], 2701.6, delta=H1)
        self.assertEqual(sum(w for _, _, w in W.REFUND_PROCESS), 1410)
        self.assertAlmostEqual(1425 / 60, 23.75)

    def test_automate_fast_step(self):
        r = W.lead_time(skip=("Tiếp nhận và phân loại",))
        self.assertEqual(r["closed"], 1302.0)
        self.assertAlmostEqual(r["mean"], 1296.1, delta=H1)
        self.assertAlmostEqual(100 * (1 - 1302 / 1425), 8.6, delta=H1)

    def test_remove_approval(self):
        # approvals only above the threshold tau* = 100 dollars of the agents chapter: 82% of refunds skip the step
        r = W.lead_time(skip=("Quản lý phê duyệt",), skip_share=0.82)
        self.assertAlmostEqual(r["closed"], 636.2, delta=H1)
        self.assertAlmostEqual(0.82 * 962, 788.84)
        self.assertAlmostEqual(1425 - 788.84, 636.16)
        self.assertAlmostEqual(r["mean"], 632.5, delta=H1)
        self.assertAlmostEqual(r["median"], 456.8, delta=H1)
        self.assertAlmostEqual(r["p90"], 1217.3, delta=H1)
        self.assertAlmostEqual(100 * (1 - 636.16 / 1425), 55.4, delta=H1)

    def test_breakeven(self):
        self.assertAlmostEqual(W.breakeven_accuracy(5, 0.5, 40), 0.9375)
        self.assertAlmostEqual(5 * 0.5 / 40, 0.0625)


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestOrchestration(unittest.TestCase):
    def test_closed_form_steps(self):
        p, k = 0.05, 4
        q = (1 - p) ** k
        self.assertAlmostEqual(q, 0.814506, delta=5e-7)
        self.assertAlmostEqual(1 - 0.814506, 0.185494, delta=1e-12)
        self.assertAlmostEqual(0.05 * 0.814506, 0.0407253, delta=5e-8)
        self.assertAlmostEqual(0.185494 / 0.0407253, 4.555, delta=H3)
        self.assertAlmostEqual(4 / 0.95, 4.211, delta=H3)
        c = W.orchestration_closed_form("naive", p)
        self.assertAlmostEqual(c["calls"], 4.555, delta=H3)
        self.assertAlmostEqual(c["duplicates"], 0.555, delta=H3)
        self.assertAlmostEqual(W.orchestration_closed_form("durable", p)["calls"], 4.211, delta=H3)
        self.assertEqual(W.orchestration_closed_form("restart_idem", p)["duplicates"], 0.0)

    def test_simulation(self):
        expect = {"naive": (0.553, 4.553), "restart_idem": (0.0, 4.553), "durable": (0.0, 4.208)}
        for s, (dup, calls) in expect.items():
            r = W.simulate_orchestration(s, 0.05)
            with self.subTest(strategy=s):
                self.assertAlmostEqual(r["duplicates"], dup, delta=H3)
                self.assertAlmostEqual(r["calls"], calls, delta=H3)
                self.assertAlmostEqual(r["effects"] - r["duplicates"], 4.0)

    def test_high_crash_rate(self):
        self.assertAlmostEqual(W.orchestration_closed_form("naive", 0.2)["duplicates"], 3.207, delta=H3)
        self.assertAlmostEqual(W.orchestration_closed_form("durable", 0.2)["calls"], 5.0)
        self.assertAlmostEqual(W.simulate_orchestration("naive", 0.2)["duplicates"], 3.237, delta=H3)
        self.assertAlmostEqual(W.simulate_orchestration("durable", 0.2)["calls"], 5.008, delta=H3)
        self.assertAlmostEqual(W.orchestration_closed_form("naive", 0.2)["calls"], 7.207, delta=H3)
        self.assertAlmostEqual(W.simulate_orchestration("restart_idem", 0.2)["calls"], 7.237, delta=H3)
        self.assertEqual(W.simulate_orchestration("restart_idem", 0.2)["duplicates"], 0.0)

    def test_listing_contract(self):
        calls = []
        state = {"id": 7}
        flips = iter([False, True, False, False, False])
        ok = W.run_durable(["a", "b", "c"], state, lambda s, key: calls.append(key), lambda: next(flips))
        self.assertFalse(ok)
        self.assertTrue(W.run_durable(["a", "b", "c"], state, lambda s, key: calls.append(key), lambda: next(flips)))
        self.assertEqual(calls, ["7:a", "7:b", "7:b", "7:c"])
        log = []
        W.compensate(["reserve", "charge"], {"reserve": lambda: log.append("r"), "charge": lambda: log.append("c")})
        self.assertEqual(log, ["c", "r"])
        self.assertEqual(W.route(0.9, 0.9), "auto")
        self.assertEqual(W.route(0.89, 0.9), "human")


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestIntegration(unittest.TestCase):
    def test_saga(self):
        r = W.saga_experiment()
        self.assertAlmostEqual(100 * r["plain"]["inconsistent"], 2.945, delta=1e-9)
        self.assertEqual(r["saga"]["inconsistent"], 0.0)
        self.assertAlmostEqual(100 * r["saga"]["compensated"], 2.945, delta=1e-9)

    def test_outbox(self):
        r = W.outbox_experiment()
        self.assertAlmostEqual(100 * r["dual_write_lost"], 0.987, delta=1e-9)
        self.assertEqual(r["outbox_lost"], 0.0)
        self.assertAlmostEqual(100 * r["outbox_duplicates"], 1.046, delta=1e-9)

    def test_outage(self):
        f = W.outage_fluid(100, 120, 30)
        self.assertEqual((f["backlog"], f["drain"], f["max_wait"], f["sync_failed"]), (3000, 150.0, 30, 3000))
        self.assertAlmostEqual(3000 / 120, 25.0)
        s = W.outage_sim()
        self.assertEqual(s["peak"], 2959.0)
        self.assertAlmostEqual(s["drain"], 156.0, delta=H1)


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = W.routing_table()

    def test_model_error(self):
        self.assertAlmostEqual(self.r["model_error"], 1.5 / 9.5)
        self.assertAlmostEqual(self.r["model_error"], 0.1579, delta=H4)

    def test_table(self):
        # threshold: automated %, error of automated cases (% of all cases), blind %, assisted %
        expect = {0.8: (70.15, 6.86, 7.45, 9.54), 0.9: (37.12, 2.03, 3.29, 6.16),
                  0.95: (16.15, 0.46, 2.14, 5.06), 0.99: (1.71, 0.01, 1.98, 4.74)}
        for th, (auto, ae, blind, assisted) in expect.items():
            r = self.r[th]
            with self.subTest(th=th):
                self.assertAlmostEqual(100 * r["auto"], auto, delta=H2)
                self.assertAlmostEqual(100 * r["auto_error"], ae, delta=H2)
                self.assertAlmostEqual(100 * r["blind"], blind, delta=H2)
                self.assertAlmostEqual(100 * r["assisted"], assisted, delta=H2)
                self.assertGreater(r["assisted"], r["blind"])
                self.assertAlmostEqual(r["sim_assisted"], r["assisted"], delta=0.0015)

    def test_worked_example(self):
        r = self.r[0.9]
        self.assertAlmostEqual(r["auto"], 0.3712, delta=H4)
        self.assertAlmostEqual(r["human"], 0.6288, delta=H4)
        self.assertAlmostEqual(r["auto_error"], 0.0203, delta=H4)
        self.assertAlmostEqual(r["wrong_sent"], 0.1376, delta=H4)
        self.assertAlmostEqual(0.1579 - 0.0203, 0.1376, delta=1e-12)
        self.assertAlmostEqual(0.6288 * 0.02, 0.0126, delta=H4)
        self.assertAlmostEqual(0.0203 + 0.0126, 0.0329, delta=1e-12)
        self.assertAlmostEqual(r["blind"], 0.0329, delta=H4)
        self.assertAlmostEqual(0.3 * 0.1376, 0.0413, delta=H4)
        self.assertAlmostEqual(0.0203 + 0.0413, 0.0616, delta=1e-12)
        self.assertAlmostEqual(r["assisted"], 0.0616, delta=H4)
        self.assertAlmostEqual(r["sim_assisted"], 0.0611, delta=H4)
        # bias at which assisted review equals blind review at this threshold
        self.assertAlmostEqual(0.6288 * 0.02 / 0.1376, 0.091, delta=H3)


@unittest.skipUnless(HAVE, "needs numpy and scipy")
class TestAudit(unittest.TestCase):
    def test_audit(self):
        self.assertEqual(W.audit_size(0.01), 299)
        self.assertAlmostEqual(math.log(0.05) / math.log(0.99), 298.1, delta=H1)
        self.assertAlmostEqual(2.9957 / 0.01005, 298.1, delta=H1)
        self.assertAlmostEqual(math.log(0.05), -2.9957, delta=H4)
        self.assertAlmostEqual(math.log(0.99), -0.01005, delta=0.000005)
        self.assertEqual(W.audit_table(), {0: 299, 1: 473, 2: 628})
        self.assertAlmostEqual(3 / 0.01, 300)
        for k, n in {0: 299, 1: 473, 2: 628}.items():
            self.assertLess(W.clopper_pearson_upper(k, n), 0.01)
            self.assertGreaterEqual(W.clopper_pearson_upper(k, n - 1), 0.01)


if __name__ == "__main__":
    unittest.main()
