import json
import sqlite3
import unittest
from pathlib import Path

from review import plan

ROOT = Path(__file__).parent


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.r = json.loads((ROOT / "synthetic.json").read_text())
        self.m = self.r["metrics"]
        self.m["stress_net"] = 5
        self.m["joint_net"] = 2
        self.r["checks"]["paired_feed_ok"] = True
        self.m["paired_lower"] = 0.01

    def check(self, action):
        result = plan(self.r)
        self.assertEqual(result["action"], action)
        self.assertFalse(result["order_authorized"] or result["deployment_authorized"])

    def test_archive(self):
        self.r = json.loads((ROOT / "legacy.json").read_text())
        self.check("SIP_REPLAY")

    def test_feed_roles(self):
        del self.r["checks"]["paired_feed_ok"]
        self.check("FEED_CHECK")
        self.r["mode"] = "shadow"
        with self.assertRaises(ValueError):
            plan(self.r)
        self.r["feed"] = "iex"
        self.check("REVIEW")
        self.r["mode"] = "development"
        self.check("REVIEW")
        self.r["feed"] = "raw"
        with self.assertRaises(ValueError):
            plan(self.r)

    def test_cost_contract(self):
        self.m["joint_net"] = -1
        self.check("COST")
        del self.m["joint_net"]
        with self.assertRaises(ValueError):
            plan(self.r)
        self.r["primary_bps"] = 1.5
        self.m["joint_net"] = 2
        with self.assertRaises(ValueError):
            plan(self.r)

    def test_sealed(self):
        self.r["mode"] = "sealed"
        with self.assertRaises(ValueError):
            plan(self.r)
        self.r = {k: self.r[k] for k in ("run_id", "symbol", "revision", "mode", "source")}
        self.check("SEALED")

    def test_incident_precedence(self):
        self.r["mode"] = "live"
        self.r["checks"].update(integrity_ok=False, reconciled=False, drift=True)
        del self.r["metrics"]
        self.check("INCIDENT")
        self.r["checks"]["reconciled"] = True
        self.check("INTEGRITY")

    def test_quality(self):
        self.check("REVIEW")
        self.m["paired_lower"] = 0
        self.check("UNCERTAIN")
        self.m["green_days"] = 30
        self.check("DAILY")
        self.m["payoff"] = 1.1
        self.check("EDGE")
        self.m["ex_best_day"] = -1
        self.check("CONCENTRATION")
        self.m["delayed_net"] = -1
        self.check("COST")
        self.m["max_dd_fraction"] = 0.16
        self.check("TAIL")

    def test_feedback(self):
        self.r["checks"]["calibration_bad"] = True
        self.check("CALIBRATE")
        self.r["checks"]["drift"] = True
        self.check("DRIFT")
        self.r["checks"]["cost_gap"] = True
        self.check("EXECUTION")

    def test_paper_requires_both(self):
        self.r["mode"] = "paper"
        self.r["feed"] = "iex"
        self.m.update(days=29, green_days=20)
        self.check("COLLECT")
        self.m.update(days=30, trades=99)
        self.check("COLLECT")
        self.m["trades"] = 100
        self.check("REVIEW")

    def test_bad_input(self):
        for value in (float("nan"), False, -1, None, 0.8):
            self.m["pf"] = value
            with self.assertRaises(ValueError):
                plan(self.r)
        self.m["pf"] = 1.24
        del self.r["checks"]["risk_ok"]
        with self.assertRaises(ValueError):
            plan(self.r)

    def test_memory(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.m["stress_net"] = -12
        first = plan(self.r, db)
        self.assertEqual(first["action"], "COST")
        self.assertEqual(first, plan(self.r, db))
        self.r["revision"] = "PA02-demo-b"
        with self.assertRaises(ValueError):
            plan(self.r, db)
        self.r["run_id"] = "new"
        self.assertEqual(plan(self.r, db)["action"], "PARK")
        self.r["run_id"] = "other"
        self.r["symbol"] = "NVDA"
        self.assertEqual(plan(self.r, db)["action"], "COST")


if __name__ == "__main__":
    unittest.main()
