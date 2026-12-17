import json
import math
import sqlite3
import unittest

from prometheus_client import generate_latest
from pipeline import live_scores, regression_scores


class RegressionMetrics(unittest.TestCase):
    def test_known_scores(self):
        scores = regression_scores([0, 2], [1, 2])
        self.assertEqual(scores["mae"], .5)
        self.assertAlmostEqual(scores["rmse"], math.sqrt(.5))
        self.assertEqual(scores["r2"], .5)
        self.assertTrue(math.isnan(regression_scores([1, 1], [1, 2])["r2"]))

    def test_live_join(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
        CREATE TABLE predictions(day,home,away,home_mean,away_mean);
        CREATE TABLE matches(day,home,away,hg,ag);
        INSERT INTO predictions VALUES(1,'A','B',1,2),(2,'C','D',3,4);
        """)
        self.assertTrue(math.isnan(live_scores(db)["live_mae"]))
        db.execute("INSERT INTO matches VALUES(1,'A','B',0,2)")
        scores = live_scores(db)
        self.assertEqual(scores["live_matches"], 1)
        self.assertEqual(scores["live_r2"], .5)
        self.assertEqual(scores["live_mae"], .5)
        self.assertAlmostEqual(scores["live_rmse"], math.sqrt(.5))
        db.close()

    def test_dashboard_metrics(self):
        with open("monitor/boards/football.json", encoding="utf8") as board:
            queries = {t["expr"] for p in json.load(board)["panels"] for t in p["targets"]}
        exported = generate_latest().decode()
        for prefix in ("football_", "football_baseline_", "football_live_"):
            for name in ("mae", "rmse", "r2"):
                self.assertIn(prefix + name, queries)
                self.assertIn("\n" + prefix + name + " ", exported)
