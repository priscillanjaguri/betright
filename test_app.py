import unittest
from math import exp
from unittest.mock import patch
import sqlite3
import app


class Dashboard(unittest.TestCase):
    def test_probability_mass(self):
        for h,a in [(1.9,1.1),(.3,.4),(6,7)]:
            d = app.probabilities(h,a)
            self.assertAlmostEqual(sum(map(sum,d["matrix"])),1)
            self.assertAlmostEqual(d["matrix"][0][0],exp(-h-a))
            self.assertAlmostEqual(d["home_win"]+d["draw"]+d["away_win"],1)
            self.assertAlmostEqual(d["home_win"],app.probabilities(a,h)["away_win"])
            self.assertGreater(d["over"]["1.5"],d["over"]["2.5"])

    def test_reject_invalid_teams(self):
        for away in ("A","C"):
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE matches AS SELECT 'A' home,'B' away")
            with patch.object(app,"snapshot",return_value=((None,)*6,db)):
                with self.assertRaises(app.HTTPException) as ctx:
                    app.predict("A",away,app.today())
                self.assertEqual(ctx.exception.status_code,422)
