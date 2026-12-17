import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import select
from enrichment import backfill
from pipeline import features


class PhaseFour(unittest.TestCase):
    def test_promotion(self):
        scores = {"Poisson": dict(mae=1,rmse=1.1), "Ensemble": dict(mae=.995,rmse=1.09)}
        self.assertEqual(select(scores,"Poisson"),"Poisson")
        scores["Ensemble"].update(mae=.98,rmse=1.11)
        self.assertEqual(select(scores,"Poisson"),"Poisson")
        scores["Ensemble"]["rmse"] = 1.09
        self.assertEqual(select(scores,"Poisson"),"Ensemble")

    def test_decay(self):
        x = features([("2026-01-01","A","B",4,0,5,1)],
                     [("2026-01-02","A","C"),("2026-04-01","A","C")])[-1]
        self.assertGreater(x.iloc[0].team_decay_goals,x.iloc[2].team_decay_goals)

    def test_verified_archive(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
          CREATE TABLE matches(day, home, away, hg, ag, hxg, axg);
          INSERT INTO matches VALUES('2023-09-01','Man City','A',1,0,NULL,NULL),
            ('2023-09-02','Man City','B',2,0,NULL,NULL),
            ('2023-09-03','Man City','C',1,0,1.7,0.4);
        """)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "understat-2023.csv").write_text(
                "provider,season,date,home,away,score,home_xg,away_xg,totals_unreliable\n" +
                "".join(f"Understat,2023,2023-09-0{i},Manchester City,{club},1-0,1.2,0.3,false\n"
                        for i,club in enumerate("ABC",1)))
            backfill(db,root)
        self.assertEqual(db.execute("SELECT hxg FROM matches ORDER BY day").fetchall(),
                         [(1.2,), (None,), (1.7,)])
        db.close()
