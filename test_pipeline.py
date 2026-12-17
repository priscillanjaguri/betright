import unittest
from pipeline import features


class Features(unittest.TestCase):
    def test_phase_two(self):
        games = [("2026-08-01", "A", "B", 3, 0, 8, 2, 2.2, 0.6)]
        x, _, _, f = features(games, [("2026-08-07", "A", "B"),
                                      ("2026-08-14", "B", "A")])
        self.assertEqual(x.team_elo.tolist(), [1500, 1500])
        self.assertAlmostEqual(x.iloc[0].team_xg_5, 1.4)
        self.assertGreater(f.iloc[0].team_elo, 1500)
        self.assertAlmostEqual(f.iloc[0].team_elo + f.iloc[1].team_elo, 3000)
        self.assertAlmostEqual(f.iloc[0].team_xg_5, 1.6)
        self.assertAlmostEqual(f.iloc[1].team_xga_5, 1.6)
        self.assertAlmostEqual(f.iloc[0].team_venue_goals_5, 1.8)
        self.assertAlmostEqual(f.iloc[3].team_venue_goals_5, 1.4)

    def test_only_prior_days(self):
        games = [("2026-08-01", "A", "B", 3, 0, 8, 2),
                 ("2026-08-02", "B", "A", 2, 1, 5, 4)]
        x, y, _, future = features(games, [("2026-08-07", "A", "C")])
        self.assertEqual(y.tolist(), [3, 0, 2, 1])
        self.assertAlmostEqual(x.iloc[0].team_goals_5, 1.4)
        self.assertAlmostEqual(x.iloc[2].opponent_goals_5, 1.8)
        self.assertEqual(future.team_rest.tolist(), [5, 7])
        self.assertEqual(future.home.tolist(), [1, 0])
        self.assertTrue(x.columns.equals(future.columns))


if __name__ == "__main__":
    unittest.main()
