import unittest
import numpy as np
import benchmark
from pipeline import features


class Evaluation(unittest.TestCase):
    def test_boundaries(self):
        dates = [f"2026-03-{i:02}" for i in range(1, 22) for _ in range(6)]
        cuts = benchmark.boundaries(dates)
        self.assertEqual(len(set(cuts)), 4)
        for c in cuts:
            self.assertEqual(c % 2, 0)
            self.assertLess(dates[c-1], dates[c])

    def test_models(self):
        games = [(f"2026-03-{i:02}", "ABCD"[i%4], "ABCD"[(i+1)%4],
                  i%3, i%2, i%6, i%5) for i in range(1, 31)]
        future = [("2026-04-01", "A", "E")]
        x, y, _, frame = features(games, future)
        for name in ("Poisson", "Dixon-Coles", "LightGBM", "XGBoost", "CatBoost"):
            with self.subTest(name=name):
                model = benchmark.fit(name, x, y, games)
                pred = benchmark.predict(model, frame, future)
                self.assertEqual(pred.shape, (2,))
                self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
