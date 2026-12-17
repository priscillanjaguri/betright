import sqlite3
import unittest
from datetime import date, timedelta
from unittest.mock import patch
import pandas as pd
import feature_store as store


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.matches = [((date(2025,1,1)+timedelta(days=i)).isoformat(),
                         *("AB" if i < 6 else "BA"), i%4, i%2, 5, 4, 2.1, 1.2)
                        for i in range(35)]
        store.materialize(self.db,"one",self.matches)

    def test_offline_online_parity(self):
        games = [("2025-03-01","A","B"),("2025-03-08","B","A")]
        x,y,dates,future = store.features(self.matches,games)
        actual,goals,days = store.training(self.db,"one")
        pd.testing.assert_frame_equal(x,actual)
        pd.testing.assert_series_equal(y,goals)
        self.assertEqual(dates,days)
        pd.testing.assert_frame_equal(store.online(self.db,"one",games),future)
        with self.assertRaises(ValueError):
            store.online(self.db,"one",[self.matches[-1][:3]])

    def test_reuse(self):
        with patch.object(store,"features",side_effect=AssertionError):
            store.materialize(self.db,"one",self.matches)
        self.assertEqual(store.metadata(self.db,"one")["rows"],70)

    def test_revision_and_leakage(self):
        revised = self.matches.copy()
        revised[1] = (*revised[1][:3],9,*revised[1][4:])
        store.materialize(self.db,"two",revised)
        for i in [0,1]:
            pd.testing.assert_frame_equal(store.historical(self.db,"one",*revised[i][:3]),
                                          store.historical(self.db,"two",*revised[i][:3]))
        self.assertFalse(store.historical(self.db,"one",*revised[2][:3]).equals(
                         store.historical(self.db,"two",*revised[2][:3])))
        self.assertEqual(store.training(self.db,"one")[1].iat[2],1)
