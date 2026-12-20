"""Focused temporal invariance checks, including equal-timestamp posts."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal

from lab1.features import earlier_history


class TemporalFeaturesTest(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"author":["a"]*9,
            "posted_at":pd.to_datetime(["2026-01-01","2026-01-02","2026-01-03",
             "2026-01-04","2026-01-05","2026-01-06","2026-01-07","2026-01-07","2026-03-01"],utc=True),
            "log_reactions":np.log1p([10,20,30,20,10,40,50,60,100]),
            "text":["text"]*9,"content_type":["text"]*9})

    def test_current_and_future_reactions_cannot_change_target_features(self):
        frame = self.fixture()
        before = earlier_history(frame).loc[6]
        frame.loc[6:,"log_reactions"] = 99999.0
        after = earlier_history(frame).loc[6]
        assert_series_equal(before,after)

    def test_tied_timestamp_is_excluded(self):
        frame = self.fixture()
        before = earlier_history(frame).loc[7]
        frame.loc[6,"log_reactions"] = 99999.0
        assert_series_equal(before,earlier_history(frame).loc[7])

    def test_past_reactions_do_change_target_features(self):
        frame = self.fixture()
        before = earlier_history(frame).loc[6,"recent_mean_3"]
        frame.loc[5,"log_reactions"] = 20.0
        self.assertNotEqual(before,earlier_history(frame).loc[6,"recent_mean_3"])

    def test_timestamp_units_and_recent_window(self):
        frame = self.fixture()
        result = earlier_history(frame)
        self.assertEqual(result.loc[6,"tenure_days"],6.0)
        self.assertEqual(result.loc[8,"posts_last_30d"],0)


if __name__ == "__main__":
    unittest.main()
