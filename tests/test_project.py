import json
import unittest

import numpy as np
import pandas as pd

from climate import samples
from predict import predict
from train import metrics, OUT


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.read_csv("example.csv", index_col=0, parse_dates=[0])

    def test_saved_model(self):
        table = pd.read_csv(OUT / "predictions.csv", index_col=0, parse_dates=[0])
        t = self.frame.index[-1] + pd.Timedelta(hours=1)
        self.assertAlmostEqual(predict(self.frame), table.loc[t, "lstm"], places=4)

    def test_gap(self):
        self.frame.index = self.frame.index[:-1].append(self.frame.index[-1:] + pd.Timedelta(hours=1))
        with self.assertRaises(ValueError):
            predict(self.frame)

    def test_no_leakage(self):
        data = pd.concat([self.frame]*5, ignore_index=True)
        data.index = pd.date_range("2014-12-30", periods=len(data), freq="h")
        x, _, last, times, mean, _ = samples(data)
        self.assertEqual(times[0], data.index[13])
        self.assertEqual(last[0], data.iloc[12, 0])
        data.loc["2015":, "T (degC)"] += 100
        changed = samples(data)
        np.testing.assert_array_equal(mean, changed[4])
        np.testing.assert_array_equal(x[times <= "2015-01-01"], changed[0][times <= "2015-01-01"])

    def test_metrics(self):
        df = pd.read_csv(OUT / "predictions.csv")
        report = json.loads((OUT / "metrics.json").read_text())
        self.assertEqual(len(df), report["counts"][2])
        self.assertTrue(df.time.is_unique and df.time.str.startswith("2016").all())
        for name in ("lstm", "persistence"):
            for key, value in metrics(df[name]-df.actual).items():
                self.assertAlmostEqual(value, report[name][key], places=6)
