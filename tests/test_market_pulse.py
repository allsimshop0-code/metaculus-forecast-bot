import unittest
from datetime import date, datetime, timezone
from unittest import mock

import numpy as np

from market_pulse import bot, families, model
from market_pulse.data import Series


def random_series(seed: int, level: float, vol: float, last: str = "2026-12-18") -> Series:
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64(last) - np.timedelta64(4000, "D"), np.datetime64(last) + np.timedelta64(1, "D"))
    dates = dates[np.is_busday(dates)]
    close = level * np.exp(np.cumsum(rng.normal(0, vol, len(dates))))
    close *= level / close[-1]
    return Series(dates, close, close * 1.02)


def question(low: float, high: float, steps: int = 200, **extra) -> dict:
    return {
        "id": 1,
        "title": "q",
        "label": "Dec 21 - Jan 1",
        "status": "open",
        "scheduled_close_time": "2026-12-21T04:00:00Z",
        "scheduled_resolve_time": "2027-01-01T21:00:00Z",
        "open_lower_bound": True,
        "open_upper_bound": True,
        "scaling": {"continuous_range": np.linspace(low, high, steps + 1).tolist()},
        **extra,
    }


TITLES = {
    "vix_max": "What will be the maximum intraday value of the VIX over these biweekly periods in Q4 2026?",
    "us10y": "What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026?",
    "hy_oas": "What will be the ending value of the ICE BofA US High Yield Option-Adjusted Spread for these biweekly periods of Q4 2026?",
    "nvda_msft": "How much will Nvidia's stock price returns exceed Microsoft's in these biweekly periods of Q4 2026?",
    "nvda_aapl": "How much will Nvidia's stock price returns exceed Apple's in these biweekly periods of Q4 2026?",
    "nq_es": "How much will Nasdaq-100 Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q4 2026?",
    "gold_es": "How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q4 2026?",
    "oil_es": "How much will Crude Oil Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q4 2026?",
}


class FamilyTests(unittest.TestCase):
    def test_real_titles_match_their_family(self):
        for name, title in TITLES.items():
            self.assertEqual(families.match_family(title).name, name)
        self.assertIsNone(
            families.match_family(
                "What will the first reported revenues after September 2026 be for the following companies?"
            )
        )

    def test_period_labels(self):
        cases = {
            ("Dec 21 - Jan 1", date(2027, 1, 1)): (date(2026, 12, 21), date(2027, 1, 1)),
            ("Nov 9-20 (wider range)", date(2026, 11, 20)): (date(2026, 11, 9), date(2026, 11, 20)),
            ("Dec 7 - Dec 18 (wider range)", date(2026, 12, 18)): (date(2026, 12, 7), date(2026, 12, 18)),
        }
        for (label, resolves), expected in cases.items():
            self.assertEqual(families.parse_period(label, resolves), expected)
        self.assertIsNone(families.parse_period("Nvidia", date(2026, 11, 25)))

    def test_trading_days_skip_holidays(self):
        self.assertEqual(families.trading_days(date(2026, 12, 20), date(2027, 1, 1)), 8)
        self.assertEqual(families.trading_days(date(2026, 11, 22), date(2026, 12, 4)), 9)
        self.assertIn(date(2026, 4, 3), families.market_holidays(2026))
        self.assertIn(date(2027, 3, 26), families.market_holidays(2027))


class CdfTests(unittest.TestCase):
    def check(self, cdf, steps, lower=True, upper=True):
        self.assertEqual(len(cdf), steps + 1)
        slope = np.diff(cdf)
        self.assertGreaterEqual(slope.min(), 0.01 / steps - 1e-9)
        self.assertLessEqual(slope.max(), 0.2 * 200 / steps + 1e-9)
        if lower:
            self.assertGreaterEqual(cdf[0], 0.001)
        else:
            self.assertEqual(cdf[0], 0)
        if upper:
            self.assertLessEqual(cdf[-1], 0.999)
        else:
            self.assertEqual(cdf[-1], 1)

    def test_rules_hold_even_for_a_very_narrow_forecast(self):
        for steps in (200, 301):
            grid = np.linspace(0, 10, steps + 1)
            narrow = model.uniform_sample(np.linspace(4.999, 5.001, 500))
            for lower, upper in ((True, True), (False, False)):
                cdf = model.metaculus_cdf(model.sample_to_cdf(narrow, grid), lower, upper)
                self.check(cdf, steps, lower, upper)

    def test_quantiles_survive_the_conversion(self):
        values = np.random.default_rng(1).normal(5, 1, 20000)
        grid = np.linspace(0, 10, 201)
        cdf = model.metaculus_cdf(
            model.sample_to_cdf(model.uniform_sample(values), grid), True, True
        )
        self.assertAlmostEqual(np.interp(5, grid, cdf), 0.5, delta=0.01)
        self.assertAlmostEqual(np.interp(6, grid, cdf), 0.84, delta=0.02)


class ModelTests(unittest.TestCase):
    def test_spread_width_follows_current_volatility(self):
        calm = random_series(1, 100, 0.01)
        other = Series(calm.dates, np.full(len(calm.dates), 50.0), np.full(len(calm.dates), 50.0))
        rng = np.random.default_rng(3)
        moves = np.diff(np.log(calm.close))
        moves[-40:] = rng.normal(0, 0.04, 40)
        wild_close = 100 * np.exp(np.concatenate([[0], np.cumsum(moves)]))
        wild = Series(calm.dates, wild_close, wild_close)

        def width(series):
            low, mid, high = model.return_spread(series, other, 10, 0).quantiles(
                np.array([0.16, 0.5, 0.84])
            )
            self.assertAlmostEqual(mid, 0, delta=0.2)
            return high - low

        self.assertAlmostEqual(width(calm) / 2, 100 * 0.01 * 10**0.5, delta=0.8)
        self.assertGreater(width(wild), 2 * width(calm))


class BotTests(unittest.TestCase):
    def test_slugs_cover_the_next_quarter(self):
        self.assertEqual(
            bot.tournament_slugs(date(2026, 12, 21)),
            ["market-pulse-26q4", "market-pulse-27q1"],
        )

    def test_run_forecasts_known_families_and_skips_the_rest(self):
        now = datetime(2026, 12, 20, 20, tzinfo=timezone.utc)
        series = {"VIX": random_series(5, 18, 0.05)}
        api = mock.Mock()
        api.exists.side_effect = lambda slug: slug == "market-pulse-26q4"
        closed = question(10, 50, id=2, status="closed")
        api.open_posts.return_value = [
            {
                "id": 7,
                "title": TITLES["vix_max"],
                "group_of_questions": {"questions": [question(10, 50), closed]},
            },
            {
                "id": 8,
                "title": "What will the first reported revenues be?",
                "group_of_questions": {"questions": [question(1, 2, id=3)]},
            },
        ]
        with mock.patch.object(families, "load", series.__getitem__):
            self.assertEqual(bot.run(api, dry_run=False, now=now), 0)
        self.assertEqual([c.args[0] for c in api.forecast.call_args_list], [1])
        api.comment.assert_called_once()

    def test_missing_key_skips_the_family_without_failing(self):
        api = mock.Mock()
        api.exists.side_effect = lambda slug: slug == "market-pulse-26q4"
        api.open_posts.return_value = [
            {
                "id": 7,
                "title": TITLES["hy_oas"],
                "group_of_questions": {"questions": [question(1.745, 4.755, 301)]},
            }
        ]
        families.load.cache_clear()
        with mock.patch.dict("os.environ"):
            bot.os.environ.pop("FRED_API_KEY", None)
            now = datetime(2026, 12, 20, 20, tzinfo=timezone.utc)
            self.assertEqual(bot.run(api, dry_run=False, now=now), 0)
        api.forecast.assert_not_called()

    def test_stale_data_and_wrong_units_are_refused(self):
        family = families.match_family(TITLES["us10y"])
        fresh = {"US10Y": random_series(2, 4.5, 0.01)}
        with mock.patch.object(families, "load", fresh.__getitem__):
            cdf, _ = bot.build_forecast(family, question(3.5, 5.5), date(2026, 12, 20))
            self.assertEqual(len(cdf), 201)
            with self.assertRaisesRegex(ValueError, "units"):
                bot.build_forecast(family, question(350, 550), date(2026, 12, 20))
        old = {"US10Y": random_series(2, 4.5, 0.01, last="2026-12-01")}
        with mock.patch.object(families, "load", old.__getitem__):
            with self.assertRaisesRegex(ValueError, "stops"):
                bot.build_forecast(family, question(3.5, 5.5), date(2026, 12, 20))


if __name__ == "__main__":
    unittest.main()
