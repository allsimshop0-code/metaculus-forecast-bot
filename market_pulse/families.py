"""Which question gets which data and which model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache

import numpy as np

from market_pulse import data, model
from market_pulse.data import Series
from market_pulse.model import DEFAULT, Params, Sample


@dataclass(frozen=True)
class Family:
    name: str
    title: re.Pattern
    kind: str  # "spread", "yield", "credit" or "vix"
    symbols: tuple[str, ...]
    grid: tuple[float, float]  # usual question range, used by the backtest


def _title(text: str) -> re.Pattern:
    return re.compile(text, re.IGNORECASE)


FAMILIES = (
    Family("vix_max", _title(r"maximum intraday value of the VIX"), "vix", ("VIX",), (10, 50)),
    Family("us10y", _title(r"ending value of the UST 10Y Yield"), "yield", ("US10Y",), (3.5, 6)),
    Family("hy_oas", _title(r"ending value of the ICE BofA US High Yield Option-Adjusted Spread"), "credit", ("HYOAS",), (1.745, 4.755)),
    Family("nvda_msft", _title(r"Nvidia's stock price returns exceed Microsoft's"), "spread", ("NVDA", "MSFT"), (-15, 15)),
    Family("nvda_aapl", _title(r"Nvidia's stock price returns exceed Apple's"), "spread", ("NVDA", "AAPL"), (-15, 15)),
    Family("nq_es", _title(r"Nasdaq-100 Futures total price returns exceed S&P 500 Futures"), "spread", ("NQ=F", "ES=F"), (-5, 5)),
    Family("gold_es", _title(r"Gold Futures total price returns exceed S&P 500 Futures"), "spread", ("GC=F", "ES=F"), (-10, 10)),
    Family("oil_es", _title(r"Crude Oil Futures total price returns exceed S&P 500 Futures"), "spread", ("CL=F", "ES=F"), (-25, 25)),
)


def match_family(title: str) -> Family | None:
    return next((f for f in FAMILIES if f.title.search(title)), None)


@lru_cache(maxsize=None)
def load(symbol: str) -> Series:
    if symbol == "VIX":
        return data.vix()
    if symbol == "US10Y":
        return data.ten_year_yield()
    if symbol == "HYOAS":
        return data.fred("BAMLH0A0HYM2")
    return data.yahoo(symbol)


def predict(
    family: Family,
    series: list[Series],
    horizon: int,
    skip: int,
    params: Params = DEFAULT,
) -> Sample:
    """`skip` trading days pass before the period; the period lasts `horizon` days."""
    if family.kind == "spread":
        return model.return_spread(series[0], series[1], horizon, skip, params)
    if family.kind == "yield":
        return model.yield_level(series[0], horizon + skip, params)
    if family.kind == "credit":
        return model.credit_spread_level(series[0], horizon + skip, params)
    return model.vix_maximum(series[0], horizon, skip, params)


PERIOD = re.compile(r"([A-Z][a-z]{2})[a-z]* (\d{1,2})\s*[-–]\s*(?:([A-Z][a-z]{2})[a-z]* )?(\d{1,2})")


def parse_period(label: str, resolves: date) -> tuple[date, date] | None:
    """'Dec 21 - Jan 1' or 'Nov 9-20 (wider range)', with the year from `resolves`."""
    found = PERIOD.search(label)
    if not found:
        return None
    month, first, end_month, last = found.groups()

    def nearest(month_name: str, day: str) -> date:
        number = datetime.strptime(month_name, "%b").month
        options = [date(resolves.year + k, number, int(day)) for k in (-1, 0, 1)]
        return min(options, key=lambda d: abs((d - resolves).days))

    try:
        start, end = nearest(month, first), nearest(end_month or month, last)
    except ValueError:
        return None
    return (start, end) if start <= end else None


def _observed(day: date) -> date:
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _good_friday(year: int) -> date:
    # Anonymous Gregorian algorithm for Easter Sunday.
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    month, day = divmod(h + k - 7 * m + 114, 31)
    return date(year, month, day + 1) - timedelta(days=2)


@lru_cache(maxsize=None)
def market_holidays(year: int) -> frozenset[date]:
    memorial = date(year, 5, 31)
    memorial -= timedelta(days=memorial.weekday())
    days = {
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _good_friday(year),
        memorial,
        _observed(date(year, 6, 19)),
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(date(year, 12, 25)),
    }
    # The exchange does not move a Saturday New Year's Day to Friday.
    if date(year, 1, 1).weekday() != 5:
        days.add(_observed(date(year, 1, 1)))
    return frozenset(days)


def trading_days(after: date, through: date) -> int:
    """US trading days later than `after`, up to and including `through`."""
    count = 0
    day = after + timedelta(days=1)
    while day <= through:
        if day.weekday() < 5 and day not in market_holidays(day.year):
            count += 1
        day += timedelta(days=1)
    return count


def last_date(series: list[Series]) -> date:
    return min(np.datetime64(s.dates[-1], "D").astype(date) for s in series)
