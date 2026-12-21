"""Daily market history from free, key-less sources (Yahoo, FRED, CBOE)."""

from __future__ import annotations

import csv
import io
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import requests

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
USER_AGENT = "market-pulse-bot/1.0"


@dataclass(frozen=True)
class Series:
    """A daily series: ascending dates, and one float array per column."""

    dates: np.ndarray  # datetime64[D]
    close: np.ndarray
    high: np.ndarray

    def until(self, day: np.datetime64) -> "Series":
        n = int(np.searchsorted(self.dates, day, side="right"))
        return Series(self.dates[:n], self.close[:n], self.high[:n])


def make_series(rows: list[tuple[str, float, float]]) -> Series:
    """Build a Series from (iso date, close, high) rows, last row wins per date."""
    by_date = {day: (close, high) for day, close, high in rows}
    if not by_date:
        raise ValueError("no rows in market data response")
    days = sorted(by_date)
    return Series(
        np.array(days, dtype="datetime64[D]"),
        np.array([by_date[d][0] for d in days], dtype=float),
        np.array([by_date[d][1] for d in days], dtype=float),
    )


def _get(url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(4):
        try:
            response = requests.get(
                url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30
            )
            if response.ok:
                return response
            error = f"HTTP {response.status_code}"
        except requests.RequestException as e:
            error = type(e).__name__  # the message can contain the URL and its key
        time.sleep(2 * 2**attempt)
    raise RuntimeError(f"could not fetch {url}: {error}")


def yahoo(symbol: str, start: str = "2005-01-01") -> Series:
    """Daily bars; close is adjusted for splits and dividends."""
    begin = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    payload = _get(
        YAHOO_URL.format(symbol=requests.utils.quote(symbol)),
        {
            "interval": "1d",
            "period1": int(begin.timestamp()),
            "period2": int(time.time()),
            "events": "div,splits",
        },
    ).json()
    result = payload["chart"]["result"][0]
    offset = result["meta"].get("gmtoffset", 0)
    quote = result["indicators"]["quote"][0]
    closes = result["indicators"].get("adjclose", [{}])[0].get("adjclose") or quote["close"]
    rows = []
    for stamp, close, high in zip(result["timestamp"], closes, quote["high"]):
        if close is None or high is None:
            continue
        day = datetime.fromtimestamp(stamp + offset, timezone.utc).date().isoformat()
        rows.append((day, close, high))
    return make_series(rows)


def fred(series_id: str) -> Series:
    """FRED's official API when FRED_API_KEY (free) is set, else its public CSV."""
    key = os.getenv("FRED_API_KEY")
    if key:
        payload = _get(
            FRED_API_URL, {"series_id": series_id, "api_key": key, "file_type": "json"}
        ).json()
        pairs = [(o["date"], o["value"]) for o in payload["observations"]]
    else:
        text = _get(FRED_URL, {"id": series_id}).text
        pairs = [tuple(r) for r in list(csv.reader(io.StringIO(text)))[1:] if len(r) == 2]
    return make_series(
        [(day, float(v), float(v)) for day, v in pairs if v not in ("", ".")]
    )


def cboe_vix() -> Series:
    rows = []
    for row in csv.DictReader(io.StringIO(_get(CBOE_VIX_URL).text)):
        day = datetime.strptime(row["DATE"], "%m/%d/%Y").date().isoformat()
        rows.append((day, float(row["CLOSE"]), float(row["HIGH"])))
    return make_series(rows)


def vix() -> Series:
    try:
        return cboe_vix()
    except Exception as e:
        print(f"CBOE VIX history failed ({e}); using Yahoo")
        return yahoo("^VIX")


def ten_year_yield() -> Series:
    """FRED DGS10, extended with Yahoo ^TNX for the days FRED has not published."""
    recent = yahoo("^TNX")
    try:
        base = fred("DGS10")
    except Exception as e:
        print(f"FRED DGS10 failed ({e}); using ^TNX only")
        return recent
    new = recent.dates > base.dates[-1]
    return Series(
        np.concatenate([base.dates, recent.dates[new]]),
        np.concatenate([base.close, recent.close[new]]),
        np.concatenate([base.high, recent.high[new]]),
    )


def align(a: Series, b: Series) -> tuple[Series, Series]:
    """Keep only the dates both series have."""
    _, ia, ib = np.intersect1d(a.dates, b.dates, return_indices=True)
    return (
        Series(a.dates[ia], a.close[ia], a.high[ia]),
        Series(b.dates[ib], b.close[ib], b.high[ib]),
    )
