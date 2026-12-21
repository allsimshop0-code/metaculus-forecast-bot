"""Score the models on past two-week periods, using only data known at the time.

    uv run python -m market_pulse.backtest

The score is the log score against a uniform forecast over the question range, times
100. "naive" is a normal distribution with the volatility of the previous three
years (for the VIX it is centred on the last close, not on a maximum, so that gain is
flattering). "gain" is model minus naive. "PIT" counts how often the outcome landed in each
fifth of the forecast; equal counts mean honest uncertainty.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from market_pulse import families
from market_pulse.data import NotConfigured, Series, align
from market_pulse.families import FAMILIES, Family
from market_pulse.model import (
    DEFAULT,
    Params,
    Sample,
    metaculus_cdf,
    sample_to_cdf,
    uniform_sample,
)

HORIZON = 10
VARIANTS = {
    "default": DEFAULT,
    "fast vol": Params(half_life=15),
    "slow vol": Params(half_life=60),
    "low persistence": Params(vol_persistence=0.3),
    "full persistence": Params(vol_persistence=1.0),
}


def outcome(family: Family, series: list[Series], i: int) -> float:
    if family.kind == "spread":
        a, b = series
        return 100 * float(
            a.close[i + HORIZON] / a.close[i] - b.close[i + HORIZON] / b.close[i]
        )
    if family.kind == "vix":
        return float(series[0].high[i + 1 : i + 1 + HORIZON].max())
    return float(series[0].close[i + HORIZON])


def naive(family: Family, past: list[Series]) -> Sample:
    z = np.random.default_rng(0).standard_normal(4000)
    close = past[0].close[-750:]
    if family.kind == "spread":
        changes = 100 * (np.diff(np.log(close)) - np.diff(np.log(past[1].close[-750:])))
        return uniform_sample(changes.std() * HORIZON**0.5 * z)
    if family.kind == "yield":
        return uniform_sample(close[-1] + np.diff(close).std() * HORIZON**0.5 * z)
    spread = np.diff(np.log(close)).std() * HORIZON**0.5
    return uniform_sample(close[-1] * np.exp(spread * z))


def log_score(cdf: list[float], grid: np.ndarray, value: float) -> float:
    k = int(np.searchsorted(grid, value))
    if k == 0:
        mass = cdf[0]
    elif k == len(grid):
        mass = 1 - cdf[-1]
    else:
        mass = cdf[k] - cdf[k - 1]
    return 100 * float(np.log(mass * (len(grid) - 1)))


def evaluate(family: Family, start: str) -> list[str]:
    series = [families.load(symbol) for symbol in family.symbols]
    if len(series) == 2:
        series = list(align(*series))
        keep = (series[0].close > 0) & (series[1].close > 0)
        series = [Series(s.dates[keep], s.close[keep], s.high[keep]) for s in series]
    first = max(int(np.searchsorted(series[0].dates, np.datetime64(start))), 400)
    days = range(first, len(series[0].dates) - HORIZON, HORIZON)
    scores: dict[str, list[float]] = {name: [] for name in ("naive", *VARIANTS)}
    pit = []
    for i in days:
        past = [Series(s.dates[: i + 1], s.close[: i + 1], s.high[: i + 1]) for s in series]
        value = outcome(family, series, i)
        # Question ranges for levels move with the market; spreads and VIX do not.
        shift = past[0].close[-1] if family.kind in ("yield", "credit") else 0
        grid = np.linspace(*family.grid, 201) + shift
        base = metaculus_cdf(sample_to_cdf(naive(family, past), grid), True, True)
        scores["naive"].append(log_score(base, grid, value))
        for name, params in VARIANTS.items():
            sample = families.predict(family, past, HORIZON, 0, params)
            cdf = metaculus_cdf(sample_to_cdf(sample, grid, params), True, True)
            scores[name].append(log_score(cdf, grid, value))
            if name == "default":
                pit.append(np.interp(value, grid, cdf))
    if not pit:
        return [f"{family.name}: not enough history"]
    base = np.array(scores["naive"])
    gain = np.array(scores["default"]) - base
    error = gain.std() / len(gain) ** 0.5
    counts = np.histogram(pit, 5, (0, 1))[0].tolist()
    lines = [
        f"{family.name}: n={len(gain)} from {series[0].dates[days[0]]}, "
        f"naive {base.mean():.0f}, gain {gain.mean():+.1f} (se {error:.1f}), PIT {counts}"
    ]
    others = [
        f"{name} {np.mean(scores[name]) - base.mean():+.1f}"
        for name in VARIANTS
        if name != "default"
    ]
    lines.append(f"{family.name} variants: {', '.join(others)}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--only", choices=[f.name for f in FAMILIES])
    args = parser.parse_args()
    chosen = [f for f in FAMILIES if args.only in (None, f.name)]
    failed = False
    with ProcessPoolExecutor() as pool:
        jobs = [(f, pool.submit(evaluate, f, args.start)) for f in chosen]
        for family, job in jobs:
            try:
                for line in job.result():
                    print(f"::notice::{line}")
            except NotConfigured as e:
                print(f"::warning::{family.name} not checked: {e}")
            except Exception as e:
                failed = True
                print(f"::error::{family.name}: {e}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
