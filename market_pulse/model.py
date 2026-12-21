"""Statistical forecasts for the recurring Market Pulse question families.

Every model returns a weighted sample of possible outcomes. The sample comes from
what actually happened after comparable days in the past, rescaled to today's
volatility, so fat tails and skew come from the data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from market_pulse.data import Series, align


@dataclass(frozen=True)
class Params:
    half_life: float = 20.0  # trading days, for the volatility estimate
    vol_persistence: float = 0.8  # 1 = today's volatility lasts, 0 = long-run average
    vix_bandwidth: float = 0.15  # kernel width, in log VIX
    smoothing: float = 0.2  # kernel width, as a fraction of the sample's spread
    tail_weight: float = 0.05  # share of a 2.5x wider copy mixed in


DEFAULT = Params()
MIN_HISTORY = 250


@dataclass(frozen=True)
class Sample:
    values: np.ndarray
    weights: np.ndarray

    def quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        order = np.argsort(self.values)
        cumulative = np.cumsum(self.weights[order])
        midpoints = (cumulative - 0.5 * self.weights[order]) / cumulative[-1]
        return np.interp(probabilities, midpoints, self.values[order])


def uniform_sample(values: np.ndarray) -> Sample:
    return Sample(values, np.full(len(values), 1.0 / len(values)))


def ewma_volatility(changes: np.ndarray, half_life: float) -> np.ndarray:
    """Volatility known at the end of each day, from that day's and earlier changes."""
    decay = 0.5 ** (1.0 / half_life)
    variance = float(np.mean(changes[:60] ** 2))
    out = np.empty(len(changes))
    for i, change in enumerate(changes):
        variance = decay * variance + (1 - decay) * change * change
        out[i] = variance
    return np.sqrt(np.maximum(out, 1e-12))


def _scaled_moves(
    changes: np.ndarray, horizon: int, skip: int, params: Params
) -> np.ndarray:
    """Past `horizon`-day moves starting `skip` days ahead, at today's volatility."""
    if len(changes) < MIN_HISTORY + horizon + skip:
        raise ValueError("not enough history")
    vol = ewma_volatility(changes, params.half_life)
    long_run = math.sqrt(float(np.mean(vol**2)))
    expected = vol**params.vol_persistence * long_run ** (1 - params.vol_persistence)
    total = np.concatenate([[0.0], np.cumsum(changes)])
    starts = np.arange(20, len(changes) - horizon - skip)
    begin = starts + 1 + skip
    moves = total[begin + horizon] - total[begin]
    return moves / expected[starts] * expected[-1]


def return_spread(
    a: Series, b: Series, horizon: int, skip: int, params: Params = DEFAULT
) -> Sample:
    """Percentage-point gap between the returns of a and b over the period."""
    a, b = align(a, b)
    # Crude oil futures closed below zero once (2020-04-20); drop such days.
    valid = (a.close > 0) & (b.close > 0)
    changes = 100 * (
        np.diff(np.log(a.close[valid])) - np.diff(np.log(b.close[valid]))
    )
    moves = _scaled_moves(changes, horizon, skip, params)
    # Past outperformance is not evidence of future outperformance: no drift.
    return uniform_sample(np.concatenate([moves, -moves]))


def yield_level(series: Series, horizon: int, params: Params = DEFAULT) -> Sample:
    moves = _scaled_moves(np.diff(series.close), horizon, 0, params)
    return uniform_sample(series.close[-1] + np.concatenate([moves, -moves]))


def credit_spread_level(
    series: Series, horizon: int, params: Params = DEFAULT
) -> Sample:
    """Log changes, so the skew towards sudden widening is kept."""
    moves = _scaled_moves(np.diff(np.log(series.close)), horizon, 0, params)
    return uniform_sample(series.close[-1] * np.exp(moves - np.median(moves)))


def vix_maximum(
    series: Series, horizon: int, skip: int, params: Params = DEFAULT
) -> Sample:
    """Highest intraday VIX in the period, learned from days with a similar VIX."""
    level = np.log(series.close)
    if len(level) < MIN_HISTORY + horizon + skip:
        raise ValueError("not enough history")
    windows = np.lib.stride_tricks.sliding_window_view(np.log(series.high), horizon)
    starts = np.arange(len(level) - horizon - skip)
    ratio = windows[starts + 1 + skip].max(axis=1) - level[starts]
    distance = (level[starts] - level[-1]) / params.vix_bandwidth
    weights = np.exp(-0.5 * distance**2) + 1e-6
    return Sample(np.exp(level[-1] + ratio), weights / weights.sum())


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2)))


def sample_to_cdf(
    sample: Sample, grid: np.ndarray, params: Params = DEFAULT
) -> np.ndarray:
    """Smooth probability of the outcome being at or below each grid point."""
    points = sample.quantiles((np.arange(200) + 0.5) / 200)
    low, mid, high = sample.quantiles(np.array([0.16, 0.5, 0.84]))
    width = max((high - low) / 2, 1e-9)

    def smooth(centres: np.ndarray, bandwidth: float) -> np.ndarray:
        return _normal_cdf((grid[:, None] - centres[None, :]) / bandwidth).mean(axis=1)

    core = smooth(points, params.smoothing * width)
    wide = smooth(mid + 2.5 * (points - mid), 2.5 * params.smoothing * width)
    return (1 - params.tail_weight) * core + params.tail_weight * wide


def metaculus_cdf(cdf: np.ndarray, open_lower: bool, open_upper: bool) -> list[float]:
    """Apply Metaculus's rules: minimum slope, maximum step, mass at open bounds."""
    n = len(cdf) - 1
    low = 0.0 if open_lower else float(cdf[0])
    high = 1.0 if open_upper else float(cdf[-1])
    scaled = (np.asarray(cdf, dtype=float) - low) / (high - low)
    floor = 0.001 if open_lower else 0.0
    ceiling = 0.999 if open_upper else 1.0
    location = np.arange(n + 1) / n
    out = floor + (ceiling - floor - 0.01) * scaled + 0.01 * location
    # No single step may hold more than 0.2 (for 200 steps); spread any excess.
    cap = 0.2 * 200 / n * 0.95
    steps = np.diff(out)
    if steps.max() > cap:
        total = steps.sum()
        for _ in range(100):
            over = steps > cap
            excess = float((steps[over] - cap).sum())
            if excess < 1e-12:
                break
            steps[over] = cap
            steps[~over] *= 1 + excess / steps[~over].sum()
        steps *= total / steps.sum()
        out = np.concatenate([[out[0]], out[0] + np.cumsum(steps)])
    return [float(v) for v in np.round(np.clip(out, 0.0, 1.0), 10)]
