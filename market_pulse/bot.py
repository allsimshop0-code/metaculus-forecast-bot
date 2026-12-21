"""Forecast the open questions of Metaculus's quarterly Market Pulse Challenge.

    uv run python -m market_pulse.bot             # submit forecasts
    uv run python -m market_pulse.bot --dry-run   # print them only

Questions without a statistical model (earnings, company guidance) are skipped: in
this tournament a skipped question scores 0, while a poor forecast scores below 0.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import requests

from market_pulse import families
from market_pulse.data import NotConfigured
from market_pulse.families import Family
from market_pulse.model import metaculus_cdf, sample_to_cdf

API = "https://www.metaculus.com/api"
MAX_DATA_AGE_DAYS = 6


def tournament_slugs(today: date) -> list[str]:
    """This quarter's contest and the next one, which can open before the quarter."""
    override = os.getenv("MARKET_PULSE_TOURNAMENT")
    if override:
        return [override]
    quarter = (today.month - 1) // 3
    following = (today.year + 1, 0) if quarter == 3 else (today.year, quarter + 1)
    return [
        f"market-pulse-{year % 100}q{q + 1}"
        for year, q in ((today.year, quarter), following)
    ]


class Metaculus:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Token {token}"

    def exists(self, slug: str) -> bool:
        response = self.session.get(f"{API}/projects/tournaments/{slug}/", timeout=60)
        if response.status_code == 404:
            return False
        response.raise_for_status()
        return True

    def open_posts(self, slug: str) -> list[dict]:
        posts: list[dict] = []
        while True:
            response = self.session.get(
                f"{API}/posts/",
                params={
                    "tournaments": slug,
                    "statuses": "open",
                    "limit": 50,
                    "offset": len(posts),
                    "include_description": "true",
                },
                timeout=60,
            )
            response.raise_for_status()
            page = response.json()["results"]
            posts += page
            if len(page) < 50:
                return posts

    def forecast(self, question_id: int, cdf: list[float]) -> None:
        response = self.session.post(
            f"{API}/questions/forecast/",
            json=[
                {
                    "question": question_id,
                    "source": "api",
                    "probability_yes": None,
                    "probability_yes_per_category": None,
                    "continuous_cdf": cdf,
                }
            ],
            timeout=60,
        )
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")

    def comment(self, post_id: int, text: str) -> None:
        response = self.session.post(
            f"{API}/comments/create/",
            json={
                "text": text,
                "parent": None,
                "included_forecast": True,
                "is_private": True,
                "on_post": post_id,
            },
            timeout=60,
        )
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")


def open_questions(post: dict, now: datetime) -> list[dict]:
    group = post.get("group_of_questions")
    questions = group["questions"] if group else [post.get("question")]
    return [
        q
        for q in questions
        if q
        and q.get("status") == "open"
        and datetime.fromisoformat(q["scheduled_close_time"].replace("Z", "+00:00")) > now
    ]


def build_forecast(
    family: Family, question: dict, today: date
) -> tuple[list[float], str]:
    resolves = date.fromisoformat(question["scheduled_resolve_time"][:10])
    label = question.get("label") or question["title"]
    period = families.parse_period(label, resolves)
    if period is None:
        raise ValueError(f"cannot read the period from {label!r}")
    start, end = period
    series = [families.load(symbol) for symbol in family.symbols]
    known = families.last_date(series)
    if today - known > timedelta(days=MAX_DATA_AGE_DAYS):
        raise ValueError(f"market data stops at {known}")
    if known >= start:
        raise ValueError("the period has already started")
    skip = families.trading_days(known, start - timedelta(days=1))
    horizon = families.trading_days(start - timedelta(days=1), end)
    sample = families.predict(family, series, horizon, skip)

    scaling = question["scaling"]
    grid = np.array(scaling["continuous_range"], dtype=float)
    low, mid, high = sample.quantiles(np.array([0.1, 0.5, 0.9]))
    width = grid[-1] - grid[0]
    if not grid[0] - width < mid < grid[-1] + width:
        raise ValueError(f"median {mid:.3g} is far outside the range; units changed?")
    cdf = metaculus_cdf(
        sample_to_cdf(sample, grid),
        question["open_lower_bound"],
        question["open_upper_bound"],
    )
    summary = (
        f"{label}: median {mid:.2f}, 80% interval {low:.2f} to {high:.2f} "
        f"(data through {known}, {skip}+{horizon} trading days)"
    )
    return cdf, summary


METHOD = (
    "Statistical forecast. The distribution comes from historical outcomes over the "
    "same number of trading days, rescaled to current volatility (for the VIX, "
    "weighted towards days with a similar VIX level). No directional view is taken."
)


def run(api: Metaculus, dry_run: bool, now: datetime) -> int:
    """Forecast everything that is open; returns the number of failures."""
    submitted = failures = 0
    found = False
    for slug in tournament_slugs(now.date()):
        if not api.exists(slug):
            print(f"{slug}: not published yet")
            continue
        found = True
        for post in api.open_posts(slug):
            family = families.match_family(post["title"])
            questions = open_questions(post, now)
            if family is None:
                if questions:
                    print(f"SKIP (no model) {post['title']}")
                continue
            summaries = []
            first_time = False
            for question in questions:
                try:
                    cdf, summary = build_forecast(family, question, now.date())
                    if not dry_run:
                        api.forecast(question["id"], cdf)
                except NotConfigured as e:
                    print(f"::warning::{family.name} skipped: {e}")
                    break
                except Exception as e:
                    failures += 1
                    print(f"::error::{family.name} question {question['id']}: {e}")
                    continue
                submitted += 1
                summaries.append(summary)
                mine = question.get("my_forecasts") or {}
                first_time = first_time or not mine.get("latest")
                print(f"{'DRY RUN' if dry_run else 'OK'} {family.name} {summary}")
            if summaries and first_time and not dry_run:
                try:
                    api.comment(post["id"], METHOD + "\n\n" + "\n".join(summaries))
                except Exception as e:
                    print(f"::warning::comment on post {post['id']} failed: {e}")
    if found:
        print(f"::notice::Market Pulse: {submitted} forecasts, {failures} failures")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    token = os.getenv("METACULUS_TOKEN")
    if not token:
        sys.exit("METACULUS_TOKEN is not set")
    if run(Metaculus(token), args.dry_run, datetime.now(timezone.utc)):
        sys.exit(1)


if __name__ == "__main__":
    main()
