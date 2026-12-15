"""The nightly's feed alarms. Pure: no Modal, no network, no filesystem.

Two silences these turn into failures (design:
docs/superpowers/specs/2026-12-15-empty-feed-alarm-design.md):

- FEED EMPTY: feedparser returns an empty entry list on a network failure, an
  HTTP error or an error page, and the planner reads that as "nothing to do".
- SHOW QUIET: a show can stop publishing while its feed still lists old
  episodes. The Observing Japan Podcast did, from 2026-06-19 until it was
  dropped on 2026-12-14, and nothing said so.

A failure in `transcribe` reaches the developer as the Modal failure email
that `scheduled_job` already sends.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from corpus.identity import parse_transcript_filename

# A show with no transcript dated within this many days is reported quiet.
#
# A constant, for the same reason as the caps in corpus/planning.py: a
# threshold changeable with no code diff is one nobody can audit. Largest
# gaps between transcripts, measured on the live volume listing 2026-12-15
# (469 files): Geopolitical Cousins 35 days, The Jacob Shapiro Podcast 32.
QUIET_SHOW_DAYS = 45


@dataclass(frozen=True)
class FeedFetch:
    """What the fetch of one feed reported, for the FEED EMPTY message."""

    status: int | None
    bozo: bool
    error: str | None
    entries: int


def _describe(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def feed_fetch_of(
    parsed: Mapping[str, Any], status: int | None, fetch_error: BaseException | None
) -> FeedFetch:
    """The fetch facts, from the caller's own fetch and feedparser's result.

    A fetch error wins over a parse error: when the download failed, the
    parser only ever saw an empty body, and its complaint about that is noise.
    """
    parse_error = parsed.get("bozo_exception")
    error = fetch_error if fetch_error is not None else parse_error
    return FeedFetch(
        status=status,
        bozo=bool(parsed.get("bozo")),
        error=_describe(error) if error is not None else None,
        entries=len(parsed.get("entries", [])),
    )


def empty_feed_alarm(show: str, episode_count: int, fetch: FeedFetch) -> str | None:
    """A FEED EMPTY message when the feed yielded no episodes, else None.

    `episode_count` is episodes WITH audio, so a feed whose entries lost their
    enclosures alarms too; `entries` in the message tells the two apart.
    """
    if episode_count > 0:
        return None
    status = "none" if fetch.status is None else str(fetch.status)
    return (
        f"FEED EMPTY: {show} yielded 0 episodes "
        f"(status={status}, bozo={fetch.bozo}, entries={fetch.entries}, "
        f"error={fetch.error or 'none'}). Nothing was planned for this show."
    )


def quiet_show_alarms(
    show: str,
    filenames: Iterable[str],
    today: date,
    threshold_days: int = QUIET_SHOW_DAYS,
) -> list[str]:
    """SHOW QUIET and FUTURE-DATED TRANSCRIPT messages for `show`; [] if none.

    Only filenames that parse as this show's transcripts count. A date after
    tomorrow is left out of the newest date and reported on its own: kept in,
    one bad date would hold the check silent until that date arrived. One day
    of slack allows for a feed dated in a timezone ahead of UTC.
    """
    latest_allowed = today + timedelta(days=1)
    dates: list[date] = []
    alarms: list[str] = []
    for name in filenames:
        parsed = parse_transcript_filename(name)
        if parsed is None or parsed[0] != show:
            continue
        try:
            when = date.fromisoformat(parsed[2])
        except ValueError:
            continue
        if when > latest_allowed:
            alarms.append(
                f"FUTURE-DATED TRANSCRIPT: {show} {name} is dated after "
                f"{latest_allowed.isoformat()}; left out of the quiet check."
            )
            continue
        dates.append(when)

    if not dates:
        alarms.append(f"SHOW QUIET: {show} has no dated transcript on the volume.")
        return alarms
    newest = max(dates)
    age = (today - newest).days
    if age > threshold_days:
        alarms.append(
            f"SHOW QUIET: {show} newest transcript {newest.isoformat()}, "
            f"{age} days ago (threshold {threshold_days}). Check for a hiatus, "
            f"a cancellation or a moved feed."
        )
    return alarms
