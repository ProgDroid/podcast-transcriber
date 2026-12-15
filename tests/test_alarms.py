"""The feed alarms: an empty feed and a show that has gone quiet.

Each test names the production change that would make it fail in its
docstring only where that is not obvious from the assertion.
"""

from datetime import date

from corpus.alarms import (
    FeedFetch,
    empty_feed_alarm,
    feed_fetch_of,
    quiet_show_alarms,
)

TODAY = date(2026, 12, 15)


def test_feed_with_episodes_is_not_an_alarm():
    assert empty_feed_alarm("S", 3, FeedFetch(200, False, None, 3)) is None


def test_empty_feed_names_status_and_error():
    fetch = feed_fetch_of(
        {"bozo": 1, "bozo_exception": ValueError("not xml"), "entries": []}, 200, None
    )
    alarm = empty_feed_alarm("S", 0, fetch)
    assert alarm is not None
    assert alarm.startswith("FEED EMPTY: S")
    for part in ("status=200", "bozo=True", "ValueError: not xml", "entries=0"):
        assert part in alarm


def test_fetch_exception_reads_as_status_none():
    fetch = feed_fetch_of({"bozo": 0, "entries": []}, None, TimeoutError("timed out"))
    assert fetch.status is None
    assert fetch.error == "TimeoutError: timed out"
    alarm = empty_feed_alarm("S", 0, fetch)
    assert alarm is not None
    assert "status=none" in alarm


def test_fetch_error_wins_over_parse_error():
    fetch = feed_fetch_of(
        {"bozo": 1, "bozo_exception": ValueError("not xml"), "entries": []},
        None,
        ConnectionResetError("reset"),
    )
    assert fetch.error == "ConnectionResetError: reset"


def test_entries_without_audio_still_alarm():
    alarm = empty_feed_alarm("S", 0, FeedFetch(200, False, None, 12))
    assert alarm is not None
    assert "entries=12" in alarm


def test_recent_transcript_is_not_quiet():
    assert quiet_show_alarms("S", ["S - Episode 5 - 2026-12-04.txt"], TODAY) == []


def test_exactly_threshold_is_not_quiet_and_one_more_is():
    files = ["S - Episode 5 - 2026-12-04.txt"]
    assert quiet_show_alarms("S", files, date(2027, 1, 18)) == []
    alarms = quiet_show_alarms("S", files, date(2027, 1, 19))
    assert len(alarms) == 1
    assert alarms[0].startswith("SHOW QUIET: S")
    assert "2026-12-04" in alarms[0]
    assert "46" in alarms[0]


def test_newest_date_wins():
    files = ["S - Episode 1 - 2026-01-01.txt", "S - Episode 2 - 2026-12-10.txt"]
    assert quiet_show_alarms("S", files, TODAY) == []


def test_other_shows_and_non_transcripts_are_ignored():
    files = [
        "Geopolitical Cousins - Episode 9 - 2026-12-14.txt",
        "renumbered",
        "identity-maps",
        "Cousins - Episode 1 - 2026-01-01.txt",
        "x.json",
    ]
    alarms = quiet_show_alarms("Cousins", files, TODAY)
    assert len(alarms) == 1
    assert alarms[0].startswith("SHOW QUIET: Cousins")
    assert "2026-01-01" in alarms[0]


def test_impossible_date_is_skipped_not_raised():
    files = ["S - Episode 1 - 2026-02-30.txt", "S - Episode 2 - 2026-12-10.txt"]
    assert quiet_show_alarms("S", files, TODAY) == []


def test_future_date_is_reported_and_cannot_disarm():
    files = ["S - Episode 1 - 2026-01-01.txt", "S - Episode 2 - 2027-06-01.txt"]
    alarms = quiet_show_alarms("S", files, TODAY)
    assert len(alarms) == 2
    future = [a for a in alarms if a.startswith("FUTURE-DATED TRANSCRIPT: S")]
    quiet = [a for a in alarms if a.startswith("SHOW QUIET: S")]
    assert len(future) == 1 and "2027-06-01" in future[0]
    assert len(quiet) == 1 and "2026-01-01" in quiet[0]


def test_tomorrow_is_not_future():
    assert quiet_show_alarms("S", ["S - Episode 1 - 2026-12-16.txt"], TODAY) == []


def test_show_with_no_transcript_is_quiet():
    alarms = quiet_show_alarms("S", ["Other - Episode 1 - 2026-12-14.txt"], TODAY)
    assert len(alarms) == 1
    assert alarms[0].startswith("SHOW QUIET: S")
    assert "no dated transcript" in alarms[0]
