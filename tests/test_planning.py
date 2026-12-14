import pytest

from corpus.exclusions import EXCLUDED_EPISODES, is_excluded
from corpus.identity import IDENTITY_VERSION
from corpus.planning import (
    RECHUNK_CAP,
    Action,
    cap_rechunk,
    cap_work,
    decide_action,
    guard_transcribe,
)


def _decide(**overrides):
    kwargs = {
        "transcript_exists": True,
        "complete_in_chroma": True,
        "stored_rules_version": "1",
        "stored_identity_version": IDENTITY_VERSION,
        "excluded": False,
        "parses_to_chunks": True,
    }
    kwargs.update(overrides)
    return decide_action(**kwargs)


def test_healthy_episode_is_skipped():
    assert _decide() is Action.SKIP


def test_missing_transcript_is_transcribed():
    assert _decide(transcript_exists=False) is Action.TRANSCRIBE


def test_transcript_present_but_incomplete_is_embed_only():
    assert _decide(complete_in_chroma=False) is Action.EMBED_ONLY


def test_stale_rules_version_forces_rechunk():
    # Completeness alone returns SKIP for every episode after migration, so
    # without this a rules-change re-embed is a silent no-op.
    assert _decide(stored_rules_version="0") is Action.RECHUNK


def test_absent_rules_version_forces_rechunk():
    assert _decide(stored_rules_version=None) is Action.RECHUNK


def test_exclusion_beats_embed_only():
    # Both excluded episodes have transcripts on the volume, so without this
    # the cron re-embeds them nightly and reverts the approved deletion.
    assert _decide(excluded=True, complete_in_chroma=False) is Action.EXCLUDE


def test_exclusion_beats_transcribe():
    assert _decide(excluded=True, transcript_exists=False) is Action.EXCLUDE


def test_unparseable_transcript_is_terminal_not_a_re_embed_loop():
    assert (
        _decide(parses_to_chunks=False, complete_in_chroma=False) is Action.UNPARSEABLE
    )


def test_missing_transcript_is_transcribed_even_if_it_would_not_parse():
    # UNPARSEABLE is terminal and means "a transcript exists on disk that will
    # never produce chunks". With no transcript at all the answer is TRANSCRIBE
    # -- go fetch it. Ordering these the other way round would permanently
    # foreclose transcription for an episode that merely needs transcribing.
    assert _decide(transcript_exists=False, parses_to_chunks=False) is Action.TRANSCRIBE


def test_exclusion_beats_unparseable():
    assert _decide(excluded=True, parses_to_chunks=False) is Action.EXCLUDE


@pytest.mark.parametrize("episode", sorted(EXCLUDED_EPISODES))
def test_every_excluded_episode_is_recognised(episode):
    assert is_excluded(*episode)


def test_the_geopolitical_cousins_originals_are_not_excluded():
    # Only the Jacob Shapiro re-posts are excluded; the GC originals stay.
    assert not is_excluded("Geopolitical Cousins", "73", "2026-07-29")
    assert not is_excluded("Geopolitical Cousins", "74", "2026-07-31")


def test_exclusions_are_exactly_the_five_cross_posts():
    # The 2026 pair fall back to "Unknown" because Captivate publishes no
    # itunes_episode for them; the 2025 pair carry real numbers because it
    # does. Both shapes have to survive in one list, so the literal set is
    # asserted rather than a count -- a count would not notice a triple
    # silently changing shape.
    assert EXCLUDED_EPISODES == frozenset(
        {
            ("The Jacob Shapiro Podcast", "Unknown", "2026-07-29"),
            ("The Jacob Shapiro Podcast", "Unknown", "2026-07-31"),
            ("The Jacob Shapiro Podcast", "271", "2025-04-04"),
            ("The Jacob Shapiro Podcast", "273", "2025-04-08"),
            ("The Jacob Shapiro Podcast", "339", "2025-03-28"),
        }
    )


def test_jsp_339_is_excluded_by_guid_and_cousins_3_is_not():
    # Feed title 'Geopolitical Cousins - Get Off Our Lawn'; its guid differs
    # from the original's, so the original cannot be caught by either arm.
    assert is_excluded(
        "The Jacob Shapiro Podcast",
        "999",
        "2025-03-28",
        "57462f39-52d4-443f-90c9-dce6a14fb0aa",
    )
    assert not is_excluded(
        "Geopolitical Cousins",
        "3",
        "2025-03-28",
        "516df8bb-cd43-49ed-93b6-100c4864b8ab",
    )


def test_derived_views_cannot_drift_from_the_record_list():
    from corpus.exclusions import EXCLUDED, EXCLUDED_GUIDS

    assert EXCLUDED_EPISODES == frozenset(e.triple for e in EXCLUDED)
    assert EXCLUDED_GUIDS == frozenset(e.guid for e in EXCLUDED if e.guid)
    assert all(e.reason for e in EXCLUDED)


def test_guid_arm_survives_an_episode_number_backfill():
    # Both excluded episodes fall back to "Unknown" because Captivate
    # publishes no itunes_episode for them. If it ever backfills one, the
    # triple changes and the triple arm silently stops matching.
    assert is_excluded(
        "The Jacob Shapiro Podcast",
        "352",  # a backfilled number -- the triple no longer matches
        "2026-07-29",
        episode_guid="1c45dbd9-0dc3-4d07-b2d1-758fe78405fe",
    )


def test_guid_arm_does_not_over_match():
    assert not is_excluded(
        "Geopolitical Cousins", "73", "2026-07-29", episode_guid="some-other-guid"
    )


def test_the_guid_arm_never_excludes_the_original_it_was_cross_posted_from():
    # THE BUG THIS PINS, found by reading a real repair run's plan output.
    # Every excluded episode is a CROSS-POST, and a cross-post syndicated
    # through Captivate carries THE SAME GUID as the episode it copies. An
    # unscoped guid arm therefore matched Geopolitical Cousins 73 itself --
    # the 431-chunk episode this whole project exists to repair -- and the
    # repair run planned EXCLUDE for it and for 74.
    #
    # test_guid_arm_does_not_over_match cannot catch this: it passes a guid
    # that is not in EXCLUDED_GUIDS at all, so it never exercises the arm.
    shared_guid = "1c45dbd9-0dc3-4d07-b2d1-758fe78405fe"
    assert not is_excluded(
        "Geopolitical Cousins", "73", "2026-07-29", episode_guid=shared_guid
    )
    # ...while the cross-post itself is still excluded by that same guid,
    # so the arm is scoped, not disabled.
    assert is_excluded(
        "The Jacob Shapiro Podcast", "Unknown", "2026-07-29", episode_guid=shared_guid
    )


# --- IDENTIFY_ONLY ----------------------------------------------------------


def test_stale_identity_version_queues_an_identity_repair():
    # The signal records that identification RAN, not that it MATCHED. 27% of
    # archive clusters legitimately match nobody, so a planner keyed on
    # `speaker_id` absence would re-download their audio every night forever.
    assert _decide(stored_identity_version="0@1") is Action.IDENTIFY_ONLY


def test_absent_identity_version_queues_an_identity_repair():
    # The state left by an EMBED_ONLY re-embed, an enrolment failure, and an
    # identify_clusters exception -- the three producers that never recover
    # today because decide_action never branches on identity.
    assert _decide(stored_identity_version=None) is Action.IDENTIFY_ONLY


def test_identity_is_not_repaired_while_the_episode_is_torn():
    # Identity is derived from chunks, so chunks settle first. Repairing
    # identity over a torn episode stamps a chunk set that is about to be
    # rewritten.
    assert (
        _decide(complete_in_chroma=False, stored_identity_version=None)
        is Action.EMBED_ONLY
    )


def test_identity_is_not_repaired_while_the_rules_version_is_stale():
    assert (
        _decide(stored_rules_version="0", stored_identity_version=None)
        is Action.RECHUNK
    )


def test_skip_requires_identity_current_as_well_as_complete_and_current():
    assert _decide() is Action.SKIP


def test_exclusion_beats_identify_only():
    assert _decide(excluded=True, stored_identity_version=None) is Action.EXCLUDE


def test_a_missing_transcript_is_transcribed_not_identity_repaired():
    assert (
        _decide(transcript_exists=False, stored_identity_version=None)
        is Action.TRANSCRIBE
    )


def test_an_unparseable_transcript_is_not_identity_repaired():
    assert (
        _decide(parses_to_chunks=False, stored_identity_version=None)
        is Action.UNPARSEABLE
    )


# --- cap_work ---------------------------------------------------------------


def _eps(n):
    return [{"episode_number": str(i)} for i in range(n)]


def test_cap_work_under_the_cap_acts_on_everything_and_leaves_none():
    todo, left = cap_work(_eps(3), 25)
    assert [e["episode_number"] for e in todo] == ["0", "1", "2"]
    assert left == 0


def test_cap_work_at_the_cap_acts_on_everything_and_leaves_none():
    todo, left = cap_work(_eps(25), 25)
    assert len(todo) == 25
    assert left == 0


def test_cap_work_over_the_cap_acts_on_the_cap_and_reports_the_remainder():
    todo, left = cap_work(_eps(30), 25)
    assert len(todo) == 25
    assert left == 5


def test_cap_work_preserves_the_feeds_ordering():
    # The caps drain a backlog nightly. Re-ordering here would let an episode
    # at the tail starve while the head is repaired repeatedly.
    todo, _ = cap_work(_eps(30), 3)
    assert [e["episode_number"] for e in todo] == ["0", "1", "2"]


def test_cap_work_at_zero_acts_on_nothing_and_reports_the_whole_backlog():
    # Part 5's landing order: ship the code with the caps at 0 so the planner
    # classifies and reports against production for one night with no
    # bandwidth spent. A cap of 0 that acted on everything would spend it.
    todo, left = cap_work(_eps(30), 0)
    assert todo == []
    assert left == 30


def test_cap_work_does_not_alias_the_caller_list():
    episodes = _eps(30)
    todo, _ = cap_work(episodes, 25)
    todo.append({"episode_number": "injected"})
    assert len(episodes) == 30


# --- guard_transcribe -------------------------------------------------------
#
# 2026-11-15: the JSP feed shifted every <itunes:episode> by +72, so 301
# archive episodes looked untranscribed and the night spent its whole 2h
# timeout re-transcribing them, starving the show after it. A normal night
# plans 0-2 TRANSCRIBEs per show; a plan far above that is a feed-shape
# change, and the guard refuses it rather than acting on it.


def test_guard_transcribe_at_the_threshold_acts_on_everything():
    todo, refusal = guard_transcribe(_eps(10), threshold=10)
    assert len(todo) == 10
    assert refusal is None


def test_guard_transcribe_above_the_threshold_acts_on_nothing():
    # All or nothing, not a cap: a capped drain of a renumbered feed would
    # still re-transcribe the whole archive, just more slowly.
    todo, refusal = guard_transcribe(_eps(11), threshold=10)
    assert todo == []
    assert refusal is not None


def test_guard_transcribe_refusal_names_the_count_and_the_threshold():
    _, refusal = guard_transcribe(_eps(314), threshold=10)
    assert "314" in refusal
    assert "10" in refusal


def test_guard_transcribe_default_passes_a_normal_night_and_refuses_the_renumber():
    assert guard_transcribe(_eps(2))[1] is None
    assert guard_transcribe(_eps(314))[1] is not None


def test_guard_transcribe_does_not_alias_the_caller_list():
    episodes = _eps(3)
    todo, _ = guard_transcribe(episodes, threshold=10)
    todo.append({"episode_number": "injected"})
    assert len(episodes) == 3


def test_rechunk_wins_over_embed_only_when_torn_and_rules_stale():
    assert _decide(complete_in_chroma=False, stored_rules_version="0") is Action.RECHUNK


def test_torn_but_rules_current_is_still_embed_only():
    assert _decide(complete_in_chroma=False) is Action.EMBED_ONLY


def test_exclusion_and_missing_transcript_still_beat_rechunk():
    assert _decide(excluded=True, stored_rules_version="0") is Action.EXCLUDE
    assert (
        _decide(transcript_exists=False, stored_rules_version="0") is Action.TRANSCRIBE
    )


def test_unparseable_still_beats_rechunk():
    assert (
        _decide(parses_to_chunks=False, stored_rules_version="0") is Action.UNPARSEABLE
    )


def test_rechunk_cap_raised_after_trial():
    # Part 5: shipped at 0 to classify and report for a night, deleting nothing,
    # then raised to 25 by its own commit after Task 7's trial run passed.
    assert RECHUNK_CAP == 25


# --- cap_rechunk ------------------------------------------------------------
#
# While RECHUNK_CAP is 0, an episode with a transcript and zero records plans
# RECHUNK (a new episode whose first Chroma write failed, or a TRANSCRIBE that
# crashed after its delete) and nothing rewrites it. Printing only "(1 left)"
# every night let that go quiet after the first, so a held episode is a
# failure line naming it.


def _dated(*pairs):
    return [{"episode_number": n, "date": d} for n, d in pairs]


def test_cap_rechunk_holding_nothing_reports_no_failure():
    todo, left, failure = cap_rechunk("Show", _dated(("1", "2026-01-01")), 25)
    assert [e["episode_number"] for e in todo] == ["1"]
    assert left == 0
    assert failure is None


def test_cap_rechunk_with_nothing_planned_reports_no_failure():
    assert cap_rechunk("Show", [], 0) == ([], 0, None)


def test_cap_rechunk_at_zero_names_every_held_episode_in_plan_order():
    planned = _dated(("12", "2026-03-04"), ("3", "2025-01-02"))
    todo, left, failure = cap_rechunk("Show", planned, 0)

    assert todo == []
    assert left == 2
    assert failure is not None
    assert failure.startswith("Show: ")
    # The plan's order, not a re-sort by number.
    assert failure.index("ep12 (2026-03-04)") < failure.index("ep3 (2025-01-02)")
    assert "RECHUNK_CAP" in failure
    assert "docs/operations.md" in failure


def test_cap_rechunk_names_only_the_held_tail():
    planned = _dated(("1", "2026-01-01"), ("2", "2026-01-02"), ("3", "2026-01-03"))
    todo, left, failure = cap_rechunk("Show", planned, 2)

    assert [e["episode_number"] for e in todo] == ["1", "2"]
    assert left == 1
    assert "ep3 (2026-01-03)" in failure
    assert "ep1 " not in failure
    assert "ep2 " not in failure


def test_cap_rechunk_acts_on_what_cap_work_acts_on():
    planned = _dated(*[(str(i), f"2026-01-{i + 1:02d}") for i in range(30)])
    todo, left, _ = cap_rechunk("Show", planned, 25)
    assert (todo, left) == cap_work(planned, 25)
