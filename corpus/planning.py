"""What to do with one episode.

Pure: takes booleans and version strings, returns an action. No Modal, no
Chroma, no filesystem -- so every branch is tested in milliseconds.
"""

from __future__ import annotations

from enum import StrEnum

from corpus.identity import IDENTITY_VERSION, RULES_VERSION

# How many episodes one run may repair identity for, per show.
#
# Deliberately a constant and not an env var: a bandwidth bound changeable in
# the Modal dashboard with no code diff is the shape `resolve_collection_name`
# exists to refuse. It shipped at 0 so the planner classified and reported
# against production for a night with no bandwidth spent, and was raised to 25
# by a one-line commit (fad0d0f, 2026-12-14) after the landing order's step 3
# confirmed the counts matched Part 5's pre-registration.
IDENTITY_REPAIR_CAP = 25

# How many episodes one run may RECHUNK, per show.
#
# A constant for the same reason as IDENTITY_REPAIR_CAP. RECHUNK deletes an
# episode's records before rewriting them, so its justification is blast
# radius alone (spec 3.8): the cap bounds how much a wrong delete can cost.
# Shipped at 0 so the planner classified and reported for a night while
# deleting nothing (v13, 2026-12-14: 0 to rechunk on both shows). Raised to 25
# by its own commit after the single-episode trial (rechunk_trial.py on
# Geopolitical Cousins ep 87, 2026-12-14: TRIAL PASSED, 90 deleted, 90 written).
RECHUNK_CAP = 25

# Above this many TRANSCRIBEs in one show's plan, the plan is refused.
#
# A normal night plans 0-2 per show. On 2026-11-15 the JSP feed had shifted
# every <itunes:episode> by +72, the filename-keyed transcript check missed all
# 301 archive episodes, and the run spent its whole 2h timeout re-transcribing
# them -- starving the show scheduled after it. A plan this large is a feed-
# shape change (renumbering, a date shift), not new episodes, and a human has
# to look before any GPU time goes on it. The guard sits inside `transcribe`,
# so a hand-run is refused too: a deliberate bulk ingest (adding a show)
# raises this in the commit that adds the show, and lowers it after.
TRANSCRIBE_ANOMALY_THRESHOLD = 10


class Action(StrEnum):
    TRANSCRIBE = "TRANSCRIBE"
    EMBED_ONLY = "EMBED_ONLY"
    RECHUNK = "RECHUNK"
    IDENTIFY_ONLY = "IDENTIFY_ONLY"
    SKIP = "SKIP"
    EXCLUDE = "EXCLUDE"
    UNPARSEABLE = "UNPARSEABLE"


def decide_action(
    *,
    transcript_exists: bool,
    complete_in_chroma: bool,
    stored_rules_version: str | None,
    stored_identity_version: str | None,
    excluded: bool,
    parses_to_chunks: bool,
) -> Action:
    """Decide what this episode needs.

    Order matters. EXCLUDE is checked first because both excluded episodes
    have transcripts on the volume and are incomplete in Chroma, so any later
    branch would re-embed them -- reverting an approved deletion every night.

    transcript_exists is checked before parses_to_chunks: UNPARSEABLE means
    "a transcript exists on disk that will never produce chunks" and is
    terminal precisely because such an episode can never become complete, so
    treating it as incomplete would re-embed it forever. That reasoning
    presupposes a transcript exists to have failed parsing. If no transcript
    exists at all, the correct action is TRANSCRIBE, not mark it terminal.
    Measured: 0 of 438 transcripts currently parse to zero chunks, but a total
    state machine is not the same as one no current input breaks.

    The rules check comes BEFORE the completeness check. An episode that is
    both torn and rules-stale needs the stronger action: its surviving
    records carry boundaries and speaker ids from the old rules, so an
    in-place embed would mix generations. RECHUNK deletes and rewrites;
    EMBED_ONLY only fills gaps.

    IDENTIFY_ONLY is placed LAST, after both chunk checks. Identity is derived
    from chunks, so chunks settle first: repairing identity over an episode
    that is torn or rules-stale stamps a chunk set that is about to be
    rewritten, and the stamp would be positional rather than earned.

    `stored_identity_version` is taken as a value rather than a pre-computed
    boolean, for symmetry with `stored_rules_version` -- the comparison
    against the current version is this function's to make, and a caller that
    made it would be a second place the version constant is read.
    """
    if excluded:
        return Action.EXCLUDE
    if not transcript_exists:
        return Action.TRANSCRIBE
    if not parses_to_chunks:
        return Action.UNPARSEABLE
    if stored_rules_version != RULES_VERSION:
        return Action.RECHUNK
    if not complete_in_chroma:
        return Action.EMBED_ONLY
    if stored_identity_version != IDENTITY_VERSION:
        return Action.IDENTIFY_ONLY
    return Action.SKIP


def cap_work(episodes: list[dict], cap: int) -> tuple[list[dict], int]:
    """The episodes to act on now, and how many are left over.

    Ordering is the feed's, preserved: re-ordering would let an episode at the
    tail starve while the head is repaired repeatedly.

    A new list is returned rather than a slice alias, so a caller mutating the
    work list cannot reach back into the plan it came from.
    """
    if cap <= 0:
        return [], len(episodes)
    return list(episodes[:cap]), max(0, len(episodes) - cap)


def cap_rechunk(
    show: str, episodes: list[dict], cap: int
) -> tuple[list[dict], int, str | None]:
    """`cap_work` for RECHUNK, plus a failure line when the cap holds any back.

    While `RECHUNK_CAP` is 0, an episode with a transcript and zero records
    plans RECHUNK -- a new episode whose first Chroma write failed, or a
    TRANSCRIBE that crashed after its delete -- and nothing rewrites it. A
    count alone (`(1 left)`) is loud on the night it fails and quiet every
    night after, so the held episodes are named, in the plan's order, as a
    failure the caller adds to the show's verdict.
    """
    todo, left = cap_work(episodes, cap)
    if left == 0:
        return todo, left, None
    held = ", ".join(
        f"ep{e['episode_number']} ({e['date']})" for e in episodes[len(todo) :]
    )
    return (
        todo,
        left,
        f"{show}: {left} episode(s) planned for RECHUNK held by "
        f"RECHUNK_CAP = {cap}: {held}. They wait for RECHUNK_CAP to be raised "
        f"(docs/operations.md, phase 2 section).",
    )


def guard_transcribe(
    episodes: list[dict], threshold: int = TRANSCRIBE_ANOMALY_THRESHOLD
) -> tuple[list[dict], str | None]:
    """The TRANSCRIBE work to act on, and a refusal if the plan is anomalous.

    All or nothing, unlike `cap_work`: capping a renumbered feed would still
    re-transcribe the whole archive, just across more nights. The refusal is
    returned rather than raised so the caller can still do the show's embed
    and identity work and let the other shows run.
    """
    if len(episodes) <= threshold:
        return list(episodes), None
    return [], (
        f"{len(episodes)} episodes planned for TRANSCRIBE, above the anomaly "
        f"threshold of {threshold}; refused. A plan this large usually means "
        f"the feed changed shape (renumbered or re-dated episodes), so its "
        f"archive no longer matches the transcript filenames on the volume."
    )
