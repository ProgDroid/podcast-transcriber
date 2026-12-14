"""Is this episode fully and currently stored?"""

from __future__ import annotations

from corpus.chunking import count_chunks_from_text
from corpus.exclusions import is_excluded
from corpus.planning import Action, decide_action
from corpus.remap import is_non_episode
from corpus.store import episode_where, is_complete, paged_get


def episode_state(
    collection, show: str, episode_number: str, date_str: str
) -> tuple[list[str], int | None, str | None, str | None]:
    """Stored ids, the expected chunk count, and the two version stamps.

    A version stamp is returned only when EVERY episode record agrees on it;
    a mixed stamp reads as None, which `decide_action` treats as not current
    (RECHUNK for `rules_version`, IDENTIFY_ONLY for `identity_version`).

    This used to read one arbitrary record and relied on every record of an
    episode agreeing. A write killed between upsert batches breaks that
    (viamodal-e5z): the head lands with the current stamps, the tail does not,
    the next EMBED_ONLY's carry withholds the version from what it writes
    while the merge keeps the head's, and a one-record read of the head
    called the episode SKIP with its tail unnamed for good. Reading every
    record's metadata costs nothing extra in round trips (it replaces the
    separate head read) and measured 5.8 s for the whole corpus
    (probe_uniformity.py, 2026-12-14, when 0 of 464 episodes were mixed).

    Non-episode records (a book sharing the triple) are left out of the
    agreement, as everywhere else, but still counted in `ids`, which feeds
    the completeness check exactly as before.

    `n_chunks` is still one record's value; `plan_episode` never uses it.

    The read is PAGED. An unlimited get() silently returns 300, so an
    unpaged count against a 431-chunk episode reports short, judges a healthy
    episode torn, and re-embeds it on every run forever.
    """
    where = episode_where(show, episode_number, date_str)
    got = paged_get(collection, where, include=["metadatas"])
    ids = got["ids"]
    if not ids:
        return [], None, None, None
    metas = [m for m in got["metadatas"] if not is_non_episode(m)]
    n_chunks = metas[0].get("n_chunks") if metas else None
    return (
        ids,
        n_chunks if isinstance(n_chunks, int) else None,
        _agreed(metas, "rules_version"),
        _agreed(metas, "identity_version"),
    )


def _agreed(metas: list[dict], key: str) -> str | None:
    """The value every record holds for `key`, or None if they differ."""
    values = {m.get(key) for m in metas}
    return values.pop() if len(values) == 1 else None


def plan_episode(
    collection,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    transcript_text: str | None,
    episode_guid: str | None = None,
    expected_n_chunks: int | None = None,
) -> Action:
    """What this episode needs.

    `expected_n_chunks` may be supplied by a caller that has already counted;
    otherwise it is derived from the transcript. It is NEVER taken from stored
    records, which would freeze a torn episode as permanently complete.

    `episode_guid` MUST be passed by the cron path. Without it the exclusion
    check falls back to the triple alone, and the guid arm -- which exists
    precisely because the triple is not durable -- is unreachable from the
    only path that runs nightly.
    """
    excluded = is_excluded(show, episode_number, date_str, episode_guid)
    if transcript_text is None:
        return decide_action(
            transcript_exists=False,
            complete_in_chroma=False,
            stored_rules_version=None,
            stored_identity_version=None,
            excluded=excluded,
            parses_to_chunks=True,
        )

    if expected_n_chunks is None:
        expected_n_chunks = count_chunks_from_text(
            transcript_text, show, episode_number, "", date_str
        )
    stored_ids, _stored_n, stored_rules, stored_identity = episode_state(
        collection, show, episode_number, date_str
    )
    return decide_action(
        transcript_exists=True,
        complete_in_chroma=is_complete(stored_ids, expected_n_chunks),
        stored_rules_version=stored_rules,
        stored_identity_version=stored_identity,
        excluded=excluded,
        parses_to_chunks=expected_n_chunks > 0,
    )
