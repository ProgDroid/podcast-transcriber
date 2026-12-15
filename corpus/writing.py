"""Full-replacement episode writes.

"Full replacement" is a claim about the episode's CHUNK SET, not about an
individual record. The set is replaced exactly: every chunk is upserted and
every id the episode no longer occupies is pruned. But Chroma's upsert MERGES
a record's metadata rather than overwriting it, so a key present on the old
record and absent from the new one SURVIVES. That is relied upon rather than
worked around -- it is how records written before a field existed acquire it
without a backfill -- but it means a metadata key can never be removed by
rewriting the episode, only by deleting the record.

UPSERT FIRST, THEN PRUNE is the default -- not delete-then-upsert. A new
episode's delete matches nothing so the trickle case has no window either way,
but a full-archive re-embed opens one destructive window per healthy episode.
And the failure that matters is not an exception: transcribe runs with a 7200s
timeout covering a whole show, and a Modal timeout kills the container without
raising anything an `except` clause can see. Under delete-first that is a
deleted-and-never-rewritten episode with no log line. This way a crash leaves
a SUPERSET, never a hole, and the next run prunes it.

`replace_identity=True` is the ONE permitted delete-first, and only its two
callers set it: `TRANSCRIBE` and `RECHUNK`, the writes that move chunk
boundaries. On those writes the merge above is a defect: chunk i keeps a
`speaker_id` stamped when position i held a different passage, and only a
delete clears a key. The window the delete opens is bounded by invariant 3
(spec Part 6, docs/superpowers/specs/2026-09-05-identity-lifecycle-design.md):
zero or partial records fail completeness, so a crash after the delete is
planned as `RECHUNK` and rewritten from the transcript already committed to
the volume. That recovers CHUNKS, not identity, which is why `before_delete`
runs ahead of the first delete: the caller persists the cluster->person map
there. The flag is always set explicitly by the caller, never derived from the
data (spec section 3.4): a false positive here is a delete.
"""

from __future__ import annotations

from collections.abc import Callable

from corpus.identity import chunk_id, episode_id_prefix
from corpus.remap import is_non_episode
from corpus.store import (
    BATCH,
    batched,
    episode_where,
    guid_where,
    paged_get,
    stale_ids,
)


def _matched_ids_and_non_episode_ids(
    collection, where: dict
) -> tuple[set[str], set[str]]:
    """ids matching `where`, split out the ones that aren't episode chunks.

    Fetches metadata in the same paged pass rather than a second round trip.
    A non-episode id (e.g. a book record sharing this triple/guid) is never
    eligible for pruning or deletion -- see `upsert_then_prune`'s guard below.
    """
    result = paged_get(collection, where, include=["metadatas"])
    ids = set(result["ids"])
    non_episode = {
        _id
        for _id, meta in zip(result["ids"], result["metadatas"], strict=True)
        if is_non_episode(meta)
    }
    return ids, non_episode


def _episode_ids_and_non_episode_ids(
    collection,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    episode_guid: str | None,
) -> tuple[set[str], set[str]]:
    """Every id the episode occupies (both arms), and the non-episode ones.

    Shared by the `replace_identity` delete and the prune, so the two cannot
    disagree about which records are the episode's.
    """
    # UNION, never "guid if present else triple". Every record written before
    # the migration is triple-keyed with no guid, so a guid-only prune matches
    # nothing and strands the entire old record set.
    #
    # The triple arm is deliberately NOT restricted to "guid absent or mine".
    # That restriction would protect against pruning a DIFFERENT episode that
    # happens to share this triple -- but such an episode cannot be
    # distinguished here anyway, because episode_id_prefix is keyed on exactly
    # this triple (corpus/identity.py), so both episodes generate identical
    # chunk ids and the second write overwrites the first before any prune
    # runs. Adding the guid restriction would convert a deterministic
    # overwrite into stranded orphans without preventing the collision. The
    # collision is an ID-SCHEME problem, and it has to be fixed there or not
    # at all.
    existing, non_episode = _matched_ids_and_non_episode_ids(
        collection, episode_where(show, episode_number, date_str)
    )
    if episode_guid:
        # $and with show: a guid is only unique WITHIN a feed. Two different
        # shows can carry the same guid on a cross-posted episode (see
        # corpus/exclusions.py), and an unscoped guid arm would prune the
        # other show's records too. Cost of that narrowing: a genuine feed
        # SHOW RENAME now strands the old records under the old show instead
        # of the guid arm cleaning them up -- accepted, because a stranded
        # (recoverable) orphan is a smaller failure than a cross-show
        # over-delete (not recoverable from the guid arm alone).
        guid_ids, guid_non_episode = _matched_ids_and_non_episode_ids(
            collection,
            {"$and": [guid_where(episode_guid), {"show": {"$eq": show}}]},
        )
        existing |= guid_ids
        non_episode |= guid_non_episode
    return existing, non_episode


def delete_episode_records(
    collection,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    episode_guid: str | None,
    before_delete: Callable[[], None] | None = None,
) -> int:
    """Delete every record the episode occupies, non-episode records excepted.

    Both arms (`_episode_ids_and_non_episode_ids`). `before_delete` runs once,
    ahead of the first delete, and only when there is something to delete.
    Returns how many records were deleted.

    `existing - non_episode`, NOT the prune's `to_prune`: that one has the
    incoming ids subtracted, and those are exactly the records whose stale
    stamps `replace_identity` exists to clear. The non-episode guard is the
    prune's (see `upsert_then_prune`).
    """
    existing, non_episode = _episode_ids_and_non_episode_ids(
        collection,
        show=show,
        episode_number=episode_number,
        date_str=date_str,
        episode_guid=episode_guid,
    )
    to_delete = sorted(existing - non_episode)
    if to_delete:
        if before_delete is not None:
            before_delete()
        for batch in batched(to_delete, BATCH):
            collection.delete(ids=batch)
    return len(to_delete)


def clear_before_commit(
    collection,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    episode_guid: str | None,
    commit: Callable[[], None],
) -> int:
    """Delete the episode's records, THEN commit its new transcript.

    For TRANSCRIBE (viamodal-6a3, review M12). Between committing a new
    transcript and writing its chunks the run identifies on the GPU and
    embeds, for minutes. A kill in that window used to leave the OLD
    transcript's records beside the NEW transcript, and the next EMBED_ONLY
    carried their names onto the new transcript's cluster labels by label and
    certified them: diarisation numbers clusters per run, so the same label
    can be a different voice. Deleting first means a kill anywhere lands in a
    state the planner already handles: no transcript (TRANSCRIBE again), or
    the new transcript over zero records (RECHUNK with nothing to carry, then
    IDENTIFY_ONLY, where an old saved map is refused by its fingerprint).

    If the delete raises, `commit` is not called. Returns how many records
    were deleted.
    """
    deleted = delete_episode_records(
        collection,
        show=show,
        episode_number=episode_number,
        date_str=date_str,
        episode_guid=episode_guid,
    )
    commit()
    return deleted


def upsert_then_prune(
    collection,
    chunks: list[dict],
    embeddings: list[list[float]],
    *,
    show: str,
    episode_number: str,
    date_str: str,
    episode_guid: str | None,
    replace_identity: bool = False,
    before_delete: Callable[[], None] | None = None,
    _skip_prune: bool = False,
    _skip_upsert: bool = False,
) -> dict:
    """Write an episode's chunks, then remove whatever it no longer occupies.

    With `replace_identity`, first delete every record the episode occupies
    on either arm, non-episode records excepted, INCLUDING the ids about to be
    rewritten (see the module docstring). `before_delete` is called exactly
    once, ahead of the first delete, and only when there is something to
    delete. The result's `deleted` is 0 whenever `replace_identity` is false.

    `_skip_prune` and `_skip_upsert` exist only so a test can simulate a crash
    between phases. `_skip_upsert` simulates a crash right after the delete:
    it returns there, so the prune does not run either, which is intended.
    Never pass either from production code.
    """
    prefix = episode_id_prefix(show, episode_number, date_str)
    new_ids = [chunk_id(prefix, i) for i in range(len(chunks))]

    deleted = 0
    if replace_identity:
        deleted = delete_episode_records(
            collection,
            show=show,
            episode_number=episode_number,
            date_str=date_str,
            episode_guid=episode_guid,
            before_delete=before_delete,
        )

    if _skip_upsert:
        return {"written": 0, "pruned": 0, "deleted": deleted}

    for batch in batched(list(range(len(new_ids))), BATCH):
        collection.upsert(
            ids=[new_ids[i] for i in batch],
            embeddings=[embeddings[i] for i in batch],
            documents=[chunks[i]["text"] for i in batch],
            metadatas=[chunks[i]["metadata"] for i in batch],
        )

    if _skip_prune:
        return {"written": len(new_ids), "pruned": 0, "deleted": deleted}

    existing, non_episode = _episode_ids_and_non_episode_ids(
        collection,
        show=show,
        episode_number=episode_number,
        date_str=date_str,
        episode_guid=episode_guid,
    )

    # A non-episode record (e.g. upload_book.py's book chunks) can share this
    # exact triple or guid by construction -- see corpus/remap.py's docstring
    # -- and must never be pruned just because it isn't in `new_ids`. Cost of
    # that guard: any record stamping a `source` other than "podcast" becomes
    # permanently un-prunable by this function, forever -- accepted, because
    # the alternative is the 191-record book destruction this guard exists
    # to prevent, and an un-prunable stray record is recoverable by hand
    # while a wrongly deleted corpus is not. The `replace_identity` delete
    # above honours the same guard, for the same reason.
    to_prune = [i for i in stale_ids(existing, new_ids) if i not in non_episode]
    for batch in batched(to_prune, BATCH):
        collection.delete(ids=batch)
    return {"written": len(new_ids), "pruned": len(to_prune), "deleted": deleted}
