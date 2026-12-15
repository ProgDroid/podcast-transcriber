import math

import pytest

from corpus.store import BATCH, batched, episode_where, paged_get_ids
from corpus.writing import upsert_then_prune

SHOW, EP, DATE = "Geopolitical Cousins", "73", "2026-07-29"

# upload_book.py's own metadata, reused verbatim: it deliberately populates
# show/episode_number/date "so filters work consistently" with the podcast
# episodes -- the field values below are its BOOK_TITLE, its sentinel
# episode_number, and its publication-year date, not made up for this test.
BOOK_SHOW, BOOK_EP, BOOK_DATE = "Geopolitical Alpha", "N/A", "2021-01-01"
BOOK_AUTHOR = "Marko Papic"


def _chunks_for(show, ep, date, n, speaker="SPEAKER_00", guid=None, source=None):
    out = []
    for i in range(n):
        meta = {
            "show": show,
            "episode_number": ep,
            "date": date,
            "speaker": speaker,
            "n_chunks": n,
        }
        if guid:
            meta["episode_guid"] = guid
        if source:
            meta["source"] = source
        out.append({"text": f"[{speaker}] chunk {i}", "metadata": meta})
    return out


def _chunks(n, speaker="SPEAKER_00", guid=None, source=None):
    return _chunks_for(SHOW, EP, DATE, n, speaker=speaker, guid=guid, source=source)


def _seed_book(collection, n, guid=None):
    """Seed book records with upload_book.py's REAL id shape and metadata
    (upload_book.py:71-89, 104-105), not `upsert_then_prune`'s episode-shaped
    ids.

    Seeding through `upsert_then_prune` (as rounds 1-2 did) builds ids from
    `chunk_id`/`episode_id_prefix` -- an episode-shaped id, never the book's
    real `{title}-p{page}-{i}`. A later write at the book's own triple then
    silently COLLIDES with book chunk 0 and overwrites its document via
    upsert's merge semantics, while an id-COUNT assertion stays green and
    never notices. Real ids can't collide with an episode-shaped write, so
    this is what actually reproduces the hazard -- and lets a test assert on
    documents, not just how many ids exist.
    """
    ids, documents, metadatas = [], [], []
    for i in range(n):
        meta = {
            "source": "book",
            "title": BOOK_SHOW,
            "author": BOOK_AUTHOR,
            "date": BOOK_DATE,
            "date_ts": 20210101,
            "page": i,
            "show": BOOK_SHOW,
            "episode_number": BOOK_EP,
            "episode_title": BOOK_SHOW,
            "speaker": BOOK_AUTHOR,
            "start_time": float(i),
        }
        if guid:
            meta["episode_guid"] = guid
        ids.append(f"{BOOK_SHOW.replace(' ', '_')}-p{i}-{i}")
        documents.append(f"book chunk {i}")
        metadatas.append(meta)
    for batch in batched(list(range(n))):
        collection.upsert(
            ids=[ids[i] for i in batch],
            documents=[documents[i] for i in batch],
            metadatas=[metadatas[i] for i in batch],
        )
    return ids, documents


def _embeddings(n):
    return [[float(i), 0.0, 1.0] for i in range(n)]


def _write(collection, n, **kw):
    return upsert_then_prune(
        collection,
        _chunks(n, **kw),
        _embeddings(n),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=kw.get("guid"),
    )


def _write_triple(collection, show, ep, date, n, guid=None):
    return upsert_then_prune(
        collection,
        _chunks_for(show, ep, date, n, guid=guid),
        _embeddings(n),
        show=show,
        episode_number=ep,
        date_str=date,
        episode_guid=guid,
    )


def test_writes_a_431_chunk_episode_without_hitting_the_request_cap(collection):
    result = _write(collection, 431)
    assert result["written"] == 431
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 431


def test_a_shrinking_re_embed_leaves_no_orphans(collection):
    _write(collection, 431)
    result = _write(collection, 300, speaker="Jacob Shapiro")
    assert result["pruned"] == 131
    ids = paged_get_ids(collection, episode_where(SHOW, EP, DATE))
    assert len(ids) == 300
    docs = collection.get(ids=ids, include=["documents"])["documents"]
    assert all("SPEAKER_00" not in d for d in docs)


def test_a_growing_re_embed_prunes_nothing(collection):
    _write(collection, 100)
    result = _write(collection, 150)
    assert result["pruned"] == 0
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 150


def test_a_crash_between_upsert_and_prune_leaves_a_superset_not_a_hole(collection):
    # Simulate: the upsert landed, the prune did not.
    _write(collection, 431)
    upsert_then_prune(
        collection,
        _chunks(300, speaker="Jacob Shapiro"),
        _embeddings(300),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        _skip_prune=True,
    )
    ids = paged_get_ids(collection, episode_where(SHOW, EP, DATE))
    assert len(ids) == 431  # superset -- every chunk 0..299 rewritten, 300..430 stale
    # The next run converges.
    _write(collection, 300, speaker="Jacob Shapiro")
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 300


def test_prune_unions_guid_and_triple_so_old_records_are_not_stranded(collection):
    # Pre-migration records are triple-keyed with NO guid. A guid-only prune
    # would match nothing and leave the entire old set behind.
    _write(collection, 50)  # no guid
    result = _write(collection, 40, guid="guid-abc")
    assert result["pruned"] == 10
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 40


def test_another_episode_is_never_touched(collection):
    _write(collection, 20)
    upsert_then_prune(
        collection,
        [
            {
                "text": "other",
                "metadata": {
                    "show": SHOW,
                    "episode_number": "74",
                    "date": "2026-07-31",
                    "n_chunks": 1,
                },
            }
        ],
        [[0.0, 0.0, 1.0]],
        show=SHOW,
        episode_number="74",
        date_str="2026-07-31",
        episode_guid=None,
    )
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 20


def test_a_normal_episode_write_never_touches_the_book(collection):
    # upload_book.py reuses show/episode_number/date "so filters work
    # consistently" -- 191 real records at a triple no feed can ever produce.
    # A normal podcast write is at a completely different triple; confirm the
    # triple scoping alone is sufficient to leave the book alone, with no
    # source/id-shape check needed in upsert_then_prune.
    book_ids, book_documents = _seed_book(collection, 191)
    _write(collection, 20)
    stored = collection.get(ids=book_ids, include=["documents"])
    assert stored["ids"] == book_ids
    assert stored["documents"] == book_documents
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 20


def test_same_show_and_episode_number_different_date_is_never_confused(collection):
    # The Jacob Shapiro Podcast Episode 243 exists on both 2024-11-07 and
    # 2024-11-08 -- distinct episodes. Dropping `date` from the prune's scope
    # would make each write wipe the other.
    show = "The Jacob Shapiro Podcast"
    _write_triple(collection, show, "243", "2024-11-07", 15)
    _write_triple(collection, show, "243", "2024-11-08", 12)
    assert (
        len(paged_get_ids(collection, episode_where(show, "243", "2024-11-07"))) == 15
    )
    assert (
        len(paged_get_ids(collection, episode_where(show, "243", "2024-11-08"))) == 12
    )


def test_prune_deletes_are_batched_at_the_store_batch_size(collection):
    _write(collection, 431)
    result = _write(collection, 100, speaker="Jacob Shapiro")
    assert result["pruned"] == 331

    delete_calls = [n for kind, n in collection.calls if kind == "delete"]
    assert delete_calls
    assert max(delete_calls) <= BATCH
    assert len(delete_calls) == math.ceil(331 / BATCH)


def test_prune_by_guid_reaches_records_backfilled_to_a_different_triple(collection):
    # Pre-backfill: episode_number was the sentinel "Unknown", guid already
    # known. The feed later backfills the true number -- the triple changes
    # but the guid doesn't move, so the guid arm must still find the old set
    # even though it now lives under a DIFFERENT triple than the new write.
    _write_triple(collection, SHOW, "Unknown", DATE, 20, guid="guid-xyz")
    result = _write_triple(collection, SHOW, EP, DATE, 20, guid="guid-xyz")
    assert result["pruned"] == 20
    assert len(paged_get_ids(collection, episode_where(SHOW, "Unknown", DATE))) == 0
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 20


def test_different_shows_same_episode_number_and_date_are_never_confused(collection):
    # Two feeds publishing on the same date is routine, and five episodes
    # carry the literal "Unknown" episode number -- episode_number and date
    # alone are not enough to key a prune; `show` must always be in it too.
    _write_triple(collection, "Geopolitical Cousins", "1", "2020-06-15", 10)
    _write_triple(collection, "The Jacob Shapiro Podcast", "1", "2020-06-15", 8)
    assert (
        len(
            paged_get_ids(
                collection, episode_where("Geopolitical Cousins", "1", "2020-06-15")
            )
        )
        == 10
    )
    assert (
        len(
            paged_get_ids(
                collection,
                episode_where("The Jacob Shapiro Podcast", "1", "2020-06-15"),
            )
        )
        == 8
    )


def test_a_write_at_the_books_own_triple_never_prunes_the_book(collection):
    # Reproduces the destroying case directly: something writes at the exact
    # triple upload_book.py's records occupy. Even though nothing in the
    # pipeline can produce that triple today (transcribe.py's sentinel is
    # "Unknown", never "N/A", and parse_transcript_filename's episode-number
    # group can't match "N/A"), the guard must hold regardless of triple --
    # "unguarded but unreachable" is exactly the shape this branch keeps
    # finding one task later. Real book ids (see _seed_book) never collide
    # with the new write's episode-shaped ids, so every book document must
    # come back byte-for-byte unchanged, not merely still present.
    book_ids, book_documents = _seed_book(collection, 191)
    result = upsert_then_prune(
        collection,
        _chunks_for(BOOK_SHOW, BOOK_EP, BOOK_DATE, 1),
        _embeddings(1),
        show=BOOK_SHOW,
        episode_number=BOOK_EP,
        date_str=BOOK_DATE,
        episode_guid=None,
    )
    assert result["pruned"] == 0
    stored = collection.get(ids=book_ids, include=["documents"])
    assert stored["ids"] == book_ids
    assert stored["documents"] == book_documents


def test_prune_never_strands_a_non_episode_record_reached_only_via_guid(collection):
    # The non-episode guard is checked on BOTH arms of the union. A book-like
    # record can carry an episode_guid and the writing show, at a DIFFERENT
    # triple, and be reachable ONLY through the guid arm -- the triple arm
    # never sees it at all. The guard must hold there too, not just on the
    # triple arm.
    non_episode_id = "some-other-source-record-0"
    collection.upsert(
        ids=[non_episode_id],
        documents=["not an episode"],
        metadatas=[
            {
                "source": "book",
                "show": SHOW,
                "episode_number": "other",
                "date": "1999-01-01",
                "episode_guid": "shared-guid",
            }
        ],
    )
    result = _write(collection, 5, guid="shared-guid")
    assert result["pruned"] == 0
    stored = collection.get(ids=[non_episode_id], include=["documents"])
    assert stored["documents"] == ["not an episode"]


def test_source_podcast_is_pruned_normally_on_a_shrinking_re_embed(collection):
    # is_non_episode keys on the VALUE of `source`, not merely its presence
    # (test_remap.py::test_source_podcast_is_still_remapped pins this on the
    # migration side already) -- an episode record explicitly declaring
    # source="podcast" must still be pruned normally here on the write path,
    # the only other consumer of the shared predicate.
    upsert_then_prune(
        collection,
        _chunks_for(SHOW, EP, DATE, 431, source="podcast"),
        _embeddings(431),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
    )
    result = upsert_then_prune(
        collection,
        _chunks_for(SHOW, EP, DATE, 300, speaker="Jacob Shapiro", source="podcast"),
        _embeddings(300),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
    )
    assert result["pruned"] == 131
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 300


def test_prune_by_guid_never_crosses_a_show_boundary(collection):
    # A guid is only unique WITHIN a feed. Geopolitical Cousins 73 was
    # cross-posted (different guid) but a shared guid on a different show is
    # exactly the shape a guid-only prune would wrongly cross.
    other_show = "The Jacob Shapiro Podcast"
    _write_triple(collection, other_show, "1", "2020-01-01", 30, guid="shared-guid")
    result = _write_triple(collection, SHOW, EP, DATE, 25, guid="shared-guid")
    assert result["pruned"] == 0
    assert (
        len(paged_get_ids(collection, episode_where(other_show, "1", "2020-01-01")))
        == 30
    )
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 25


# --- stale speaker_id across a re-transcribe --------------------------------
#
# upsert_then_prune writes POSITIONAL ids (chunk_id(prefix, i)) and Chroma
# MERGES metadata. stamp_chunks writes speaker_id only for matched clusters
# and cannot remove one. So if an episode that already carries speaker_id is
# transcribed AGAIN -- transcript lost from the volume, or a forced re-run --
# diarisation renumbers SPEAKER_XX and re-chunking shifts boundaries, but
# chunk i keeps the PREVIOUS run's speaker_id. A chunk whose speaker is now
# SPEAKER_02 can carry a name assigned when cluster 2 was somebody else, and
# display_speaker prefers speaker_id, so a reader sees a confident wrong name.
# `replace_identity=True` (spec §3.4) deletes the episode's records before the
# upsert, which is the only way to clear a key.


def _rewrite(collection, chunks, *, replace_identity, guid=None, **kw):
    """Write `chunks` at SHOW/EP/DATE, as a re-transcribe or re-embed would."""
    return upsert_then_prune(
        collection,
        chunks,
        _embeddings(len(chunks)),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=guid,
        replace_identity=replace_identity,
        **kw,
    )


def _named(n, speaker, speaker_id=None, **extra):
    """Real episode-shaped chunks (show/episode_number/date in metadata, so
    `episode_where` finds them), optionally stamped with a speaker_id. Records
    without those keys would give the delete an empty set and a test would
    fail, or pass, for the wrong reason."""
    chunks = _chunks(n, speaker=speaker)
    for c in chunks:
        if speaker_id is not None:
            c["metadata"]["speaker_id"] = speaker_id
        c["metadata"].update(extra)
    return chunks


def _stored_metadatas(collection):
    ids = paged_get_ids(collection, episode_where(SHOW, EP, DATE))
    return collection.get(ids=ids, include=["metadatas"])["metadatas"]


def test_a_stale_speaker_id_is_cleared_by_a_re_transcribe(collection):
    # The first run named cluster SPEAKER_01. The re-transcribe renumbered
    # it to SPEAKER_02, which matched NOBODY, so the new chunk carries no
    # speaker_id at all. Only deleting the record can remove the old name.
    _rewrite(
        collection,
        _named(1, "SPEAKER_01", speaker_id="Marko Papic"),
        replace_identity=False,
    )
    _rewrite(collection, _named(1, "SPEAKER_02"), replace_identity=True)

    stored = _stored_metadatas(collection)
    assert len(stored) == 1, stored
    meta = stored[0]
    assert meta["speaker"] == "SPEAKER_02", "the cluster label did update"
    assert "speaker_id" not in meta, meta


def test_without_replace_identity_a_backfilled_speaker_id_survives_a_re_embed(
    collection,
):
    # EMBED_ONLY relies on the merge: a re-embed must not drop a speaker_id
    # an earlier identification wrote. Pins that the delete is opt-in and
    # never global.
    _rewrite(
        collection,
        _named(1, "SPEAKER_01", speaker_id="Marko Papic"),
        replace_identity=False,
    )
    result = _rewrite(collection, _named(1, "SPEAKER_01"), replace_identity=False)

    assert result["deleted"] == 0
    stored = _stored_metadatas(collection)
    assert len(stored) == 1, stored
    assert stored[0].get("speaker_id") == "Marko Papic"


def test_replace_identity_deletes_ids_about_to_be_rewritten(collection):
    # The delete set must INCLUDE the incoming ids. `to_prune` excludes them,
    # and those are exactly the records carrying the stale stamp.
    _rewrite(collection, _named(3, "SPEAKER_00", stale="yes"), replace_identity=False)
    _rewrite(collection, _named(3, "SPEAKER_00"), replace_identity=True)

    stored = _stored_metadatas(collection)
    assert stored, "the rewrite must have landed"
    assert all("stale" not in meta for meta in stored), stored


def test_replace_identity_deletes_through_the_guid_arm(collection):
    # The delete set is the UNION of both arms. The old set sits at another
    # triple (a backfilled episode number) and only its guid reaches it, so
    # the delete must count it rather than leave it to the prune.
    _write_triple(collection, SHOW, "Unknown", DATE, 20, guid="guid-xyz")
    result = _rewrite(
        collection,
        _chunks(20, guid="guid-xyz"),
        replace_identity=True,
        guid="guid-xyz",
    )
    assert result["deleted"] == 20
    assert result["pruned"] == 0
    assert len(paged_get_ids(collection, episode_where(SHOW, "Unknown", DATE))) == 0
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 20


def test_replace_identity_never_deletes_the_book_at_its_own_triple(collection):
    # As test_a_write_at_the_books_own_triple_never_prunes_the_book, through
    # the delete: every book record is in the triple arm's `existing`.
    book_ids, book_documents = _seed_book(collection, 191)
    result = upsert_then_prune(
        collection,
        _chunks_for(BOOK_SHOW, BOOK_EP, BOOK_DATE, 1),
        _embeddings(1),
        show=BOOK_SHOW,
        episode_number=BOOK_EP,
        date_str=BOOK_DATE,
        episode_guid=None,
        replace_identity=True,
    )
    assert result["deleted"] == 0
    assert result["pruned"] == 0
    stored = collection.get(ids=book_ids, include=["documents"])
    assert stored["ids"] == book_ids
    assert stored["documents"] == book_documents


def test_replace_identity_never_deletes_a_book_reached_only_via_guid(collection):
    # As test_prune_never_strands_a_non_episode_record_reached_only_via_guid,
    # through the delete.
    non_episode_id = "some-other-source-record-0"
    collection.upsert(
        ids=[non_episode_id],
        documents=["not an episode"],
        metadatas=[
            {
                "source": "book",
                "show": SHOW,
                "episode_number": "other",
                "date": "1999-01-01",
                "episode_guid": "shared-guid",
            }
        ],
    )
    # Stored episode records too, so the delete set is non-empty and the
    # delete really runs alongside the book.
    _write(collection, 5, guid="shared-guid")
    result = _rewrite(
        collection,
        _chunks(5, guid="shared-guid"),
        replace_identity=True,
        guid="shared-guid",
    )
    assert result["deleted"] == 5
    stored = collection.get(ids=[non_episode_id], include=["documents"])
    assert stored["documents"] == ["not an episode"]


def test_replace_identity_never_crosses_a_show_boundary_on_the_guid_arm(collection):
    # As test_prune_by_guid_never_crosses_a_show_boundary, through the delete.
    other_show = "The Jacob Shapiro Podcast"
    _write_triple(collection, other_show, "1", "2020-01-01", 30, guid="shared-guid")
    _write_triple(collection, SHOW, EP, DATE, 25, guid="shared-guid")
    result = _rewrite(
        collection,
        _chunks(25, guid="shared-guid"),
        replace_identity=True,
        guid="shared-guid",
    )
    assert result["deleted"] == 25
    assert (
        len(paged_get_ids(collection, episode_where(other_show, "1", "2020-01-01")))
        == 30
    )
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 25


def test_before_delete_runs_before_the_first_delete(collection):
    _write(collection, 3)
    log = []
    real_delete = collection.delete

    def logging_delete(*args, **kwargs):
        log.append("delete")
        return real_delete(*args, **kwargs)

    collection.delete = logging_delete
    _rewrite(
        collection,
        _chunks(3),
        replace_identity=True,
        before_delete=lambda: log.append("map"),
    )
    assert log[0] == "map", log
    assert "delete" in log
    assert log.count("map") == 1, log


def test_before_delete_is_not_called_when_nothing_is_stored(collection):
    log = []
    result = _rewrite(
        collection,
        _chunks(3),
        replace_identity=True,
        before_delete=lambda: log.append("map"),
    )
    assert log == []
    assert result["deleted"] == 0
    assert len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))) == 3


def test_before_delete_is_not_called_without_replace_identity(collection):
    _write(collection, 3)
    log = []
    _rewrite(
        collection,
        _chunks(3),
        replace_identity=False,
        before_delete=lambda: log.append("map"),
    )
    assert log == []


def test_a_failing_before_delete_stops_the_delete(collection):
    # If persisting the map fails, the delete must not run: deleting with no
    # map saved is the permanent identity loss spec Part 6 guards against.
    _rewrite(
        collection,
        _named(3, "SPEAKER_01", speaker_id="Marko Papic"),
        replace_identity=False,
    )

    def failing_map_write():
        raise OSError("volume unavailable")

    with pytest.raises(OSError):
        _rewrite(
            collection,
            _named(3, "SPEAKER_02"),
            replace_identity=True,
            before_delete=failing_map_write,
        )
    stored = _stored_metadatas(collection)
    assert len(stored) == 3
    assert all(m.get("speaker_id") == "Marko Papic" for m in stored), stored


def test_replace_identity_deletes_are_batched_at_the_store_batch_size(collection):
    _write(collection, 431)
    collection.calls.clear()
    result = _rewrite(collection, _chunks(431), replace_identity=True)
    assert result["deleted"] == 431

    delete_calls = [n for kind, n in collection.calls if kind == "delete"]
    assert delete_calls
    assert max(delete_calls) <= BATCH
    assert len(delete_calls) == math.ceil(431 / BATCH)


def test_deleted_is_reported(collection):
    _write(collection, 3)
    result = _rewrite(collection, _chunks(3), replace_identity=True)
    assert result["deleted"] == 3
    assert result["written"] == 3


def test_a_crash_after_the_delete_leaves_zero_records(collection):
    # Spec Part 6's window: the delete landed, the upsert did not. Zero
    # records is the state the planner must route to RECHUNK.
    from corpus.completeness import plan_episode
    from corpus.planning import Action

    _write(collection, 3)
    result = _rewrite(collection, _chunks(3), replace_identity=True, _skip_upsert=True)
    assert result["deleted"] == 3
    assert paged_get_ids(collection, episode_where(SHOW, EP, DATE)) == []
    transcript = "# Geopolitical Cousins - Episode 73\n\n[SPEAKER_00] 1.0s - One.\n"
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=transcript,
        )
        is Action.RECHUNK
    )


# --- clear_before_commit (viamodal-6a3) -------------------------------------
#
# TRANSCRIBE deletes the episode's records BEFORE committing the new
# transcript, so old-transcript records can never sit beside a new transcript
# when identification or embedding is killed. The selection is the
# replace_identity delete's own, so the tests above cover what it reaches.


def _clear(collection, commit, guid=None):
    from corpus.writing import clear_before_commit

    return clear_before_commit(
        collection,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=guid,
        commit=commit,
    )


def test_clear_before_commit_deletes_before_the_transcript_is_committed(collection):
    _write(collection, 3)
    seen = []

    def commit():
        seen.append(len(paged_get_ids(collection, episode_where(SHOW, EP, DATE))))

    assert _clear(collection, commit) == 3
    assert seen == [0]


def test_clear_before_commit_does_not_commit_if_the_delete_fails(collection):
    _write(collection, 3)
    committed = []

    def broken_delete(*args, **kwargs):
        raise RuntimeError("store unreachable")

    collection.delete = broken_delete
    with pytest.raises(RuntimeError, match="store unreachable"):
        _clear(collection, lambda: committed.append(True))
    assert committed == []


def test_clear_before_commit_reaches_the_guid_arm_and_spares_the_book(collection):
    _seed_book(collection, 2, guid="g-73")
    upsert_then_prune(
        collection,
        _chunks_for(SHOW, "1", "2020-01-01", 2, guid="g-73"),
        _embeddings(2),
        show=SHOW,
        episode_number="1",
        date_str="2020-01-01",
        episode_guid="g-73",
    )

    assert _clear(collection, lambda: None, guid="g-73") == 2
    assert paged_get_ids(collection, episode_where(SHOW, "1", "2020-01-01")) == []
    assert len(paged_get_ids(collection, {"source": {"$eq": "book"}})) == 2


def test_clear_before_commit_on_a_new_episode_deletes_nothing(collection):
    committed = []
    assert _clear(collection, lambda: committed.append(True)) == 0
    assert committed == [True]
