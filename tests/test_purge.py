"""Removing an excluded episode's records from the store.

`corpus/exclusions.py` only stops the planner touching an episode; records
already written stay searchable until something deletes them. The 2025 pair
were deleted by hand on 2026-09-01. The purge makes that a planned, counted,
read-back step, and it must select records the way the write path does
(`_episode_ids_and_non_episode_ids`): both arms, guid scoped to the show, book
records never touched.
"""

from __future__ import annotations

import pytest

from corpus.exclusions import ExcludedEpisode
from corpus.purge import apply_purge, plan_purge

JSP = "The Jacob Shapiro Podcast"
GC = "Geopolitical Cousins"

COPY = ExcludedEpisode(JSP, "339", "2025-03-28", "guid-copy", "cross-post of GC 3")


def _put(collection, ids, *, show, ep, date, guid=None, extra=None):
    metas = []
    for _ in ids:
        meta = {"show": show, "episode_number": ep, "date": date}
        if guid is not None:
            meta["episode_guid"] = guid
        meta.update(extra or {})
        metas.append(meta)
    collection.upsert(ids=list(ids), documents=["text"] * len(ids), metadatas=metas)


def test_plan_selects_the_excluded_episodes_records_by_triple(collection):
    _put(collection, ["j339-0", "j339-1"], show=JSP, ep="339", date="2025-03-28")
    _put(collection, ["j340-0"], show=JSP, ep="340", date="2025-03-28")

    plan = plan_purge(collection, [COPY])

    assert plan == [(COPY, ["j339-0", "j339-1"])]


def test_plan_follows_the_guid_after_a_renumbering(collection):
    # The 2025 pair were excluded as 271/273 and the feed now numbers them
    # 343/345: the triple arm no longer matches, the guid arm must.
    _put(
        collection,
        ["j343-0"],
        show=JSP,
        ep="343",
        date="2025-04-04",
        guid="guid-copy",
    )

    plan = plan_purge(collection, [COPY])

    assert plan == [(COPY, ["j343-0"])]


def test_plan_never_reaches_the_original_on_the_other_show(collection):
    # A cross-post can carry the SAME guid as the episode it copies (the 2026
    # pair do). The original must survive.
    _put(collection, ["gc3-0"], show=GC, ep="3", date="2025-03-28", guid="guid-copy")
    _put(collection, ["j339-0"], show=JSP, ep="339", date="2025-03-28")

    plan = plan_purge(collection, [COPY])

    assert plan == [(COPY, ["j339-0"])]


def test_plan_never_selects_a_book_record_sharing_the_triple(collection):
    _put(collection, ["j339-0"], show=JSP, ep="339", date="2025-03-28")
    _put(
        collection,
        ["book-0"],
        show=JSP,
        ep="339",
        date="2025-03-28",
        extra={"source": "book"},
    )

    plan = plan_purge(collection, [COPY])

    assert plan == [(COPY, ["j339-0"])]


def test_plan_reports_an_already_purged_episode_as_empty(collection):
    assert plan_purge(collection, [COPY]) == [(COPY, [])]


def test_apply_refuses_a_count_that_moved_and_deletes_nothing(collection):
    _put(collection, ["j339-0", "j339-1"], show=JSP, ep="339", date="2025-03-28")
    plan = plan_purge(collection, [COPY])

    with pytest.raises(RuntimeError, match="expected 1"):
        apply_purge(collection, plan, [COPY], expected=1)

    assert collection.count() == 2


def test_apply_deletes_and_reads_back_empty(collection):
    _put(collection, ["j339-0", "j339-1"], show=JSP, ep="339", date="2025-03-28")
    _put(collection, ["gc3-0"], show=GC, ep="3", date="2025-03-28", guid="guid-copy")
    plan = plan_purge(collection, [COPY])

    deleted = apply_purge(collection, plan, [COPY], expected=2)

    assert deleted == 2
    assert collection.get(where={"show": {"$eq": GC}})["ids"] == ["gc3-0"]
    assert collection.count() == 1


def test_apply_batches_deletes_under_the_request_cap(collection):
    ids = [f"j339-{i:04d}" for i in range(620)]
    for start in range(0, len(ids), 250):
        _put(
            collection,
            ids[start : start + 250],
            show=JSP,
            ep="339",
            date="2025-03-28",
        )
    plan = plan_purge(collection, [COPY])

    assert apply_purge(collection, plan, [COPY], expected=620) == 620
    assert collection.count() == 0
    assert all(n <= 300 for op, n in collection.calls if op == "delete")
