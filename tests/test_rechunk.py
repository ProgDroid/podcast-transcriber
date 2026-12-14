"""`rechunk_write`: the RECHUNK write, which deletes before it upserts.

The decisions live here rather than in `transcribe.py` because this is the
code that deletes, and mypy and the tests reach `corpus/` only. The Modal side
supplies one thing, `save_map`, which these tests replace with a recorder.

What must hold (spec Part 6, plan Global Constraints):

- the map is saved BEFORE the first delete, and a failing save deletes nothing;
- a conflicting or empty map is never saved (an empty one would read back as
  "identified, nobody matched" and certify the episode bare);
- the names stored before the write land on the new boundaries by label, and a
  name stamped at an old position does not survive at the new one.
"""

from __future__ import annotations

import pytest

from corpus.identity import IDENTITY_VERSION
from corpus.identity_map import identified_from_map, map_payload
from corpus.rechunk import rechunk_write
from corpus.store import episode_where, paged_get
from corpus.writing import upsert_then_prune

SHOW, EP, DATE = "Geopolitical Cousins", "73", "2026-07-29"
TEXT = "# Geopolitical Cousins - Episode 73\n[SPEAKER_00] 0.0s - hello\n"


def _chunk(label: str, i: int, *, person: str | None = None, version=None) -> dict:
    meta: dict = {
        "show": SHOW,
        "episode_number": EP,
        "date": DATE,
        "speaker": label,
    }
    if person is not None:
        meta["speaker_id"] = person
    if version is not None:
        meta["identity_version"] = version
    return {"text": f"[{label}] chunk {i}", "metadata": meta}


def _seed(
    collection, records: list[tuple[str, str | None]], *, version=IDENTITY_VERSION
):
    """Store an earlier write of the episode: one record per (label, person)."""
    chunks = [
        _chunk(label, i, person=person, version=version)
        for i, (label, person) in enumerate(records)
    ]
    upsert_then_prune(
        collection,
        chunks,
        [[0.0]] * len(chunks),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
    )


def _incoming(labels: list[str]) -> list[dict]:
    return [_chunk(label, i) for i, label in enumerate(labels)]


def _stored(collection) -> list[dict]:
    return paged_get(collection, episode_where(SHOW, EP, DATE), include=["metadatas"])[
        "metadatas"
    ]


def _write(collection, chunks, save_map, *, text=TEXT):
    return rechunk_write(
        collection,
        chunks,
        [[1.0]] * len(chunks),
        text,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        save_map=save_map,
    )


class _Recorder:
    """A `save_map` that records what it was given and, via `log`, when."""

    def __init__(self, log: list[str] | None = None) -> None:
        self.payloads: list[dict] = []
        self.log = log

    def __call__(self, payload: dict) -> None:
        self.payloads.append(payload)
        if self.log is not None:
            self.log.append("save_map")


def test_rechunk_write_saves_the_map_before_deleting(collection):
    _seed(collection, [("SPEAKER_00", "Alice"), ("SPEAKER_01", "Bob")])
    log: list[str] = []
    real_delete = collection.delete

    def logged_delete(*args, **kwargs):
        log.append("delete")
        return real_delete(*args, **kwargs)

    collection.delete = logged_delete
    save = _Recorder(log)

    result = _write(collection, _incoming(["SPEAKER_01", "SPEAKER_00"]), save)

    # Saved exactly once, and ahead of the first delete. The prune may delete
    # afterwards; the order of the FIRST two entries is the claim.
    assert log[:2] == ["save_map", "delete"]
    assert log.count("save_map") == 1
    assert result["map_saved"] is True
    assert result["deleted"] == 2
    assert save.payloads == [
        map_payload(
            {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"},
            TEXT,
            identity_version=IDENTITY_VERSION,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
        )
    ]
    # The saved payload is one the repair will accept for this transcript.
    assert identified_from_map(
        save.payloads[0],
        TEXT,
        {"SPEAKER_00", "SPEAKER_01"},
        identity_version=IDENTITY_VERSION,
    ) == {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"}


def test_a_failing_save_map_deletes_nothing(collection):
    # The map is the only copy of the names that survives the delete. If it
    # cannot be written, the delete must not happen.
    _seed(collection, [("SPEAKER_00", "Alice"), ("SPEAKER_01", "Bob")])
    before = _stored(collection)

    def failing_save(payload: dict) -> None:
        raise OSError("volume unavailable")

    with pytest.raises(OSError, match="volume unavailable"):
        _write(
            collection,
            _incoming(["SPEAKER_01", "SPEAKER_00", "SPEAKER_00"]),
            failing_save,
        )

    assert _stored(collection) == before


def test_rechunk_write_does_not_save_a_conflicting_map(collection):
    _seed(collection, [("SPEAKER_00", "Alice"), ("SPEAKER_00", "Bob")])
    save = _Recorder()

    result = _write(collection, _incoming(["SPEAKER_00"]), save)

    assert save.payloads == []
    assert result["map_saved"] is False
    assert result["refused"] == ["SPEAKER_00"]
    # The write itself still happens: the delete clears both stale names and
    # the episode is left unversioned, queued for an audio repair.
    assert result["deleted"] == 2
    stored = _stored(collection)
    assert len(stored) == 1
    assert "speaker_id" not in stored[0]
    assert "identity_version" not in stored[0]


def test_rechunk_write_does_not_save_an_empty_map(collection):
    # Never identified: no record carries the current identity_version. An
    # empty map saved here would read back as "identified, nobody matched".
    _seed(collection, [("SPEAKER_00", None), ("SPEAKER_01", None)], version=None)
    save = _Recorder()

    result = _write(collection, _incoming(["SPEAKER_00", "SPEAKER_01"]), save)

    assert save.payloads == []
    assert result["map_saved"] is False
    assert result["unmapped"] == ["SPEAKER_00", "SPEAKER_01"]
    assert result["stamped"] == 0
    assert result["deleted"] == 2
    for meta in _stored(collection):
        assert "identity_version" not in meta


def test_rechunk_write_does_not_save_a_map_with_unmapped_labels(collection):
    # The carry found SPEAKER_01 absent from the stored map. Once the new
    # labels are stored, identified_from_map's coverage check rejects this
    # map, so saving it could only overwrite an earlier, usable one.
    _seed(collection, [("SPEAKER_00", "Alice"), ("SPEAKER_00", "Alice")])
    save = _Recorder()

    result = _write(collection, _incoming(["SPEAKER_00", "SPEAKER_01"]), save)

    assert save.payloads == []
    assert result["map_saved"] is False
    assert result["unmapped"] == ["SPEAKER_01"]
    assert result["deleted"] == 2


def test_an_empty_map_is_not_saved_even_with_nothing_unmapped(collection):
    # An episode whose chunks carry only UNKNOWN: no cluster label comes in,
    # so the carry leaves nothing unmapped, and only the empty-map rule stops
    # a map of a never-identified episode being saved.
    _seed(collection, [("UNKNOWN", None)], version=None)
    save = _Recorder()

    result = _write(collection, _incoming(["UNKNOWN", "UNKNOWN"]), save)

    assert (result["refused"], result["unmapped"]) == ([], [])
    assert save.payloads == []
    assert result["map_saved"] is False


def test_an_all_unmatched_map_is_saved(collection):
    # Identified, and nobody matched: every label maps to None. That is a
    # result, not an absence, and losing it would send the episode to audio.
    _seed(collection, [("SPEAKER_00", None), ("SPEAKER_01", None)])
    save = _Recorder()

    result = _write(collection, _incoming(["SPEAKER_01", "SPEAKER_00"]), save)

    assert result["map_saved"] is True
    assert [p["map"] for p in save.payloads] == [
        {"SPEAKER_00": None, "SPEAKER_01": None}
    ]
    assert (result["stamped"], result["refused"], result["unmapped"]) == (0, [], [])
    for meta in _stored(collection):
        assert meta["identity_version"] == IDENTITY_VERSION
        assert "speaker_id" not in meta


def test_rechunk_write_carries_names_onto_moved_boundaries(collection):
    # Old layout: position 0 is Alice's SPEAKER_00. New layout: position 0 is
    # SPEAKER_02, who matched nobody. Under a merge without the delete,
    # position 0 would keep "Alice" -- the stale stamp this write exists to
    # clear.
    _seed(
        collection,
        [
            ("SPEAKER_00", "Alice"),
            ("SPEAKER_01", "Bob"),
            ("SPEAKER_02", None),
        ],
    )
    labels = ["SPEAKER_02", "SPEAKER_01", "SPEAKER_00", "SPEAKER_02", "SPEAKER_00"]

    result = _write(collection, _incoming(labels), _Recorder())

    assert (result["refused"], result["unmapped"]) == ([], [])
    assert result["stamped"] == 3
    assert result["written"] == 5
    expected = {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob", "SPEAKER_02": None}
    stored = _stored(collection)
    assert [m["speaker"] for m in stored] == labels
    for meta in stored:
        assert meta.get("speaker_id") == expected[meta["speaker"]]
        assert meta["identity_version"] == IDENTITY_VERSION


def test_nothing_stored_saves_no_map_and_deletes_nothing(collection):
    # The crash-after-delete shape: zero records. Nothing to map, nothing to
    # delete; the chunks are written unversioned and the saved map from the
    # earlier attempt (if any) is left for the repair.
    save = _Recorder()

    result = _write(collection, _incoming(["SPEAKER_00"]), save)

    assert save.payloads == []
    assert result["map_saved"] is False
    assert result["deleted"] == 0
    assert result["written"] == 1
    assert result["unmapped"] == ["SPEAKER_00"]


def test_zero_chunks_is_refused_before_anything_is_deleted(collection):
    # With the delete in front, an empty chunk set would erase the episode
    # and write nothing back.
    _seed(collection, [("SPEAKER_00", "Alice")])
    before = _stored(collection)
    save = _Recorder()

    with pytest.raises(ValueError, match="0 chunks"):
        _write(collection, [], save)

    assert _stored(collection) == before
    assert save.payloads == []


def test_mismatched_embeddings_are_refused_before_anything_is_deleted(collection):
    # An upsert that fails part-way AFTER the delete leaves a hole; catch the
    # mismatch while the records are still there.
    _seed(collection, [("SPEAKER_00", "Alice")])
    before = _stored(collection)
    save = _Recorder()

    with pytest.raises(ValueError, match="embeddings"):
        rechunk_write(
            collection,
            _incoming(["SPEAKER_00", "SPEAKER_00"]),
            [[1.0]],
            TEXT,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            episode_guid=None,
            save_map=save,
        )

    assert _stored(collection) == before
    assert save.payloads == []
