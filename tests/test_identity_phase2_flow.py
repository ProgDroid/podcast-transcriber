"""Phase-2 acceptance flows on the fake collection.

These compose the same pure `corpus/` calls the Modal app makes, so the spec's
acceptance criteria 4 and 5 and the plan's Review Focus 3 and 5 are asserted
end to end rather than narrated. Each flow ends on the state a reader cares
about: the name per label, `identity_version` on every record, and the Action
`plan_episode` returns.

Chunk boundaries are moved for real: `build_chunks_from_text` is run at two
`MAX_CHUNK_WORDS` settings, so the two chunk sets differ in COUNT and in where
each label sits. A positional carry would therefore put names on the wrong
passages and the tests below would see it.
"""

from __future__ import annotations

import pytest

from corpus import chunking
from corpus.chunking import build_chunks_from_text
from corpus.completeness import plan_episode
from corpus.identify import carry_identity, plan_repair_updates, stamp_chunks
from corpus.identity import IDENTITY_VERSION, RULES_VERSION
from corpus.identity_map import (
    build_identity_map,
    identified_from_map,
    identity_map_path,
    map_payload,
)
from corpus.planning import Action
from corpus.rechunk import rechunk_write
from corpus.store import episode_where, paged_get
from corpus.writing import upsert_then_prune
from tests.conftest import FakeCollection

SHOW, EP, DATE = "Geopolitical Cousins", "73", "2026-07-29"
NAMES = {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"}


def _words(tag: str, n: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


# 40 + 15 + 40 + 10 words, three clusters. SPEAKER_02 is short and last.
TEXT = (
    "# Geopolitical Cousins - Episode 73\n\n"
    f"[SPEAKER_00] 0.0s - {_words('a', 40)}\n"
    f"[SPEAKER_01] 10.0s - {_words('b', 15)}\n"
    f"[SPEAKER_00] 20.0s - {_words('c', 40)}\n"
    f"[SPEAKER_02] 30.0s - {_words('d', 10)}\n"
)


def _build(monkeypatch, max_words: int, *, rules_version: str = RULES_VERSION):
    monkeypatch.setattr(chunking, "MAX_CHUNK_WORDS", max_words)
    monkeypatch.setattr(chunking, "CHUNK_OVERLAP_WORDS", 3)
    return build_chunks_from_text(TEXT, SHOW, EP, "", DATE, rules_version=rules_version)


def _store(collection, chunks: list[dict]) -> None:
    upsert_then_prune(
        collection,
        chunks,
        [[0.0]] * len(chunks),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
    )


def _records(collection) -> list[tuple[str, str, dict]]:
    got = paged_get(
        collection,
        episode_where(SHOW, EP, DATE),
        include=["metadatas", "documents"],
    )
    return sorted(
        zip(got["ids"], got["documents"], got["metadatas"], strict=True),
        key=lambda r: r[0],
    )


def _plan(collection) -> Action:
    return plan_episode(
        collection,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        transcript_text=TEXT,
    )


def _rechunk(collection, chunks, saved: list[dict]):
    return rechunk_write(
        collection,
        chunks,
        [[1.0]] * len(chunks),
        TEXT,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        save_map=saved.append,
    )


def test_a_rules_bump_re_carries_every_name_with_no_audio(collection, monkeypatch):
    # Stored under the OLD rules, at a chunk size of 20, identified: Alice and
    # Bob named, SPEAKER_02 matched nobody.
    old = _build(monkeypatch, 20, rules_version="old-rules")
    assert stamp_chunks(old, NAMES, identity_version=IDENTITY_VERSION) > 0
    _store(collection, old)

    # Rules bumped: boundaries move (chunk size 12), the count changes.
    new = _build(monkeypatch, 12)
    assert len(new) != len(old)
    old_labels = [c["metadata"]["speaker"] for c in old]
    new_labels = [c["metadata"]["speaker"] for c in new]
    assert new_labels[: len(old_labels)] != old_labels[: len(new_labels)]
    assert _plan(collection) is Action.RECHUNK

    saved: list[dict] = []
    result = _rechunk(collection, new, saved)

    assert result["refused"] == [] and result["unmapped"] == []
    assert result["stamped"] > 0 and result["map_saved"] is True
    records = _records(collection)
    assert len(records) == len(new)
    for _id, document, meta in records:
        label = meta["speaker"]
        # The name for the label, on the passage that label spoke.
        assert document.startswith(f"[{label}]")
        assert meta.get("speaker_id") == NAMES.get(label)
        assert meta["identity_version"] == IDENTITY_VERSION
        assert meta["rules_version"] == RULES_VERSION
    assert {m["speaker"] for _, _, m in records} == {
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_02",
    }
    assert _plan(collection) is Action.SKIP


def test_a_re_transcribe_leaves_no_stale_speaker_id(collection, monkeypatch):
    # Same chunk count both times, so positional ids collide and Chroma's
    # metadata merge would keep the old name if the delete did not run.
    old = _build(monkeypatch, 20)
    stamp_chunks(old, {"SPEAKER_01": "Bob"}, identity_version=IDENTITY_VERSION)
    _store(collection, old)
    assert any(m.get("speaker_id") == "Bob" for _, _, m in _records(collection))

    # The new transcript's clusters are numbered differently: SPEAKER_01 is
    # gone and SPEAKER_02 matched nobody.
    new = _build(monkeypatch, 20)
    for chunk in new:
        if chunk["metadata"]["speaker"] == "SPEAKER_01":
            chunk["metadata"]["speaker"] = "SPEAKER_02"
    stamp_chunks(new, {}, identity_version=IDENTITY_VERSION)
    result = upsert_then_prune(
        collection,
        new,
        [[1.0]] * len(new),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        replace_identity=True,
    )

    assert result["deleted"] == len(old)
    records = _records(collection)
    assert len(records) == len(new)
    for _id, _doc, meta in records:
        assert "speaker_id" not in meta
        assert meta["identity_version"] == IDENTITY_VERSION
    assert _plan(collection) is Action.SKIP


def test_a_never_identified_episode_is_not_certified_by_a_rechunk(
    collection, monkeypatch
):
    old = _build(monkeypatch, 20, rules_version="old-rules")
    assert all("identity_version" not in c["metadata"] for c in old)
    _store(collection, old)

    new = _build(monkeypatch, 12)
    saved: list[dict] = []
    result = _rechunk(collection, new, saved)

    assert result["stamped"] == 0
    assert result["map_saved"] is False and saved == []
    assert result["unmapped"] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    records = _records(collection)
    assert len(records) == len(new)
    for _id, _doc, meta in records:
        assert "identity_version" not in meta
        assert "speaker_id" not in meta
    # Still queued for audio, not retired.
    assert _plan(collection) is Action.IDENTIFY_ONLY


@pytest.mark.parametrize(
    "named",
    [
        pytest.param(NAMES, id="named"),
        pytest.param({}, id="nobody-matched"),
    ],
)
def test_a_crash_after_the_delete_is_recovered_from_the_map_without_audio(
    collection, monkeypatch, named
):
    # `named == {}` is the all-unmatched episode: identification ran, nobody
    # matched, and the map is all-None. It must still reach SKIP, bare.
    old = _build(monkeypatch, 20, rules_version="old-rules")
    stamp_chunks(old, named, identity_version=IDENTITY_VERSION)
    assert all(c["metadata"]["identity_version"] == IDENTITY_VERSION for c in old)
    _store(collection, old)

    stored = [m for _, _, m in _records(collection)]
    mapping, conflicts = build_identity_map(stored, identity_version=IDENTITY_VERSION)
    assert conflicts == []
    assert mapping == {
        "SPEAKER_00": named.get("SPEAKER_00"),
        "SPEAKER_01": named.get("SPEAKER_01"),
        "SPEAKER_02": None,
    }
    payload = map_payload(
        mapping,
        TEXT,
        identity_version=IDENTITY_VERSION,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
    )
    assert identity_map_path("/vol", SHOW, EP, DATE).startswith("/vol/identity-maps/")

    # The crash window: the delete landed, the upsert never did.
    new = _build(monkeypatch, 12)
    result = upsert_then_prune(
        collection,
        new,
        [[1.0]] * len(new),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        replace_identity=True,
        _skip_upsert=True,
    )
    assert result["deleted"] == len(old)
    assert _records(collection) == []
    assert _plan(collection) is Action.RECHUNK

    # The next run rewrites the chunks. Nothing is stored, so the carry finds
    # no map: the subset rule withholds the version and nothing is saved over
    # the persisted payload.
    saved: list[dict] = []
    rewrite = _rechunk(collection, new, saved)
    assert rewrite["stamped"] == 0 and rewrite["map_saved"] is False and saved == []
    for _id, _doc, meta in _records(collection):
        assert "identity_version" not in meta
        assert "speaker_id" not in meta
    assert _plan(collection) is Action.IDENTIFY_ONLY

    # The repair reads the persisted map, not the audio.
    got = paged_get(collection, episode_where(SHOW, EP, DATE), include=["metadatas"])
    labels = {m["speaker"] for m in got["metadatas"]}
    identified = identified_from_map(
        payload, TEXT, labels, identity_version=IDENTITY_VERSION
    )
    assert identified == named
    plan = plan_repair_updates(
        got["ids"],
        got["metadatas"],
        identified or {},
        identity_version=IDENTITY_VERSION,
    )
    assert plan.refusal is None
    assert len(plan.ids) == len(new)
    collection.update(ids=plan.ids, metadatas=plan.metadatas)

    records = _records(collection)
    assert len(records) == len(new)
    for _id, _doc, meta in records:
        assert meta["identity_version"] == IDENTITY_VERSION
        assert meta.get("speaker_id") == named.get(meta["speaker"])
    assert _plan(collection) is Action.SKIP


class _CrashAfterFirstUpsert(FakeCollection):
    """Raises on the second upsert call: a container killed between batches."""

    def __init__(self) -> None:
        super().__init__()
        self.upserts = 0

    def upsert(self, *args, **kwargs):
        self.upserts += 1
        if self.upserts > 1:
            raise RuntimeError("container killed between upsert batches")
        return super().upsert(*args, **kwargs)


def test_a_crash_between_upsert_batches_is_repaired_not_skipped(monkeypatch):
    """viamodal-e5z: the head of a torn rewrite must not certify its tail.

    A RECHUNK on an episode larger than one batch is killed after its first
    batch. The head records carry the current rules and identity versions, the
    tail is gone, and a cluster that speaks only in the tail has no stored
    record. The next night re-embeds (EMBED_ONLY); the carry finds that cluster
    unmapped and withholds the version from the chunks it writes, but the
    merge keeps the head's stamp. The episode is then NON-UNIFORM, and a state
    read that looks at one record (the head, here: the fake returns ids sorted)
    would call it SKIP with the tail unnamed for good.
    """
    names = {**NAMES, "SPEAKER_02": "Carol"}
    collection = _CrashAfterFirstUpsert()

    old = _build(monkeypatch, 20, rules_version="old-rules")
    stamp_chunks(old, names, identity_version=IDENTITY_VERSION)
    _store(collection, old)
    collection.upserts = 0

    new = _build(monkeypatch, 12)
    assert _plan(collection) is Action.RECHUNK

    # Batches of 3, so the first batch is the head and SPEAKER_02 (short, last)
    # lives only in what never lands.
    monkeypatch.setattr("corpus.writing.BATCH", 3)
    assert "SPEAKER_02" not in {c["metadata"]["speaker"] for c in new[:3]}
    saved: list[dict] = []
    with pytest.raises(RuntimeError, match="between upsert batches"):
        _rechunk(collection, new, saved)
    assert len(saved) == 1  # the map landed before the delete
    head = _records(collection)
    assert len(head) == 3
    assert all(m["identity_version"] == IDENTITY_VERSION for _, _, m in head)
    assert _plan(collection) is Action.EMBED_ONLY

    # The next night's EMBED_ONLY: carry, then the merge write.
    collection.upserts = -1000
    stored = [m for _, _, m in _records(collection)]
    chunks = _build(monkeypatch, 12)
    stamped, refused, unmapped = carry_identity(
        stored, chunks, identity_version=IDENTITY_VERSION
    )
    assert (stamped, refused) == (0, [])
    assert "SPEAKER_02" in unmapped
    _store(collection, chunks)

    records = _records(collection)
    assert len(records) == len(new)
    versions = {m.get("identity_version") for _, _, m in records}
    assert versions == {IDENTITY_VERSION, None}  # non-uniform, as in production
    assert _plan(collection) is Action.IDENTIFY_ONLY

    # The repair: the saved map, no audio.
    got = paged_get(collection, episode_where(SHOW, EP, DATE), include=["metadatas"])
    labels = {m["speaker"] for m in got["metadatas"]}
    identified = identified_from_map(
        saved[0], TEXT, labels, identity_version=IDENTITY_VERSION
    )
    assert identified == names
    plan = plan_repair_updates(
        got["ids"],
        got["metadatas"],
        identified or {},
        identity_version=IDENTITY_VERSION,
    )
    assert plan.refusal is None
    collection.update(ids=plan.ids, metadatas=plan.metadatas)

    for _id, document, meta in _records(collection):
        assert meta["identity_version"] == IDENTITY_VERSION
        assert meta.get("speaker_id") == names[meta["speaker"]]
        assert document.startswith(f"[{meta['speaker']}]")
    assert _plan(collection) is Action.SKIP


def test_a_re_transcribe_killed_after_its_commit_carries_no_old_names(
    collection, monkeypatch
):
    """viamodal-6a3 (review M12): no old-transcript names on a new transcript.

    The episode is stored and identified from transcript A, and A's map is on
    the volume. Its transcript goes missing, so the nightly re-transcribes it:
    transcript B, whose diarisation numbered the clusters differently (A's
    SPEAKER_00 is B's SPEAKER_01). The run commits B and is then killed during
    identification. Had A's records survived beside B, the next EMBED_ONLY
    carry would join A's names onto B's labels by label and certify them.
    `clear_before_commit` deletes them first, so the next night starts from
    zero records, carries nothing, and A's map is refused by its fingerprint.
    """
    from corpus.writing import clear_before_commit

    old = _build(monkeypatch, 20)
    stamp_chunks(old, NAMES, identity_version=IDENTITY_VERSION)
    _store(collection, old)
    old_map = map_payload(
        build_identity_map(
            [m for _, _, m in _records(collection)], identity_version=IDENTITY_VERSION
        )[0],
        TEXT,
        identity_version=IDENTITY_VERSION,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
    )

    text_b = TEXT
    for a, b in (
        ("SPEAKER_00", "TMP"),
        ("SPEAKER_01", "SPEAKER_00"),
        ("TMP", "SPEAKER_01"),
    ):
        text_b = text_b.replace(a, b)
    assert text_b != TEXT

    # The control: had A's records survived beside B, the carry would stamp
    # A's names onto B's labels -- Alice onto what B calls SPEAKER_00, which
    # is Bob's voice -- and certify the episode.
    hazard = build_chunks_from_text(text_b, SHOW, EP, "", DATE)
    stamped, refused, unmapped = carry_identity(
        [m for _, _, m in _records(collection)],
        hazard,
        identity_version=IDENTITY_VERSION,
    )
    assert stamped > 0 and refused == [] and unmapped == []
    assert any(
        c["metadata"]["speaker"] == "SPEAKER_00"
        and c["metadata"]["speaker_id"] == "Alice"
        and "b0" in c["text"].split()  # one of Bob's words
        for c in hazard
    )

    volume: dict[str, str] = {}
    deleted = clear_before_commit(
        collection,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        commit=lambda: volume.update(transcript=text_b),
    )
    assert deleted == len(old)
    assert volume == {"transcript": text_b}
    # ...and the run is killed here, during identification.

    def plan_b():
        return plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=text_b,
        )

    assert _records(collection) == []
    assert plan_b() is Action.RECHUNK

    chunks_b = build_chunks_from_text(text_b, SHOW, EP, "", DATE)
    saved: list[dict] = []
    rewrite = rechunk_write(
        collection,
        chunks_b,
        [[1.0]] * len(chunks_b),
        text_b,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=None,
        save_map=saved.append,
    )
    assert rewrite["stamped"] == 0 and saved == []
    for _id, _doc, meta in _records(collection):
        assert "speaker_id" not in meta
        assert "identity_version" not in meta
    assert plan_b() is Action.IDENTIFY_ONLY

    # A's map would have named B's clusters the wrong way round; it is refused,
    # so the repair goes to audio.
    labels = {m["speaker"] for _, _, m in _records(collection)}
    assert (
        identified_from_map(old_map, text_b, labels, identity_version=IDENTITY_VERSION)
        is None
    )


def test_the_carry_joins_on_label_not_position(monkeypatch):
    # Pure check on the same fixtures, so the mutation has a second witness
    # that does not go through the collection.
    old = _build(monkeypatch, 20)
    stamp_chunks(old, NAMES, identity_version=IDENTITY_VERSION)
    new = _build(monkeypatch, 12)
    assert len(new) != len(old)
    stored = [c["metadata"] for c in old]
    stamped, refused, unmapped = carry_identity(
        stored, new, identity_version=IDENTITY_VERSION
    )
    assert (refused, unmapped) == ([], [])
    assert stamped == sum(1 for c in new if c["metadata"]["speaker"] in NAMES)
    for chunk in new:
        meta = chunk["metadata"]
        assert meta.get("speaker_id") == NAMES.get(meta["speaker"])
