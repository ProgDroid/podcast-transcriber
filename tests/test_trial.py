"""`corpus/trial.py`: Task 7's one-episode RECHUNK trial, decided on the fake.

`rechunk_trial.py` is thin Modal glue around two decisions, both made here:

- `build_trial`: from the stored records and the saved transcript, what the
  trial will do (the stored count N, the names per label, the map
  `rechunk_write` will save, the new chunk count) and whether it must refuse
  to apply. It refuses whenever the map would not be saved, because a trial
  whose names cannot survive the delete is the wrong trial.
- `verify_trial`: after the write, read back, whether the trial held.

The passing flow runs the REAL `rechunk_write` on the FakeCollection, so the
pre-registered map is compared with the payload the real writer hands
`save_map`, not with a re-derivation of it.
"""

from __future__ import annotations

import copy

import pytest

from corpus.chunking import build_chunks_from_text
from corpus.completeness import plan_episode
from corpus.identity import IDENTITY_VERSION
from corpus.planning import Action
from corpus.rechunk import rechunk_write
from corpus.store import episode_where, paged_get
from corpus.trial import (
    TrialAborted,
    TrialPlan,
    apply_refusals,
    build_trial,
    checked_save_map,
    stored_value,
    trial_delete_count,
    trial_write,
    verify_trial,
)
from corpus.writing import upsert_then_prune

SHOW, EP, DATE = "Geopolitical Cousins", "73", "2026-07-29"
GUID = "guid-73"
TITLE = "Episode seventy-three"
NAMES = {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"}


def _words(tag: str, n: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


TEXT = (
    "# Geopolitical Cousins - Episode 73\n\n"
    f"[SPEAKER_00] 0.0s - {_words('a', 40)}\n"
    f"[SPEAKER_01] 10.0s - {_words('b', 15)}\n"
    f"[SPEAKER_00] 20.0s - {_words('c', 40)}\n"
    f"[SPEAKER_02] 30.0s - {_words('d', 10)}\n"
)

# The full map, SPEAKER_02 included as "identified, matched nobody".
FULL_MAP = {**NAMES, "SPEAKER_02": None}


def _stored_chunks(
    text: str = TEXT,
    *,
    names: dict[str, str | None] = FULL_MAP,
    version: str | None = IDENTITY_VERSION,
    title: str = TITLE,
) -> list[dict]:
    chunks = build_chunks_from_text(text, SHOW, EP, title, DATE, episode_guid=GUID)
    for chunk in chunks:
        meta = chunk["metadata"]
        person = names.get(meta["speaker"])
        if person is not None:
            meta["speaker_id"] = person
        if version is not None:
            meta["identity_version"] = version
    return chunks


def _store(collection, chunks: list[dict]) -> None:
    upsert_then_prune(
        collection,
        chunks,
        [[0.0]] * len(chunks),
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=GUID,
    )


def _prior(collection) -> list[dict]:
    return paged_get(collection, episode_where(SHOW, EP, DATE), include=["metadatas"])[
        "metadatas"
    ]


def _plan(collection, text: str = TEXT, *, delete_count: int | None = None):
    prior = _prior(collection)
    return build_trial(
        prior,
        text,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        delete_count=(
            trial_delete_count(
                collection,
                show=SHOW,
                episode_number=EP,
                date_str=DATE,
                episode_guid=GUID,
            )
            if delete_count is None
            else delete_count
        ),
    )


class _Recorder:
    def __init__(self) -> None:
        self.payloads: list[dict] = []

    def __call__(self, payload: dict) -> None:
        self.payloads.append(payload)


def _run_trial(collection) -> tuple[TrialPlan, _Recorder, dict]:
    """The whole trial against the fake: plan, the guarded real write."""
    plan, chunks = _plan(collection)
    assert plan.refusals == []
    save = _Recorder()
    result = trial_write(
        collection, plan, chunks, [[1.0]] * len(chunks), TEXT, save_map=save
    )
    return plan, save, result


def _action(collection) -> Action:
    return plan_episode(
        collection,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        transcript_text=TEXT,
        episode_guid=GUID,
    )


# A result shaped like rechunk_write's, for a plan that never wrote.
CLEAN_RESULT = {
    "written": 0,
    "pruned": 0,
    "deleted": 0,
    "stamped": 0,
    "refused": [],
    "unmapped": [],
    "map_saved": False,
}


@pytest.fixture
def stored(collection):
    _store(collection, _stored_chunks())
    return collection


# -- build_trial ----------------------------------------------------------


def test_build_trial_pre_registers_count_names_and_map(stored):
    plan, chunks = _plan(stored)

    n = len(_stored_chunks())
    assert plan.stored_count == n
    assert plan.non_episode_count == 0
    assert plan.delete_count == n
    assert plan.names_before == FULL_MAP
    assert plan.conflicts == []
    assert plan.unmapped == []
    assert plan.new_chunk_count == len(chunks) == n
    assert plan.episode_title == TITLE
    assert plan.episode_guid == GUID
    assert plan.refusals == []
    assert plan.expected_map is not None
    assert plan.expected_map["map"] == FULL_MAP
    assert plan.expected_map["identity_version"] == IDENTITY_VERSION


def test_build_trial_returns_unstamped_chunks_and_leaves_prior_alone(stored):
    # rechunk_write does its own carry; build_trial's dry carry must not leak
    # names onto the chunks it hands back, or onto the records it was given.
    prior = _prior(stored)
    before = copy.deepcopy(prior)
    _plan_obj, chunks = build_trial(
        prior,
        TEXT,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        delete_count=len(prior),
    )
    assert prior == before
    assert all("speaker_id" not in c["metadata"] for c in chunks)
    assert all("identity_version" not in c["metadata"] for c in chunks)
    assert {c["metadata"]["episode_title"] for c in chunks} == {TITLE}
    assert {c["metadata"]["episode_guid"] for c in chunks} == {GUID}


def test_the_pre_registered_map_is_what_rechunk_write_saves(stored):
    plan, save, result = _run_trial(stored)
    assert save.payloads == [plan.expected_map]


def test_build_trial_refuses_a_never_identified_episode(collection):
    _store(collection, _stored_chunks(version=None))
    plan, chunks = _plan(collection)

    assert plan.expected_map is None
    assert any("empty" in r for r in plan.refusals)
    # The real writer agrees: it would save nothing for this episode.
    save = _Recorder()
    result = rechunk_write(
        collection,
        chunks,
        [[1.0]] * len(chunks),
        TEXT,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        episode_guid=GUID,
        save_map=save,
    )
    assert result["map_saved"] is False
    assert save.payloads == []


def test_build_trial_refuses_a_conflicting_label(collection):
    chunks = _stored_chunks()
    first_00 = next(c for c in chunks if c["metadata"]["speaker"] == "SPEAKER_00")
    first_00["metadata"]["speaker_id"] = "Carol"
    _store(collection, chunks)

    plan, _ = _plan(collection)

    assert plan.conflicts == ["SPEAKER_00"]
    assert plan.expected_map is None
    assert any("conflict" in r for r in plan.refusals)


def test_build_trial_refuses_an_unmapped_label(stored):
    # The saved transcript gained a cluster the stored records never held.
    text = TEXT + f"[SPEAKER_03] 40.0s - {_words('e', 10)}\n"
    plan, _ = _plan(stored, text)

    assert plan.unmapped == ["SPEAKER_03"]
    assert plan.expected_map is None
    assert any("unmapped" in r for r in plan.refusals)


def test_build_trial_refuses_fewer_than_two_named_clusters(collection):
    _store(collection, _stored_chunks(names={"SPEAKER_00": "Alice"}))
    plan, _ = _plan(collection)

    # The map itself is fine and would be saved...
    assert plan.expected_map is not None
    # ...but one name cannot show that names land by label, not position.
    assert any("named cluster" in r for r in plan.refusals)


def test_build_trial_refuses_a_delete_that_reaches_beyond_the_triple(stored):
    plan, _ = _plan(stored, delete_count=len(_prior(stored)) + 1)
    assert any("delete" in r for r in plan.refusals)


def test_build_trial_refuses_an_episode_with_no_stored_records(collection):
    plan, _ = _plan(collection)
    assert plan.stored_count == 0
    assert any("no stored records" in r for r in plan.refusals)


def test_build_trial_refuses_disagreeing_stored_titles(collection):
    chunks = _stored_chunks()
    chunks[0]["metadata"]["episode_title"] = "Another title"
    _store(collection, chunks)

    plan, _ = _plan(collection)
    assert any("episode_title" in r for r in plan.refusals)


def test_build_trial_counts_a_book_record_apart_and_never_maps_it(stored):
    # A non-episode record sharing the triple is not an episode record: not in
    # N, not in the map (its speaker would otherwise look like a cluster).
    stored.upsert(
        ids=["book-1"],
        documents=["a book passage"],
        metadatas=[
            {
                "show": SHOW,
                "episode_number": EP,
                "date": DATE,
                "source": "book",
                "speaker": "SPEAKER_09",
                "speaker_id": "Mallory",
                "identity_version": IDENTITY_VERSION,
            }
        ],
    )
    plan, _ = _plan(stored, delete_count=len(_stored_chunks()))

    assert plan.stored_count == len(_stored_chunks())
    assert plan.non_episode_count == 1
    assert "SPEAKER_09" not in plan.names_before
    assert plan.refusals == []


# -- trial_delete_count ---------------------------------------------------


def _delete_count(collection, guid: str | None = GUID) -> int:
    return trial_delete_count(
        collection, show=SHOW, episode_number=EP, date_str=DATE, episode_guid=guid
    )


def test_trial_delete_count_is_the_triple_when_nothing_else_shares_it(stored):
    assert _delete_count(stored) == len(_stored_chunks())


def test_trial_delete_count_excludes_a_book_at_the_triple(stored):
    stored.upsert(
        ids=["book-1"],
        documents=["a book passage"],
        metadatas=[
            {"show": SHOW, "episode_number": EP, "date": DATE, "source": "book"}
        ],
    )
    assert _delete_count(stored) == len(_stored_chunks())


def test_trial_delete_count_includes_the_guid_arm(stored):
    # A record of the same show under another triple but the same guid (a
    # renumbered episode, say) is deleted by the real write, so it counts, and
    # build_trial then refuses because the delete reaches beyond N.
    stored.upsert(
        ids=["renumbered-0"],
        documents=["old copy"],
        metadatas=[
            {"show": SHOW, "episode_number": "72", "date": DATE, "episode_guid": GUID}
        ],
    )
    n = len(_stored_chunks())
    assert _delete_count(stored) == n + 1
    assert _delete_count(stored, guid=None) == n
    plan, _ = _plan(stored)
    assert any("delete" in r for r in plan.refusals)


# -- apply_refusals --------------------------------------------------------


def test_apply_refusals_accepts_a_clean_plan_with_the_right_expect(stored):
    plan, _ = _plan(stored)
    assert (
        apply_refusals(plan, expect=plan.stored_count, action_before=Action.SKIP) == []
    )


def test_apply_refusals_refuses_a_moved_count(stored):
    plan, _ = _plan(stored)
    reasons = apply_refusals(
        plan, expect=plan.stored_count + 1, action_before=Action.SKIP
    )
    assert len(reasons) == 1
    assert "--expect" in reasons[0]


def test_apply_refusals_carries_the_plans_refusals(collection):
    _store(collection, _stored_chunks(version=None))
    plan, _ = _plan(collection)
    reasons = apply_refusals(plan, expect=plan.stored_count, action_before=Action.SKIP)
    assert reasons == plan.refusals
    assert reasons


# -- verify_trial ----------------------------------------------------------


def test_a_trial_that_held_passes(stored):
    plan, save, result = _run_trial(stored)
    action = _action(stored)

    assert action is Action.SKIP
    assert verify_trial(plan, result, _prior(stored), save.payloads[0], action) == []


def test_a_lost_name_fails(stored):
    plan, save, result = _run_trial(stored)
    after = _prior(stored)
    # One record of a label that has several: the label's majority still
    # reads "Alice", so only a check of EVERY record sees the loss.
    alice = [m for m in after if m["speaker"] == "SPEAKER_00"]
    assert len(alice) >= 2
    alice[0]["speaker_id"] = None

    failures = verify_trial(plan, result, after, save.payloads[0], Action.SKIP)

    assert len(failures) == 1
    assert "SPEAKER_00" in failures[0]


def test_a_name_moved_to_another_person_fails(stored):
    plan, save, result = _run_trial(stored)
    after = _prior(stored)
    for meta in after:
        if meta["speaker"] == "SPEAKER_00":
            meta["speaker_id"] = "Bob"

    failures = verify_trial(plan, result, after, save.payloads[0], Action.SKIP)

    assert len(failures) == 1
    assert "SPEAKER_00" in failures[0]


def test_a_label_absent_after_fails(stored):
    plan, save, result = _run_trial(stored)
    after = [m for m in _prior(stored) if m["speaker"] != "SPEAKER_02"]

    failures = verify_trial(plan, result, after, save.payloads[0], Action.SKIP)

    assert any("SPEAKER_02" in f for f in failures)


def test_a_missing_identity_version_fails(stored):
    plan, save, result = _run_trial(stored)
    after = _prior(stored)
    del after[0]["identity_version"]

    failures = verify_trial(plan, result, after, save.payloads[0], Action.SKIP)

    assert len(failures) == 1
    assert "identity_version" in failures[0]


def test_a_wrong_record_count_fails(stored):
    plan, save, result = _run_trial(stored)
    ids = paged_get(stored, episode_where(SHOW, EP, DATE), include=[])["ids"]
    stored.delete(ids=[ids[-1]])

    failures = verify_trial(
        plan, result, _prior(stored), save.payloads[0], _action(stored)
    )

    assert any("records" in f and str(plan.new_chunk_count) in f for f in failures)
    # A torn episode is not SKIP, and that is reported too.
    assert any("plan_episode" in f for f in failures)


def test_a_missing_map_file_fails(stored):
    plan, _save, result = _run_trial(stored)
    failures = verify_trial(plan, result, _prior(stored), None, Action.SKIP)
    assert len(failures) == 1
    assert "missing" in failures[0]


def test_a_different_map_fails(stored):
    plan, save, result = _run_trial(stored)
    saved = copy.deepcopy(save.payloads[0])
    saved["map"]["SPEAKER_01"] = "Carol"

    failures = verify_trial(plan, result, _prior(stored), saved, Action.SKIP)

    assert len(failures) == 1
    assert "map" in failures[0]


def test_a_map_file_with_a_different_header_fails(stored):
    plan, save, result = _run_trial(stored)
    saved = copy.deepcopy(save.payloads[0])
    saved["transcript_sha256"] = "0" * 64

    failures = verify_trial(plan, result, _prior(stored), saved, Action.SKIP)

    assert len(failures) == 1
    assert "transcript_sha256" in failures[0]


@pytest.mark.parametrize(
    "action", [Action.IDENTIFY_ONLY, Action.EMBED_ONLY, Action.RECHUNK]
)
def test_plan_episode_not_skip_fails(stored, action):
    plan, save, result = _run_trial(stored)
    failures = verify_trial(plan, result, _prior(stored), save.payloads[0], action)
    assert failures == [f"plan_episode returns {action}, not SKIP"]


def test_a_deleted_book_record_fails(stored):
    book = {
        "show": SHOW,
        "episode_number": EP,
        "date": DATE,
        "source": "book",
    }
    stored.upsert(ids=["book-1"], documents=["a book passage"], metadatas=[book])
    plan, save, result = _run_trial(stored)
    after = [m for m in _prior(stored) if m.get("source") != "book"]

    failures = verify_trial(plan, result, after, save.payloads[0], Action.SKIP)

    assert len(failures) == 1
    assert "non-episode" in failures[0]


def test_a_plan_with_no_pre_registered_map_cannot_pass(collection):
    _store(collection, _stored_chunks(version=None))
    plan, _ = _plan(collection)
    failures = verify_trial(plan, CLEAN_RESULT, _prior(collection), None, Action.SKIP)
    assert any("pre-registered" in f for f in failures)


# -- stored_value ----------------------------------------------------------


def test_stored_value_ignores_non_episode_records_and_reports_disagreement():
    episode = {"episode_guid": "g1"}
    book = {"episode_guid": "book-guid", "source": "book"}
    assert stored_value([episode, book, {"episode_guid": "g1"}], "episode_guid") == (
        "g1",
        None,
    )
    assert stored_value([{}, book], "episode_guid") == (None, None)
    value, problem = stored_value([episode, {"episode_guid": "g2"}], "episode_guid")
    assert value is None
    assert problem is not None and "g1" in problem and "g2" in problem


# -- fix round 1: I1, apply refuses an ambiguous trial ----------------------


@pytest.mark.parametrize(
    "action",
    [Action.IDENTIFY_ONLY, Action.EMBED_ONLY, Action.RECHUNK, Action.EXCLUDE],
)
def test_apply_refusals_refuses_an_episode_not_skip_before(stored, action):
    # A trial on an episode that was not SKIP before cannot show that SKIP
    # after was the write's doing; EXCLUDE must never be rewritten at all.
    plan, _ = _plan(stored)
    reasons = apply_refusals(plan, expect=plan.stored_count, action_before=action)
    assert reasons == [f"plan_episode returns {action} before the trial, not SKIP"]


def test_apply_refusals_refuses_n_different_from_the_new_chunk_count(stored):
    # The episode holds one record more than the transcript now chunks to.
    stored.upsert(
        ids=["stray"],
        documents=["stray"],
        metadatas=[{"show": SHOW, "episode_number": EP, "date": DATE}],
    )
    plan, _ = _plan(stored)
    assert plan.stored_count == plan.new_chunk_count + 1
    reasons = apply_refusals(plan, expect=plan.stored_count, action_before=Action.SKIP)
    assert len(reasons) == 1
    assert str(plan.stored_count) in reasons[0]
    assert str(plan.new_chunk_count) in reasons[0]


# -- fix round 1: I2, verify what the write reported ------------------------


@pytest.mark.parametrize(
    ("key", "value", "needle"),
    [
        ("deleted", 0, "deleted"),
        ("written", 1, "written"),
        ("map_saved", False, "map_saved"),
        ("refused", ["SPEAKER_00"], "refused"),
        ("unmapped", ["SPEAKER_03"], "unmapped"),
    ],
)
def test_a_write_that_reported_otherwise_fails(stored, key, value, needle):
    plan, save, result = _run_trial(stored)
    reported = {**result, key: value}

    failures = verify_trial(
        plan, reported, _prior(stored), save.payloads[0], Action.SKIP
    )

    assert len(failures) == 1
    assert needle in failures[0]


def test_trial_write_aborts_when_the_delete_set_moved(stored):
    plan, chunks = _plan(stored)
    # Between the plan and the write, a record joins the episode by guid.
    stored.upsert(
        ids=["late-0"],
        documents=["late"],
        metadatas=[
            {"show": SHOW, "episode_number": "72", "date": DATE, "episode_guid": GUID}
        ],
    )
    before = _prior(stored)
    count = stored.count()
    save = _Recorder()

    with pytest.raises(TrialAborted, match="nothing written"):
        trial_write(stored, plan, chunks, [[1.0]] * len(chunks), TEXT, save_map=save)

    assert save.payloads == []
    assert _prior(stored) == before
    assert stored.count() == count


# -- fix round 1: M1, the map must land before the delete -------------------


def test_a_map_that_did_not_land_stops_the_delete(stored):
    plan, chunks = _plan(stored)
    before = _prior(stored)
    save = _Recorder()

    with pytest.raises(RuntimeError, match="did not land"):
        trial_write(
            stored,
            plan,
            chunks,
            [[1.0]] * len(chunks),
            TEXT,
            save_map=checked_save_map(save, lambda: None),
        )

    assert len(save.payloads) == 1
    assert _prior(stored) == before


def test_a_map_that_landed_different_stops_the_delete(stored):
    plan, chunks = _plan(stored)
    before = _prior(stored)
    save = _Recorder()

    def read_back() -> dict:
        landed = copy.deepcopy(save.payloads[-1])
        landed["map"]["SPEAKER_00"] = "Carol"
        return landed

    with pytest.raises(RuntimeError, match="did not land"):
        trial_write(
            stored,
            plan,
            chunks,
            [[1.0]] * len(chunks),
            TEXT,
            save_map=checked_save_map(save, read_back),
        )
    assert _prior(stored) == before


def test_a_map_that_landed_lets_the_write_run(stored):
    plan, chunks = _plan(stored)
    save = _Recorder()
    result = trial_write(
        stored,
        plan,
        chunks,
        [[1.0]] * len(chunks),
        TEXT,
        save_map=checked_save_map(save, lambda: copy.deepcopy(save.payloads[-1])),
    )
    assert result["map_saved"] is True
    failures = verify_trial(
        plan, result, _prior(stored), save.payloads[0], _action(stored)
    )
    assert failures == []


# -- fix round 1: M2, no name outside the labels that had one ---------------


def test_a_name_on_a_label_outside_the_map_fails(stored):
    plan, save, result = _run_trial(stored)
    after = _prior(stored)
    alice = [m for m in after if m["speaker"] == "SPEAKER_00"]
    assert len(alice) >= 2
    # An UNKNOWN chunk carrying a name: SPEAKER_00 is still Alice everywhere
    # else, so only a check over labels NOT in the map sees it.
    alice[0]["speaker"] = "UNKNOWN"

    failures = verify_trial(plan, result, after, save.payloads[0], Action.SKIP)

    assert len(failures) == 1
    assert "UNKNOWN" in failures[0]
