from corpus.completeness import episode_state, plan_episode
from corpus.identity import IDENTITY_VERSION
from corpus.planning import Action
from corpus.store import batched

SHOW, EP, DATE = "Geopolitical Cousins", "73", "2026-07-29"

TRANSCRIPT = """# Geopolitical Cousins - Episode 73

[SPEAKER_00] 1.0s - One.
[SPEAKER_01] 2.0s - Two.
"""


def _seed(
    collection, n, *, n_chunks, rules_version="1", identity_version=IDENTITY_VERSION
):
    for batch in batched(list(range(n))):
        collection.upsert(
            ids=[f"Geopolitical_Cousins-ep73-2026-07-29-{i}" for i in batch],
            documents=[f"d{i}" for i in batch],
            metadatas=[
                {
                    "show": SHOW,
                    "episode_number": EP,
                    "date": DATE,
                    "n_chunks": n_chunks,
                    "rules_version": rules_version,
                    **(
                        {"identity_version": identity_version}
                        if identity_version is not None
                        else {}
                    ),
                }
                for _ in batch
            ],
        )


def test_state_of_an_absent_episode(collection):
    ids, n_chunks, rules, identity = episode_state(collection, SHOW, EP, DATE)
    assert (ids, n_chunks, rules, identity) == ([], None, None, None)


def test_state_reads_expected_count_and_version(collection):
    _seed(collection, 2, n_chunks=2)
    ids, n_chunks, rules, identity = episode_state(collection, SHOW, EP, DATE)
    assert identity == IDENTITY_VERSION
    assert len(ids) == 2
    assert n_chunks == 2
    assert rules == "1"


def _restamp(collection, ids, **fields):
    collection.update(ids=ids, metadatas=[dict(fields) for _ in ids])


def _ids(n):
    return [f"Geopolitical_Cousins-ep73-2026-07-29-{i}" for i in range(n)]


def test_a_mixed_identity_version_reads_as_not_current(collection):
    # viamodal-e5z: the head stamped, the tail not. The sorted-first record is
    # a stamped one, so a one-record read would return the current version.
    _seed(collection, 4, n_chunks=4, identity_version=None)
    _restamp(collection, _ids(2), identity_version=IDENTITY_VERSION)
    _ids_, _n, rules, identity = episode_state(collection, SHOW, EP, DATE)
    assert rules == "1"
    assert identity is None


def test_a_mixed_identity_version_plans_identity_repair_not_skip(collection):
    _seed(collection, 2, n_chunks=2, identity_version=None)
    _restamp(collection, _ids(1), identity_version=IDENTITY_VERSION)
    action = plan_episode(
        collection,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        transcript_text=TRANSCRIPT,
    )
    assert action is Action.IDENTIFY_ONLY


def test_a_mixed_rules_version_plans_rechunk(collection):
    _seed(collection, 2, n_chunks=2, rules_version="0")
    _restamp(collection, _ids(1), rules_version="1")
    _ids_, _n, rules, _identity = episode_state(collection, SHOW, EP, DATE)
    assert rules is None
    action = plan_episode(
        collection,
        show=SHOW,
        episode_number=EP,
        date_str=DATE,
        transcript_text=TRANSCRIPT,
    )
    assert action is Action.RECHUNK


def test_a_book_record_sharing_the_triple_does_not_make_an_episode_mixed(collection):
    _seed(collection, 2, n_chunks=2)
    collection.upsert(
        ids=["book-0"],
        documents=["a page"],
        metadatas=[
            {"show": SHOW, "episode_number": EP, "date": DATE, "source": "book"}
        ],
    )
    ids, _n, rules, identity = episode_state(collection, SHOW, EP, DATE)
    assert (rules, identity) == ("1", IDENTITY_VERSION)
    # Completeness still counts what it always counted.
    assert len(ids) == 3


def test_complete_episode_is_skipped(collection):
    _seed(collection, 2, n_chunks=2)
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.SKIP
    )


def test_torn_episode_is_re_embedded(collection):
    # One surviving orphan out of two. A boolean check would call this healthy.
    _seed(collection, 1, n_chunks=2)
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.EMBED_ONLY
    )


def test_an_over_stored_episode_is_re_embedded_not_skipped(collection):
    # Orphans left behind by a previous, longer version of the episode. If
    # this planned SKIP, upsert_then_prune would never run and the orphans
    # would answer searches forever -- self-healing failing silently.
    _seed(collection, 3, n_chunks=3)
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.EMBED_ONLY
    )


def test_stale_rules_version_is_rechunked(collection):
    _seed(collection, 2, n_chunks=2, rules_version="0")
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.RECHUNK
    )


def test_an_episode_with_a_transcript_and_zero_records_plans_rechunk(collection):
    # Spec Part 6's recovery claim: a replace_identity delete followed by a
    # crash before the upsert leaves zero records, and that must plan as
    # RECHUNK (a rewrite from the committed transcript), never SKIP.
    assert collection.count() == 0
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.RECHUNK
    )


def test_absent_transcript_is_transcribed(collection):
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=None,
        )
        is Action.TRANSCRIBE
    )


def test_excluded_episode_is_excluded(collection):
    assert (
        plan_episode(
            collection,
            show="The Jacob Shapiro Podcast",
            episode_number="Unknown",
            date_str="2026-07-29",
            transcript_text=TRANSCRIPT,
        )
        is Action.EXCLUDE
    )


def test_exclusion_survives_a_backfilled_episode_number_via_the_guid(collection):
    # THE enforcement test. Captivate backfilling itunes_episode changes the
    # triple, so the triple arm stops matching -- and without the guid
    # threaded through plan_episode the whole guid arm is unreachable from the
    # cron path, present and documented and never firing.
    assert (
        plan_episode(
            collection,
            show="The Jacob Shapiro Podcast",
            episode_number="352",  # backfilled; the triple no longer matches
            date_str="2026-07-29",
            transcript_text=TRANSCRIPT,
            episode_guid="1c45dbd9-0dc3-4d07-b2d1-758fe78405fe",
        )
        is Action.EXCLUDE
    )


def test_a_normal_episode_with_a_guid_is_not_excluded(collection):
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
            episode_guid="b4a9c88b-9dbf-46b7-9dc1-a7812a9bde65",
        )
        is not Action.EXCLUDE
    )


def test_a_431_chunk_episode_is_judged_complete_not_looping(collection):
    # Unpaged, the count would come back 300 against n_chunks=431 and this
    # episode would be re-embedded on every cron run forever.
    _seed(collection, 431, n_chunks=431)
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
            expected_n_chunks=431,
        )
        is Action.SKIP
    )


def test_records_with_no_identity_version_are_queued_for_repair(collection):
    # The live population: an EMBED_ONLY re-embed has no audio and cannot
    # identify, and an enrolment failure stores the whole batch unstamped.
    # Neither recovered before this branch existed, because decide_action
    # looked only at completeness and the rules version.
    _seed(collection, 2, n_chunks=2, identity_version=None)
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.IDENTIFY_ONLY
    )


def test_a_stale_identity_version_is_queued_for_repair(collection):
    _seed(collection, 2, n_chunks=2, identity_version="0@1")
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.IDENTIFY_ONLY
    )


def test_an_identified_episode_that_matched_nobody_terminates(collection):
    # THE TERMINATION TEST. `identity_version` records that identification
    # RAN, never that it MATCHED, so an episode whose clusters are all
    # legitimately unenrolled -- 27% of archive clusters are -- must reach
    # SKIP and stay there. Planning it twice is the check: a signal keyed on
    # `speaker_id` absence would re-queue it forever.
    _seed(collection, 2, n_chunks=2)
    for _ in range(2):
        assert (
            plan_episode(
                collection,
                show=SHOW,
                episode_number=EP,
                date_str=DATE,
                transcript_text=TRANSCRIPT,
            )
            is Action.SKIP
        )


def test_a_torn_episode_is_re_embedded_before_its_identity_is_repaired(collection):
    # Identity is derived from chunks. Repairing identity here would stamp a
    # chunk set that is about to be rewritten.
    _seed(collection, 1, n_chunks=2, identity_version=None)
    assert (
        plan_episode(
            collection,
            show=SHOW,
            episode_number=EP,
            date_str=DATE,
            transcript_text=TRANSCRIPT,
        )
        is Action.EMBED_ONLY
    )
