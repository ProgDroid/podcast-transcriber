"""The persisted identity map: pure builder, payload, path and validity rules."""

from __future__ import annotations

import json
import os

from corpus.identity import IDENTITY_VERSION, parse_transcript_filename
from corpus.identity_map import (
    MAP_DIR,
    build_identity_map,
    identified_from_map,
    identity_map_path,
    map_payload,
    stored_episode_labels,
)

TEXT = "[SPEAKER_00] hello\n[SPEAKER_01] hi\n"


def _rec(label, person=None, version=IDENTITY_VERSION, **extra):
    meta = {"speaker": label}
    if version is not None:
        meta["identity_version"] = version
    if person is not None:
        meta["speaker_id"] = person
    meta.update(extra)
    return meta


def _payload(mapping, text=TEXT, version=IDENTITY_VERSION):
    return map_payload(
        mapping,
        text,
        identity_version=version,
        show="Show",
        episode_number="1",
        date_str="2026-01-02",
    )


def test_build_identity_map_matches_carry_identitys_rules():
    stored = [
        _rec("SPEAKER_00"),
        _rec("SPEAKER_00", "Alice"),  # present beats absent
        _rec("SPEAKER_01"),
        _rec("UNKNOWN", "Mallory"),  # never a cluster
        _rec("SPEAKER_02", "Carol", source="book"),  # book record excluded
        _rec("SPEAKER_03", "Dan"),
        _rec("SPEAKER_03", "Eve"),  # conflict
    ]

    mapping, conflicting = build_identity_map(stored, identity_version=IDENTITY_VERSION)

    assert mapping == {
        "SPEAKER_00": "Alice",
        "SPEAKER_01": None,
        "SPEAKER_03": "Dan",
    }
    assert conflicting == ["SPEAKER_03"]


def test_build_identity_map_reports_conflicts_sorted():
    stored = [
        _rec("SPEAKER_05", "A"),
        _rec("SPEAKER_05", "B"),
        _rec("SPEAKER_02", "A"),
        _rec("SPEAKER_02", "B"),
    ]

    _, conflicting = build_identity_map(stored, identity_version=IDENTITY_VERSION)

    assert conflicting == ["SPEAKER_02", "SPEAKER_05"]


def test_build_identity_map_ignores_records_identification_never_ran_on():
    stored = [
        _rec("SPEAKER_00", version=None),
        _rec("SPEAKER_01", "Bob", version="0@1"),
        _rec("SPEAKER_02", "Cy", version=None),
    ]

    mapping, conflicting = build_identity_map(stored, identity_version=IDENTITY_VERSION)

    assert mapping == {}
    assert conflicting == []


def test_a_map_from_older_identity_rules_is_not_used():
    payload = _payload({"SPEAKER_00": "Alice"}, version="0@1")

    assert (
        identified_from_map(
            payload, TEXT, {"SPEAKER_00"}, identity_version=IDENTITY_VERSION
        )
        is None
    )


def test_payload_round_trips_through_json():
    p = _payload({"SPEAKER_00": "Alice", "SPEAKER_01": None})

    assert json.loads(json.dumps(p)) == p
    assert p["format"] == 1
    assert p["identity_version"] == IDENTITY_VERSION
    assert (p["show"], p["episode_number"], p["date"]) == ("Show", "1", "2026-01-02")
    assert len(p["transcript_sha256"]) == 64


def test_payload_hashes_the_transcript_as_utf8():
    import hashlib

    text = "[SPEAKER_00] café — naïve\n"
    p = _payload({}, text=text)

    assert p["transcript_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_identity_map_path_is_in_a_subfolder_not_beside_transcripts():
    path = identity_map_path("/vol", "Show", "1", "2026-01-02")

    assert path == "/vol/identity-maps/Show - Episode 1 - 2026-01-02.json"
    assert f"/{MAP_DIR}/" in path
    assert path.endswith(".json")
    assert not parse_transcript_filename(os.path.basename(path))


def test_a_map_for_the_same_transcript_is_used():
    payload = _payload({"SPEAKER_00": "Jacob Shapiro", "SPEAKER_01": None})

    got = identified_from_map(
        payload,
        TEXT,
        {"SPEAKER_00", "SPEAKER_01"},
        identity_version=IDENTITY_VERSION,
    )

    assert got == {"SPEAKER_00": "Jacob Shapiro"}


def test_a_map_for_a_different_transcript_is_not_used():
    payload = _payload({"SPEAKER_00": "Jacob Shapiro"})

    got = identified_from_map(
        payload,
        TEXT + "a re-transcribed line\n",
        {"SPEAKER_00"},
        identity_version=IDENTITY_VERSION,
    )

    assert got is None


def test_a_missing_or_malformed_map_is_not_used():
    good = _payload({"SPEAKER_00": "A"})
    cases = [
        None,
        {},
        {**good, "format": 2},
        {**good, "map": ["SPEAKER_00"]},
        {**good, "map": None},
        {k: v for k, v in good.items() if k != "transcript_sha256"},
        {k: v for k, v in good.items() if k != "identity_version"},
    ]

    for payload in cases:
        assert (
            identified_from_map(
                payload, TEXT, {"SPEAKER_00"}, identity_version=IDENTITY_VERSION
            )
            is None
        ), payload


def test_a_stored_label_absent_from_the_map_is_not_used():
    payload = _payload({"SPEAKER_00": "A"})

    got = identified_from_map(
        payload,
        TEXT,
        {"SPEAKER_00", "SPEAKER_02"},
        identity_version=IDENTITY_VERSION,
    )

    assert got is None


def test_unknown_labels_are_not_required_in_the_map():
    payload = _payload({"SPEAKER_00": "A"})

    got = identified_from_map(
        payload,
        TEXT,
        {"SPEAKER_00", "UNKNOWN"},
        identity_version=IDENTITY_VERSION,
    )

    assert got == {"SPEAKER_00": "A"}


def test_an_all_unmatched_map_yields_an_empty_identification():
    payload = _payload({"SPEAKER_00": None, "SPEAKER_01": None})

    got = identified_from_map(
        payload,
        TEXT,
        {"SPEAKER_00", "SPEAKER_01"},
        identity_version=IDENTITY_VERSION,
    )

    assert got == {}
    assert got is not None


def test_a_corrupt_map_value_falls_back_to_audio():
    for bad in (3, "", ["x"]):
        payload = _payload({"SPEAKER_00": bad})

        got = identified_from_map(
            payload, TEXT, {"SPEAKER_00"}, identity_version=IDENTITY_VERSION
        )

        assert got is None, bad


def test_a_non_string_map_key_falls_back_to_audio():
    payload = _payload({"SPEAKER_00": "A"})
    payload["map"][7] = "B"

    got = identified_from_map(
        payload, TEXT, {"SPEAKER_00"}, identity_version=IDENTITY_VERSION
    )

    assert got is None


# --- "" is not a name (as plan_repair_updates already holds) ----------------


def test_an_empty_speaker_id_beside_a_name_maps_to_the_name_without_conflict():
    for order in (["", "Alice"], ["Alice", ""]):
        stored = [_rec("SPEAKER_00", person) for person in order]
        mapping, conflicting = build_identity_map(
            stored, identity_version=IDENTITY_VERSION
        )
        assert mapping == {"SPEAKER_00": "Alice"}, order
        assert conflicting == [], order


def test_a_label_whose_only_speaker_id_is_empty_maps_to_none():
    mapping, conflicting = build_identity_map(
        [_rec("SPEAKER_00", ""), _rec("SPEAKER_00", "")],
        identity_version=IDENTITY_VERSION,
    )
    assert mapping == {"SPEAKER_00": None}
    assert conflicting == []


# --- stored_episode_labels --------------------------------------------------


def test_stored_episode_labels_skips_non_episode_records_and_missing_labels():
    stored = [
        _rec("SPEAKER_00"),
        _rec("SPEAKER_01", "Alice"),
        _rec("UNKNOWN"),
        _rec("SPEAKER_07", source="book"),  # a book upload sharing the triple
        {"identity_version": IDENTITY_VERSION},  # no speaker at all
    ]
    assert stored_episode_labels(stored) == {"SPEAKER_00", "SPEAKER_01", "UNKNOWN"}


def test_a_book_records_label_does_not_force_the_repair_to_audio():
    stored = [
        _rec("SPEAKER_00", "Alice"),
        _rec("SPEAKER_01"),
        _rec("SPEAKER_07", source="book"),
    ]
    payload = _payload({"SPEAKER_00": "Alice", "SPEAKER_01": None})

    identified = identified_from_map(
        payload,
        TEXT,
        stored_episode_labels(stored),
        identity_version=IDENTITY_VERSION,
    )

    assert identified == {"SPEAKER_00": "Alice"}
