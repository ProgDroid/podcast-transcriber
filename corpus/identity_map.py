"""The persisted cluster->person map of an episode (pure; no Modal imports).

A RECHUNK deletes an episode's records before rewriting them, so the names the
records held must survive the delete somewhere. This module builds that map
from stored records, wraps it with what is needed to know later whether it is
still valid, and decides whether a saved map may be used.

A saved map is trusted only for the transcript it was derived from (sha256 of
the text) and only under the identity rules it was made under; otherwise the
caller falls back to audio.
"""

from __future__ import annotations

import hashlib
from typing import TypeGuard

from corpus.identity import transcript_filename
from corpus.remap import is_non_episode

MAP_DIR = "identity-maps"
MAP_FORMAT = 1


def _is_cluster(label: object) -> TypeGuard[str]:
    """Is this label a diarisation cluster, as opposed to `UNKNOWN`?

    `corpus/chunking.py` substitutes the literal `UNKNOWN` for a segment
    carrying no speaker, and 53 of the 439 transcripts hold such a bucket
    (measured 2026-09-05). That bucket is audio belonging to nobody in
    particular, and naming it would be the silent over-merge this line of work
    treats as the error that matters most.

    `corpus/embedding.py::cluster_crop_plan` already filters to this same
    prefix, so `UNKNOWN` never reaches `assign` and never acquires a
    `speaker_id` in the first place. THE GUARANTEE IS REAL BUT INHERITED FROM
    ANOTHER MODULE: the map is built from stored records rather than
    `identify_clusters`' output, so it must not depend on a filter three
    modules away staying where it is. It applies the rule itself, here, where
    a reader of this file meets it.
    """
    return isinstance(label, str) and label.startswith("SPEAKER_")


def build_identity_map(
    stored: list[dict], *, identity_version: str
) -> tuple[dict[str, str | None], list[str]]:
    """Build `(label -> person-or-None, sorted conflicting labels)` from stored records.

    Only records whose `identity_version` equals the one passed contribute. A
    record where identification never ran (or ran under other rules) says
    nothing about its cluster: counting it turns "never identified" into
    "nobody matched", and a caller would then certify the episode with no
    names. Non-episode records (book uploads that can share a triple or guid)
    are skipped, `UNKNOWN` is skipped, an empty `speaker_id` counts as no
    name, and within one label PRESENT BEATS ABSENT. A label whose records
    name two different people is reported as conflicting, sorted so two runs
    over the same data print the same line.
    """
    mapping: dict[str, str | None] = {}
    conflicting: set[str] = set()

    for meta in stored:
        if is_non_episode(meta):
            continue
        if meta.get("identity_version") != identity_version:
            continue
        label = meta.get("speaker")
        if not _is_cluster(label):
            continue
        # "" is not a name, as `plan_repair_updates` already holds: counting
        # it would report "" against a real name as a conflict, and a label
        # whose only value is "" would save a map that is always rejected.
        person = meta.get("speaker_id") or None
        if label not in mapping:
            mapping[label] = person
            continue
        current = mapping[label]
        if person is None or person == current:
            continue
        if current is None:
            mapping[label] = person
            continue
        conflicting.add(label)

    return mapping, sorted(conflicting)


def stored_episode_labels(stored: list[dict]) -> set[str]:
    """The `speaker` labels of an episode's stored records, for `identified_from_map`.

    Non-episode records (book uploads that can share a triple or guid) are
    skipped, as `build_identity_map` skips them: a label only a book record
    carries is never in the map, and counting it would send every such
    episode to audio. Records with no `speaker` contribute nothing.
    """
    labels: set[str] = set()
    for meta in stored:
        if is_non_episode(meta):
            continue
        label = meta.get("speaker")
        if isinstance(label, str):
            labels.add(label)
    return labels


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def map_payload(
    mapping: dict[str, str | None],
    transcript_text: str,
    *,
    identity_version: str,
    show: str,
    episode_number: str,
    date_str: str,
) -> dict:
    """The JSON-serialisable record written to the volume."""
    return {
        "format": MAP_FORMAT,
        "identity_version": identity_version,
        "show": show,
        "episode_number": episode_number,
        "date": date_str,
        "transcript_sha256": _sha256(transcript_text),
        "map": mapping,
    }


def identity_map_path(
    volume_path: str, show: str, episode_number: str, date_str: str
) -> str:
    """`<volume>/identity-maps/<transcript stem>.json`.

    A subfolder, so nothing listing the volume root for transcripts can mistake
    a map for one.
    """
    stem = transcript_filename(show, episode_number, date_str).removesuffix(".txt")
    return f"{volume_path}/{MAP_DIR}/{stem}.json"


def identified_from_map(
    payload: dict | None,
    transcript_text: str,
    stored_labels: set[str],
    *,
    identity_version: str,
) -> dict[str, str] | None:
    """The `{label: person}` to hand `plan_repair_updates`, or None for "use audio".

    None unless the payload is well formed, was made under the CURRENT
    `identity_version` (an older rules version must be re-earned from audio, or
    a rules bump would silently re-stamp old names), was derived from this very
    transcript (a re-transcribe changes what the labels mean), and covers every
    stored cluster label (`UNKNOWN` is not required), with every key a str and
    every stored label's value a non-empty str or None. An empty dict means the
    identification completed and nobody matched, which is not None.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("format") != MAP_FORMAT:
        return None
    if payload.get("identity_version") != identity_version:
        return None
    if payload.get("transcript_sha256") != _sha256(transcript_text):
        return None
    mapping = payload.get("map")
    if not isinstance(mapping, dict):
        return None
    if any(not isinstance(label, str) for label in mapping):
        return None
    if any(_is_cluster(label) and label not in mapping for label in stored_labels):
        return None
    # A value that is neither a non-empty name nor None is corruption, not
    # "nobody matched": dropping it would certify the episode with a name
    # missing, so fall back to audio.
    for label in stored_labels:
        if _is_cluster(label):
            value = mapping[label]
            if value is not None and not (isinstance(value, str) and value):
                return None
    return {
        label: person
        for label, person in mapping.items()
        if _is_cluster(label) and isinstance(person, str) and person
    }
