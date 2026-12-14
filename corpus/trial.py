"""Task 7's one-episode RECHUNK trial: what it will do, and whether it held.

`RECHUNK_CAP` ships at 0, and nothing is rules-stale today, so without a trial
the first real delete-before-write would run on the next `RULES_VERSION` bump,
up to 25 episodes per show at once. `rechunk_trial.py` runs it on ONE episode,
on purpose. That script is thin Modal glue; every decision it acts on is made
here, where mypy and the tests reach (plan decision 8's reasoning).

Two decisions:

- `build_trial`: what the trial pre-registers (the stored count N, the
  `speaker_id` per label, the map `rechunk_write` will save, the new chunk
  count) and the reasons it must not apply. The map not being saved is always
  a reason: a trial on an episode whose names would not survive the delete is
  the wrong trial.
- `verify_trial`: after the write, read back from the store and the volume,
  the reasons the trial did NOT hold. Empty means it passed.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from corpus.chunking import build_chunks_from_text
from corpus.identify import carry_identity
from corpus.identity import IDENTITY_VERSION
from corpus.identity_map import build_identity_map, map_payload
from corpus.planning import Action
from corpus.remap import is_non_episode
from corpus.writing import _episode_ids_and_non_episode_ids

# One name cannot show that names land by LABEL rather than by position; two
# can (plan Task 7, step 2: "at least two named clusters").
MIN_NAMED_CLUSTERS = 2


@dataclass(frozen=True)
class TrialPlan:
    """What the dry run prints and the apply is later checked against."""

    show: str
    episode_number: str
    date: str
    episode_title: str | None
    episode_guid: str | None
    stored_count: int
    non_episode_count: int
    delete_count: int
    names_before: dict[str, str | None]
    conflicts: list[str]
    unmapped: list[str]
    expected_map: dict | None
    new_chunk_count: int
    refusals: list[str]


def trial_delete_count(
    collection,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    episode_guid: str | None,
) -> int:
    """How many records the `replace_identity` delete would remove now.

    The SAME set `upsert_then_prune` deletes (both arms, non-episode records
    excepted), computed by the same private function rather than re-derived,
    so the trial cannot disagree with the write about it.
    """
    existing, non_episode = _episode_ids_and_non_episode_ids(
        collection,
        show=show,
        episode_number=episode_number,
        date_str=date_str,
        episode_guid=episode_guid,
    )
    return len(existing - non_episode)


def stored_value(prior: list[dict], key: str) -> tuple[str | None, str | None]:
    """`(value, problem)`: the one value of `key` across the episode's records.

    Non-episode records are ignored (a book sharing the triple says nothing
    about the episode's title or guid). Absent everywhere is `(None, None)`;
    two different values is `(None, <refusal>)`.
    """
    episode = [m for m in prior if not is_non_episode(m)]
    values = sorted({m[key] for m in episode if m.get(key) is not None})
    if len(values) > 1:
        return None, f"stored records disagree on {key}: {values}"
    return (values[0] if values else None), None


def build_trial(
    prior: list[dict],
    transcript_text: str,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    delete_count: int,
) -> tuple[TrialPlan, list[dict]]:
    """The trial's pre-registration, and the chunks the apply will write.

    `prior` is the episode's stored metadata (triple arm, paged); non-episode
    records in it are counted apart and never mapped. The chunks are rebuilt
    from the saved transcript with the title and guid the records already
    carry, so the rewrite changes boundaries and nothing else. They come back
    UNSTAMPED: the carry here runs on a copy, because `rechunk_write` does its
    own.

    Refuses (in `refusals`, sorted by check order, never raised) when: nothing
    is stored; the records disagree on title or guid, or carry no title; the
    transcript parses to no chunks; the map `rechunk_write` would save is
    empty, conflicting or leaves a label unmapped (it would then save
    nothing); fewer than `MIN_NAMED_CLUSTERS` clusters are named; or the
    delete would reach records the triple does not hold (the read-back
    verifies only the triple, so such a delete would go unverified).
    """
    episode = [m for m in prior if not is_non_episode(m)]
    refusals: list[str] = []
    if not episode:
        refusals.append("no stored records for this episode")

    title, problem = stored_value(prior, "episode_title")
    if problem:
        refusals.append(problem)
    elif title is None and episode:
        refusals.append("stored records carry no episode_title")
    guid, problem = stored_value(prior, "episode_guid")
    if problem:
        refusals.append(problem)

    chunks = build_chunks_from_text(
        transcript_text,
        show,
        episode_number,
        title or "",
        date_str,
        episode_guid=guid,
    )
    if not chunks:
        refusals.append("the saved transcript parses to 0 chunks")

    names_before, _ = build_identity_map(prior, identity_version=IDENTITY_VERSION)
    _stamped, conflicts, unmapped = carry_identity(
        copy.deepcopy(prior), copy.deepcopy(chunks), identity_version=IDENTITY_VERSION
    )
    # rechunk_write's own condition for saving the map (corpus/rechunk.py,
    # `before_delete`). `test_the_pre_registered_map_is_what_rechunk_write_saves`
    # and the never-identified test hold the two together.
    expected_map: dict | None = None
    if not names_before:
        refusals.append(
            f"the map would be empty: no stored record carries "
            f"identity_version={IDENTITY_VERSION}, so the map is not saved"
        )
    if conflicts:
        refusals.append(
            f"conflicting labels {conflicts}: the carry refuses and the map is "
            f"not saved"
        )
    if unmapped:
        refusals.append(
            f"unmapped labels {unmapped} in the new chunks: the carry refuses and "
            f"the map is not saved"
        )
    if names_before and not conflicts and not unmapped:
        expected_map = map_payload(
            names_before,
            transcript_text,
            identity_version=IDENTITY_VERSION,
            show=show,
            episode_number=episode_number,
            date_str=date_str,
        )

    named = sum(1 for person in names_before.values() if person is not None)
    if named < MIN_NAMED_CLUSTERS:
        refusals.append(
            f"{named} named cluster(s); a trial needs at least "
            f"{MIN_NAMED_CLUSTERS} to show names land by label"
        )
    if delete_count != len(episode):
        refusals.append(
            f"the delete would remove {delete_count} records but the triple holds "
            f"{len(episode)}; the read-back could not verify the difference"
        )

    plan = TrialPlan(
        show=show,
        episode_number=episode_number,
        date=date_str,
        episode_title=title,
        episode_guid=guid,
        stored_count=len(episode),
        non_episode_count=len(prior) - len(episode),
        delete_count=delete_count,
        names_before=names_before,
        conflicts=conflicts,
        unmapped=unmapped,
        expected_map=expected_map,
        new_chunk_count=len(chunks),
        refusals=refusals,
    )
    return plan, chunks


def apply_refusals(plan: TrialPlan, *, expect: int) -> list[str]:
    """Every reason `--apply --expect <expect>` must not write.

    `expect` is the count the operator carried by hand from the dry run; a
    mismatch means the episode moved since. A missing `--expect` is refused
    earlier, by `backfill_speaker_id._require_expect`.
    """
    reasons = list(plan.refusals)
    if expect != plan.stored_count:
        reasons.append(
            f"--expect {expect} but the episode now holds {plan.stored_count} "
            f"records; re-run the dry run"
        )
    return reasons


def verify_trial(
    plan: TrialPlan,
    after: list[dict],
    saved_map: dict | None,
    action_after: Action,
) -> list[str]:
    """Every reason the trial did not hold. Empty means TRIAL PASSED.

    `after` is the episode's stored metadata read back (triple arm, paged);
    `saved_map` the map file read back from the volume (None if absent);
    `action_after` what `plan_episode` returns now.

    Per label, EVERY record after must carry the name the label held before:
    the write stamps a label uniformly, so one record off is a defect even
    when the label's majority is right.
    """
    failures: list[str] = []
    episode = [m for m in after if not is_non_episode(m)]
    non_episode = len(after) - len(episode)

    if len(episode) != plan.new_chunk_count:
        failures.append(
            f"{len(episode)} records after, expected {plan.new_chunk_count} "
            f"(the new chunk count)"
        )
    if non_episode != plan.non_episode_count:
        failures.append(
            f"non-episode records at the triple: {plan.non_episode_count} "
            f"before, {non_episode} after"
        )

    unversioned = sum(
        1 for m in episode if m.get("identity_version") != IDENTITY_VERSION
    )
    if unversioned:
        failures.append(
            f"{unversioned} record(s) do not carry identity_version={IDENTITY_VERSION}"
        )

    for label in sorted(plan.names_before):
        before = plan.names_before[label]
        values = {m.get("speaker_id") for m in episode if m.get("speaker") == label}
        if not values:
            failures.append(f"{label}: held {before!r} before, absent after")
        elif values != {before}:
            got = sorted(values, key=lambda v: (v is not None, v or ""))
            failures.append(f"{label}: held {before!r} before, {got} after")

    if plan.expected_map is None:
        failures.append("no pre-registered map: this trial should not have applied")
    elif saved_map is None:
        failures.append("the map file is missing from the volume")
    elif saved_map.get("map") != plan.expected_map["map"]:
        failures.append(
            f"the saved map {saved_map.get('map')} differs from the "
            f"pre-registered {plan.expected_map['map']}"
        )
    else:
        differing = sorted(
            key
            for key in set(saved_map) | set(plan.expected_map)
            if saved_map.get(key) != plan.expected_map.get(key)
        )
        if differing:
            failures.append(
                f"the saved map file differs from the pre-registered one in {differing}"
            )

    if action_after is not Action.SKIP:
        failures.append(f"plan_episode returns {action_after}, not SKIP")
    return failures
