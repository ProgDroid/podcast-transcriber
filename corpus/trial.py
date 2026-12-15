"""Task 7's one-episode RECHUNK trial: what it will do, and whether it held.

`RECHUNK_CAP` shipped at 0 with nothing rules-stale, so without a trial the
first real delete-before-write would have run on the next `RULES_VERSION`
bump, up to 25 episodes per show at once. `rechunk_trial.py` runs it on ONE
episode, on purpose (run 2026-12-14 on Geopolitical Cousins ep 87: TRIAL
PASSED; the cap was then raised to 25). That script is thin Modal glue; every
decision it acts on is made here, where mypy and the tests reach (plan
decision 8's reasoning).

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
from collections.abc import Callable
from dataclasses import dataclass

from corpus.chunking import build_chunks_from_text
from corpus.identify import carry_identity
from corpus.identity import IDENTITY_VERSION
from corpus.identity_map import build_identity_map, map_payload
from corpus.planning import Action
from corpus.rechunk import rechunk_write
from corpus.remap import is_non_episode
from corpus.writing import _episode_ids_and_non_episode_ids

# An episode filter (plan Task 7, step 2: "at least two named clusters"), so
# the read-back checks more than one name. It does NOT make the trial prove the
# label join: the trial requires SKIP before and stored_count ==
# new_chunk_count, so chunk boundaries do not move and a label join and a
# position join give the same answer. What the trial proves is the production
# delete, the map save, the read-back inside the write and the rewrite. The
# label join is proven by the mutation-checked tests in
# tests/test_identity_phase2_flow.py:
# test_a_rules_bump_re_carries_every_name_with_no_audio and
# test_the_carry_joins_on_label_not_position.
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
            f"{named} named cluster(s); a trial needs at least {MIN_NAMED_CLUSTERS}"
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


def apply_refusals(plan: TrialPlan, *, expect: int, action_before: Action) -> list[str]:
    """Every reason `--apply --expect <expect>` must not write.

    `expect` is the count the operator carried by hand from the dry run; a
    mismatch means the episode moved since. A missing `--expect` is refused
    earlier, by `backfill_speaker_id._require_expect`.

    `action_before` is what `plan_episode` returns before the trial. Anything
    but SKIP is refused: SKIP after the write proves the write only if the
    episode was SKIP before it, and an EXCLUDE episode must never be
    rewritten. N must also equal the new chunk count, so "N records after"
    (plan Task 7, step 3) and "as many records as chunks" are one claim.
    """
    reasons = list(plan.refusals)
    if action_before is not Action.SKIP:
        reasons.append(
            f"plan_episode returns {action_before} before the trial, not SKIP"
        )
    if plan.stored_count != plan.new_chunk_count:
        reasons.append(
            f"the episode holds {plan.stored_count} records but the transcript "
            f"chunks to {plan.new_chunk_count}; a trial needs them equal"
        )
    if expect != plan.stored_count:
        reasons.append(
            f"--expect {expect} but the episode now holds {plan.stored_count} "
            f"records; re-run the dry run"
        )
    return reasons


class TrialAborted(RuntimeError):
    """The episode moved between the plan and the write; nothing was written."""


def checked_save_map(
    save: Callable[[dict], None], read_back: Callable[[], dict | None]
) -> Callable[[dict], None]:
    """`save`, then read the map back and raise unless it is the one saved.

    Passed to `rechunk_write` as `save_map`, so it runs inside `before_delete`:
    a map that did not land raises there and the delete never runs. The read
    back proves the map was on the volume before the delete, by whatever
    commit put it there; it does not prove which commit that was.
    """

    def save_and_check(payload: dict) -> None:
        save(payload)
        landed = read_back()
        if landed != payload:
            raise RuntimeError(
                "the identity map did not land on the volume as saved "
                f"(read back {'nothing' if landed is None else 'a different map'})"
                "; nothing deleted"
            )

    return save_and_check


def trial_write(
    collection,
    plan: TrialPlan,
    chunks: list[dict],
    embeddings: list[list[float]],
    transcript_text: str,
    *,
    save_map: Callable[[dict], None],
) -> dict:
    """`rechunk_write` for the trial, behind a last check of the delete set.

    The plan was read before the model load and the embedding, minutes
    earlier. If the delete would now remove a different number of records,
    the plan no longer describes the episode, so this refuses (`TrialAborted`)
    before `rechunk_write` reads or deletes anything.
    """
    now = trial_delete_count(
        collection,
        show=plan.show,
        episode_number=plan.episode_number,
        date_str=plan.date,
        episode_guid=plan.episode_guid,
    )
    if now != plan.delete_count:
        raise TrialAborted(
            f"TRIAL ABORTED, nothing written: the delete would now remove {now} "
            f"records, the plan said {plan.delete_count}; re-run the dry run"
        )
    return rechunk_write(
        collection,
        chunks,
        embeddings,
        transcript_text,
        show=plan.show,
        episode_number=plan.episode_number,
        date_str=plan.date,
        episode_guid=plan.episode_guid,
        save_map=save_map,
    )


def _result_failures(plan: TrialPlan, result: dict) -> list[str]:
    """What `rechunk_write` reported, against what the plan said it would do."""
    failures: list[str] = []
    if result.get("deleted") != plan.delete_count:
        failures.append(
            f"rechunk_write deleted {result.get('deleted')}, the plan said "
            f"{plan.delete_count}"
        )
    if result.get("written") != plan.new_chunk_count:
        failures.append(
            f"rechunk_write written {result.get('written')}, the plan said "
            f"{plan.new_chunk_count}"
        )
    if result.get("map_saved") is not True:
        failures.append(f"rechunk_write map_saved is {result.get('map_saved')!r}")
    if result.get("refused"):
        failures.append(f"rechunk_write refused {result.get('refused')}")
    if result.get("unmapped"):
        failures.append(f"rechunk_write left unmapped {result.get('unmapped')}")
    return failures


def verify_trial(
    plan: TrialPlan,
    result: dict,
    after: list[dict],
    saved_map: dict | None,
    action_after: Action,
) -> list[str]:
    """Every reason the trial did not hold. Empty means TRIAL PASSED.

    `result` is what `rechunk_write` returned; `after` is the episode's
    stored metadata read back (triple arm, paged);
    `saved_map` the map file read back from the volume (None if absent);
    `action_after` what `plan_episode` returns now.

    Per label, EVERY record after must carry the name the label held before:
    the write stamps a label uniformly, so one record off is a defect even
    when the label's majority is right. A label that held no entry in the
    map (`UNKNOWN`, chiefly) must carry no name at all.
    """
    failures: list[str] = _result_failures(plan, result)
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

    stray = sorted(
        {
            str(m.get("speaker"))
            for m in episode
            if m.get("speaker") not in plan.names_before
            and m.get("speaker_id") is not None
        }
    )
    if stray:
        failures.append(f"label(s) {stray} carry a speaker_id but had no map entry")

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
