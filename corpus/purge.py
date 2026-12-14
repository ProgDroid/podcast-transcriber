"""Delete the stored records of episodes on the exclusion list.

`corpus/exclusions.py` stops the planner touching an episode. It does not
remove what was already written, so an episode excluded after it was embedded
stays searchable, and a search returns each copied passage twice. The 2025
pair were deleted by hand on 2026-09-01; this makes the same step planned,
counted and read back.

Records are selected exactly as the write path selects an episode's records
(`corpus.writing._episode_ids_and_non_episode_ids`): the triple arm UNION the
guid arm, the guid arm scoped to the excluded episode's own show, and
non-episode (book) records left alone. Sharing that function is the point: a
cross-post can carry the same guid as the original it copies, and the scoping
that keeps the write path off the other show keeps this off it too.
"""

from __future__ import annotations

from collections.abc import Iterable

from corpus.exclusions import ExcludedEpisode
from corpus.store import batched
from corpus.writing import _episode_ids_and_non_episode_ids

PurgePlan = list[tuple[ExcludedEpisode, list[str]]]


def plan_purge(collection, excluded: Iterable[ExcludedEpisode]) -> PurgePlan:
    """Each excluded episode with the ids of its stored episode records.

    Sorted by triple, then id, so the dry run's printed count is reproducible.
    An episode with nothing stored is listed with an empty list rather than
    left out: the dry run should show every entry it checked.
    """
    plan: PurgePlan = []
    for episode in sorted(excluded, key=lambda e: e.triple):
        ids, non_episode = _episode_ids_and_non_episode_ids(
            collection,
            show=episode.show,
            episode_number=episode.episode_number,
            date_str=episode.date,
            episode_guid=episode.guid,
        )
        plan.append((episode, sorted(ids - non_episode)))
    return plan


def apply_purge(
    collection,
    plan: PurgePlan,
    excluded: Iterable[ExcludedEpisode],
    *,
    expected: int,
) -> int:
    """Delete what `plan` names, then re-plan and require nothing left.

    `expected` must come from an earlier dry run, not from `plan`: if the
    count moved between the two, something wrote to these episodes in the
    meantime and nothing is deleted.
    """
    ids = [_id for _, episode_ids in plan for _id in episode_ids]
    if len(ids) != expected:
        raise RuntimeError(
            f"REFUSING: the plan holds {len(ids)} record(s), expected {expected}. "
            f"Nothing was deleted; dry-run again."
        )
    for batch in batched(ids):
        collection.delete(ids=batch)
    left = [
        (episode, episode_ids)
        for episode, episode_ids in plan_purge(collection, excluded)
        if episode_ids
    ]
    if left:
        named = ", ".join(
            f"{e.show} {e.episode_number} ({e.date}): {len(i)}" for e, i in left
        )
        raise RuntimeError(f"PURGE INCOMPLETE: records remain for {named}")
    return len(ids)
