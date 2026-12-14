"""Delete the stored records of every episode on the exclusion list.

WHY THIS EXISTS. Adding an episode to `corpus/exclusions.py` stops the nightly
touching it; it does not remove records already written. JSP 339 (a copy of
Geopolitical Cousins 3) was excluded on 2026-12-14 with its records still in
the store. The four earlier entries were deleted by hand on 2026-09-01, so a
dry run should show 0 for each of them: that is the control.

THIN GLUE. Selection, the count gate and the read-back are `corpus/purge.py`'s,
where the tests reach; the `--expect` gate is `backfill_speaker_id`'s.

    modal run purge_excluded.py                      # dry run: counts, deletes nothing
    modal run purge_excluded.py --apply --expect N   # N from the dry run

Take a backup first (`modal run backup.py`): a delete has no other undo.
"""

from __future__ import annotations

import modal
from backfill_speaker_id import _require_expect

from corpus.exclusions import EXCLUDED
from corpus.purge import apply_purge, plan_purge

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("chromadb==1.5.9")
    # transcribe is mounted for get_chroma_collection, the one helper that
    # applies resolve_collection_name.
    .add_local_python_source("corpus", "transcribe", "backfill_speaker_id")
)

app = modal.App("purge-excluded")


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("podcast-secrets"),
        modal.Secret.from_name("chroma-selfhosted"),
    ],
    timeout=900,
)
def run_purge(apply: bool, expect: int = -1) -> dict:
    from transcribe import get_chroma_collection

    collection = get_chroma_collection()
    before = collection.count()
    print(f"collection holds {before} records")

    plan = plan_purge(collection, EXCLUDED)
    for episode, ids in plan:
        print(
            f"  {episode.show} {episode.episode_number} ({episode.date}): "
            f"{len(ids)} record(s) -- {episode.reason}"
        )
    total = sum(len(ids) for _, ids in plan)
    print(f"planned {total} record(s) to delete")

    if not apply:
        print("DRY RUN -- nothing deleted.")
        print(f"Re-run with: --apply --expect {total}")
        print("PURGE PLAN COMPLETE")
        return {"planned": total, "deleted": 0}

    deleted = apply_purge(collection, plan, EXCLUDED, expected=_require_expect(expect))
    after = collection.count()
    print(f"deleted {deleted}; collection {before} -> {after}")
    if before - after != deleted:
        raise RuntimeError(
            f"COUNT MISMATCH: deleted {deleted} but the collection shrank by "
            f"{before - after}."
        )
    print("PURGE COMPLETE")
    return {"planned": total, "deleted": deleted, "before": before, "after": after}


@app.local_entrypoint()
def main(apply: bool = False, expect: int = -1) -> None:
    print(run_purge.remote(apply, expect))
