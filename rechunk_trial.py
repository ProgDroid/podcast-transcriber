"""Task 7: run the RECHUNK delete-before-write once, on ONE episode, on purpose.

WHY THIS EXISTS. `RECHUNK_CAP` shipped at 0 with nothing rules-stale, so
without this the first real delete-before-write would have happened on the
next `RULES_VERSION` bump, up to 25 episodes per show at once. This runs it
once, with a fresh backup behind it (`modal run backup.py` first), and reads
the episode back. Run 2026-12-14 on Geopolitical Cousins ep 87: TRIAL PASSED;
the cap was then raised to 25.

THIN GLUE. Every decision -- what to pre-register, when to refuse, whether the
trial held -- is `corpus/trial.py`'s, where the tests reach. The write is the
production one: `corpus.rechunk.rechunk_write`, fed `transcribe.py`'s own
`_embed_chunks` (BGE, normalised) and `_identity_map_saver` (writes
`identity_map_path(...)`, then `volume.commit()`). `transcribe` is imported
INSIDE the container only, so importing this file locally registers no second
app and pulls no heavy dependency.

THE VERDICT IS READ BACK, NOT ONLY REPORTED. `--apply` refuses unless the
episode is SKIP before and N equals the new chunk count, and the write is
aborted, with nothing written, if the delete set moved while the model loaded
(`corpus.trial.trial_write`). Inside the write, the map is read back through
THIS app's volume handle (`volume.read_file`, Modal's API) before the delete
runs, and a map that did not land stops the delete. That proves the map was on
the volume before the delete, by whatever commit put it there; it does not
prove which commit that was. After the write the container reads the episode
from Chroma again and asks `plan_episode`; the map file is then read once more
by THIS process, and `verify_trial` checks both what `rechunk_write` reported
and what was read back.

    # dry run: prints N, the names per label, the map, the new chunk count,
    # the Action now, and any refusal. Changes nothing.
    modal run rechunk_trial.py --show "<show>" --episode <n> --date <YYYY-MM-DD>

    # the write; N is the dry run's stored count
    modal run rechunk_trial.py --show "<show>" --episode <n> --date <YYYY-MM-DD> \
        --apply --expect N

Exit status is non-zero, with TRIAL FAILED and every reason, unless the read
back holds; TRIAL PASSED otherwise.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import modal
from backfill_speaker_id import _require_expect

from corpus.identity_map import identity_map_path
from corpus.planning import Action
from corpus.trial import TrialPlan, apply_refusals, verify_trial

# The same names transcribe.py uses (VOLUME_PATH, MODEL_PATH and the two
# volumes). Restated rather than imported: importing transcribe here would
# build its CUDA image definition and register its app in this process.
VOLUME_NAME = "podcast-transcripts"
VOLUME_PATH = "/transcripts"
MODEL_CACHE_NAME = "whisperx-model-cache"
MODEL_PATH = "/models"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

volume = modal.Volume.from_name(VOLUME_NAME)
model_cache = modal.Volume.from_name(MODEL_CACHE_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # Pinned to transcribe.py's versions, so the vectors written here come
    # from the same model build as the nightly's.
    .pip_install(
        "torch==2.8.0",
        "sentence-transformers==5.4.1",
        "chromadb==1.5.9",
    )
    # transcribe is mounted for get_chroma_collection (the one helper that
    # applies resolve_collection_name), _embed_chunks and _identity_map_saver.
    .add_local_python_source("corpus", "transcribe", "backfill_speaker_id")
)

app = modal.App("rechunk-trial")


def _print_plan(plan: TrialPlan, action_now: str) -> None:
    print(f"episode: {plan.show} ep{plan.episode_number} ({plan.date})")
    print(f"  title {plan.episode_title!r}, guid {plan.episode_guid!r}")
    print(f"stored records N = {plan.stored_count}")
    if plan.non_episode_count:
        print(f"  plus {plan.non_episode_count} non-episode record(s), never deleted")
    print(f"the delete would remove {plan.delete_count} record(s)")
    print("speaker_id per label (records carrying the current identity_version):")
    for label in sorted(plan.names_before):
        print(f"  {label}: {plan.names_before[label]!r}")
    if plan.conflicts:
        print(f"  conflicting: {plan.conflicts}")
    if plan.unmapped:
        print(f"  unmapped in the new chunks: {plan.unmapped}")
    if plan.expected_map is None:
        print("map rechunk_write would save: NONE (it would save nothing)")
    else:
        print("map rechunk_write would save:")
        print(json.dumps(plan.expected_map, sort_keys=True, indent=2))
    print(f"new chunk count = {plan.new_chunk_count}")
    print(f"plan_episode now: {action_now}")


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={VOLUME_PATH: volume, MODEL_PATH: model_cache},
    secrets=[
        modal.Secret.from_name("podcast-secrets"),
        modal.Secret.from_name("chroma-selfhosted"),
    ],
)
def run_trial(
    show: str, episode_number: str, date_str: str, apply: bool, expect: int
) -> dict:
    import os

    from transcribe import _embed_chunks, _identity_map_saver, get_chroma_collection

    from corpus.completeness import plan_episode
    from corpus.identity import transcript_filename
    from corpus.store import episode_where, paged_get
    from corpus.trial import (
        build_trial,
        checked_save_map,
        stored_value,
        trial_delete_count,
        trial_write,
    )

    collection = get_chroma_collection()
    where = episode_where(show, episode_number, date_str)

    path = f"{VOLUME_PATH}/{transcript_filename(show, episode_number, date_str)}"
    if not os.path.exists(path):
        raise RuntimeError(f"REFUSING: no saved transcript at {path}")
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    def action_now(guid: str | None) -> Action:
        return plan_episode(
            collection,
            show=show,
            episode_number=episode_number,
            date_str=date_str,
            transcript_text=text,
            episode_guid=guid,
        )

    prior = paged_get(collection, where, include=["metadatas"])["metadatas"]
    # The guid the delete's second arm will use is the one the records carry,
    # read by the same helper build_trial uses (it refuses if they disagree).
    guid, _ = stored_value(prior, "episode_guid")
    plan, chunks = build_trial(
        prior,
        text,
        show=show,
        episode_number=episode_number,
        date_str=date_str,
        delete_count=trial_delete_count(
            collection,
            show=show,
            episode_number=episode_number,
            date_str=date_str,
            episode_guid=guid,
        ),
    )
    before = action_now(plan.episode_guid)
    _print_plan(plan, str(before))

    if not apply:
        print("DRY RUN -- nothing written.")
        would = apply_refusals(plan, expect=plan.stored_count, action_before=before)
        if would:
            print("--apply WOULD BE REFUSED:")
            for reason in would:
                print(f"  {reason}")
        else:
            print(f"Re-run with: --apply --expect {plan.stored_count}")
        return {"plan": asdict(plan), "applied": False}

    reasons = apply_refusals(plan, expect=_require_expect(expect), action_before=before)
    if reasons:
        raise RuntimeError(
            "REFUSING --apply, nothing written:\n  " + "\n  ".join(reasons)
        )

    from sentence_transformers import SentenceTransformer

    os.environ["HF_HOME"] = MODEL_PATH
    print("Loading BGE embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cuda", cache_folder=MODEL_PATH)
    embeddings = _embed_chunks(chunks, model)

    # Raises TrialAborted, writing nothing, if the delete set moved since the
    # plan; the map save raises, deleting nothing, if the map did not land.
    result = trial_write(
        collection,
        plan,
        chunks,
        embeddings,
        text,
        save_map=checked_save_map(
            _identity_map_saver(show, episode_number, date_str),
            lambda: _read_saved_map(show, episode_number, date_str),
        ),
    )
    print(
        f"rechunk_write: written {result['written']}, pruned {result['pruned']}, "
        f"deleted {result['deleted']}, stamped {result['stamped']}, "
        f"map_saved {result['map_saved']}, refused {result['refused']}, "
        f"unmapped {result['unmapped']}"
    )

    after = paged_get(collection, where, include=["metadatas"])["metadatas"]
    after_action = action_now(plan.episode_guid)
    print(f"read back {len(after)} record(s); plan_episode now: {after_action}")
    return {
        "plan": asdict(plan),
        "applied": True,
        "result": result,
        "after": after,
        "action_after": str(after_action),
    }


def _read_saved_map(show: str, episode_number: str, date_str: str) -> dict | None:
    """The committed map file, read through this app's volume handle (Modal's
    API, not a mounted path); None if absent. Used inside the container before
    the delete and again locally after the write.
    """
    rel = identity_map_path("", show, episode_number, date_str).lstrip("/")
    try:
        data = b"".join(volume.read_file(rel))
    except FileNotFoundError:
        return None
    return json.loads(data.decode("utf-8"))


@app.local_entrypoint()
def main(
    show: str,
    episode: str,
    date: str,
    apply: bool = False,
    expect: int = -1,
) -> None:
    out = run_trial.remote(show, episode, date, apply, expect)
    if not out["applied"]:
        print("TRIAL PLAN COMPLETE (dry run)")
        return

    plan = TrialPlan(**out["plan"])
    saved = _read_saved_map(show, episode, date)
    failures = verify_trial(
        plan, out["result"], out["after"], saved, Action(out["action_after"])
    )
    if failures:
        print("TRIAL FAILED:")
        for reason in failures:
            print(f"  {reason}")
        raise RuntimeError(f"TRIAL FAILED: {len(failures)} check(s) did not hold")
    print(
        f"TRIAL PASSED: deleted {plan.delete_count}, wrote "
        f"{plan.new_chunk_count} records, identity_version on all, "
        f"{len(plan.names_before)} label(s) unchanged, map file matches, SKIP"
    )
