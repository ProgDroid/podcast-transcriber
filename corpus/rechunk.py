"""The RECHUNK write: carry the names, save the map, delete, rewrite.

A `RECHUNK` episode is rewritten from its saved transcript under new chunking
rules, so its chunk boundaries move. `upsert_then_prune`'s merge would leave
chunk i holding the `speaker_id` stamped when position i held a different
passage, so this write runs with `replace_identity=True` and deletes the
episode's records first (spec section 3.4).

That delete destroys the only copy of the cluster->person map. Invariant 3
recovers CHUNKS after a crash, never identity (spec Part 6), so the map is
handed to `save_map` from inside `before_delete`, which runs ahead of the
first delete; an exception from `save_map` stops the write before anything is
deleted. The caller's `save_map` must make the map durable before it returns
(on Modal: write the file, then `volume.commit()`).

Everything that decides what is deleted and whether the map is saved lives
here, in `corpus/`, where mypy and the tests reach. `transcribe.py` supplies
only the embeddings and `save_map` (plan decision 8).
"""

from __future__ import annotations

from collections.abc import Callable

from corpus.identify import carry_identity
from corpus.identity import IDENTITY_VERSION
from corpus.identity_map import build_identity_map, map_payload
from corpus.store import episode_where, paged_get
from corpus.writing import upsert_then_prune


def rechunk_write(
    collection,
    chunks: list[dict],
    embeddings: list[list[float]],
    transcript_text: str,
    *,
    show: str,
    episode_number: str,
    date_str: str,
    episode_guid: str | None,
    save_map: Callable[[dict], None],
) -> dict:
    """Rewrite a RECHUNK episode, carrying its stored names by label.

    Reads the stored records (triple arm), carries their cluster->person map
    onto `chunks` (`carry_identity`, which refuses on a conflict or an
    unmapped label and then stamps nothing), and writes with
    `replace_identity=True`. Ahead of the first delete, the map is passed to
    `save_map` unless it is empty (nothing carried the current
    `identity_version`, so it would read back as "nobody matched"), the carry
    refused a conflicting label (its names are not to be trusted), or the
    carry left an incoming label unmapped (once the new labels are stored,
    `identified_from_map`'s coverage check rejects such a map, so saving it
    could only overwrite an earlier, usable one at the same path).

    Returns `upsert_then_prune`'s result plus `stamped`, `refused`,
    `unmapped` (both sorted) and `map_saved`.

    Refuses, before reading or deleting anything, a chunk set that is empty or
    does not match its embeddings: behind a delete, either one leaves a hole
    where the episode was.
    """
    if not chunks:
        raise ValueError("0 chunks to write; refusing to delete the episode's records")
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"{len(chunks)} chunks but {len(embeddings)} embeddings; "
            f"refusing to delete the episode's records"
        )

    prior = paged_get(
        collection, episode_where(show, episode_number, date_str), include=["metadatas"]
    )["metadatas"]
    stamped, refused, unmapped = carry_identity(
        prior, chunks, identity_version=IDENTITY_VERSION
    )
    # The mapping itself, for the payload. The decision to save reads the
    # carry's `refused` and `unmapped`, so the conflicts are judged once.
    mapping, _ = build_identity_map(prior, identity_version=IDENTITY_VERSION)

    map_saved = False

    def before_delete() -> None:
        nonlocal map_saved
        if not mapping or refused or unmapped:
            return
        save_map(
            map_payload(
                mapping,
                transcript_text,
                identity_version=IDENTITY_VERSION,
                show=show,
                episode_number=episode_number,
                date_str=date_str,
            )
        )
        map_saved = True

    result = upsert_then_prune(
        collection,
        chunks,
        embeddings,
        show=show,
        episode_number=episode_number,
        date_str=date_str,
        episode_guid=episode_guid,
        replace_identity=True,
        before_delete=before_delete,
    )
    return {
        **result,
        "stamped": stamped,
        "refused": refused,
        "unmapped": unmapped,
        "map_saved": map_saved,
    }
