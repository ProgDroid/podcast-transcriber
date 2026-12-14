"""How many stored episodes carry NON-UNIFORM version stamps? Read-only.

`episode_state` reads one arbitrary record per episode and is sound only if
every record of an episode agrees on `rules_version` and `identity_version`
(viamodal-e5z). This counts the episodes where they do not, and times a full
metadata read, which is what a reader that checked every record would cost.

    uv run modal run probe_uniformity.py

RESULT 2026-12-14 (v15, before the fix): 30960 records' metadata read in
5.8 s; 464 episodes, 4 over 250 records; rules_version values {'1'};
identity_version values {'1@1', None}; NON-UNIFORM rules_version 0,
identity_version 0. So the every-record read in `episode_state` queues
nothing on deploy, and costs seconds.
"""

from __future__ import annotations

import time
from collections import defaultdict

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("chromadb==1.5.9")
    .add_local_python_source("corpus", "transcribe", "backfill_speaker_id")
)
app = modal.App("probe-uniformity")


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("podcast-secrets"),
        modal.Secret.from_name("chroma-selfhosted"),
    ],
    timeout=1200,
)
def probe() -> None:
    from transcribe import get_chroma_collection

    from corpus.remap import is_non_episode
    from corpus.store import PAGE

    col = get_chroma_collection()
    t0 = time.monotonic()
    metas = []
    offset = 0
    while True:
        page = col.get(limit=PAGE, offset=offset, include=["metadatas"])
        if not page["ids"]:
            break
        metas.extend(page["metadatas"])
        offset += len(page["ids"])
    elapsed = time.monotonic() - t0
    print(f"read {len(metas)} records' metadata in {elapsed:.1f}s")

    rules = defaultdict(set)
    ident = defaultdict(set)
    sizes = defaultdict(int)
    for m in metas:
        if is_non_episode(m):
            continue
        key = (m.get("show"), m.get("episode_number"), m.get("date"))
        rules[key].add(m.get("rules_version"))
        ident[key].add(m.get("identity_version"))
        sizes[key] += 1
    print(f"episodes {len(sizes)}; over 250 records: {sum(1 for n in sizes.values() if n > 250)}")
    print("rules_version values:", sorted({str(v) for s in rules.values() for v in s}))
    print("identity_version values:", sorted({str(v) for s in ident.values() for v in s}))
    bad_r = {k: v for k, v in rules.items() if len(v) > 1}
    bad_i = {k: v for k, v in ident.items() if len(v) > 1}
    print(f"NON-UNIFORM rules_version: {len(bad_r)}")
    for k, v in sorted(bad_r.items()):
        print("   ", k, sorted(map(str, v)))
    print(f"NON-UNIFORM identity_version: {len(bad_i)}")
    for k, v in sorted(bad_i.items()):
        print("   ", k, sorted(map(str, v)), sizes[k])
    print("PROBE COMPLETE")


@app.local_entrypoint()
def main() -> None:
    probe.remote()
