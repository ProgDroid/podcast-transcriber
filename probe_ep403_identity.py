"""THROWAWAY PROBE -- why does JSP ep 403 (2026-03-10) stay IDENTIFY_ONLY?

Every nightly since at least 2026-11-16 has printed `identity backlog 1` for
JSP, naming `IDENTIFY_ONLY Episode 403 (2026-03-10)`. The stamp pass of
2026-09-08 read back 28644/28644, and ep 403 is the old ep 331 under the +72
renumbering of ~2026-11-12, so the GUID-rename migration of 2026-11-15 is the
first suspect.

`episode_state` reads ONE arbitrary record's metadata, so a non-uniform
episode can classify either way. This reads EVERY record that could belong to
the episode -- by date across all numbers, so leftovers under the old number
show up too -- and tallies the fields the planner keys on.

Read-only. Run locally with CHROMA_URL and CHROMA_TOKEN set (never commit the
URL):  CHROMA_URL=... CHROMA_TOKEN=... py probe_ep403_identity.py
"""

from collections import Counter

from corpus.chroma_client import make_client
from corpus.identity import IDENTITY_VERSION
from corpus.store import paged_get

SHOW = "The Jacob Shapiro Podcast"
DATE = "2026-03-10"
COLLECTION = "podcast_transcripts_v2"

col = make_client().get_collection(COLLECTION)
where = {"$and": [{"show": {"$eq": SHOW}}, {"date": {"$eq": DATE}}]}
got = paged_get(col, where, include=["metadatas"])
ids, metas = got["ids"], got["metadatas"]
print(f"current IDENTITY_VERSION = {IDENTITY_VERSION!r}")
print(f"records for {SHOW} on {DATE}: {len(ids)}")

# Control: the probe can see a known-good stamped neighbour.
ctl = paged_get(
    col,
    {"$and": [{"show": {"$eq": SHOW}}, {"episode_number": {"$eq": "402"}}]},
    include=["metadatas"],
)
print(
    "control ep 402:",
    len(ctl["ids"]),
    "records;",
    Counter(m.get("identity_version") for m in ctl["metadatas"]),
)

by_num: dict = {}
for i, m in zip(ids, metas, strict=True):
    by_num.setdefault(m.get("episode_number"), []).append((i, m))

for num, rows in sorted(by_num.items(), key=lambda kv: str(kv[0])):
    ms = [m for _, m in rows]
    print(f"\n== episode_number={num!r}: {len(rows)} records")
    for key in ("identity_version", "episode_guid", "n_chunks", "rules_version"):
        print(f"  {key}: {dict(Counter(m.get(key) for m in ms))}")
    print(f"  speaker_id present: {sum('speaker_id' in m for m in ms)}/{len(ms)}")
    print(f"  id prefixes: {dict(Counter(i.rsplit('_', 1)[0] for i, _ in rows))}")
    print(f"  metadata keys (union): {sorted(set().union(*ms))}")
