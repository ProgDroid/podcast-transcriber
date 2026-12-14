"""Restore drill: prove a backup export restores into a working collection.

Usage (the export's three files fetched one by one, see docs/backups.md):

    uv run python restore_drill.py <export dir>       # in-process Chroma
    # or against a throwaway server, closer to how Fly runs it:
    docker run -d --rm --name restore-drill -p 8765:8000 chromadb/chroma:1.5.9
    uv run python restore_drill.py <export dir> --port 8765
    docker stop restore-drill

The in-process default uses the project's own chromadb (the same 1.5.9 the
server image pins) in a temporary directory, so no container is needed. Exit
0 only when every check passes. Local only: it never touches the live server,
and `restore_into` refuses a target collection that already holds records.

The checks, and what each one can and cannot see:

  1. `verify_export`: sha256 of both files, row counts, unique ids, finite
     embeddings; plus unit norms (cosine over normalized BGE vectors).
  2. Restore into an EMPTY collection created with the manifest's distance
     space (`distance_space`; a collection created without it gets l2).
  3. COMPLETENESS: the restored id set equals the export's, exactly.
  4. FIDELITY: sampled records read back by id carry the export's document,
     metadata and embedding.
  5. SELF-QUERIES: a record's own embedding returns it first. An exact TIE
     counts as a match: the corpus holds records with identical vectors
     (boilerplate intros and outros, cross-posted episodes; 163 groups in the
     2026-12-13 export), and which of two tied records comes first is
     arbitrary. Scored strictly, the second drill read 49/50 on a tie.
  6. RANKING: top-10 against exact numpy cosine search, ties counted, and the
     reported distance against `1 - cos`. Recall measures the approximate
     index Chroma builds on restore, not the backup, so its floor (0.95) only
     asks that the index works. The first drill read 1.000; the second
     (2026-12-14) read 0.977 to 0.983 tie-aware: stable across repeated
     queries of one index, varying a little between restores as the index is
     rebuilt. Checks 3 and 4 carry "nothing was lost".

`--sabotage` is the positive control: it damages the restored copy (one
record deleted, one record's metadata replaced) and must end DRILL FAILED.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import chromadb
import numpy as np

from corpus.backup import distance_space, load_export, restore_into, verify_export

FIDELITY_SAMPLE = 500
SELF_QUERIES = 50
PERTURBED = 30
TOP_K = 10
NOISE = 0.05
SEED = 20261214
RECALL_FLOOR = 0.95
TIE = 1e-6
PAGE = 1000


def _canon(meta) -> str:
    return json.dumps(meta or None, sort_keys=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir", type=Path)
    ap.add_argument(
        "--port", type=int, help="a local Chroma server; omit for in-process"
    )
    ap.add_argument(
        "--sabotage",
        action="store_true",
        help="positive control: damage the restored copy, expect DRILL FAILED",
    )
    args = ap.parse_args()
    failures: list[str] = []

    # 1. The export itself.
    manifest = verify_export(args.export_dir)
    ids, docs, metas, embs = load_export(args.export_dir)
    n = len(ids)
    index = {rid: k for k, rid in enumerate(ids)}
    worst_norm = float(np.abs(np.linalg.norm(embs, axis=1) - 1).max()) if n else 0.0
    print(f"verify_export: OK, {n} records, dimension {manifest['dimension']}")
    print(
        f"  backend {manifest['source'].get('backend')}, "
        f"created {manifest['created_at']}"
    )
    print(f"  max |norm - 1| = {worst_norm:.2e}")
    if worst_norm > 1e-3:
        failures.append(f"embeddings not unit-norm (max deviation {worst_norm:.2e})")

    # 2. Restore.
    space = distance_space(manifest)
    if args.port:
        client = chromadb.HttpClient(host="localhost", port=args.port)
        print(f"target: local server on port {args.port}")
    else:
        scratch = tempfile.mkdtemp(prefix="restore-drill-")
        client = chromadb.PersistentClient(path=scratch)
        print(f"target: in-process chromadb {chromadb.__version__} at {scratch}")
    col = client.create_collection(
        manifest["collection"], metadata={"hnsw:space": space}
    )
    t0 = time.monotonic()
    restored = restore_into(col, args.export_dir)
    print(
        f"restore_into: {restored} records in {time.monotonic() - t0:.0f} s "
        f"(space {space})"
    )

    rng = np.random.default_rng(SEED)
    fid = rng.choice(n, size=min(FIDELITY_SAMPLE, n), replace=False)

    if args.sabotage:
        # Lose one record and corrupt another's metadata, both inside the
        # fidelity sample, so checks 3 and 4 must each catch one.
        col.delete(ids=[ids[fid[0]]])
        col.update(ids=[ids[fid[1]]], metadatas=[{"sabotaged": True}])
        print(f"SABOTAGE: deleted {ids[fid[0]]}, altered metadata of {ids[fid[1]]}")

    # 3. Completeness.
    got_ids: list[str] = []
    offset = 0
    while True:
        page = col.get(include=[], limit=PAGE, offset=offset)
        if not page["ids"]:
            break
        got_ids.extend(page["ids"])
        offset += len(page["ids"])
    missing = set(ids) - set(got_ids)
    extra = set(got_ids) - set(ids)
    print(
        f"completeness: {len(got_ids)} ids read back, {len(missing)} missing, "
        f"{len(extra)} unexpected"
    )
    if missing or extra or len(got_ids) != n:
        failures.append(
            f"id set differs ({len(missing)} missing, {len(extra)} extra, "
            f"{len(got_ids)} read for {n})"
        )

    # 4. Fidelity by id.
    back = col.get(
        ids=[ids[i] for i in fid], include=["documents", "metadatas", "embeddings"]
    )
    by_id = {
        rid: (d, m, e)
        for rid, d, m, e in zip(
            back["ids"],
            back["documents"],
            back["metadatas"],
            back["embeddings"],
            strict=True,
        )
    }
    fid_ok = 0
    for i in fid:
        got = by_id.get(ids[i])
        if (
            got is not None
            and got[0] == docs[i]
            and _canon(got[1]) == _canon(metas[i])
            and np.allclose(np.asarray(got[2]), embs[i], atol=1e-6)
        ):
            fid_ok += 1
    print(f"fidelity: {fid_ok}/{len(fid)} records match document, metadata, vector")
    if fid_ok != len(fid):
        failures.append(f"fidelity {fid_ok}/{len(fid)}")

    # 5. Self-queries, ties counted.
    sample = rng.choice(n, size=min(SELF_QUERIES, n), replace=False)
    res = col.query(query_embeddings=embs[sample].tolist(), n_results=1, include=[])
    strict = tied = 0
    for row, i in enumerate(sample):
        j = index[res["ids"][row][0]]
        if j == i:
            strict += 1
        elif float(embs[i] @ embs[j]) > 1 - TIE:
            tied += 1
    print(
        f"self-queries: {strict + tied}/{len(sample)} "
        f"({strict} exact, {tied} returned an identical-vector twin)"
    )
    if strict + tied != len(sample):
        failures.append(f"self-queries {strict + tied}/{len(sample)}")

    # 6. Ranking against exact search, ties counted.
    base = rng.choice(n, size=min(PERTURBED, n), replace=False)
    noise = rng.normal(0, NOISE, size=(len(base), embs.shape[1]))
    q = embs[base] + noise.astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    exact = q @ embs.T
    res = col.query(query_embeddings=q.tolist(), n_results=TOP_K, include=["distances"])
    hits = 0
    worst_dist = 0.0
    for row in range(len(base)):
        kth = np.sort(exact[row])[-TOP_K]
        got = [index[rid] for rid in res["ids"][row]]
        hits += sum(exact[row][g] >= kth - TIE for g in got)
        for g, d in zip(got, res["distances"][row], strict=True):
            worst_dist = max(worst_dist, abs(d - (1 - exact[row][g])))
    recall = hits / (len(base) * TOP_K)
    print(
        f"ranking: top-{TOP_K} recall {recall:.3f} (floor {RECALL_FLOOR}); "
        f"max |distance - (1 - cos)| {worst_dist:.1e}"
    )
    if recall < RECALL_FLOOR:
        failures.append(f"recall {recall:.3f} < {RECALL_FLOOR}")
    if worst_dist > 1e-4:
        failures.append(f"distance error {worst_dist:.1e} > 1e-4")

    if failures:
        print("DRILL FAILED: " + "; ".join(failures))
        return 1
    print("DRILL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
