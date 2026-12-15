# Operations

Runbook for the things that are only done occasionally, and the verification
habits that caught real bugs while doing them.

## Verifying the corpus

```bash
uv run modal run migration/reconcile_report.py
```

Read-only. Compares the transcript volume, the store and the live feeds.
A healthy run looks like:

```
volume=439 feed=433 records=29160
MISSING (0)  EXTRA (0)  NON_CONTIGUOUS (0)  SHARED_PREFIXES (0)
EXCLUDED_WITH_RECORDS (0)  INCOMPLETE (0)  FEED_UNREACHABLE (6)  CLEAN: True
```

`FEED_UNREACHABLE` is expected and is **not** a fault: the earliest Jacob
Shapiro episodes have aged off the front of their feed.

> **Measured 2026-12-14, the first run against the self-hosted store** (until
> then this script read the retired Chroma Cloud copy, see Beads
> `viamodal-5vb`): `volume=469 feed=444 records=30960`, `MISSING (0)`,
> `EXCLUDED_WITH_RECORDS (0)`, `FEED_UNREACHABLE (27)`, `CLEAN: True`. The 27
> include volume files still under pre-renumbering names (for example 271 and
> 273, which the feed now numbers 343 and 345) as well as the aged-off front;
> not decomposed further. Treat 27 as the baseline from here.

> **This number GROWS — it is a moving baseline, not a constant.** The feed
> keeps a fixed window, so each time its front rolls, one more episode on the
> volume stops being feed-reachable. It read `6` (episodes 1-6) when this was
> written; **measured 2026-09-07 directly from the feed, episode 7 has also
> rolled off — the oldest entry the feed now emits is episode 8 (2022-06-03),
> so expect `7`.** Treat a value one higher than last time as normal, and only
> the *shape* described below as a fault. `volume=439 feed=433` above moves
> the same way: `feed` is a window, `volume` only grows.

> **A transient feed failure invalidates that show's verdict.** If
> `FEED_UNREACHABLE` lists *every* episode of a show, its feed did not load —
> that is the signature, as opposed to a handful of old episodes ageing off.
> `MISSING`, `EXTRA` and `NON_CONTIGUOUS` for that show are then **UNKNOWN**,
> not clean, because the comparison had nothing to compare against. Re-run
> before accepting the result. The discriminating check is the `feed=` count:
> a transient failure shows up as a drop there.

## Repairing a show

> Repairing *chunks*. For repairing *identity* -- an episode stored
> without a `speaker_id` because it was re-embedded with no audio, or
> because enrolment failed that night -- see **Identity repair** below.
> They are different actions with different containers, and a re-embed
> does not fix identity.

```bash
uv run modal run transcribe.py::transcribe \
  --feed-url "<feed url>" --show-name "<show name>"
```

Idempotent. Plans every episode and acts only where needed. Planning runs on
CPU; a GPU container starts only if there is real work.

Before running against the corpus, **pre-register what you expect** — which
episodes, which action, how many chunks — and compare afterwards. Every
production bug found in this project was found this way: by a real run's
output disagreeing with a number written down beforehand, never by reading
the code.

The plan output names an action per episode:

| Action | Meaning |
|---|---|
| `SKIP` | complete and current |
| `EMBED_ONLY` | transcript on disk, records missing or incomplete |
| `TRANSCRIBE` | no transcript |
| `EXCLUDE` | on the human exclusion list |
| `UNPARSEABLE` | transcript exists but yields no chunks — terminal |

### `TRANSCRIBE REFUSED`: the feed changed shape

A show whose plan holds more than `TRANSCRIBE_ANOMALY_THRESHOLD` (10)
`TRANSCRIBE`s gets none of them acted on (`corpus/planning.py`). The run still
does that show's embed and identity work, the other shows still run, and the
night fails loudly. A normal night plans 0-2 per show, so a large count means
the feed renumbered or re-dated its archive and the filename-keyed transcript
check no longer matches, not that new episodes arrived.

**2026-11-15, the case that produced it:** the JSP feed shifted every
`<itunes:episode>` by +72 (three by +73). 301 archive episodes looked
untranscribed. Two nights each spent the full 2h timeout re-transcribing them
until the nested `scheduled_job` → `transcribe` → `process_episodes` chain was
cancelled, and Observing Japan, scheduled last, never ran. The corpus was not
duplicated, because the GUID survived and `upsert_then_prune`'s GUID arm
removed the old-number records.

**The fix, without a GPU:** `migration/renumber.py` matches each feed entry to
its stored triple by GUID, re-keys the records (stored embeddings copied),
renames the transcript, and moves old files to `/renumbered/` on the volume.
Dry run first; apply only with `--expect-renames` / `--expect-orphans` from
the dry run. Take a `modal run backup.py` export before applying. Measured on
the 2026-11-15 apply: 299 renamed (15,313 records), 46 orphans archived,
count 30,550 before and after, JSP re-plan `0 to transcribe, 0 to re-embed`.
Its `FEEDS` holds only JSP; add the show the refusal names.

**Adding a show deliberately** (a bulk ingest) is refused too. Raise the
threshold in the commit that adds the show, and lower it afterwards.

### `FEED EMPTY`, `SHOW QUIET` and `FUTURE-DATED TRANSCRIPT`

Three ways a show fails that used to be silent (`corpus/alarms.py`; design
`docs/superpowers/specs/2026-12-15-empty-feed-alarm-design.md`). Each fails
only its own show; the other show still runs and the night ends in the usual
failure email. None of them writes or deletes anything.

- **`FEED EMPTY`**: the feed yielded 0 episodes with audio. Raised before
  planning, so the show does nothing that night. The message names the HTTP
  `status` (`none` when no response headers arrived: DNS, refused, or a stall
  past `FEED_TIMEOUT_S` in `transcribe.py`, 60 s per socket operation rather
  than in total; a status WITH an error means the headers came but the body
  read failed, and the partial body is discarded), `bozo` (feedparser could
  not parse the body; a well-formed HTML page can still read `bozo=False`),
  `entries` (`entries=12` with 0 episodes means the items lost their audio
  links) and the error. First check: fetch the feed from your
  own machine and compare. Modal and local fetches have disagreed before
  (Observing Japan on 2026-12-14: Modal got 0, a local fetch got 7), which
  points at the host treating Modal's traffic differently, not at the show.
- **`SHOW QUIET`**: the show's newest transcript on the volume is more than
  `QUIET_SHOW_DAYS` (45) days old. Largest gaps seen: 35 days (Cousins), 32
  (Jacob Shapiro). Raised after the night's work, so it never blocks repairs.
  Check the show's site for a hiatus, a cancellation or a moved feed. If
  Cousins publishes nothing after its 2026-12-04 episode, this first fires in
  the 2027-01-19 nightly.
- **`FUTURE-DATED TRANSCRIPT`**: a transcript of the show is dated after
  tomorrow (UTC). It is left out of the quiet check, which it would otherwise
  hold silent until that date. Check that episode's pubDate in the feed.

**An alarm you accept** (a cancelled show, a long break) has no mute: drop the
show from `scheduled_job`'s list and deploy, as was done for Observing Japan
(fe54073). Its stored episodes stay searchable.

## Cutting over to a new collection

Both apps read `CHROMA_COLLECTION` from the `podcast-secrets` Modal secret. It
is deliberately **one shared variable**: pointing writer and reader at
different collections is the failure it exists to prevent, and a cutover is
then one edit rather than two that must agree.

1. Copy and validate with `migration/` (see its own README notes).
2. Edit `CHROMA_COLLECTION` in the secret.
3. Redeploy **both** apps.
4. Verify with the tells below.

Three things worth knowing:

- **A wrong name fails loudly.** The reader uses `get_collection`, not
  `get_or_create_collection` — a typo raises instead of silently creating an
  empty collection and serving zero results, which looks exactly like a broken
  query and is much harder to diagnose.
- **There is no in-band version tell.** This runbook used to say `n_chunks` on
  a search result was one. It is not: `n_chunks` is put into the searcher's
  result dict at `mcp_server.py:126` and never rendered into the string a
  caller receives, so no consumer has ever been able to see it. Verified
  2026-09-02 against the deployed endpoint. It was also only ever a
  discriminator by accident — v2 happened to add the field — so a future
  migration that adds nothing would leave the tell silently useless, which is
  worse than having none at all. Use the log line below instead.
- **A warm container must be cycled, not waited out.** A container that
  entered `load()` before the cutover holds a `Collection` handle bound to the
  old collection. That handle has no name to re-resolve, so nothing raises and
  `get_collection` does not help — it serves the old data correctly and
  silently for as long as the container lives. `modal app stop
  podcast-mcp-server`, then redeploy.
- **After cycling, the log line is authoritative.** `load()` prints
  `Reading from collection: <name>` (`mcp_server.py:62`). That is the direct
  answer to what the reader is bound to, rather than an inference from a schema
  artefact. It is only unambiguous *after* a stop-and-redeploy, because that is
  what guarantees a single generation of containers — which is the same step
  the bullet above already requires, so the in-band tell was redundant with it.

If a future migration needs a probe readable from a response without stopping
production, **design one deliberately** — a small status tool returning the
collection name and count — rather than inheriting whatever field the new
schema happens to carry. Note it would cold-start the search class (CPU since
2026-11-16; it held a T4 before).

**`modal secret create --force` replaces the secret wholesale**, so re-supply
every key or you will silently drop one. Losing `MCP_ALLOWED_HOST` returns the
MCP endpoint to `421` on every call.

## Deleting records

> **There is no second copy of the corpus.** The v1 collection
> `podcast_transcripts` (28,541 records) was deleted on 2026-09-02 after a clean
> reconciliation, so `podcast_transcripts_v2` in `geo-podcasts-us` is now the
> only copy that exists — as is already true of the region, since the EU
> database went in July. Any destructive operation here is unrecoverable.

Three deletions have been performed: two cross-post duplicate episodes, the
v1 collection, and (2026-12-14) a third cross-post, JSP 339, a copy of
Geopolitical Cousins 3 (93 records, every text identical to the original's 93).
For a cross-post the delete is now `purge_excluded.py` (dry run, then
`--apply --expect N`): it deletes the stored records of every episode on the
exclusion list, selecting them as the write path does, so a dry run reading 0
for the older entries is its own control. The procedure is worth repeating
because the ordering is load-bearing (the 339 delete ran before its deploy and
the deploy followed the same night, inside the window before 09:00 UTC; do
not rely on that window):

1. **Add the exclusion first, and deploy it.** Otherwise the 09:00 UTC cron
   restores what you deleted the next morning.
2. **Prove the surviving copy exists.** For a cross-post, the question is not
   "does the copy exist" but "does the *original* still hold records". If it
   does not, deleting the copy destroys the only copy.
3. **Pre-register the counts and assert them in the script**, so a collection
   that moved since the probe causes a refusal rather than an unknown-size
   delete.
4. Re-run reconciliation. `MISSING (0)` afterwards is the end-to-end proof the
   exclusion works, and a stronger one than a planning run: the episodes are
   still in the reachable feed, so their absence from `MISSING` can only mean
   the feed-derived triple matches the exclusion triple exactly — using the
   same derivation the planner uses.

## Identity repair, and the phase gate

Design: [`docs/superpowers/specs/2026-09-05-identity-lifecycle-design.md`](superpowers/specs/2026-09-05-identity-lifecycle-design.md).
**Phases 1 and 2 are built and deployed.** Phase 2 went live as v13 on
2026-12-14, with `RECHUNK_CAP` raised to 25 after the one-episode trial. See
"Phase 2" at the bottom of this section.

### The key, and why it is not `speaker_id`

`identity_version` (`"1@1"` — `IDENTITY_RULES_VERSION@RULES_VERSION`) records
that identification **ran** over an episode's chunks under these rules. It
never carries an outcome.

The distinction is the whole point. `speaker_id` present means matched, absent
means unmatched, and **266 of the 970 archive clusters (27%) are legitimately
unmatched** — nobody enrolled speaks in them. A planner keyed on `speaker_id`
absence would re-download the audio of every one of those episodes every
night, forever. `identity_version` is what lets an episode where nobody
matched reach `SKIP` and stay there.

It is written on **every** chunk of an episode, including the chunks of
clusters that matched nobody, because `episode_state` reads metadata from one
arbitrary record. Non-uniformity is the one state that read cannot survive.

### The new action

`IDENTIFY_ONLY` — complete, rules-current, and `identity_version` missing or
stale. Ordered **last**, after the completeness and rules checks: identity is
derived from chunks, so chunks settle first.

`repair_identity` acts on it. It re-reads the **saved transcript**, identifies
from audio, and writes **metadata only** — it never re-diarises (labels would
not match the stored `speaker` values) and never re-transcribes (that moves
chunk boundaries). A mid-run kill is harmless.

### Reading the nightly output

```
identity backlog 312 (repairing 25 this run, 287 left)
repaired 25, verified current 25
```

- **`identity backlog N`** is ABSOLUTE, and it is the number to compare across
  nights. A backlog reported only as a delta is indistinguishable, on night 6
  of a drain, from a queue that has been stuck since night 2.
- **`verified current`** is RE-MEASURED, not `25 - 0`. After the repair the run
  re-plans only the episodes it just repaired and asks whether they are now
  identity-current. Arithmetic would be blind to precisely the failure a
  metadata-only `update()` invites: reporting success and writing nothing.
  `verified` below `repaired` raises.
- **`IDENTITY REPAIR REFUSED`** — the repair declined to half-fix an episode.
  Most often a stored `speaker_id` the fresh run does not confirm. Refusals
  write nothing at all, so the episode stays queued and says so again
  tomorrow.
- **`IDENTITY CONFLICT`** — one label maps to two people in stored records.
  **Do not read this as corruption.** A same-day unnumbered triple collision
  makes two distinct episodes share `episode_id_prefix` and interleave, at
  which point one label legitimately carries two people. Check the triple
  before concluding the stamps are bad.
- **`Repaired from saved map Episode N`** — the repair named the episode from
  the map a `RECHUNK` saved (see "Phase 2" below) and did not download audio.
  The plain `Repaired Episode N` line means it went to audio.

### The landing order — do these in order

**Status 2026-12-14: all four steps are done.** Step 3 was read that day
(backlog 0 / 1 / 0, the 1 being JSP ep 403); step 4 was commit `fad0d0f`
(cap raised to 25, deployed as v11); ep 403 was then repaired by a manual run
of v12 the same day (backlog 0). The steps below are kept as the record of how
it was done.

1. **Deploy with `IDENTITY_REPAIR_CAP = 0`** (its value at the time). The
   planner classifies and reports and acts on nothing. One night of real
   classification against production with no bandwidth spent.
   - Expected on that night: `IDENTIFY_ONLY` for essentially every episode,
     because nothing carries the key yet. **A small number here means the
     planner is not reading it.**
   - **MEASURED 2026-09-08 09:00 UTC: 428, as 345 / 76 / 7** — three backlog
     lines, one per show, because `scheduled_job` calls `transcribe.remote`
     once per show. The archive is 433 episodes (350 / 76 / 7) and the
     shortfall is JSP's alone, decomposing exactly:

     > 350 archive − 1 (ep 7, 2022-05-30, has rolled off the feed) − 4
     > (`corpus/exclusions.py` cross-posts: 271, 273, and the two unnumbered
     > 2026-07-29 / 2026-07-31) = **345**

     The JSP block prints all three classes and they sum to the feed:
     `4 EXCLUDE + 345 IDENTIFY_ONLY + 1 TRANSCRIBE = 350`. Subtracting the
     feed roll-off but forgetting the exclusion list is what produced an
     earlier prediction of 349, so check the `EXCLUDE` count before treating
     a four-episode gap as a fault.
2. **Run the stamp pass:**
   ```bash
   uv run modal run stamp_identity_version.py                      # dry run
   uv run modal run stamp_identity_version.py --apply --expect N   # N from the dry run
   ```
   Expected: **433** episodes across **3** shows (350 / 76 / 7). It verifies by
   reading back and refuses to report success on a partial stamp.

   **`N` is the CHUNK-update count the dry run prints, not the episode count.**
   The two numbers sit four lines apart in the same output and 433 is the
   wrong one. Measured 2026-09-08: 433 episodes, **`--expect 28644`**.

   **RUN 2026-09-08: `wrote 28644; read back 28644/28644 records carrying the
   version`, then `STAMP COMPLETE`.** `written` equalled `planned` (the gate
   saw no drift between the two calls) and `total` equalled `planned` (no
   non-episode rows inside the stamp set).

   The stamp set is built from `assignments.json` and does **not** filter
   `corpus/exclusions.py`, which is harmless: `plan_stamp_updates` selects by
   triple against the STORE, so JSP 271 and 273 — whose records were deleted
   by hand on 2026-09-01 — contribute zero chunk ids, and `verify_stamped`
   only counts records that exist. No refusal, no partial-stamp alarm.

   Reconciling the dry run: 29321 records held, 28644 planned, **677 not
   planned**. 161 of those are the two 2026-09-07 episodes (Cousins 77 at 115
   chunks, JSP 354 at 46), ingested under v7 and already stamped, so correctly
   outside a stamp set built from a 2026-09-04 assignments file — the same 161
   by which `records=29160` at the top of this file has grown. The remaining
   516 are records the planner never reaches, because it enumerates from the
   FEED and every feed episode already carries a classification line (see step
   1). Bounded rather than decomposed: they cannot enter the stamp and cannot
   enter the backlog. **Step 3 is the independent read on that** — if the next
   night is not 0, this residual is the first suspect.
3. **Confirm the next night's plan. Expect `0`, on all three shows.**
   - This corrects the wording that stood here before 2026-09-08, which said
     to expect "the episodes published since each show's archive boundary".
     That predated the v7 deploy. v7 went live 2026-09-07 18:21 UTC, **before**
     the only two post-boundary episodes were ingested, so Cousins 77 and JSP
     354 were stamped on the TRANSCRIBE path at ingest and never enter the
     backlog. Nothing else was published between the archive boundaries
     (2026-08-31, 2026-08-22, 2026-06-19) and 2026-09-07 — verified against
     all three live feeds on 2026-09-08.
   - **`428` here means the stamp did not land.** (Not 433: four of the
     archive's JSP episodes are `EXCLUDE` and one has rolled off the feed, so
     433 is a number the planner cannot print. See step 1.)
   - Aged-off episodes contribute 0 because `parse_all_episodes` never emits
     them. **That is exactly one episode, not six** — JSP ep 7 (2022-05-30);
     the feed's oldest entry is ep 8 (2022-06-03), measured 2026-09-08. The
     "six" was the `volume=439 feed=433` gap at the top of this file, which is
     a different quantity and does not belong to this step.
4. **Only then raise `IDENTITY_REPAIR_CAP` to 25**, as a one-line commit
   (done: `fad0d0f`, 2026-12-14). It is
   a constant and not an env var on purpose: a bandwidth bound changeable in
   the Modal dashboard with no code diff is the shape `resolve_collection_name`
   exists to refuse.

Caps are **per show, per run** — `scheduled_job` calls `transcribe.remote`
once per show behind its own `try`, so there is no cross-show accumulator.

### Phase 2: the delete, `RECHUNK`, and the saved map

Phase 1 carried two constraints: do not bump `RULES_VERSION`, and do not
re-transcribe an identified episode. Until phase 2 is deployed both apply.
**Deploying it lifts only the re-transcribe constraint.** A `RULES_VERSION`
bump had to wait until both of these held, and as of 2026-12-14 both do:

1. `RECHUNK_CAP` has been raised, after the one-episode trial (plan Task 7,
   `rechunk_trial.py`). At `0`, a bump moves the whole archive into `RECHUNK`
   and rewrites none of it. **Done:** trial passed, cap 25 (v14).
2. The parked crash case (Beads `viamodal-e5z`) is fixed. A `RECHUNK` or
   `TRANSCRIBE` that crashes between upsert batches, on an episode larger than
   the store batch (`BATCH = 250` chunks, `corpus/store.py`), leaves head
   records at the current versions over an unnamed tail. **Fixed:**
   `episode_state` now reports a version stamp only when every record of the
   episode agrees, so that episode plans `EMBED_ONLY`, then `IDENTIFY_ONLY`,
   and the repair names the tail (from the saved map after a `RECHUNK`, from
   audio after a `TRANSCRIBE`). Flow test:
   `tests/test_identity_phase2_flow.py::test_a_crash_between_upsert_batches_is_repaired_not_skipped`.
   `probe_uniformity.py` re-counts mixed episodes in the live store (0 of 464
   on 2026-12-14).

And **do not run `bulk_embed` on rules-stale episodes.** It still writes with
the merge, not the delete, so a re-chunk that adds chunks can certify a stale
name.

Status as of 2026-12-14: deployed as v13. The first manual run matched the
pre-registration below (`0 to rechunk (0 left)`, `identity backlog 0` on both
shows). The one-episode trial passed on Geopolitical Cousins ep 87 (90 records
deleted and rewritten, both names kept, map saved, `SKIP` after), with a backup
taken first (`2026-12-14T2330Z`, 31,053 records), and `RECHUNK_CAP` was then
raised to 25.

- **`RECHUNK`** is the planner action for an episode that has a parseable
  transcript and whose stored `rules_version` differs from `RULES_VERSION`.
  `decide_action` checks this before completeness, so it covers complete
  episodes, torn ones, and an episode with a transcript and zero records (its
  stored version reads as `None`). It rewrites the episode from the
  transcript already on the volume. It runs in `process_episodes`' T4
  container and embeds with BGE, but needs no whisper and no audio download.
  Unlike
  `EMBED_ONLY`, deletes the episode's records first, so a stale `speaker_id`
  cannot survive on a moved chunk boundary. Ordering and tests:
  `corpus/planning.py::decide_action`, `tests/test_planning.py`.
- **`TRANSCRIBE`** now also deletes first (`replace_identity=True` in
  `corpus/writing.py::upsert_then_prune`). The phase-1 guard that withheld
  `identity_version` after a re-transcribe, and its `IDENTITY NOT CERTIFIED`
  line, are removed. Book and other non-episode records are excluded from the
  delete; see `tests/test_write_path.py`. Since 2026-12-14 (Beads
  `viamodal-6a3`) the delete runs earlier, BEFORE the new transcript is
  written and committed (`corpus/writing.py::clear_before_commit`), so a run
  killed during identification or embedding cannot leave the old transcript's
  records beside the new one for the next night's carry to certify. The log
  line is `Transcript saved: <path> (N old record(s) deleted first)`.
- **`to rechunk (N left)`** is a new count on the nightly line
  `X to transcribe, Y to re-embed, Z to rechunk (N left).` `N` is what
  `RECHUNK_CAP` held back. `RECHUNK_CAP` is a constant in
  `corpus/planning.py`, per show per run. It shipped at `0` (the planner
  reported `RECHUNK` episodes and rewrote none) and was raised to `25` by its
  own commit after the one-episode trial on 2026-12-14. Check the file for its
  current value rather than this page.
- **`RECHUNK HELD: <show>: N episode(s) planned for RECHUNK held by
  RECHUNK_CAP = 0: epX (date), ...`** is a failure line, so the nightly
  ends as a failure whenever the cap holds an episode back. While the cap is
  `0` this names more than rules-stale episodes: an episode with a transcript
  and **zero records** also plans `RECHUNK` (a new episode whose first Chroma
  write failed, or a `TRANSCRIBE` that crashed after its delete). Such an
  episode is missing from search and nothing rewrites it until the cap is
  raised; before phase 2 it was `EMBED_ONLY` and healed the next night. The
  remedy is the one-episode trial (plan Task 7, `rechunk_trial.py`) and then
  the cap raise. Code and tests: `corpus/planning.py::cap_rechunk`,
  `tests/test_planning.py`.
- **`identity-maps/`** is a folder on the transcripts volume holding
  `<transcript stem>.json` files. One is written when a `RECHUNK`'s
  `corpus/rechunk.py::rechunk_write` save condition holds (read it there),
  and `rechunk_trial.py --apply` writes one for its episode. It records
  cluster to person, the transcript's sha256 and the `IDENTITY_VERSION` it was
  made under. It is written, and the volume committed, before the delete, so a
  crash after the delete does not lose the names. Code and tests:
  `corpus/identity_map.py`, `corpus/rechunk.py`, `tests/test_identity_map.py`.
  It is not written on `TRANSCRIBE`, because a re-transcribe changes what the
  cluster labels mean.
  A saved map is checked against the transcript and `IDENTITY_VERSION`, not
  against later edits to the records. **A manual `speaker_id` correction made
  at the same `IDENTITY_VERSION`** (for example with `backfill_speaker_id.py`)
  is not reflected in an existing map, and a later repair would apply the
  older map. Any such correction must bump `IDENTITY_RULES_VERSION` or delete
  that episode's file in `identity-maps/`.
- **`Repaired from saved map Episode N`** is what the repair prints when it
  used that map instead of audio. The rule for when a saved map is
  usable, and otherwise the repair falls back to audio, is
  `corpus/identity_map.py::identified_from_map` (for example, a different
  transcript hash or a different identity version makes it return `None`).
- `carry_identity` counts only stored records that carry the current
  `identity_version`, so an episode where identification never ran carries
  nothing and stays queued, rather than being certified with no names.

**Pre-registered for the first nightly after deploy:** `0 to rechunk` on both
shows (and `(0 left)`), and an unchanged `identity backlog 0`. Reason: the
2026-12-14 nightly and that day's manual run both planned `0 to re-embed` on
both shows, and under the old ordering that count included rules-stale
episodes, so no episode is expected to be rules-stale. This is unmeasured on
the new code until the first run. A nonzero count means something this page did
not expect: investigate before the next nightly. With the cap at `0` a nonzero
count also prints `RECHUNK HELD` and fails the run (see above).

## Pinning images

Each Modal image is built once and cached, so **each froze whatever versions
were current on its own build date**. The transcriber and MCP images name the
same unpinned requirements and resolved differently — torch 2.8.0 vs
2.11.0+cu128, transformers 4.57.6 vs 5.8.0, huggingface-hub 0.36.2 vs 1.14.0.

**The two images are not meant to agree.** Pin each to versions probed from
*its own* running image; carrying one image's numbers across to the other
would downgrade a working system. A pin the running system contradicts is
worse than no pin.

To probe an image's versions, replicate its spec **verbatim** so Modal's
content-addressing reuses the cache. If the run prints build lines instead of
reusing, the spec has drifted and the numbers are not the deployed ones.

`.add_local_python_source("corpus")` must stay **last** in the transcriber's
image chain.

## Watching a long Modal run

The local client is killed at ten minutes by some harnesses while the remote
function keeps going. Use `modal run --detach` so the run survives, then:

> **`modal app logs <id>` is not a completion probe.** It returns a window and
> exits 0 having possibly matched nothing, while the app still holds a running
> task. A short or empty log there is **UNKNOWN**, not failure.
>
> Completion is `modal app list` showing the app `stopped` with 0 tasks, **and**
> the terminal `All done.` marker present in the log. Check for the marker, not
> for the absence of errors.
